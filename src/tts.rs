use anyhow::{bail, Context, Result};
use chrono::Local;
use futures::stream::StreamExt;
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::Client;
use serde_json::{json, Value};
use std::path::Path;
use tokio::io::AsyncWriteExt;

use crate::audio::{format_to_extension, preview_prefix};
use crate::discovery::{is_openrouter_url, OPENROUTER_HTTP_REFERER, OPENROUTER_TITLE};
use crate::provider::{sanitize_filename_component, TtsProvider};

/// Configuration for audio generation, grouping all parameters needed by the TTS API call.
pub struct AudioGenConfig<'a> {
    pub model: &'a str,
    pub voice: &'a str,
    pub format: &'a str,
    pub api_key: &'a str,
    pub speed: f32,
    pub include_speed: bool,
    pub api_endpoint: &'a str,
    pub provider: TtsProvider,
    pub elevenlabs_model: &'a str,
    pub elevenlabs_stability: f32,
    pub elevenlabs_similarity: f32,
    pub custom_headers: &'a [(String, String)],
}

/// Pure representation of an outgoing TTS HTTP request (for testability and clarity).
#[derive(Debug, Clone, PartialEq)]
pub struct BuiltTtsRequest {
    pub url: String,
    pub headers: Vec<(String, String)>,
    pub body: Value,
}

/// Builds the provider-specific URL, headers, and JSON body for a single text chunk.
pub fn build_tts_request(config: &AudioGenConfig<'_>, chunk_text: &str) -> BuiltTtsRequest {
    let mut headers = vec![("Content-Type".to_string(), "application/json".to_string())];

    match config.provider {
        TtsProvider::OpenAI => {
            if !config.api_key.is_empty() {
                headers.push((
                    "Authorization".to_string(),
                    format!("Bearer {}", config.api_key),
                ));
            }
            let body = json!({
                "model": config.model,
                "voice": config.voice.to_ascii_lowercase(),
                "input": chunk_text,
                "speed": config.speed,
                "response_format": config.format,
            });
            BuiltTtsRequest {
                url: config.api_endpoint.to_string(),
                headers,
                body,
            }
        }
        TtsProvider::OpenRouter => {
            if !config.api_key.is_empty() {
                headers.push((
                    "Authorization".to_string(),
                    format!("Bearer {}", config.api_key),
                ));
            }
            headers.push((
                "HTTP-Referer".to_string(),
                OPENROUTER_HTTP_REFERER.to_string(),
            ));
            headers.push(("X-Title".to_string(), OPENROUTER_TITLE.to_string()));

            let mut obj = serde_json::Map::new();
            obj.insert("model".to_string(), json!(config.model));
            // Preserve exact voice casing for OpenRouter backend providers.
            obj.insert("voice".to_string(), json!(config.voice));
            obj.insert("input".to_string(), json!(chunk_text));
            obj.insert("response_format".to_string(), json!(config.format));
            if config.include_speed {
                obj.insert("speed".to_string(), json!(config.speed));
            }
            BuiltTtsRequest {
                url: config.api_endpoint.to_string(),
                headers,
                body: Value::Object(obj),
            }
        }
        TtsProvider::Custom => {
            if !config.api_key.is_empty() {
                headers.push((
                    "Authorization".to_string(),
                    format!("Bearer {}", config.api_key),
                ));
            }
            if is_openrouter_url(config.api_endpoint) {
                headers.push((
                    "HTTP-Referer".to_string(),
                    OPENROUTER_HTTP_REFERER.to_string(),
                ));
                headers.push(("X-Title".to_string(), OPENROUTER_TITLE.to_string()));
            }
            for (name, value) in config.custom_headers {
                if !name.trim().is_empty() {
                    headers.push((name.trim().to_string(), value.trim().to_string()));
                }
            }

            let mut obj = serde_json::Map::new();
            obj.insert("model".to_string(), json!(config.model));
            // Preserve exact voice casing for custom endpoints.
            obj.insert("voice".to_string(), json!(config.voice));
            obj.insert("input".to_string(), json!(chunk_text));
            obj.insert("response_format".to_string(), json!(config.format));
            if config.include_speed {
                obj.insert("speed".to_string(), json!(config.speed));
            }
            BuiltTtsRequest {
                url: config.api_endpoint.to_string(),
                headers,
                body: Value::Object(obj),
            }
        }
        TtsProvider::ElevenLabs => {
            let url = if config.api_endpoint.contains("output_format=") {
                config.api_endpoint.to_string()
            } else if config.api_endpoint.contains('?') {
                format!("{}&output_format={}", config.api_endpoint, config.format)
            } else {
                format!("{}?output_format={}", config.api_endpoint, config.format)
            };
            if !config.api_key.is_empty() {
                headers.push(("xi-api-key".to_string(), config.api_key.to_string()));
            }
            let body = json!({
                "text": chunk_text,
                "model_id": config.elevenlabs_model,
                "voice_settings": {
                    "stability": config.elevenlabs_stability,
                    "similarity_boost": config.elevenlabs_similarity,
                }
            });
            BuiltTtsRequest { url, headers, body }
        }
    }
}

fn green_text(text: &str) -> String {
    format!("\x1b[92m{}\x1b[0m", text)
}

/// Generates audio files for each chunk of text using the specified API endpoint.
/// Returns `(timestamp, sanitized_voice_tag)` for identifying the generated files.
pub async fn generate_audio_files(
    chunks: &[String],
    output_dir: &Path,
    client: &Client,
    config: &AudioGenConfig<'_>,
) -> Result<(String, String)> {
    if chunks.is_empty() {
        bail!("Input text produced no non-empty chunks to synthesize.");
    }

    let date_time_string = Local::now().format("%Y%m%d%H%M%S").to_string();
    let voice_tag = sanitize_filename_component(config.voice);
    let mut succeeded = 0usize;
    let mut failed = 0usize;

    let max_chars = match config.provider {
        TtsProvider::OpenAI => 4096,
        TtsProvider::ElevenLabs | TtsProvider::OpenRouter | TtsProvider::Custom => 5000,
    };

    for (i, chunk_string) in chunks.iter().enumerate() {
        println!("〰️〰️〰️〰️〰️〰️");
        println!(
            "{} {:06} of {}",
            green_text("Processing chunk"),
            i + 1,
            chunks.len()
        );
        println!("Input String: {}...", preview_prefix(chunk_string, 60));

        if chunk_string.len() > max_chars {
            eprintln!(
                "Warning: Chunk {:06} exceeds {} characters ({}). Attempting to process, but it might fail.",
                i + 1,
                max_chars,
                chunk_string.len()
            );
        }

        let pb = ProgressBar::new_spinner();
        pb.set_style(
            ProgressStyle::default_spinner()
                .tick_chars("⠁⠂⠄⡀⢀⠠⠐⠈ ")
                .template("{spinner:.green} {msg}")?,
        );
        pb.set_message(format!("Sending chunk {} to API...", i + 1));

        let built = build_tts_request(config, chunk_string);
        let mut request = client.post(&built.url).json(&built.body);
        for (name, value) in &built.headers {
            request = request.header(name, value);
        }

        let response = request.send().await;
        pb.set_message(format!("Waiting for response for chunk {}...", i + 1));

        let response = match response {
            Ok(resp) => resp,
            Err(e) => {
                failed += 1;
                pb.finish_with_message(format!(
                    "❌ Error sending request for chunk {}: {}",
                    i + 1,
                    e
                ));
                continue;
            }
        };

        if !response.status().is_success() {
            failed += 1;
            let status = response.status();
            let error_text = response
                .text()
                .await
                .unwrap_or_else(|_| "Could not read error response body".to_string());

            pb.finish_with_message(format!(
                "❌ API Error for chunk {}: Status Code: {}. Response: {}",
                i + 1,
                status,
                error_text
            ));
            continue;
        }

        let file_ext = format_to_extension(config.format);
        let file_name = format!(
            "tmp_{}_{}_chunk{:06}.{}",
            date_time_string,
            voice_tag,
            i + 1,
            file_ext
        );
        let file_path = output_dir.join(&file_name);

        let file_result = async {
            let mut file = tokio::fs::File::create(&file_path)
                .await
                .context("Failed to create file")?;
            let mut stream = response.bytes_stream();
            while let Some(item) = stream.next().await {
                let chunk_bytes = item.context("Failed to read chunk from response stream")?;
                file.write_all(&chunk_bytes)
                    .await
                    .context("Failed to write chunk to file")?;
            }
            file.flush().await.context("Failed to flush audio file")?;
            Ok::<(), anyhow::Error>(())
        }
        .await;

        match file_result {
            Ok(()) => {
                succeeded += 1;
                pb.finish_with_message(format!(
                    "✅ Chunk {} audio saved as {}",
                    i + 1,
                    file_path.display()
                ));
            }
            Err(e) => {
                failed += 1;
                pb.finish_with_message(format!("❌ Error saving audio for chunk {}: {}", i + 1, e));
                if let Err(rm_err) = tokio::fs::remove_file(&file_path).await {
                    eprintln!(
                        "Warning: Failed to clean up partial file {}: {}",
                        file_path.display(),
                        rm_err
                    );
                }
            }
        }
    }

    if succeeded == 0 {
        bail!(
            "All {} chunk(s) failed to synthesize. Check the API errors above.",
            chunks.len()
        );
    }

    if failed > 0 {
        eprintln!(
            "Warning: {}/{} chunk(s) failed; combining the {} succeeded chunk(s).",
            failed,
            chunks.len(),
            succeeded
        );
    }

    Ok((date_time_string, voice_tag))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};
    use tokio::io::AsyncReadExt;
    use tokio::net::TcpListener;

    fn base_config(provider: TtsProvider, endpoint: &str) -> AudioGenConfig<'_> {
        AudioGenConfig {
            model: "test-model",
            voice: "AlloyVoice",
            format: "mp3",
            api_key: "secret-key",
            speed: 1.25,
            include_speed: true,
            api_endpoint: endpoint,
            provider,
            elevenlabs_model: "eleven_turbo_v2_5",
            elevenlabs_stability: 0.5,
            elevenlabs_similarity: 0.75,
            custom_headers: &[],
        }
    }

    fn unique_temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ttsrs_tts_test_{}_{}_{}",
            name,
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn build_request_openai_lowercases_voice() {
        let cfg = base_config(
            TtsProvider::OpenAI,
            "https://api.openai.com/v1/audio/speech",
        );
        let built = build_tts_request(&cfg, "hello");
        assert_eq!(built.body["voice"], "alloyvoice");
        assert_eq!(built.body["speed"], 1.25);
        assert!(built
            .headers
            .contains(&("Authorization".to_string(), "Bearer secret-key".to_string())));
    }

    #[test]
    fn build_request_openrouter_preserves_case_and_omits_speed_when_disabled() {
        let mut cfg = base_config(
            TtsProvider::OpenRouter,
            "https://openrouter.ai/api/v1/audio/speech",
        );
        cfg.voice = "Rachel_Pro";
        cfg.include_speed = false;

        let built = build_tts_request(&cfg, "hello");
        assert_eq!(built.body["voice"], "Rachel_Pro");
        assert!(built.body.get("speed").is_none());
        assert!(built
            .headers
            .contains(&("X-Title".to_string(), "ttsrs".to_string())));
        assert!(built.headers.iter().any(|(k, _)| k == "HTTP-Referer"));
    }

    #[test]
    fn build_request_elevenlabs_appends_output_format_query_param() {
        let mut cfg = base_config(
            TtsProvider::ElevenLabs,
            "https://api.elevenlabs.io/v1/text-to-speech/voice123",
        );
        cfg.format = "mp3_44100_192";
        let built = build_tts_request(&cfg, "hello");
        assert_eq!(
            built.url,
            "https://api.elevenlabs.io/v1/text-to-speech/voice123?output_format=mp3_44100_192"
        );
        assert!(built
            .headers
            .contains(&("xi-api-key".to_string(), "secret-key".to_string())));
        assert_eq!(built.body["text"], "hello");
        assert_eq!(built.body["model_id"], "eleven_turbo_v2_5");

        // Does not duplicate if already present
        cfg.api_endpoint =
            "https://api.elevenlabs.io/v1/text-to-speech/voice123?output_format=pcm_16000";
        let built2 = build_tts_request(&cfg, "hello");
        assert_eq!(built2.url, cfg.api_endpoint);
    }

    #[test]
    fn build_request_custom_skips_empty_auth_and_appends_custom_headers() {
        let custom_headers = vec![("X-Org-Id".to_string(), "org-42".to_string())];
        let mut cfg = base_config(TtsProvider::Custom, "http://localhost:1234/v1/audio/speech");
        cfg.api_key = "";
        cfg.custom_headers = &custom_headers;
        let built = build_tts_request(&cfg, "hi");
        assert!(!built.headers.iter().any(|(k, _)| k == "Authorization"));
        assert!(built
            .headers
            .contains(&("X-Org-Id".to_string(), "org-42".to_string())));
        assert_eq!(built.body["voice"], "AlloyVoice");
    }

    async fn spawn_tts_mock(
        status_line: &'static str,
        body: &'static [u8],
    ) -> (String, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let n = stream.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let header = format!(
                "HTTP/1.1 {}\r\nContent-Type: audio/mpeg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                status_line,
                body.len()
            );
            stream.write_all(header.as_bytes()).await.unwrap();
            stream.write_all(body).await.unwrap();
            req
        });
        (format!("http://{}", addr), handle)
    }

    #[tokio::test]
    async fn generate_audio_files_streams_bytes_with_sanitized_voice_tag() {
        let (url, handle) = spawn_tts_mock("200 OK", b"FAKE_MP3_BYTES").await;
        let dir = unique_temp_dir("ok");
        let mut cfg = base_config(TtsProvider::OpenRouter, &url);
        cfg.voice = "vendor/Voice Name";

        let chunks = vec!["Hello world".to_string()];
        let client = Client::new();
        let (ts, voice_tag) = generate_audio_files(&chunks, &dir, &client, &cfg)
            .await
            .unwrap();
        let _ = handle.await.unwrap();

        assert_eq!(voice_tag, "vendorVoiceName");
        let saved = dir.join(format!("tmp_{}_{}_chunk000001.mp3", ts, voice_tag));
        assert_eq!(fs::read(&saved).unwrap(), b"FAKE_MP3_BYTES");

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn generate_audio_files_errors_when_all_chunks_fail() {
        let (url, handle) = spawn_tts_mock("500 Internal Server Error", b"boom").await;
        let dir = unique_temp_dir("fail");
        let cfg = base_config(TtsProvider::OpenAI, &url);
        let chunks = vec!["Hello".to_string()];
        let client = Client::new();

        let err = generate_audio_files(&chunks, &dir, &client, &cfg)
            .await
            .unwrap_err();
        let _ = handle.await.unwrap();
        assert!(err.to_string().contains("failed to synthesize"));

        let _ = fs::remove_dir_all(&dir);
    }
}
