use anyhow::{bail, ensure, Context, Result};
use chrono::Local;
use futures::stream::StreamExt;
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::Client;
use serde_json::{json, Value};
use std::path::Path;
use tokio::io::AsyncWriteExt;

use crate::audio::{format_to_extension, preview_prefix, PcmParameters, PCM_PARAMETER_ERROR};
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
    let mut headers = Vec::new();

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

fn parse_chunk_pcm_parameters(
    response: &reqwest::Response,
    config: &AudioGenConfig<'_>,
) -> Result<PcmParameters> {
    let mut headers = response
        .headers()
        .get_all(reqwest::header::CONTENT_TYPE)
        .iter();
    let content_type = headers.next().and_then(|value| value.to_str().ok());
    if headers.next().is_some() {
        bail!(PCM_PARAMETER_ERROR);
    }

    match PcmParameters::from_content_type(content_type) {
        Ok(params) => Ok(params),
        Err(err) => {
            let allows_fallback = match content_type.map(str::trim) {
                None => true,
                Some(ct) => {
                    ct.eq_ignore_ascii_case("application/octet-stream")
                        || ct.eq_ignore_ascii_case("audio/pcm")
                }
            };
            if allows_fallback {
                if let Some(fallback) =
                    PcmParameters::from_provider_format_fallback(config.provider, config.format)
                {
                    return Ok(fallback);
                }
            }
            Err(err)
        }
    }
}

fn green_text(text: &str) -> String {
    format!("\x1b[92m{}\x1b[0m", text)
}

/// Generates audio files for each chunk of text using the specified API endpoint.
/// Returns `(timestamp, sanitized_voice_tag, pcm_parameters)` where `pcm_parameters`
/// is populated and verified consistent across chunks when downloading raw PCM.
pub async fn generate_audio_files(
    chunks: &[String],
    output_dir: &Path,
    client: &Client,
    config: &AudioGenConfig<'_>,
) -> Result<(String, String, Option<PcmParameters>)> {
    if chunks.is_empty() {
        bail!("Input text produced no non-empty chunks to synthesize.");
    }

    let mut pcm_parameters = None;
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
        let mut request = client.post(&built.url);
        for (name, value) in &built.headers {
            request = request.header(name, value);
        }
        let request = request.json(&built.body);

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
        let chunk_pcm_parameters =
            (file_ext == "pcm").then(|| parse_chunk_pcm_parameters(&response, config));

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
                // Save the audio before reporting invalid metadata so it can be recovered.
                if let Some(parameters) = chunk_pcm_parameters {
                    let parameters = parameters?;
                    if let Some(previous) = pcm_parameters {
                        ensure!(
                            previous == parameters,
                            "PCM parameters differ between chunks; ffmpeg cannot be called to produce mp3."
                        );
                    }
                    pcm_parameters = Some(parameters);
                }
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

    Ok((date_time_string, voice_tag, pcm_parameters))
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

    async fn spawn_tts_mock_seq(
        responses: Vec<(&'static str, Option<&'static str>, &'static [u8])>,
    ) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            for (status_line, content_type, body) in responses {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 4096];
                let _ = stream.read(&mut buf).await.unwrap();
                let ct_header = content_type
                    .map(|ct| format!("Content-Type: {}\r\n", ct))
                    .unwrap_or_default();
                let header = format!(
                    "HTTP/1.1 {}\r\n{}Content-Length: {}\r\nConnection: close\r\n\r\n",
                    status_line,
                    ct_header,
                    body.len()
                );
                stream.write_all(header.as_bytes()).await.unwrap();
                stream.write_all(body).await.unwrap();
            }
        });
        (format!("http://{}", addr), handle)
    }

    #[tokio::test]
    async fn synthesis_sends_one_json_content_type_and_parseable_body() {
        for provider in [
            TtsProvider::OpenAI,
            TtsProvider::OpenRouter,
            TtsProvider::Custom,
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let handle = tokio::spawn(async move {
                let (mut stream, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                let (header_end, content_length) = loop {
                    let mut buf = [0u8; 1024];
                    let n = stream.read(&mut buf).await.unwrap();
                    assert_ne!(n, 0);
                    request.extend_from_slice(&buf[..n]);
                    if let Some(pos) = request.windows(4).position(|w| w == b"\r\n\r\n") {
                        let header_end = pos + 4;
                        let headers = std::str::from_utf8(&request[..pos]).unwrap();
                        let content_types: Vec<_> = headers
                            .lines()
                            .filter_map(|line| line.split_once(':'))
                            .filter(|(name, _)| name.eq_ignore_ascii_case("content-type"))
                            .map(|(_, value)| value.trim())
                            .collect();
                        assert_eq!(content_types, ["application/json"]);
                        let content_length = headers
                            .lines()
                            .filter_map(|line| line.split_once(':'))
                            .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
                            .unwrap()
                            .1
                            .trim()
                            .parse::<usize>()
                            .unwrap();
                        break (header_end, content_length);
                    }
                };
                while request.len() < header_end + content_length {
                    let mut buf = [0u8; 1024];
                    let n = stream.read(&mut buf).await.unwrap();
                    assert_ne!(n, 0);
                    request.extend_from_slice(&buf[..n]);
                }
                let body: Value =
                    serde_json::from_slice(&request[header_end..header_end + content_length])
                        .unwrap();
                assert_eq!(body["model"], "test-model");
                assert_eq!(body["input"], "Hello");
                stream
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\nConnection: close\r\n\r\nMP3",
                    )
                    .await
                    .unwrap();
            });
            let dir = unique_temp_dir("json_request");
            let custom_headers = vec![("Content-Type".to_string(), "application/json".to_string())];
            let mut cfg = base_config(provider, &url);
            if provider == TtsProvider::Custom {
                cfg.custom_headers = &custom_headers;
            }
            let result =
                generate_audio_files(&["Hello".to_string()], &dir, &Client::new(), &cfg).await;
            handle.await.unwrap();
            result.unwrap();
            fs::remove_dir_all(&dir).unwrap();
        }
    }

    #[tokio::test]
    async fn generate_audio_files_streams_bytes_with_sanitized_voice_tag() {
        let (url, handle) =
            spawn_tts_mock_seq(vec![("200 OK", Some("audio/mpeg"), b"FAKE_MP3_BYTES")]).await;
        let dir = unique_temp_dir("ok");
        let mut cfg = base_config(TtsProvider::OpenRouter, &url);
        cfg.voice = "vendor/Voice Name";

        let chunks = vec!["Hello world".to_string()];
        let client = Client::new();
        let (ts, voice_tag, pcm_params) = generate_audio_files(&chunks, &dir, &client, &cfg)
            .await
            .unwrap();
        handle.await.unwrap();

        assert_eq!(voice_tag, "vendorVoiceName");
        assert!(pcm_params.is_none());
        let saved = dir.join(format!("tmp_{}_{}_chunk000001.mp3", ts, voice_tag));
        assert_eq!(fs::read(&saved).unwrap(), b"FAKE_MP3_BYTES");

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn generate_audio_files_errors_when_all_chunks_fail() {
        let (url, handle) = spawn_tts_mock_seq(vec![(
            "500 Internal Server Error",
            Some("text/plain"),
            b"boom",
        )])
        .await;
        let dir = unique_temp_dir("fail");
        let cfg = base_config(TtsProvider::OpenAI, &url);
        let chunks = vec!["Hello".to_string()];
        let client = Client::new();

        let err = generate_audio_files(&chunks, &dir, &client, &cfg)
            .await
            .unwrap_err();
        handle.await.unwrap();
        assert!(err.to_string().contains("failed to synthesize"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn generate_audio_files_parses_openrouter_pcm_headers() {
        let (url, handle) = spawn_tts_mock_seq(vec![(
            "200 OK",
            Some("audio/pcm;rate=44100;channels=1"),
            b"PCM1",
        )])
        .await;
        let dir = unique_temp_dir("pcm_ok");
        let mut cfg = base_config(TtsProvider::OpenRouter, &url);
        cfg.format = "pcm";

        let chunks = vec!["Hello".to_string()];
        let client = Client::new();
        let (_ts, _voice_tag, pcm_params) = generate_audio_files(&chunks, &dir, &client, &cfg)
            .await
            .unwrap();
        handle.await.unwrap();

        assert_eq!(
            pcm_params,
            Some(PcmParameters {
                sample_rate: 44_100,
                channels: 1
            })
        );
        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn generate_audio_files_saves_chunk_before_erroring_on_missing_openrouter_pcm_headers() {
        let (url, handle) = spawn_tts_mock_seq(vec![("200 OK", None, b"SAVED_PCM")]).await;
        let dir = unique_temp_dir("pcm_missing");
        let mut cfg = base_config(TtsProvider::OpenRouter, &url);
        cfg.format = "pcm";

        let chunks = vec!["Hello".to_string()];
        let client = Client::new();
        let err = generate_audio_files(&chunks, &dir, &client, &cfg)
            .await
            .unwrap_err();
        handle.await.unwrap();

        assert_eq!(err.to_string(), PCM_PARAMETER_ERROR);
        let saved_files: Vec<_> = fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("pcm"))
            .collect();
        assert_eq!(saved_files.len(), 1);
        assert_eq!(fs::read(saved_files[0].path()).unwrap(), b"SAVED_PCM");

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn generate_audio_files_rejects_mismatched_pcm_parameters_across_chunks() {
        let (url, handle) = spawn_tts_mock_seq(vec![
            ("200 OK", Some("audio/pcm;rate=44100;channels=1"), b"P1"),
            ("200 OK", Some("audio/pcm;rate=24000;channels=1"), b"P2"),
        ])
        .await;
        let dir = unique_temp_dir("pcm_mismatch");
        let mut cfg = base_config(TtsProvider::OpenRouter, &url);
        cfg.format = "pcm";

        let chunks = vec!["One".to_string(), "Two".to_string()];
        let client = Client::new();
        let err = generate_audio_files(&chunks, &dir, &client, &cfg)
            .await
            .unwrap_err();
        handle.await.unwrap();

        assert_eq!(
            err.to_string(),
            "PCM parameters differ between chunks; ffmpeg cannot be called to produce mp3."
        );
        let saved_count = fs::read_dir(&dir).unwrap().count();
        assert_eq!(saved_count, 2);

        let _ = fs::remove_dir_all(&dir);
    }

    #[tokio::test]
    async fn generate_audio_files_uses_elevenlabs_pcm_fallback_for_bare_audio_pcm() {
        let (url, handle) = spawn_tts_mock_seq(vec![("200 OK", Some("audio/pcm"), b"ELPCM")]).await;
        let dir = unique_temp_dir("el_pcm");
        let mut cfg = base_config(TtsProvider::ElevenLabs, &url);
        cfg.format = "pcm_24000";

        let chunks = vec!["Hello".to_string()];
        let client = Client::new();
        let (_ts, _voice_tag, pcm_params) = generate_audio_files(&chunks, &dir, &client, &cfg)
            .await
            .unwrap();
        handle.await.unwrap();

        assert_eq!(
            pcm_params,
            Some(PcmParameters {
                sample_rate: 24_000,
                channels: 1
            })
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
