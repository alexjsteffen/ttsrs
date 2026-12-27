use anyhow::{bail, Context, Result};
use reqwest::Client;
use serde_json::Value;
use std::fmt::Write as _;
use std::time::Duration;

use crate::provider::{TtsProvider, OPENAI_FORMATS};

pub const OPENROUTER_SPEECH_ENDPOINT: &str = "https://openrouter.ai/api/v1/audio/speech";
pub const OPENROUTER_SPEECH_MODELS_URL: &str = "https://openrouter.ai/api/v1/audio/speech/models";
pub const OPENROUTER_HTTP_REFERER: &str = "https://github.com/alexjsteffen/ttsrs";
pub const OPENROUTER_TITLE: &str = "ttsrs";

/// Metadata for a discovered TTS model and its supported parameters.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechModelInfo {
    pub id: String,
    pub name: String,
    pub description: Option<String>,
    pub voices: Vec<String>,
    pub formats: Vec<String>,
    pub speed_range: Option<(f32, f32)>,
}

impl SpeechModelInfo {
    /// Returns true if the model advertises a speed range parameter.
    pub fn supports_speed(&self) -> bool {
        self.speed_range.is_some()
    }
}

/// Returns true if the URL appears to target OpenRouter.
pub fn is_openrouter_url(url: &str) -> bool {
    url.to_ascii_lowercase().contains("openrouter.ai")
}

/// Derives the models discovery URL for a provider and endpoint configuration.
pub fn derive_models_url(
    provider: TtsProvider,
    endpoint_url: Option<&str>,
    explicit_models_url: Option<&str>,
) -> Option<String> {
    if let Some(explicit) = explicit_models_url.map(str::trim).filter(|s| !s.is_empty()) {
        return Some(explicit.to_string());
    }

    match provider {
        TtsProvider::OpenRouter => Some(OPENROUTER_SPEECH_MODELS_URL.to_string()),
        TtsProvider::Custom => {
            let endpoint = endpoint_url?.trim();
            if endpoint.is_empty() {
                return None;
            }
            if is_openrouter_url(endpoint) {
                return Some(OPENROUTER_SPEECH_MODELS_URL.to_string());
            }
            let without_query = endpoint.split('?').next().unwrap_or(endpoint);
            let trimmed = without_query.trim_end_matches('/');
            trimmed
                .strip_suffix("/audio/speech")
                .map(|base| format!("{}/models", base))
        }
        TtsProvider::OpenAI | TtsProvider::ElevenLabs => None,
    }
}

fn push_unique(target: &mut Vec<String>, value: &str) {
    let trimmed = value.trim();
    if !trimmed.is_empty() && !target.iter().any(|existing| existing == trimmed) {
        target.push(trimmed.to_string());
    }
}

fn extract_speech_params(
    modalities: Option<&Vec<Value>>,
    voices: &mut Vec<String>,
    formats: &mut Vec<String>,
    speed_range: &mut Option<(f32, f32)>,
    saw_speech_modality: &mut bool,
) {
    let Some(items) = modalities else {
        return;
    };
    for modality in items {
        let is_speech = modality
            .get("type")
            .and_then(Value::as_str)
            .map(|t| t.eq_ignore_ascii_case("speech"))
            .unwrap_or(false);
        if !is_speech {
            continue;
        }
        *saw_speech_modality = true;

        let Some(params) = modality
            .get("supported_parameters")
            .and_then(Value::as_object)
        else {
            continue;
        };

        if let Some(voice_values) = params
            .get("voice")
            .and_then(|v| v.get("values"))
            .and_then(Value::as_array)
        {
            for voice in voice_values {
                if let Some(s) = voice.as_str() {
                    push_unique(voices, s);
                }
            }
        }

        if let Some(format_values) = params
            .get("response_format")
            .and_then(|v| v.get("values"))
            .and_then(Value::as_array)
        {
            for fmt in format_values {
                if let Some(s) = fmt.as_str() {
                    push_unique(formats, s);
                }
            }
        }

        if let Some(speed) = params.get("speed").and_then(Value::as_object) {
            if let (Some(min), Some(max)) = (
                speed.get("min").and_then(Value::as_f64),
                speed.get("max").and_then(Value::as_f64),
            ) {
                let min_f = min as f32;
                let max_f = max as f32;
                if min_f.is_finite() && max_f.is_finite() && min_f <= max_f {
                    *speed_range = match *speed_range {
                        None => Some((min_f, max_f)),
                        Some((cur_min, cur_max)) => Some((cur_min.min(min_f), cur_max.max(max_f))),
                    };
                }
            }
        }
    }
}

/// Parses either OpenRouter's `/api/v1/audio/speech/models` payload or a generic
/// OpenAI-compatible `/v1/models` payload into a sorted list of `SpeechModelInfo`.
pub fn parse_speech_models_json(body: &str) -> Result<Vec<SpeechModelInfo>> {
    let root: Value =
        serde_json::from_str(body).context("Failed to parse models discovery response as JSON")?;
    let data = root
        .get("data")
        .and_then(Value::as_array)
        .context("Models response JSON is missing a top-level 'data' array")?;

    let mut models = Vec::new();

    for entry in data {
        let Some(id) = entry
            .get("id")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };

        let name = entry
            .get("name")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(id)
            .to_string();

        let description = entry
            .get("description")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(ToString::to_string);

        let mut voices = Vec::new();
        let mut formats = Vec::new();
        let mut speed_range = None;
        let mut saw_speech_modality = false;

        extract_speech_params(
            entry.get("output_modalities").and_then(Value::as_array),
            &mut voices,
            &mut formats,
            &mut speed_range,
            &mut saw_speech_modality,
        );

        if let Some(endpoints) = entry.get("endpoints").and_then(Value::as_array) {
            for endpoint in endpoints {
                extract_speech_params(
                    endpoint.get("output_modalities").and_then(Value::as_array),
                    &mut voices,
                    &mut formats,
                    &mut speed_range,
                    &mut saw_speech_modality,
                );
            }
        }

        if formats.is_empty() {
            if saw_speech_modality {
                formats = vec!["mp3".to_string(), "pcm".to_string()];
            } else {
                // Generic OpenAI-compatible /v1/models endpoint
                formats = OPENAI_FORMATS.iter().map(|s| (*s).to_string()).collect();
            }
        }

        models.push(SpeechModelInfo {
            id: id.to_string(),
            name,
            description,
            voices,
            formats,
            speed_range,
        });
    }

    models.sort_by(|a, b| a.id.cmp(&b.id));
    Ok(models)
}

fn truncate_body(body: &str, max_chars: usize) -> String {
    let trimmed = body.trim();
    if trimmed.chars().count() <= max_chars {
        trimmed.to_string()
    } else {
        let prefix: String = trimmed.chars().take(max_chars).collect();
        format!("{}...", prefix)
    }
}

/// Queries a speech models discovery endpoint (OpenRouter or OpenAI-compatible `/v1/models`).
pub async fn fetch_speech_models(
    client: &Client,
    models_url: &str,
    api_key: &str,
) -> Result<Vec<SpeechModelInfo>> {
    let mut request = client
        .get(models_url)
        .timeout(Duration::from_secs(15))
        .header("Accept", "application/json");

    let key = api_key.trim();
    if !key.is_empty() {
        request = request.header("Authorization", format!("Bearer {}", key));
    }

    if is_openrouter_url(models_url) {
        request = request
            .header("HTTP-Referer", OPENROUTER_HTTP_REFERER)
            .header("X-Title", OPENROUTER_TITLE);
    }

    let response = request
        .send()
        .await
        .with_context(|| format!("Failed to query models endpoint {}", models_url))?;

    let status = response.status();
    if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
        let body = response.text().await.unwrap_or_default();
        let detail = truncate_body(&body, 200);
        if detail.is_empty() {
            bail!(
                "Authentication failed (HTTP {}) when querying {}. Check your API key.",
                status,
                models_url
            );
        } else {
            bail!(
                "Authentication failed (HTTP {}) when querying {}. Check your API key. Response: {}",
                status,
                models_url,
                detail
            );
        }
    }

    if !status.is_success() {
        let body = response.text().await.unwrap_or_default();
        bail!(
            "Failed to fetch models from {} (HTTP {}): {}",
            models_url,
            status,
            truncate_body(&body, 300)
        );
    }

    let body = response
        .text()
        .await
        .context("Failed to read models discovery response body")?;
    parse_speech_models_json(&body)
}

/// Formats discovered models and their voices as a readable table for `--list-models`.
pub fn format_models_table(models: &[SpeechModelInfo]) -> String {
    if models.is_empty() {
        return "No models found.".to_string();
    }

    let mut out = String::new();
    let _ = writeln!(out, "Available TTS models ({}):\n", models.len());
    for model in models {
        let _ = writeln!(out, "  {} — {}", model.id, model.name);
        if model.voices.is_empty() {
            let _ = writeln!(out, "    Voices:  (provider-specific / not enumerated)");
        } else {
            let _ = writeln!(
                out,
                "    Voices ({}):  {}",
                model.voices.len(),
                model.voices.join(", ")
            );
        }
        let _ = writeln!(out, "    Formats: {}", model.formats.join(", "));
        if let Some((min, max)) = model.speed_range {
            let _ = writeln!(out, "    Speed:   {}–{}", min, max);
        }
        let _ = writeln!(out);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    #[test]
    fn derive_models_url_cases() {
        assert_eq!(
            derive_models_url(TtsProvider::OpenRouter, None, None).as_deref(),
            Some(OPENROUTER_SPEECH_MODELS_URL)
        );
        assert_eq!(
            derive_models_url(TtsProvider::Custom, Some(OPENROUTER_SPEECH_ENDPOINT), None)
                .as_deref(),
            Some(OPENROUTER_SPEECH_MODELS_URL)
        );
        assert_eq!(
            derive_models_url(
                TtsProvider::Custom,
                Some("http://localhost:1234/v1/audio/speech"),
                None
            )
            .as_deref(),
            Some("http://localhost:1234/v1/models")
        );
        assert_eq!(
            derive_models_url(
                TtsProvider::Custom,
                Some("http://localhost:1234/v1/audio/speech"),
                Some("http://localhost:1234/custom/models")
            )
            .as_deref(),
            Some("http://localhost:1234/custom/models")
        );
        assert!(derive_models_url(TtsProvider::OpenAI, None, None).is_none());
        assert!(derive_models_url(TtsProvider::ElevenLabs, None, None).is_none());
    }

    #[test]
    fn parse_openrouter_top_level_output_modalities() {
        let json = r#"{
            "data": [
                {
                    "id": "openai/gpt-4o-mini-tts",
                    "name": "OpenAI: GPT-4o mini TTS",
                    "description": "Steerable TTS",
                    "output_modalities": [
                        {
                            "type": "speech",
                            "supported_parameters": {
                                "voice": { "type": "enum", "values": ["alloy", "coral", "nova"] },
                                "response_format": { "type": "enum", "values": ["mp3", "pcm"] },
                                "speed": { "type": "range", "min": 0.25, "max": 4.0 }
                            }
                        }
                    ]
                }
            ]
        }"#;

        let models = parse_speech_models_json(json).unwrap();
        assert_eq!(models.len(), 1);
        let m = &models[0];
        assert_eq!(m.id, "openai/gpt-4o-mini-tts");
        assert_eq!(m.name, "OpenAI: GPT-4o mini TTS");
        assert_eq!(m.description.as_deref(), Some("Steerable TTS"));
        assert_eq!(m.voices, vec!["alloy", "coral", "nova"]);
        assert_eq!(m.formats, vec!["mp3", "pcm"]);
        assert_eq!(m.speed_range, Some((0.25, 4.0)));
    }

    #[test]
    fn parse_openrouter_endpoints_modalities_and_deduplicates() {
        let json = r#"{
            "data": [
                {
                    "id": "z-provider/model-b",
                    "name": "Model B",
                    "output_modalities": [
                        {
                            "type": "speech",
                            "supported_parameters": {
                                "voice": { "type": "enum", "values": ["Alice", "Bob"] }
                            }
                        }
                    ],
                    "endpoints": [
                        {
                            "provider_name": "P1",
                            "output_modalities": [
                                {
                                    "type": "speech",
                                    "supported_parameters": {
                                        "voice": { "type": "enum", "values": ["Bob", "Charlie"] },
                                        "response_format": { "type": "enum", "values": ["mp3"] }
                                    }
                                }
                            ]
                        }
                    ]
                },
                {
                    "id": "a-provider/model-a",
                    "endpoints": [
                        {
                            "output_modalities": [
                                {
                                    "type": "speech",
                                    "supported_parameters": {
                                        "voice": { "type": "enum", "values": ["en_paul_neutral"] }
                                    }
                                }
                            ]
                        }
                    ]
                }
            ]
        }"#;

        let models = parse_speech_models_json(json).unwrap();
        assert_eq!(models.len(), 2);
        // Sorted alphabetically by id
        assert_eq!(models[0].id, "a-provider/model-a");
        assert_eq!(models[0].name, "a-provider/model-a");
        assert_eq!(models[0].voices, vec!["en_paul_neutral"]);
        assert_eq!(models[0].formats, vec!["mp3", "pcm"]);
        assert_eq!(models[0].speed_range, None);

        assert_eq!(models[1].id, "z-provider/model-b");
        assert_eq!(models[1].voices, vec!["Alice", "Bob", "Charlie"]);
        assert_eq!(models[1].formats, vec!["mp3"]);
    }

    #[test]
    fn parse_generic_openai_models_response() {
        let json = r#"{
            "data": [
                { "id": "tts-1", "object": "model" },
                { "id": "kokoro-v1", "object": "model" }
            ]
        }"#;
        let models = parse_speech_models_json(json).unwrap();
        assert_eq!(models.len(), 2);
        assert_eq!(models[0].id, "kokoro-v1");
        assert!(models[0].voices.is_empty());
        assert_eq!(models[0].formats.len(), OPENAI_FORMATS.len());
    }

    async fn spawn_mock_server(
        status_line: &'static str,
        body: &'static str,
    ) -> (String, tokio::task::JoinHandle<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let handle = tokio::spawn(async move {
            let (mut stream, _) = listener.accept().await.unwrap();
            let mut buf = vec![0u8; 4096];
            let n = stream.read(&mut buf).await.unwrap();
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let resp = format!(
                "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                status_line,
                body.len(),
                body
            );
            stream.write_all(resp.as_bytes()).await.unwrap();
            req
        });
        (format!("http://{}", addr), handle)
    }

    #[tokio::test]
    async fn fetch_speech_models_sends_auth_header_and_parses_response() {
        let payload = r#"{"data":[{"id":"openai/gpt-4o-mini-tts","name":"GPT-4o mini TTS","output_modalities":[{"type":"speech","supported_parameters":{"voice":{"type":"enum","values":["alloy","shimmer"]},"response_format":{"type":"enum","values":["mp3","pcm"]}}}]}]}"#;
        let (base_url, handle) = spawn_mock_server("200 OK", payload).await;
        let url = format!(
            "{}/api/v1/audio/speech/models?provider=openrouter.ai",
            base_url
        );

        let client = Client::new();
        let models = fetch_speech_models(&client, &url, "sk-or-secret")
            .await
            .unwrap();
        let raw_req = handle.await.unwrap();

        let lower_req = raw_req.to_ascii_lowercase();
        assert!(lower_req.contains("authorization: bearer sk-or-secret"));
        assert!(lower_req.contains("x-title: ttsrs"));
        assert_eq!(models.len(), 1);
        assert_eq!(models[0].voices, vec!["alloy", "shimmer"]);
    }

    #[tokio::test]
    async fn fetch_speech_models_401_returns_auth_error() {
        let (base_url, handle) =
            spawn_mock_server("401 Unauthorized", r#"{"error":"Invalid key"}"#).await;
        let client = Client::new();
        let err = fetch_speech_models(&client, &base_url, "bad-key")
            .await
            .unwrap_err();
        let _ = handle.await.unwrap();
        let msg = err.to_string();
        assert!(msg.contains("Authentication failed"));
        assert!(msg.contains("401"));
    }
}
