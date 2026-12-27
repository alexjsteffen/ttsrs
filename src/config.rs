use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};

use crate::discovery::{
    is_openrouter_url, OPENROUTER_SPEECH_ENDPOINT, OPENROUTER_SPEECH_MODELS_URL,
};
use crate::provider::TtsProvider;

pub const CONFIG_FILE_NAME: &str = ".ttsrs_config.json";

/// Saved configuration profile for a custom OpenAI-compatible TTS API endpoint.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CustomApiProfile {
    pub name: String,
    pub endpoint_url: String,
    #[serde(default)]
    pub models_url: Option<String>,
    #[serde(default)]
    pub api_key: Option<String>,
    #[serde(default)]
    pub default_model: Option<String>,
    #[serde(default)]
    pub default_voice: Option<String>,
    #[serde(default)]
    pub default_format: Option<String>,
    #[serde(default)]
    pub headers: Vec<(String, String)>,
}

/// Returns built-in example presets for the Custom TTS API provider.
pub fn builtin_custom_presets() -> Vec<CustomApiProfile> {
    vec![
        CustomApiProfile {
            name: "OpenRouter TTS API (Example)".to_string(),
            endpoint_url: OPENROUTER_SPEECH_ENDPOINT.to_string(),
            models_url: Some(OPENROUTER_SPEECH_MODELS_URL.to_string()),
            api_key: None,
            default_model: Some("openai/gpt-4o-mini-tts".to_string()),
            default_voice: Some("alloy".to_string()),
            default_format: Some("mp3".to_string()),
            headers: Vec::new(),
        },
        CustomApiProfile {
            name: "LocalAI / LM Studio (Local)".to_string(),
            endpoint_url: "http://localhost:1234/v1/audio/speech".to_string(),
            models_url: Some("http://localhost:1234/v1/models".to_string()),
            api_key: None,
            default_model: Some("tts-1".to_string()),
            default_voice: Some("alloy".to_string()),
            default_format: Some("wav".to_string()),
            headers: Vec::new(),
        },
    ]
}

/// Persistent configuration stored in `.ttsrs_config.json`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub openai_api_key: Option<String>,
    #[serde(default)]
    pub elevenlabs_api_key: Option<String>,
    #[serde(default)]
    pub openrouter_api_key: Option<String>,
    #[serde(default)]
    pub custom_api_key: Option<String>,
    #[serde(default)]
    pub custom_apis: Vec<CustomApiProfile>,
}

impl Config {
    pub fn config_path() -> PathBuf {
        PathBuf::from(CONFIG_FILE_NAME)
    }

    pub fn load() -> Result<Self> {
        Self::load_from(&Self::config_path())
    }

    pub fn load_from(path: &Path) -> Result<Self> {
        if path.exists() {
            let contents = fs::read_to_string(path)
                .with_context(|| format!("Failed to read config file {}", path.display()))?;
            let config: Config = serde_json::from_str(&contents)
                .with_context(|| format!("Failed to parse config file {}", path.display()))?;
            Ok(config)
        } else {
            Ok(Config::default())
        }
    }

    pub fn save(&self) -> Result<()> {
        self.save_to(&Self::config_path())
    }

    pub fn save_to(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!("Failed to create config directory {}", parent.display())
                })?;
            }
        }
        let json = serde_json::to_string_pretty(self)
            .context("Failed to serialize configuration to JSON")?;
        let mut file = File::create(path)
            .with_context(|| format!("Failed to create config file {}", path.display()))?;
        file.write_all(json.as_bytes())
            .with_context(|| format!("Failed to write config file {}", path.display()))?;

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = fs::Permissions::from_mode(0o600);
            fs::set_permissions(path, perms).with_context(|| {
                format!(
                    "Failed to restrict permissions on config file {}",
                    path.display()
                )
            })?;
        }

        Ok(())
    }

    pub fn get_api_key(&self, provider: TtsProvider) -> Option<&String> {
        match provider {
            TtsProvider::OpenAI => self.openai_api_key.as_ref(),
            TtsProvider::ElevenLabs => self.elevenlabs_api_key.as_ref(),
            TtsProvider::OpenRouter => self.openrouter_api_key.as_ref(),
            TtsProvider::Custom => self.custom_api_key.as_ref(),
        }
    }

    pub fn set_api_key(&mut self, provider: TtsProvider, api_key: String) {
        let trimmed = api_key.trim().to_string();
        if trimmed.is_empty() {
            return;
        }
        match provider {
            TtsProvider::OpenAI => self.openai_api_key = Some(trimmed),
            TtsProvider::ElevenLabs => self.elevenlabs_api_key = Some(trimmed),
            TtsProvider::OpenRouter => self.openrouter_api_key = Some(trimmed),
            TtsProvider::Custom => self.custom_api_key = Some(trimmed),
        }
    }

    /// Resolves an API key from environment variables or stored config.
    /// When `provider == TtsProvider::Custom` and `endpoint_url_hint` targets OpenRouter,
    /// also falls back to `OPENROUTER_API_KEY` and `openrouter_api_key`.
    pub fn resolve_env_or_config_key(
        &self,
        provider: TtsProvider,
        endpoint_url_hint: Option<&str>,
    ) -> Option<(String, &'static str)> {
        if let Some(env_name) = provider.env_var_name() {
            if let Ok(val) = std::env::var(env_name) {
                if !val.trim().is_empty() {
                    return Some((val, env_name));
                }
            }
        }

        let targets_openrouter = provider == TtsProvider::Custom
            && endpoint_url_hint.map(is_openrouter_url).unwrap_or(false);

        if targets_openrouter {
            if let Ok(val) = std::env::var("OPENROUTER_API_KEY") {
                if !val.trim().is_empty() {
                    return Some((val, "OPENROUTER_API_KEY"));
                }
            }
        }

        if let Some(key) = self.get_api_key(provider) {
            if !key.trim().is_empty() {
                return Some((key.clone(), CONFIG_FILE_NAME));
            }
        }

        if targets_openrouter {
            if let Some(key) = self.openrouter_api_key.as_ref() {
                if !key.trim().is_empty() {
                    return Some((key.clone(), CONFIG_FILE_NAME));
                }
            }
        }

        None
    }

    /// Returns built-in presets followed by any user-saved custom API profiles.
    pub fn all_custom_profiles(&self) -> Vec<CustomApiProfile> {
        let mut profiles = builtin_custom_presets();
        profiles.extend(self.custom_apis.iter().cloned());
        profiles
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn unique_temp_path(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!(
            "ttsrs_cfg_test_{}_{}_{}.json",
            name,
            std::process::id(),
            nanos
        ))
    }

    #[test]
    fn legacy_config_deserializes_with_defaults() {
        let legacy = r#"{
            "openai_api_key": "sk-test",
            "elevenlabs_api_key": "el-test",
            "openrouter_api_key": "sk-or-test"
        }"#;
        let cfg: Config = serde_json::from_str(legacy).unwrap();
        assert_eq!(cfg.openai_api_key.as_deref(), Some("sk-test"));
        assert_eq!(cfg.elevenlabs_api_key.as_deref(), Some("el-test"));
        assert_eq!(cfg.openrouter_api_key.as_deref(), Some("sk-or-test"));
        assert!(cfg.custom_api_key.is_none());
        assert!(cfg.custom_apis.is_empty());
    }

    #[test]
    fn save_and_load_round_trip_with_custom_profiles() {
        let path = unique_temp_path("roundtrip");
        let mut cfg = Config::default();
        cfg.set_api_key(TtsProvider::OpenRouter, "sk-or-123".to_string());
        cfg.set_api_key(TtsProvider::Custom, "custom-456".to_string());
        cfg.custom_apis.push(CustomApiProfile {
            name: "My TTS".to_string(),
            endpoint_url: "https://example.com/v1/audio/speech".to_string(),
            models_url: Some("https://example.com/v1/models".to_string()),
            api_key: None,
            default_model: Some("my-model".to_string()),
            default_voice: Some("alice".to_string()),
            default_format: Some("mp3".to_string()),
            headers: vec![("X-Custom".to_string(), "value".to_string())],
        });

        cfg.save_to(&path).unwrap();
        let loaded = Config::load_from(&path).unwrap();

        assert_eq!(
            loaded
                .get_api_key(TtsProvider::OpenRouter)
                .map(String::as_str),
            Some("sk-or-123")
        );
        assert_eq!(
            loaded.get_api_key(TtsProvider::Custom).map(String::as_str),
            Some("custom-456")
        );
        assert_eq!(loaded.custom_apis.len(), 1);
        assert_eq!(loaded.custom_apis[0].name, "My TTS");
        assert_eq!(
            loaded.custom_apis[0].headers,
            vec![("X-Custom".to_string(), "value".to_string())]
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = fs::metadata(&path).unwrap().permissions().mode() & 0o777;
            assert_eq!(mode, 0o600);
        }

        let _ = fs::remove_file(&path);
    }

    #[test]
    fn builtin_presets_include_openrouter_example() {
        let presets = builtin_custom_presets();
        assert!(!presets.is_empty());
        let openrouter = &presets[0];
        assert!(openrouter.name.contains("OpenRouter"));
        assert_eq!(openrouter.endpoint_url, OPENROUTER_SPEECH_ENDPOINT);
        assert_eq!(
            openrouter.models_url.as_deref(),
            Some(OPENROUTER_SPEECH_MODELS_URL)
        );
    }

    #[test]
    fn custom_targeting_openrouter_falls_back_to_openrouter_config_key() {
        let mut cfg = Config::default();
        cfg.set_api_key(TtsProvider::OpenRouter, "sk-or-fallback".to_string());
        // Only run the config fallback check if env var is not set in this shell.
        if std::env::var("OPENROUTER_API_KEY").is_err() {
            let resolved = cfg
                .resolve_env_or_config_key(TtsProvider::Custom, Some(OPENROUTER_SPEECH_ENDPOINT));
            assert_eq!(
                resolved,
                Some(("sk-or-fallback".to_string(), CONFIG_FILE_NAME))
            );
        }
    }
}
