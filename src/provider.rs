use anyhow::{bail, Result};
use std::fmt;
use std::str::FromStr;

/// Supported text-to-speech providers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TtsProvider {
    OpenAI,
    ElevenLabs,
    OpenRouter,
    Custom,
}

/// Built-in OpenAI TTS voices with short descriptions.
pub const OPENAI_VOICES: &[(&str, &str)] = &[
    ("alloy", "Versatile and well-balanced"),
    ("ash", "Clear and conversational"),
    ("ballad", "Warm and engaging"),
    ("cedar", "Clear and measured"),
    ("coral", "Warm and friendly"),
    ("echo", "Clear and professional, ideal for announcements"),
    ("fable", "Warm and engaging, perfect for storytelling"),
    ("marin", "Calm and measured"),
    ("nova", "Young and energetic"),
    ("onyx", "Deep and authoritative"),
    ("sage", "Calm and measured"),
    ("shimmer", "Soft and soothing"),
    ("verse", "Dynamic and expressive"),
];

pub const OPENAI_FORMATS: &[&str] = &["mp3", "flac", "wav", "pcm", "opus", "aac"];
pub const OPENROUTER_FORMATS: &[&str] = &["mp3", "pcm"];
pub const ELEVENLABS_FORMATS: &[&str] = &[
    "mp3_44100_64",
    "mp3_44100_96",
    "mp3_44100_128",
    "mp3_44100_192",
    "pcm_16000",
    "pcm_22050",
    "pcm_24000",
    "pcm_44100",
    "ulaw_8000",
];

impl TtsProvider {
    pub const ALL: [TtsProvider; 4] = [
        TtsProvider::OpenAI,
        TtsProvider::ElevenLabs,
        TtsProvider::OpenRouter,
        TtsProvider::Custom,
    ];

    pub fn display_name(self) -> &'static str {
        match self {
            TtsProvider::OpenAI => "OpenAI",
            TtsProvider::ElevenLabs => "ElevenLabs",
            TtsProvider::OpenRouter => "OpenRouter",
            TtsProvider::Custom => "Custom",
        }
    }

    pub fn index(self) -> usize {
        match self {
            TtsProvider::OpenAI => 0,
            TtsProvider::ElevenLabs => 1,
            TtsProvider::OpenRouter => 2,
            TtsProvider::Custom => 3,
        }
    }

    pub fn from_index(idx: usize) -> Self {
        Self::ALL[idx % Self::ALL.len()]
    }

    pub fn default_model(self) -> &'static str {
        match self {
            TtsProvider::OpenAI => "tts-1-hd",
            TtsProvider::ElevenLabs => "eleven_turbo_v2_5",
            TtsProvider::OpenRouter => "openai/gpt-4o-mini-tts",
            TtsProvider::Custom => "tts-1",
        }
    }

    pub fn default_voice(self) -> &'static str {
        match self {
            TtsProvider::OpenAI => "alloy",
            TtsProvider::ElevenLabs => "",
            TtsProvider::OpenRouter => "alloy",
            TtsProvider::Custom => "alloy",
        }
    }

    pub fn default_format(self) -> &'static str {
        match self {
            TtsProvider::OpenAI => "flac",
            TtsProvider::ElevenLabs => "mp3_44100_128",
            TtsProvider::OpenRouter => "mp3",
            TtsProvider::Custom => "mp3",
        }
    }

    pub fn default_formats(self) -> &'static [&'static str] {
        match self {
            TtsProvider::OpenAI | TtsProvider::Custom => OPENAI_FORMATS,
            TtsProvider::OpenRouter => OPENROUTER_FORMATS,
            TtsProvider::ElevenLabs => ELEVENLABS_FORMATS,
        }
    }

    pub fn env_var_name(self) -> Option<&'static str> {
        match self {
            TtsProvider::OpenAI => Some("OPENAI_API_KEY"),
            TtsProvider::ElevenLabs => Some("ELEVENLABS_API_KEY"),
            TtsProvider::OpenRouter => Some("OPENROUTER_API_KEY"),
            TtsProvider::Custom => None,
        }
    }
}

impl fmt::Display for TtsProvider {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TtsProvider::OpenAI => write!(f, "openai"),
            TtsProvider::ElevenLabs => write!(f, "elevenlabs"),
            TtsProvider::OpenRouter => write!(f, "openrouter"),
            TtsProvider::Custom => write!(f, "custom"),
        }
    }
}

impl FromStr for TtsProvider {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "openai" => Ok(TtsProvider::OpenAI),
            "elevenlabs" => Ok(TtsProvider::ElevenLabs),
            "openrouter" => Ok(TtsProvider::OpenRouter),
            "custom" => Ok(TtsProvider::Custom),
            other => bail!(
                "Invalid provider '{}'. Must be 'openai', 'elevenlabs', 'openrouter', or 'custom'",
                other
            ),
        }
    }
}

/// Validates a speaking speed multiplier against an optional `(min, max)` range.
/// Defaults to `0.25..=4.0`.
pub fn validate_speed(speed: f32, range: Option<(f32, f32)>) -> Result<f32> {
    if !speed.is_finite() {
        bail!("Speed must be a finite number (got {})", speed);
    }
    let (min, max) = range.unwrap_or((0.25, 4.0));
    if speed < min || speed > max {
        bail!("Speed {} is out of range ({}..={})", speed, min, max);
    }
    Ok(speed)
}

/// Validates a floating-point parameter constrained to `0.0..=1.0`.
pub fn validate_unit_float(name: &str, value: f32) -> Result<f32> {
    if !value.is_finite() {
        bail!("{} must be a finite number (got {})", name, value);
    }
    if !(0.0..=1.0).contains(&value) {
        bail!("{} ({}) must be between 0.0 and 1.0", name, value);
    }
    Ok(value)
}

/// Sanitizes an arbitrary identifier (such as a voice ID) so it is safe to embed
/// inside a local temporary filename. Keeps ASCII alphanumeric characters, `_`, and `-`,
/// caps length at 32 characters, and falls back to `"voice"` if nothing remains.
pub fn sanitize_filename_component(input: &str) -> String {
    let sanitized: String = input
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || *c == '_' || *c == '-')
        .take(32)
        .collect();
    if sanitized.is_empty() {
        "voice".to_string()
    } else {
        sanitized
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provider_parse_and_display() {
        assert_eq!(
            "openai".parse::<TtsProvider>().unwrap(),
            TtsProvider::OpenAI
        );
        assert_eq!(
            "ElevenLabs".parse::<TtsProvider>().unwrap(),
            TtsProvider::ElevenLabs
        );
        assert_eq!(
            "OPENROUTER".parse::<TtsProvider>().unwrap(),
            TtsProvider::OpenRouter
        );
        assert_eq!(
            " custom ".parse::<TtsProvider>().unwrap(),
            TtsProvider::Custom
        );
        assert!("unknown".parse::<TtsProvider>().is_err());

        for p in TtsProvider::ALL {
            assert_eq!(p.to_string().parse::<TtsProvider>().unwrap(), p);
            assert_eq!(TtsProvider::from_index(p.index()), p);
        }
    }

    #[test]
    fn provider_defaults_and_voices() {
        assert_eq!(OPENAI_VOICES.len(), 13);
        assert_eq!(OPENAI_VOICES[0].0, "alloy");
        assert!(TtsProvider::ElevenLabs
            .default_formats()
            .contains(&"ulaw_8000"));
        assert!(TtsProvider::ElevenLabs
            .default_formats()
            .contains(&"mp3_44100_64"));
        assert_eq!(TtsProvider::OpenRouter.default_format(), "mp3");
        assert_eq!(TtsProvider::OpenAI.default_format(), "flac");
    }

    #[test]
    fn validate_speed_checks_bounds_and_finiteness() {
        assert_eq!(validate_speed(1.0, None).unwrap(), 1.0);
        assert_eq!(validate_speed(0.25, None).unwrap(), 0.25);
        assert_eq!(validate_speed(4.0, None).unwrap(), 4.0);
        assert!(validate_speed(0.1, None).is_err());
        assert!(validate_speed(4.5, None).is_err());
        assert!(validate_speed(f32::NAN, None).is_err());
        assert!(validate_speed(f32::INFINITY, None).is_err());
        assert_eq!(validate_speed(1.5, Some((0.5, 2.0))).unwrap(), 1.5);
        assert!(validate_speed(0.3, Some((0.5, 2.0))).is_err());
    }

    #[test]
    fn validate_unit_float_checks_bounds() {
        assert_eq!(validate_unit_float("stability", 0.0).unwrap(), 0.0);
        assert_eq!(validate_unit_float("stability", 0.5).unwrap(), 0.5);
        assert_eq!(validate_unit_float("stability", 1.0).unwrap(), 1.0);
        assert!(validate_unit_float("stability", -0.1).is_err());
        assert!(validate_unit_float("stability", 1.1).is_err());
        assert!(validate_unit_float("similarity", f32::NAN).is_err());
    }

    #[test]
    fn sanitize_filename_component_prevents_traversal_and_special_chars() {
        assert_eq!(sanitize_filename_component("alloy"), "alloy");
        assert_eq!(sanitize_filename_component("../etc/passwd"), "etcpasswd");
        assert_eq!(
            sanitize_filename_component("en_paul_neutral"),
            "en_paul_neutral"
        );
        assert_eq!(
            sanitize_filename_component("voice with spaces!"),
            "voicewithspaces"
        );
        assert_eq!(sanitize_filename_component("///..."), "voice");
        assert_eq!(sanitize_filename_component(""), "voice");
        let long = "a".repeat(60);
        assert_eq!(sanitize_filename_component(&long).len(), 32);
    }
}
