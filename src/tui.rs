use anyhow::{bail, Context, Result};
use crossterm::{
    event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    widgets::{Block, Borders, Clear, List, ListItem, ListState, Paragraph, Wrap},
    Frame, Terminal,
};
use reqwest::Client;
use std::io;
use std::time::Duration;
use tokio::sync::mpsc;

use crate::config::{Config, CustomApiProfile, CONFIG_FILE_NAME};
use crate::discovery::{
    derive_models_url, fetch_speech_models, is_openrouter_url, SpeechModelInfo,
    OPENROUTER_SPEECH_ENDPOINT, OPENROUTER_SPEECH_MODELS_URL,
};
use crate::editor::{run_editor, save_file_with_prompt, EditorResult};
use crate::provider::{
    validate_speed, validate_unit_float, TtsProvider, OPENAI_FORMATS, OPENAI_VOICES,
};
use crate::Args;

const MANUAL_OPTION_LABEL: &str = "[ Enter custom value manually... ]";

#[derive(Debug, Clone, PartialEq, Eq)]
enum FocusedField {
    Provider,
    CustomPreset,
    CustomEndpointUrl,
    CustomModelsUrl,
    ApiKey,
    FetchModels,
    Model,
    Voice,
    Format,
    Speed,
    ElevenLabsVoiceId,
    ElevenLabsModel,
    Stability,
    Similarity,
    InputFile,
    CreateTextFile,
    Submit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StatusLevel {
    Info,
    Success,
    Loading,
    Error,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PickerTarget {
    Model,
    Voice,
}

#[derive(Debug, Clone)]
struct PickerModal {
    target: PickerTarget,
    query: String,
    selected: usize,
}

#[derive(Debug)]
struct DiscoveryMessage {
    request_id: u64,
    result: Result<Vec<SpeechModelInfo>>,
}

/// RAII guard that ensures raw mode, alternate screen, and mouse capture are always restored.
struct TerminalGuard;

impl TerminalGuard {
    fn enter() -> Result<Terminal<CrosstermBackend<io::Stdout>>> {
        enable_raw_mode()?;
        let mut stdout = io::stdout();
        execute!(stdout, EnterAlternateScreen, EnableMouseCapture)?;
        let backend = CrosstermBackend::new(stdout);
        Ok(Terminal::new(backend)?)
    }
}

impl Drop for TerminalGuard {
    fn drop(&mut self) {
        let _ = disable_raw_mode();
        let _ = execute!(io::stdout(), LeaveAlternateScreen, DisableMouseCapture);
        let _ = crossterm::execute!(io::stdout(), crossterm::cursor::Show);
    }
}

pub struct TuiApp {
    provider: TtsProvider,
    focused_field: FocusedField,
    fields: Vec<FocusedField>,
    scroll_offset: usize,

    input_file: String,
    speed: String,

    // Per-provider API key + source label (e.g., "OPENROUTER_API_KEY" or ".ttsrs_config.json")
    api_key: String,
    api_key_source: Option<&'static str>,

    // OpenAI state
    openai_voice_idx: usize,
    openai_model: String,
    openai_format_idx: usize,

    // ElevenLabs state
    elevenlabs_voice_id: String,
    elevenlabs_model: String,
    elevenlabs_format_idx: usize,
    stability: String,
    similarity: String,

    // OpenRouter state
    openrouter_model: String,
    openrouter_voice: String,
    openrouter_format_idx: usize,

    // Custom TTS API state
    custom_profiles: Vec<CustomApiProfile>,
    custom_preset_idx: usize, // 0..custom_profiles.len() = preset/saved; custom_profiles.len() = manual
    custom_endpoint_url: String,
    custom_models_url: String,
    custom_model: String,
    custom_voice: String,
    custom_format_idx: usize,
    custom_headers: Vec<(String, String)>,

    // Discovered models & voices for active provider (OpenRouter or Custom)
    discovered_models: Vec<SpeechModelInfo>,
    selected_model_idx: usize,
    selected_voice_idx: usize,
    discovery_in_flight: bool,
    discovery_request_id: u64,

    // Editing & modal state
    editing_field: Option<String>,
    picker: Option<PickerModal>,
    status: Option<(StatusLevel, String)>,
    editor_help_shown: bool,
}

impl Default for TuiApp {
    fn default() -> Self {
        Self::new(&Config::default())
    }
}

impl TuiApp {
    pub fn new(config: &Config) -> Self {
        let custom_profiles = config.all_custom_profiles();
        let first_preset = custom_profiles.first().cloned();

        let mut app = TuiApp {
            provider: TtsProvider::OpenAI,
            focused_field: FocusedField::Provider,
            fields: Vec::new(),
            scroll_offset: 0,
            input_file: String::new(),
            speed: "1.0".to_string(),
            api_key: String::new(),
            api_key_source: None,
            openai_voice_idx: 0,
            openai_model: TtsProvider::OpenAI.default_model().to_string(),
            openai_format_idx: 1, // flac
            elevenlabs_voice_id: String::new(),
            elevenlabs_model: TtsProvider::ElevenLabs.default_model().to_string(),
            elevenlabs_format_idx: 2, // mp3_44100_128
            stability: "0.5".to_string(),
            similarity: "0.75".to_string(),
            openrouter_model: TtsProvider::OpenRouter.default_model().to_string(),
            openrouter_voice: TtsProvider::OpenRouter.default_voice().to_string(),
            openrouter_format_idx: 0, // mp3
            custom_profiles,
            custom_preset_idx: 0,
            custom_endpoint_url: first_preset
                .as_ref()
                .map(|p| p.endpoint_url.clone())
                .unwrap_or_else(|| OPENROUTER_SPEECH_ENDPOINT.to_string()),
            custom_models_url: first_preset
                .as_ref()
                .and_then(|p| p.models_url.clone())
                .unwrap_or_else(|| OPENROUTER_SPEECH_MODELS_URL.to_string()),
            custom_model: first_preset
                .as_ref()
                .and_then(|p| p.default_model.clone())
                .unwrap_or_else(|| TtsProvider::OpenRouter.default_model().to_string()),
            custom_voice: first_preset
                .as_ref()
                .and_then(|p| p.default_voice.clone())
                .unwrap_or_else(|| "alloy".to_string()),
            custom_format_idx: 0, // mp3
            custom_headers: first_preset
                .as_ref()
                .map(|p| p.headers.clone())
                .unwrap_or_default(),
            discovered_models: Vec::new(),
            selected_model_idx: 0,
            selected_voice_idx: 0,
            discovery_in_flight: false,
            discovery_request_id: 0,
            editing_field: None,
            picker: None,
            status: None,
            editor_help_shown: false,
        };

        app.load_key_for_active_provider(config);
        app.update_fields();
        app
    }

    fn active_custom_preset_name(&self) -> &str {
        self.custom_profiles
            .get(self.custom_preset_idx)
            .map(|p| p.name.as_str())
            .unwrap_or("Manual Custom Endpoint")
    }

    fn apply_custom_preset(&mut self, config: &Config) {
        self.clear_discovered_models();
        if let Some(profile) = self.custom_profiles.get(self.custom_preset_idx).cloned() {
            self.custom_endpoint_url = profile.endpoint_url;
            self.custom_models_url = profile.models_url.unwrap_or_default();
            if let Some(model) = profile.default_model {
                self.custom_model = model;
            }
            if let Some(voice) = profile.default_voice {
                self.custom_voice = voice;
            }
            if let Some(fmt) = profile.default_format {
                if let Some(idx) = OPENAI_FORMATS.iter().position(|f| *f == fmt) {
                    self.custom_format_idx = idx;
                }
            }
            self.custom_headers = profile.headers;
            if let Some(key) = profile.api_key.filter(|k| !k.trim().is_empty()) {
                self.api_key = key;
                self.api_key_source = Some(CONFIG_FILE_NAME);
            } else {
                self.load_key_for_active_provider(config);
            }
            self.status = Some((
                StatusLevel::Info,
                format!("Loaded preset: {}", self.active_custom_preset_name()),
            ));
        } else {
            self.custom_headers.clear();
            self.status = Some((
                StatusLevel::Info,
                "Manual Custom Endpoint mode: enter endpoint URL and optional models URL."
                    .to_string(),
            ));
        }
        self.clamp_format_index();
    }

    fn load_key_for_active_provider(&mut self, config: &Config) {
        let hint = if self.provider == TtsProvider::Custom {
            Some(self.custom_endpoint_url.as_str())
        } else {
            None
        };
        if let Some((key, source)) = config.resolve_env_or_config_key(self.provider, hint) {
            self.api_key = key;
            self.api_key_source = Some(source);
        } else {
            self.api_key.clear();
            self.api_key_source = None;
        }
    }

    fn clear_discovered_models(&mut self) {
        self.discovered_models.clear();
        self.selected_model_idx = 0;
        self.selected_voice_idx = 0;
        self.discovery_in_flight = false;
        self.discovery_request_id = self.discovery_request_id.wrapping_add(1);
    }

    fn active_discovered_model(&self) -> Option<&SpeechModelInfo> {
        if matches!(self.provider, TtsProvider::OpenRouter | TtsProvider::Custom) {
            self.discovered_models.get(self.selected_model_idx)
        } else {
            None
        }
    }

    fn active_formats(&self) -> Vec<String> {
        if let Some(model) = self.active_discovered_model() {
            if !model.formats.is_empty() {
                return model.formats.clone();
            }
        }
        self.provider
            .default_formats()
            .iter()
            .map(|s| (*s).to_string())
            .collect()
    }

    fn format_index_mut(&mut self) -> &mut usize {
        match self.provider {
            TtsProvider::OpenAI => &mut self.openai_format_idx,
            TtsProvider::ElevenLabs => &mut self.elevenlabs_format_idx,
            TtsProvider::OpenRouter => &mut self.openrouter_format_idx,
            TtsProvider::Custom => &mut self.custom_format_idx,
        }
    }

    fn format_index(&self) -> usize {
        let raw = match self.provider {
            TtsProvider::OpenAI => self.openai_format_idx,
            TtsProvider::ElevenLabs => self.elevenlabs_format_idx,
            TtsProvider::OpenRouter => self.openrouter_format_idx,
            TtsProvider::Custom => self.custom_format_idx,
        };
        let len = self.active_formats().len().max(1);
        raw.min(len - 1)
    }

    fn clamp_format_index(&mut self) {
        let len = self.active_formats().len().max(1);
        let idx = self.format_index_mut();
        if *idx >= len {
            *idx = 0;
        }
    }

    fn active_models_url(&self) -> Option<String> {
        match self.provider {
            TtsProvider::OpenRouter => derive_models_url(TtsProvider::OpenRouter, None, None),
            TtsProvider::Custom => derive_models_url(
                TtsProvider::Custom,
                Some(&self.custom_endpoint_url),
                Some(&self.custom_models_url),
            ),
            TtsProvider::OpenAI | TtsProvider::ElevenLabs => None,
        }
    }

    fn update_fields(&mut self) {
        self.fields = match self.provider {
            TtsProvider::OpenAI => vec![
                FocusedField::Provider,
                FocusedField::InputFile,
                FocusedField::CreateTextFile,
                FocusedField::Voice,
                FocusedField::Model,
                FocusedField::Format,
                FocusedField::Speed,
                FocusedField::ApiKey,
                FocusedField::Submit,
            ],
            TtsProvider::ElevenLabs => vec![
                FocusedField::Provider,
                FocusedField::InputFile,
                FocusedField::CreateTextFile,
                FocusedField::ElevenLabsVoiceId,
                FocusedField::ElevenLabsModel,
                FocusedField::Format,
                FocusedField::Stability,
                FocusedField::Similarity,
                FocusedField::ApiKey,
                FocusedField::Submit,
            ],
            TtsProvider::OpenRouter => vec![
                FocusedField::Provider,
                FocusedField::ApiKey,
                FocusedField::FetchModels,
                FocusedField::Model,
                FocusedField::Voice,
                FocusedField::Format,
                FocusedField::Speed,
                FocusedField::InputFile,
                FocusedField::CreateTextFile,
                FocusedField::Submit,
            ],
            TtsProvider::Custom => vec![
                FocusedField::Provider,
                FocusedField::CustomPreset,
                FocusedField::CustomEndpointUrl,
                FocusedField::CustomModelsUrl,
                FocusedField::ApiKey,
                FocusedField::FetchModels,
                FocusedField::Model,
                FocusedField::Voice,
                FocusedField::Format,
                FocusedField::Speed,
                FocusedField::InputFile,
                FocusedField::CreateTextFile,
                FocusedField::Submit,
            ],
        };

        self.clamp_format_index();

        if !self.fields.contains(&self.focused_field) {
            self.focused_field = self.fields[0].clone();
            self.scroll_offset = 0;
        }
    }

    fn next_field(&mut self) {
        if let Some(current_idx) = self.fields.iter().position(|f| f == &self.focused_field) {
            let next_idx = (current_idx + 1) % self.fields.len();
            self.focused_field = self.fields[next_idx].clone();
        }
    }

    fn prev_field(&mut self) {
        if let Some(current_idx) = self.fields.iter().position(|f| f == &self.focused_field) {
            let prev_idx = if current_idx == 0 {
                self.fields.len() - 1
            } else {
                current_idx - 1
            };
            self.focused_field = self.fields[prev_idx].clone();
        }
    }

    fn active_model_string_mut(&mut self) -> &mut String {
        match self.provider {
            TtsProvider::OpenAI => &mut self.openai_model,
            TtsProvider::ElevenLabs => &mut self.elevenlabs_model,
            TtsProvider::OpenRouter => &mut self.openrouter_model,
            TtsProvider::Custom => &mut self.custom_model,
        }
    }

    fn active_voice_string_mut(&mut self) -> &mut String {
        match self.provider {
            TtsProvider::OpenRouter => &mut self.openrouter_voice,
            TtsProvider::Custom => &mut self.custom_voice,
            TtsProvider::OpenAI => &mut self.openai_model, // unused for OpenAI
            TtsProvider::ElevenLabs => &mut self.elevenlabs_voice_id,
        }
    }

    fn apply_selected_discovered_model(&mut self) {
        let Some(model) = self.discovered_models.get(self.selected_model_idx).cloned() else {
            return;
        };
        *self.active_model_string_mut() = model.id;
        self.selected_voice_idx = 0;
        if let Some(first_voice) = model.voices.first() {
            *self.active_voice_string_mut() = first_voice.clone();
        }
        *self.format_index_mut() = 0;
        self.clamp_format_index();
    }

    fn apply_discovered_models(&mut self, models: Vec<SpeechModelInfo>) {
        self.discovery_in_flight = false;
        if models.is_empty() {
            self.discovered_models.clear();
            self.selected_model_idx = 0;
            self.selected_voice_idx = 0;
            self.status = Some((
                StatusLevel::Info,
                "No models returned by endpoint. You can enter a model and voice manually."
                    .to_string(),
            ));
            return;
        }

        let current_model = match self.provider {
            TtsProvider::OpenRouter => self.openrouter_model.clone(),
            TtsProvider::Custom => self.custom_model.clone(),
            _ => String::new(),
        };
        let preferred_idx = models
            .iter()
            .position(|m| m.id == current_model)
            .unwrap_or(0);

        self.discovered_models = models;
        self.selected_model_idx = preferred_idx;
        self.apply_selected_discovered_model();

        let count = self.discovered_models.len();
        let voice_count = self
            .active_discovered_model()
            .map(|m| m.voices.len())
            .unwrap_or(0);
        self.status = Some((
            StatusLevel::Success,
            format!(
                "Loaded {} model(s) — selected model has {} listed voice(s). Use ←→ or Enter to browse.",
                count, voice_count
            ),
        ));
    }

    fn should_auto_discover(&self) -> bool {
        match self.provider {
            TtsProvider::OpenRouter => !self.api_key.trim().is_empty(),
            TtsProvider::Custom => {
                let Some(url) = self.active_models_url() else {
                    return false;
                };
                if is_openrouter_url(&url) {
                    !self.api_key.trim().is_empty()
                } else {
                    false
                }
            }
            TtsProvider::OpenAI | TtsProvider::ElevenLabs => false,
        }
    }

    fn start_editing(&mut self) {
        let text = match self.focused_field {
            FocusedField::InputFile => &self.input_file,
            FocusedField::CustomEndpointUrl => &self.custom_endpoint_url,
            FocusedField::CustomModelsUrl => &self.custom_models_url,
            FocusedField::ApiKey => &self.api_key,
            FocusedField::Model => match self.provider {
                TtsProvider::OpenAI => &self.openai_model,
                TtsProvider::OpenRouter => &self.openrouter_model,
                TtsProvider::Custom => &self.custom_model,
                TtsProvider::ElevenLabs => &self.elevenlabs_model,
            },
            FocusedField::Voice => match self.provider {
                TtsProvider::OpenRouter => &self.openrouter_voice,
                TtsProvider::Custom => &self.custom_voice,
                _ => return,
            },
            FocusedField::Speed => &self.speed,
            FocusedField::ElevenLabsVoiceId => &self.elevenlabs_voice_id,
            FocusedField::ElevenLabsModel => &self.elevenlabs_model,
            FocusedField::Stability => &self.stability,
            FocusedField::Similarity => &self.similarity,
            _ => return,
        };
        self.editing_field = Some(text.clone());
    }

    /// Commits the currently edited field. Returns `true` if discovery should be triggered.
    fn finish_editing(&mut self, config: &mut Config) -> bool {
        let Some(text) = self.editing_field.take() else {
            return false;
        };
        let mut trigger_discovery = false;
        match self.focused_field {
            FocusedField::InputFile => self.input_file = text.trim().to_string(),
            FocusedField::CustomEndpointUrl => {
                self.custom_endpoint_url = text.trim().to_string();
                self.clear_discovered_models();
            }
            FocusedField::CustomModelsUrl => {
                self.custom_models_url = text.trim().to_string();
                self.clear_discovered_models();
            }
            FocusedField::ApiKey => {
                let trimmed = text.trim().to_string();
                self.api_key = trimmed.clone();
                if !trimmed.is_empty() {
                    let save_provider = if self.provider == TtsProvider::Custom
                        && is_openrouter_url(&self.custom_endpoint_url)
                    {
                        TtsProvider::OpenRouter
                    } else {
                        self.provider
                    };
                    config.set_api_key(save_provider, trimmed);
                    if let Err(e) = config.save() {
                        self.status = Some((
                            StatusLevel::Error,
                            format!("Failed to save API key to {}: {}", CONFIG_FILE_NAME, e),
                        ));
                    } else {
                        self.api_key_source = Some(CONFIG_FILE_NAME);
                        self.status = Some((
                            StatusLevel::Success,
                            format!("Saved API key to {}.", CONFIG_FILE_NAME),
                        ));
                    }
                    if self.active_models_url().is_some() {
                        trigger_discovery = true;
                    }
                } else {
                    self.api_key_source = None;
                }
            }
            FocusedField::Model => {
                let trimmed = text.trim().to_string();
                *self.active_model_string_mut() = trimmed;
            }
            FocusedField::Voice => {
                let trimmed = text.trim().to_string();
                *self.active_voice_string_mut() = trimmed;
            }
            FocusedField::Speed => self.speed = text.trim().to_string(),
            FocusedField::ElevenLabsVoiceId => self.elevenlabs_voice_id = text.trim().to_string(),
            FocusedField::ElevenLabsModel => self.elevenlabs_model = text.trim().to_string(),
            FocusedField::Stability => self.stability = text.trim().to_string(),
            FocusedField::Similarity => self.similarity = text.trim().to_string(),
            _ => {}
        }
        trigger_discovery
    }

    fn handle_char_input(&mut self, c: char) {
        if let Some(ref mut text) = self.editing_field {
            text.push(c);
        }
    }

    fn handle_backspace(&mut self) {
        if let Some(ref mut text) = self.editing_field {
            text.pop();
        }
    }

    /// Handles left/right cycling. Returns `true` if discovery should be triggered.
    fn handle_left_right(&mut self, is_right: bool, config: &Config) -> bool {
        match self.focused_field {
            FocusedField::Provider => {
                let len = TtsProvider::ALL.len();
                let next = if is_right {
                    (self.provider.index() + 1) % len
                } else if self.provider.index() == 0 {
                    len - 1
                } else {
                    self.provider.index() - 1
                };
                self.provider = TtsProvider::from_index(next);
                self.clear_discovered_models();
                self.load_key_for_active_provider(config);
                self.status = None;
                self.update_fields();
                return self.should_auto_discover();
            }
            FocusedField::CustomPreset if self.provider == TtsProvider::Custom => {
                let total = self.custom_profiles.len() + 1; // +1 for manual mode
                self.custom_preset_idx = if is_right {
                    (self.custom_preset_idx + 1) % total
                } else if self.custom_preset_idx == 0 {
                    total - 1
                } else {
                    self.custom_preset_idx - 1
                };
                self.apply_custom_preset(config);
                return self.should_auto_discover();
            }
            FocusedField::Model
                if matches!(self.provider, TtsProvider::OpenRouter | TtsProvider::Custom)
                    && !self.discovered_models.is_empty() =>
            {
                let len = self.discovered_models.len();
                self.selected_model_idx = if is_right {
                    (self.selected_model_idx + 1) % len
                } else if self.selected_model_idx == 0 {
                    len - 1
                } else {
                    self.selected_model_idx - 1
                };
                self.apply_selected_discovered_model();
            }
            FocusedField::Voice if self.provider == TtsProvider::OpenAI => {
                let len = OPENAI_VOICES.len();
                self.openai_voice_idx = if is_right {
                    (self.openai_voice_idx + 1) % len
                } else if self.openai_voice_idx == 0 {
                    len - 1
                } else {
                    self.openai_voice_idx - 1
                };
            }
            FocusedField::Voice
                if matches!(self.provider, TtsProvider::OpenRouter | TtsProvider::Custom) =>
            {
                let voices = self
                    .active_discovered_model()
                    .map(|m| m.voices.clone())
                    .unwrap_or_default();
                if !voices.is_empty() {
                    let len = voices.len();
                    self.selected_voice_idx = if is_right {
                        (self.selected_voice_idx + 1) % len
                    } else if self.selected_voice_idx == 0 {
                        len - 1
                    } else {
                        self.selected_voice_idx - 1
                    };
                    let chosen = voices[self.selected_voice_idx].clone();
                    *self.active_voice_string_mut() = chosen;
                }
            }
            FocusedField::Format => {
                let formats = self.active_formats();
                let len = formats.len().max(1);
                let current = self.format_index();
                let next = if is_right {
                    (current + 1) % len
                } else if current == 0 {
                    len - 1
                } else {
                    current - 1
                };
                *self.format_index_mut() = next;
            }
            _ => {}
        }
        false
    }

    fn picker_filtered_items(&self, picker: &PickerModal) -> Vec<(Option<usize>, String)> {
        let q = picker.query.to_ascii_lowercase();
        let mut items: Vec<(Option<usize>, String)> = match picker.target {
            PickerTarget::Model => self
                .discovered_models
                .iter()
                .enumerate()
                .filter(|(_, m)| {
                    q.is_empty()
                        || m.id.to_ascii_lowercase().contains(&q)
                        || m.name.to_ascii_lowercase().contains(&q)
                })
                .map(|(idx, m)| {
                    let label = format!("{} — {} ({} voices)", m.id, m.name, m.voices.len());
                    (Some(idx), label)
                })
                .collect(),
            PickerTarget::Voice => {
                let voices = self
                    .active_discovered_model()
                    .map(|m| m.voices.as_slice())
                    .unwrap_or(&[]);
                voices
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| q.is_empty() || v.to_ascii_lowercase().contains(&q))
                    .map(|(idx, v)| (Some(idx), v.clone()))
                    .collect()
            }
        };
        items.push((None, MANUAL_OPTION_LABEL.to_string()));
        items
    }

    fn open_picker_if_available(&mut self) -> bool {
        match self.focused_field {
            FocusedField::Model
                if matches!(self.provider, TtsProvider::OpenRouter | TtsProvider::Custom)
                    && !self.discovered_models.is_empty() =>
            {
                self.picker = Some(PickerModal {
                    target: PickerTarget::Model,
                    query: String::new(),
                    selected: self.selected_model_idx,
                });
                true
            }
            FocusedField::Voice
                if matches!(self.provider, TtsProvider::OpenRouter | TtsProvider::Custom) =>
            {
                let has_voices = self
                    .active_discovered_model()
                    .map(|m| !m.voices.is_empty())
                    .unwrap_or(false);
                if has_voices {
                    self.picker = Some(PickerModal {
                        target: PickerTarget::Voice,
                        query: String::new(),
                        selected: self.selected_voice_idx,
                    });
                    true
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn handle_picker_key(&mut self, code: KeyCode) {
        let Some(mut picker) = self.picker.take() else {
            return;
        };
        match code {
            KeyCode::Esc => {
                // Close without changing selection.
            }
            KeyCode::Down => {
                let len = self.picker_filtered_items(&picker).len();
                if len > 0 {
                    picker.selected = (picker.selected + 1) % len;
                }
                self.picker = Some(picker);
            }
            KeyCode::Up => {
                let len = self.picker_filtered_items(&picker).len();
                if len > 0 {
                    picker.selected = if picker.selected == 0 {
                        len - 1
                    } else {
                        picker.selected - 1
                    };
                }
                self.picker = Some(picker);
            }
            KeyCode::Backspace => {
                picker.query.pop();
                picker.selected = 0;
                self.picker = Some(picker);
            }
            KeyCode::Char(c) => {
                picker.query.push(c);
                picker.selected = 0;
                self.picker = Some(picker);
            }
            KeyCode::Enter => {
                let items = self.picker_filtered_items(&picker);
                let chosen = items.get(picker.selected).and_then(|(idx, _)| *idx);
                match (picker.target, chosen) {
                    (PickerTarget::Model, Some(idx)) => {
                        self.selected_model_idx = idx;
                        self.apply_selected_discovered_model();
                    }
                    (PickerTarget::Voice, Some(idx)) => {
                        self.selected_voice_idx = idx;
                        if let Some(voice) = self
                            .active_discovered_model()
                            .and_then(|m| m.voices.get(idx))
                            .cloned()
                        {
                            *self.active_voice_string_mut() = voice;
                        }
                    }
                    (_, None) => {
                        // Manual entry selected.
                        self.start_editing();
                    }
                }
            }
            _ => {
                self.picker = Some(picker);
            }
        }
    }

    pub fn validate(&self) -> Result<()> {
        if self.input_file.trim().is_empty() {
            bail!("Please enter an input text file path (or create one with the built-in editor).");
        }
        if self.provider == TtsProvider::ElevenLabs && self.elevenlabs_voice_id.trim().is_empty() {
            bail!("ElevenLabs Voice ID is required.");
        }
        if self.provider == TtsProvider::Custom && self.custom_endpoint_url.trim().is_empty() {
            bail!("Custom Endpoint URL is required.");
        }
        if self.provider != TtsProvider::ElevenLabs {
            let speed: f32 = self
                .speed
                .parse()
                .context("Invalid speaking speed — enter a number like 1.0.")?;
            let speed_range = self.active_discovered_model().and_then(|m| m.speed_range);
            let should_check_speed = match self.active_discovered_model() {
                Some(m) => m.supports_speed(),
                None => true,
            };
            if should_check_speed {
                validate_speed(speed, speed_range)?;
            }
        } else {
            let stability: f32 = self
                .stability
                .parse()
                .context("Invalid stability value — enter a number between 0.0 and 1.0.")?;
            validate_unit_float("Stability", stability)?;
            let similarity: f32 = self
                .similarity
                .parse()
                .context("Invalid similarity value — enter a number between 0.0 and 1.0.")?;
            validate_unit_float("Similarity", similarity)?;
        }
        Ok(())
    }

    pub fn to_args(&self) -> Result<Args> {
        self.validate()?;

        let provider = self.provider.to_string();
        let model = match self.provider {
            TtsProvider::OpenAI => {
                if self.openai_model.trim().is_empty() {
                    TtsProvider::OpenAI.default_model().to_string()
                } else {
                    self.openai_model.trim().to_string()
                }
            }
            TtsProvider::OpenRouter => {
                if self.openrouter_model.trim().is_empty() {
                    TtsProvider::OpenRouter.default_model().to_string()
                } else {
                    self.openrouter_model.trim().to_string()
                }
            }
            TtsProvider::Custom => {
                if self.custom_model.trim().is_empty() {
                    TtsProvider::Custom.default_model().to_string()
                } else {
                    self.custom_model.trim().to_string()
                }
            }
            TtsProvider::ElevenLabs => self.elevenlabs_model.trim().to_string(),
        };

        let voice = match self.provider {
            TtsProvider::OpenAI => OPENAI_VOICES
                .get(self.openai_voice_idx)
                .map(|(name, _)| (*name).to_string())
                .unwrap_or_else(|| "alloy".to_string()),
            TtsProvider::OpenRouter => {
                if self.openrouter_voice.trim().is_empty() {
                    TtsProvider::OpenRouter.default_voice().to_string()
                } else {
                    self.openrouter_voice.trim().to_string()
                }
            }
            TtsProvider::Custom => {
                if self.custom_voice.trim().is_empty() {
                    TtsProvider::Custom.default_voice().to_string()
                } else {
                    self.custom_voice.trim().to_string()
                }
            }
            TtsProvider::ElevenLabs => String::new(),
        };

        let formats = self.active_formats();
        let format = formats
            .get(self.format_index())
            .cloned()
            .unwrap_or_else(|| self.provider.default_format().to_string());

        let speed: f32 = if self.provider == TtsProvider::ElevenLabs {
            1.0
        } else {
            self.speed.parse().context("Invalid speed value")?
        };

        let include_speed = match self.provider {
            TtsProvider::OpenAI => Some(true),
            TtsProvider::ElevenLabs => Some(false),
            TtsProvider::OpenRouter | TtsProvider::Custom => {
                self.active_discovered_model().map(|m| m.supports_speed())
            }
        };

        let elevenlabs_stability: f32 = if self.provider == TtsProvider::ElevenLabs {
            self.stability.parse().context("Invalid stability value")?
        } else {
            0.5
        };

        let elevenlabs_similarity: f32 = if self.provider == TtsProvider::ElevenLabs {
            self.similarity
                .parse()
                .context("Invalid similarity value")?
        } else {
            0.75
        };

        Ok(Args {
            cli: false,
            input_file: Some(self.input_file.trim().to_string()),
            model: Some(model),
            voice: if self.provider == TtsProvider::ElevenLabs {
                None
            } else {
                Some(voice)
            },
            format: Some(format),
            speed,
            apikey: if self.api_key.trim().is_empty() {
                None
            } else {
                Some(self.api_key.trim().to_string())
            },
            endpoint_url: if self.provider == TtsProvider::Custom
                && !self.custom_endpoint_url.trim().is_empty()
            {
                Some(self.custom_endpoint_url.trim().to_string())
            } else {
                None
            },
            models_url: if self.provider == TtsProvider::Custom
                && !self.custom_models_url.trim().is_empty()
            {
                Some(self.custom_models_url.trim().to_string())
            } else {
                None
            },
            custom_header: Vec::new(),
            profile_headers: if self.provider == TtsProvider::Custom {
                self.custom_headers.clone()
            } else {
                Vec::new()
            },
            list_models: false,
            provider,
            elevenlabs_voice_id: if self.provider == TtsProvider::ElevenLabs {
                Some(self.elevenlabs_voice_id.trim().to_string())
            } else {
                None
            },
            elevenlabs_model: self.elevenlabs_model.trim().to_string(),
            elevenlabs_stability,
            elevenlabs_similarity,
            tui: false,
            from_tui: true,
            include_speed,
        })
    }

    fn trigger_discovery(&mut self, client: &Client, tx: &mpsc::UnboundedSender<DiscoveryMessage>) {
        let Some(models_url) = self.active_models_url() else {
            self.status = Some((
                StatusLevel::Info,
                "Set a Models Discovery URL (or use the OpenRouter preset) to query models."
                    .to_string(),
            ));
            return;
        };

        if is_openrouter_url(&models_url) && self.api_key.trim().is_empty() {
            self.status = Some((
                StatusLevel::Error,
                "Enter your OpenRouter API key first, then press Enter to query models & voices."
                    .to_string(),
            ));
            return;
        }

        self.discovery_request_id = self.discovery_request_id.wrapping_add(1);
        let request_id = self.discovery_request_id;
        self.discovery_in_flight = true;
        self.status = Some((
            StatusLevel::Loading,
            format!("Querying available models & voices from {}...", models_url),
        ));

        let client = client.clone();
        let api_key = self.api_key.trim().to_string();
        let tx = tx.clone();

        tokio::spawn(async move {
            let result = fetch_speech_models(&client, &models_url, &api_key).await;
            let _ = tx.send(DiscoveryMessage { request_id, result });
        });
    }

    fn ensure_focus_visible(&mut self, visible_slots: usize) {
        let slots = visible_slots.max(1);
        if let Some(idx) = self.fields.iter().position(|f| f == &self.focused_field) {
            if idx < self.scroll_offset {
                self.scroll_offset = idx;
            } else if idx >= self.scroll_offset + slots {
                self.scroll_offset = idx + 1 - slots;
            }
        }
        let max_offset = self.fields.len().saturating_sub(slots);
        if self.scroll_offset > max_offset {
            self.scroll_offset = max_offset;
        }
    }
}

enum TuiAppResult {
    Submit,
    Cancelled,
    OpenEditor,
}

pub async fn run_tui(config: &mut Config, client: &Client) -> Result<Option<Args>> {
    let mut app = TuiApp::new(config);

    loop {
        let result = {
            let _guard = TerminalGuard;
            let mut terminal = TerminalGuard::enter()?;
            run_app(&mut terminal, &mut app, config, client).await
        };

        match result {
            Ok(TuiAppResult::Submit) => {
                return Ok(Some(app.to_args()?));
            }
            Ok(TuiAppResult::Cancelled) => {
                return Ok(None);
            }
            Ok(TuiAppResult::OpenEditor) => {
                let show_help = !app.editor_help_shown;
                app.editor_help_shown = true;

                match run_editor(show_help)? {
                    EditorResult::Saved(content) => {
                        if let Some(path) = save_file_with_prompt(&content)? {
                            app.input_file = path.to_string_lossy().to_string();
                            app.status = Some((
                                StatusLevel::Success,
                                format!("Set input file to {}", app.input_file),
                            ));
                            println!("\nPress Enter to return to TUI...");
                            let mut input = String::new();
                            let _ = io::stdin().read_line(&mut input);
                        }
                    }
                    EditorResult::Cancelled => {}
                }
            }
            Err(e) => return Err(e),
        }
    }
}

async fn run_app<B: ratatui::backend::Backend>(
    terminal: &mut Terminal<B>,
    app: &mut TuiApp,
    config: &mut Config,
    client: &Client,
) -> Result<TuiAppResult>
where
    B::Error: Send + Sync + 'static,
{
    let (tx, mut rx) = mpsc::unbounded_channel::<DiscoveryMessage>();

    loop {
        // Drain completed async discovery results without blocking UI rendering.
        while let Ok(msg) = rx.try_recv() {
            if msg.request_id == app.discovery_request_id {
                match msg.result {
                    Ok(models) => app.apply_discovered_models(models),
                    Err(err) => {
                        app.discovery_in_flight = false;
                        app.status =
                            Some((StatusLevel::Error, format!("Discovery failed: {}", err)));
                    }
                }
            }
        }

        terminal.draw(|f| ui(f, app))?;

        if event::poll(Duration::from_millis(50))? {
            if let Event::Key(key) = event::read()? {
                if key.kind != KeyEventKind::Press {
                    continue;
                }

                if app.picker.is_some() {
                    app.handle_picker_key(key.code);
                    continue;
                }

                if app.editing_field.is_some() {
                    match key.code {
                        KeyCode::Enter => {
                            if app.finish_editing(config) {
                                app.trigger_discovery(client, &tx);
                            }
                        }
                        KeyCode::Esc => {
                            app.editing_field = None;
                        }
                        KeyCode::Char(c) => app.handle_char_input(c),
                        KeyCode::Backspace => app.handle_backspace(),
                        _ => {}
                    }
                } else {
                    match key.code {
                        KeyCode::Char('q') | KeyCode::Esc => return Ok(TuiAppResult::Cancelled),
                        KeyCode::Down | KeyCode::Tab => app.next_field(),
                        KeyCode::Up | KeyCode::BackTab => app.prev_field(),
                        KeyCode::Left => {
                            if app.handle_left_right(false, config) {
                                app.trigger_discovery(client, &tx);
                            }
                        }
                        KeyCode::Right => {
                            if app.handle_left_right(true, config) {
                                app.trigger_discovery(client, &tx);
                            }
                        }
                        KeyCode::Char('r') | KeyCode::F(5)
                            if matches!(
                                app.provider,
                                TtsProvider::OpenRouter | TtsProvider::Custom
                            ) =>
                        {
                            app.trigger_discovery(client, &tx);
                        }
                        KeyCode::Enter => match app.focused_field {
                            FocusedField::Submit => match app.validate() {
                                Ok(()) => return Ok(TuiAppResult::Submit),
                                Err(e) => {
                                    app.status = Some((StatusLevel::Error, e.to_string()));
                                }
                            },
                            FocusedField::CreateTextFile => return Ok(TuiAppResult::OpenEditor),
                            FocusedField::FetchModels => app.trigger_discovery(client, &tx),
                            _ => {
                                if !app.open_picker_if_available() {
                                    app.start_editing();
                                }
                            }
                        },
                        _ => {}
                    }
                }
            }
        }
    }
}

fn field_style(is_focused: bool, normal_color: Color) -> Style {
    if is_focused {
        Style::default()
            .fg(Color::Yellow)
            .add_modifier(Modifier::BOLD)
    } else {
        Style::default().fg(normal_color)
    }
}

fn editing_text<'a>(app: &'a TuiApp, field: &FocusedField, stored_value: &'a str) -> String {
    if let Some(ref editing) = app.editing_field {
        if &app.focused_field == field {
            return editing.clone();
        }
    }
    stored_value.to_string()
}

fn ui(f: &mut Frame, app: &mut TuiApp) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .margin(1)
        .constraints([
            Constraint::Length(3), // Title
            Constraint::Min(9),    // Scrollable form
            Constraint::Length(3), // Status / validation bar
            Constraint::Length(4), // Help bar
        ])
        .split(f.area());

    let title = Paragraph::new(format!(
        "TTSRS - Text-to-Speech TUI  |  Provider: {}",
        app.provider.display_name()
    ))
    .style(
        Style::default()
            .fg(Color::Cyan)
            .add_modifier(Modifier::BOLD),
    )
    .block(Block::default().borders(Borders::ALL));
    f.render_widget(title, chunks[0]);

    // Scrollable form container
    let inner_height = chunks[1].height.saturating_sub(2);
    let visible_slots = (inner_height as usize / 3).max(1);
    app.ensure_focus_visible(visible_slots);

    let has_above = app.scroll_offset > 0;
    let has_below = app.scroll_offset + visible_slots < app.fields.len();
    let form_title = match (has_above, has_below) {
        (true, true) => "Configuration (▲ more above | ▼ more below)",
        (true, false) => "Configuration (▲ more above)",
        (false, true) => "Configuration (▼ more below)",
        (false, false) => "Configuration",
    };
    let form_block = Block::default().borders(Borders::ALL).title(form_title);
    let form_inner = form_block.inner(chunks[1]);
    f.render_widget(form_block, chunks[1]);

    let end = (app.scroll_offset + visible_slots).min(app.fields.len());
    let visible_fields: Vec<FocusedField> = app.fields[app.scroll_offset..end].to_vec();

    let mut constraints: Vec<Constraint> = visible_fields
        .iter()
        .map(|_| Constraint::Length(3))
        .collect();
    constraints.push(Constraint::Min(0));

    let form_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints(constraints)
        .split(form_inner);

    for (slot_idx, field) in visible_fields.iter().enumerate() {
        render_field(f, app, field, form_chunks[slot_idx]);
    }

    // Status bar
    let (status_color, status_text) = match &app.status {
        Some((StatusLevel::Info, msg)) => (Color::Cyan, msg.as_str()),
        Some((StatusLevel::Success, msg)) => (Color::Green, msg.as_str()),
        Some((StatusLevel::Loading, msg)) => (Color::Yellow, msg.as_str()),
        Some((StatusLevel::Error, msg)) => (Color::Red, msg.as_str()),
        None => (
            Color::DarkGray,
            "Ready — select options with ←→, press Enter to edit/browse, or Submit when done.",
        ),
    };
    let status_bar = Paragraph::new(status_text)
        .style(Style::default().fg(status_color))
        .block(Block::default().borders(Borders::ALL).title("Status"));
    f.render_widget(status_bar, chunks[2]);

    // Help text
    let help_text = if app.picker.is_some() {
        "Picker: Type to filter | ↑↓ to move | Enter to select | Esc to close"
    } else if app.editing_field.is_some() {
        "Editing Mode: Type input | Enter to confirm | Esc to cancel\nYellow highlight = active field"
    } else {
        "Navigation: ↑↓/Tab move | ←→ cycle options | Enter edit/browse/submit | r/F5 query models | q/Esc quit\nOpenRouter & Custom presets automatically discover models and voices once an API key is provided."
    };
    let help = Paragraph::new(help_text)
        .style(Style::default().fg(Color::Gray))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .title("Help & Navigation"),
        );
    f.render_widget(help, chunks[3]);

    if app.picker.is_some() {
        render_picker_modal(f, app);
    }
}

fn render_field(f: &mut Frame, app: &TuiApp, field: &FocusedField, area: Rect) {
    let is_focused = &app.focused_field == field;
    match field {
        FocusedField::Provider => {
            let widget = Paragraph::new(format!(
                "{}  [Options: OpenAI, ElevenLabs, OpenRouter, Custom]",
                app.provider.display_name()
            ))
            .style(field_style(is_focused, Color::Cyan))
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title("TTS Provider (←→ to switch)"),
            );
            f.render_widget(widget, area);
        }
        FocusedField::CustomPreset => {
            let total = app.custom_profiles.len() + 1;
            let widget = Paragraph::new(format!(
                "{}  [{}/{} — ←→ to cycle presets]",
                app.active_custom_preset_name(),
                app.custom_preset_idx + 1,
                total
            ))
            .style(field_style(is_focused, Color::Cyan))
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title("Custom TTS API Preset (Includes OpenRouter Example)"),
            );
            f.render_widget(widget, area);
        }
        FocusedField::CustomEndpointUrl => {
            let text = editing_text(app, field, &app.custom_endpoint_url);
            let display = if text.is_empty() {
                "[Enter endpoint URL, e.g., https://openrouter.ai/api/v1/audio/speech]"
            } else {
                text.as_str()
            };
            let widget = Paragraph::new(display)
                .style(field_style(is_focused, Color::White))
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title("Custom Endpoint URL (Enter to edit)"),
                );
            f.render_widget(widget, area);
        }
        FocusedField::CustomModelsUrl => {
            let text = editing_text(app, field, &app.custom_models_url);
            let display = if text.is_empty() {
                "[Optional: models discovery URL, e.g., https://openrouter.ai/api/v1/audio/speech/models]"
            } else {
                text.as_str()
            };
            let widget = Paragraph::new(display)
                .style(field_style(is_focused, Color::White))
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title("Models Discovery URL (Optional, Enter to edit)"),
                );
            f.render_widget(widget, area);
        }
        FocusedField::ApiKey => {
            let raw_len = if let Some(ref editing) = app.editing_field {
                if is_focused {
                    editing.len()
                } else {
                    app.api_key.len()
                }
            } else {
                app.api_key.len()
            };
            let masked = "*".repeat(raw_len.min(32));
            let display = if masked.is_empty() {
                if app.provider == TtsProvider::Custom
                    && !is_openrouter_url(&app.custom_endpoint_url)
                {
                    "[Press Enter to enter API key — Optional for local endpoints]".to_string()
                } else {
                    "[Press Enter to enter API key — saves & queries models]".to_string()
                }
            } else if let Some(src) = app.api_key_source {
                format!("{}  (from {})", masked, src)
            } else {
                masked
            };
            let title = match app.provider {
                TtsProvider::OpenRouter => {
                    "OpenRouter API Key (Enter to edit — auto-queries models & voices)"
                }
                TtsProvider::Custom => "API Key (Enter to edit — saved & triggers model discovery)",
                _ => "API Key (Saved to .ttsrs_config.json)",
            };
            let widget = Paragraph::new(display)
                .style(field_style(is_focused, Color::Red))
                .block(Block::default().borders(Borders::ALL).title(title));
            f.render_widget(widget, area);
        }
        FocusedField::FetchModels => {
            let label = if app.discovery_in_flight {
                "⏳ Querying available models & voices...".to_string()
            } else if !app.discovered_models.is_empty() {
                format!(
                    "[ Refresh Models & Voices ]  ({} model(s) loaded)",
                    app.discovered_models.len()
                )
            } else {
                "[ Query Available Models & Voices ]  (Press Enter or r)".to_string()
            };
            let widget = Paragraph::new(label)
                .style(field_style(is_focused, Color::LightCyan))
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title("Model & Voice Discovery"),
                );
            f.render_widget(widget, area);
        }
        FocusedField::Model => {
            let (display, title) =
                if matches!(app.provider, TtsProvider::OpenRouter | TtsProvider::Custom)
                    && !app.discovered_models.is_empty()
                    && app.editing_field.is_none()
                {
                    let m = &app.discovered_models[app.selected_model_idx];
                    (
                        format!(
                            "{} — {} ({} voices)  [{}/{} ←→ cycle | Enter search]",
                            m.id,
                            m.name,
                            m.voices.len(),
                            app.selected_model_idx + 1,
                            app.discovered_models.len()
                        ),
                        "TTS Model (Discovered)",
                    )
                } else {
                    let stored = match app.provider {
                        TtsProvider::OpenAI => &app.openai_model,
                        TtsProvider::OpenRouter => &app.openrouter_model,
                        TtsProvider::Custom => &app.custom_model,
                        TtsProvider::ElevenLabs => &app.elevenlabs_model,
                    };
                    (
                        editing_text(app, field, stored),
                        "TTS Model (Press Enter to edit)",
                    )
                };
            let widget = Paragraph::new(display)
                .style(field_style(is_focused, Color::White))
                .block(Block::default().borders(Borders::ALL).title(title));
            f.render_widget(widget, area);
        }
        FocusedField::Voice => {
            let (display, title) = if app.provider == TtsProvider::OpenAI {
                let (name, desc) = OPENAI_VOICES[app.openai_voice_idx];
                (
                    format!(
                        "{} — {}  [{}/{} — ←→ browse]",
                        name,
                        desc,
                        app.openai_voice_idx + 1,
                        OPENAI_VOICES.len()
                    ),
                    "Voice Selection",
                )
            } else if let Some(model) = app
                .active_discovered_model()
                .filter(|m| !m.voices.is_empty() && app.editing_field.is_none())
            {
                let voice = model
                    .voices
                    .get(app.selected_voice_idx)
                    .map(String::as_str)
                    .unwrap_or("");
                (
                    format!(
                        "{}  [{}/{} voices for {} — ←→ cycle | Enter search]",
                        voice,
                        app.selected_voice_idx + 1,
                        model.voices.len(),
                        model.id
                    ),
                    "Voice Selection (Discovered for Model)",
                )
            } else {
                let stored = match app.provider {
                    TtsProvider::OpenRouter => &app.openrouter_voice,
                    TtsProvider::Custom => &app.custom_voice,
                    _ => "",
                };
                let text = editing_text(app, field, stored);
                let shown = if text.is_empty() {
                    "[Enter voice name]".to_string()
                } else {
                    text
                };
                (shown, "Voice (Press Enter to edit)")
            };
            let widget = Paragraph::new(display)
                .style(field_style(is_focused, Color::Magenta))
                .block(Block::default().borders(Borders::ALL).title(title));
            f.render_widget(widget, area);
        }
        FocusedField::Format => {
            let formats = app.active_formats();
            let idx = app.format_index();
            let current = formats.get(idx).map(String::as_str).unwrap_or("mp3");
            let widget = Paragraph::new(format!(
                "{}  [{}/{}]  Options: {}",
                current,
                idx + 1,
                formats.len(),
                formats.join(", ")
            ))
            .style(field_style(is_focused, Color::Blue))
            .block(
                Block::default()
                    .borders(Borders::ALL)
                    .title("Audio Output Format (←→ to select)"),
            );
            f.render_widget(widget, area);
        }
        FocusedField::Speed => {
            let text = editing_text(app, field, &app.speed);
            let title = if let Some(model) = app.active_discovered_model() {
                if let Some((min, max)) = model.speed_range {
                    format!("Speaking Speed ({}–{}, default 1.0)", min, max)
                } else {
                    "Speaking Speed (Not advertised by model; omitted from request)".to_string()
                }
            } else {
                "Speaking Speed (0.25–4.0, default 1.0)".to_string()
            };
            let widget = Paragraph::new(text)
                .style(field_style(is_focused, Color::White))
                .block(Block::default().borders(Borders::ALL).title(title));
            f.render_widget(widget, area);
        }
        FocusedField::ElevenLabsVoiceId => {
            let text = editing_text(app, field, &app.elevenlabs_voice_id);
            let display = if text.is_empty() {
                "[Enter ElevenLabs voice ID from voice library]"
            } else {
                text.as_str()
            };
            let widget = Paragraph::new(display)
                .style(field_style(is_focused, Color::White))
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title("ElevenLabs Voice ID (e.g., 21m00Tcm4TlvDq8ikWAM)"),
                );
            f.render_widget(widget, area);
        }
        FocusedField::ElevenLabsModel => {
            let text = editing_text(app, field, &app.elevenlabs_model);
            let widget = Paragraph::new(text)
                .style(field_style(is_focused, Color::White))
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title("ElevenLabs Model ID (default: eleven_turbo_v2_5)"),
                );
            f.render_widget(widget, area);
        }
        FocusedField::Stability => {
            let text = editing_text(app, field, &app.stability);
            let widget = Paragraph::new(text)
                .style(field_style(is_focused, Color::White))
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title("Voice Stability (0.0–1.0, default 0.5)"),
                );
            f.render_widget(widget, area);
        }
        FocusedField::Similarity => {
            let text = editing_text(app, field, &app.similarity);
            let widget = Paragraph::new(text)
                .style(field_style(is_focused, Color::White))
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title("Similarity Boost (0.0–1.0, default 0.75)"),
                );
            f.render_widget(widget, area);
        }
        FocusedField::InputFile => {
            let text = editing_text(app, field, &app.input_file);
            let display = if text.is_empty() {
                "[Enter path to text file]"
            } else {
                text.as_str()
            };
            let widget = Paragraph::new(display)
                .style(field_style(is_focused, Color::White))
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title("Input Text File (Press Enter to type path)"),
                );
            f.render_widget(widget, area);
        }
        FocusedField::CreateTextFile => {
            let widget = Paragraph::new("[ Open Text Editor ]")
                .style(field_style(is_focused, Color::LightGreen))
                .block(
                    Block::default()
                        .borders(Borders::ALL)
                        .title("Create Text File (Press Enter to open Vim editor)"),
                );
            f.render_widget(widget, area);
        }
        FocusedField::Submit => {
            let widget = Paragraph::new("[ Generate Audio ]")
                .style(field_style(is_focused, Color::Green))
                .block(Block::default().borders(Borders::ALL));
            f.render_widget(widget, area);
        }
    }
}

fn render_picker_modal(f: &mut Frame, app: &TuiApp) {
    let Some(ref picker) = app.picker else {
        return;
    };

    let area = f.area();
    let width = 76.min(area.width.saturating_sub(4));
    let height = 20.min(area.height.saturating_sub(4));
    let x = (area.width.saturating_sub(width)) / 2;
    let y = (area.height.saturating_sub(height)) / 2;
    let popup = Rect::new(x, y, width, height);

    f.render_widget(Clear, popup);

    let inner_chunks = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(3), Constraint::Min(5)])
        .split(popup);

    let title = match picker.target {
        PickerTarget::Model => "Search TTS Models",
        PickerTarget::Voice => "Search Voices",
    };

    let filter = Paragraph::new(format!("Filter: {}_", picker.query))
        .style(Style::default().fg(Color::Yellow))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Cyan))
                .title(title),
        )
        .wrap(Wrap { trim: false });
    f.render_widget(filter, inner_chunks[0]);

    let items_data = app.picker_filtered_items(picker);
    let list_items: Vec<ListItem> = items_data
        .iter()
        .map(|(_, label)| ListItem::new(label.clone()))
        .collect();

    let mut list_state = ListState::default();
    if !list_items.is_empty() {
        list_state.select(Some(picker.selected.min(list_items.len() - 1)));
    }

    let list = List::new(list_items)
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Cyan))
                .title("↑↓ navigate | Enter select | Esc cancel"),
        )
        .highlight_style(
            Style::default()
                .bg(Color::Blue)
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        );

    f.render_stateful_widget(list, inner_chunks[1], &mut list_state);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_models() -> Vec<SpeechModelInfo> {
        vec![
            SpeechModelInfo {
                id: "google/gemini-tts".to_string(),
                name: "Google Gemini TTS".to_string(),
                description: None,
                voices: vec!["Kore".to_string(), "Puck".to_string()],
                formats: vec!["mp3".to_string()],
                speed_range: None,
            },
            SpeechModelInfo {
                id: "openai/gpt-4o-mini-tts".to_string(),
                name: "GPT-4o mini TTS".to_string(),
                description: None,
                voices: vec!["alloy".to_string(), "coral".to_string(), "nova".to_string()],
                formats: vec!["mp3".to_string(), "pcm".to_string()],
                speed_range: Some((0.25, 4.0)),
            },
        ]
    }

    #[test]
    fn provider_switch_clamps_format_index_without_panic() {
        let cfg = Config::default();
        let mut app = TuiApp::new(&cfg);
        app.openai_format_idx = 5; // aac (highest OpenAI index)
        app.provider = TtsProvider::OpenRouter;
        app.update_fields();
        // OpenRouter only has 2 formats; format_index() must be valid!
        assert!(app.format_index() < app.active_formats().len());
        let _ = app.active_formats()[app.format_index()].clone();
    }

    #[test]
    fn applying_discovered_models_updates_voices_and_formats() {
        let cfg = Config::default();
        let mut app = TuiApp::new(&cfg);
        app.provider = TtsProvider::OpenRouter;
        app.update_fields();

        app.apply_discovered_models(sample_models());
        assert_eq!(app.discovered_models.len(), 2);
        // Should preserve default openai/gpt-4o-mini-tts at index 1
        assert_eq!(app.openrouter_model, "openai/gpt-4o-mini-tts");
        assert_eq!(app.openrouter_voice, "alloy");
        assert_eq!(app.active_formats(), vec!["mp3", "pcm"]);

        // Switch model left to google/gemini-tts
        app.focused_field = FocusedField::Model;
        app.handle_left_right(false, &cfg);
        assert_eq!(app.openrouter_model, "google/gemini-tts");
        assert_eq!(app.openrouter_voice, "Kore");
        assert_eq!(app.active_formats(), vec!["mp3"]);
    }

    #[test]
    fn custom_preset_openrouter_example_populates_endpoints() {
        let cfg = Config::default();
        let mut app = TuiApp::new(&cfg);
        app.provider = TtsProvider::Custom;
        app.update_fields();
        assert!(app.active_custom_preset_name().contains("OpenRouter"));
        assert_eq!(app.custom_endpoint_url, OPENROUTER_SPEECH_ENDPOINT);
        assert_eq!(app.custom_models_url, OPENROUTER_SPEECH_MODELS_URL);

        // Cycle to LocalAI preset
        app.focused_field = FocusedField::CustomPreset;
        app.handle_left_right(true, &cfg);
        assert!(app.active_custom_preset_name().contains("LocalAI"));
        assert!(app.custom_endpoint_url.contains("localhost:1234"));
    }

    #[test]
    fn picker_filters_and_selects_voice() {
        let cfg = Config::default();
        let mut app = TuiApp::new(&cfg);
        app.provider = TtsProvider::OpenRouter;
        app.update_fields();
        app.apply_discovered_models(sample_models());
        app.focused_field = FocusedField::Voice;

        assert!(app.open_picker_if_available());
        app.handle_picker_key(KeyCode::Char('n'));
        app.handle_picker_key(KeyCode::Char('o'));
        app.handle_picker_key(KeyCode::Char('v'));
        app.handle_picker_key(KeyCode::Enter);
        assert_eq!(app.openrouter_voice, "nova");
        assert!(app.picker.is_none());
    }

    #[test]
    fn validation_catches_missing_input_speed_and_elevenlabs_voice() {
        let cfg = Config::default();
        let mut app = TuiApp::new(&cfg);
        assert!(app.validate().is_err());

        app.input_file = "story.txt".to_string();
        assert!(app.validate().is_ok());

        app.speed = "9.0".to_string();
        assert!(app.validate().is_err());

        app.speed = "1.0".to_string();
        app.provider = TtsProvider::ElevenLabs;
        app.update_fields();
        assert!(app.validate().is_err());

        app.elevenlabs_voice_id = "21m00Tcm4TlvDq8ikWAM".to_string();
        assert!(app.validate().is_ok());
    }

    #[test]
    fn to_args_sets_from_tui_and_provider_fields() {
        let cfg = Config::default();
        let mut app = TuiApp::new(&cfg);
        app.input_file = "notes.txt".to_string();
        app.api_key = "sk-test".to_string();
        app.provider = TtsProvider::OpenRouter;
        app.update_fields();
        app.apply_discovered_models(sample_models());
        // Select google/gemini-tts (speed_range = None)
        app.selected_model_idx = 0;
        app.apply_selected_discovered_model();

        let args = app.to_args().unwrap();
        assert!(args.from_tui);
        assert_eq!(args.provider, "openrouter");
        assert_eq!(args.model.as_deref(), Some("google/gemini-tts"));
        assert_eq!(args.voice.as_deref(), Some("Kore"));
        assert_eq!(args.format.as_deref(), Some("mp3"));
        assert_eq!(args.include_speed, Some(false));
    }

    #[test]
    fn manual_custom_preset_label() {
        let cfg = Config::default();
        let mut app = TuiApp::new(&cfg);
        app.provider = TtsProvider::Custom;
        assert_ne!(app.active_custom_preset_name(), "Manual Custom Endpoint");
        app.custom_preset_idx = app.custom_profiles.len();
        assert_eq!(app.active_custom_preset_name(), "Manual Custom Endpoint");
    }
}
