use anyhow::{bail, Context, Result};
use clap::Parser;
use dialoguer::{Input, Select};
use indicatif::{ProgressBar, ProgressStyle};
use reqwest::Client;
use std::fs;
use std::path::Path;
use std::time::Duration;

mod audio;
mod config;
mod discovery;
mod editor;
mod provider;
mod tts;
mod tui;

use audio::{
    chunk_text, combine_audio_files, format_to_extension, output_extension_for_input,
    read_text_file, remove_tmp,
};
use config::{Config, CONFIG_FILE_NAME};
use discovery::{
    derive_models_url, fetch_speech_models, format_models_table, is_openrouter_url,
    SpeechModelInfo, OPENROUTER_SPEECH_ENDPOINT,
};
use provider::{validate_speed, validate_unit_float, TtsProvider, OPENAI_VOICES};
use tts::{generate_audio_files, AudioGenConfig};

/// Command-line arguments for ttsrs.
#[derive(Parser, Debug)]
#[command(
    author,
    version,
    about = "Text-to-speech CLI using OpenAI, ElevenLabs, OpenRouter, or custom APIs"
)]
pub struct Args {
    /// Use classic command-line mode (default launches interactive TUI)
    #[arg(long)]
    pub cli: bool,

    /// Input text file path
    #[arg()]
    pub input_file: Option<String>,

    /// TTS model to use (prompts interactively when omitted for OpenRouter/Custom)
    #[arg(short, long)]
    pub model: Option<String>,

    /// Voice name or identifier (prompts interactively when omitted)
    #[arg(short, long)]
    pub voice: Option<String>,

    /// Output audio format (prompts interactively when omitted)
    #[arg(short, long)]
    pub format: Option<String>,

    /// Speaking speed (0.25–4.0, supported by OpenAI and compatible models)
    #[arg(long, default_value = "1.0")]
    pub speed: f32,

    /// API key (can also be set via OPENAI_API_KEY, ELEVENLABS_API_KEY, or OPENROUTER_API_KEY)
    #[arg(short, long)]
    pub apikey: Option<String>,

    /// Custom API endpoint URL (e.g., https://openrouter.ai/api/v1/audio/speech)
    #[arg(long)]
    pub endpoint_url: Option<String>,

    /// Custom models discovery URL (e.g., https://openrouter.ai/api/v1/audio/speech/models)
    #[arg(long)]
    pub models_url: Option<String>,

    /// Additional HTTP header for custom endpoints, formatted as "Name: Value" (repeatable)
    #[arg(long = "custom-header")]
    pub custom_header: Vec<String>,

    /// Query and print available models and voices for OpenRouter or custom endpoints, then exit
    #[arg(long)]
    pub list_models: bool,

    /// TTS provider: openai, elevenlabs, openrouter, or custom
    #[arg(long, default_value = "openai")]
    pub provider: String,

    /// ElevenLabs voice ID (required for ElevenLabs provider)
    #[arg(long)]
    pub elevenlabs_voice_id: Option<String>,

    /// ElevenLabs model ID
    #[arg(long, default_value = "eleven_turbo_v2_5")]
    pub elevenlabs_model: String,

    /// ElevenLabs voice stability (0.0–1.0)
    #[arg(long, default_value = "0.5")]
    pub elevenlabs_stability: f32,

    /// ElevenLabs voice similarity boost (0.0–1.0)
    #[arg(long, default_value = "0.75")]
    pub elevenlabs_similarity: f32,

    /// Launch TUI mode for interactive configuration
    #[arg(long)]
    pub tui: bool,

    /// Internal flag set when arguments were produced by the TUI (skips CLI re-prompting)
    #[arg(skip)]
    pub from_tui: bool,

    /// Internal override controlling whether `speed` is included in the JSON request body
    #[arg(skip)]
    pub include_speed: Option<bool>,

    /// Internal headers inherited from a selected TUI custom API profile
    #[arg(skip)]
    pub profile_headers: Vec<(String, String)>,
}

fn green_text(text: &str) -> String {
    format!("\x1b[92m{}\x1b[0m", text)
}

fn parse_custom_headers(raw_headers: &[String]) -> Result<Vec<(String, String)>> {
    let mut parsed = Vec::new();
    for entry in raw_headers {
        let Some((name, value)) = entry.split_once(':') else {
            bail!(
                "Invalid --custom-header '{}'. Expected format 'Header-Name: value'.",
                entry
            );
        };
        let name = name.trim();
        if name.is_empty() {
            bail!("Invalid --custom-header '{}': header name is empty.", entry);
        }
        parsed.push((name.to_string(), value.trim().to_string()));
    }
    Ok(parsed)
}

fn resolve_api_key(
    args: &Args,
    provider: TtsProvider,
    endpoint_hint: Option<&str>,
    config: &mut Config,
    allow_prompt: bool,
) -> Result<String> {
    if let Some(key) = args
        .apikey
        .as_deref()
        .map(str::trim)
        .filter(|k| !k.is_empty())
    {
        return Ok(key.to_string());
    }

    if let Some((key, _source)) = config.resolve_env_or_config_key(provider, endpoint_hint) {
        return Ok(key);
    }

    let targets_openrouter =
        provider == TtsProvider::Custom && endpoint_hint.map(is_openrouter_url).unwrap_or(false);

    if !allow_prompt {
        if provider == TtsProvider::Custom && !targets_openrouter {
            return Ok(String::new());
        }
        bail!(
            "API key not provided. Set it via --apikey, the appropriate environment variable, or {}.",
            CONFIG_FILE_NAME
        );
    }

    let prompt = match provider {
        TtsProvider::OpenAI => "Enter your OpenAI API Key",
        TtsProvider::ElevenLabs => "Enter your ElevenLabs API Key",
        TtsProvider::OpenRouter => "Enter your OpenRouter API Key",
        TtsProvider::Custom if targets_openrouter => "Enter your OpenRouter API Key",
        TtsProvider::Custom => "Enter your Custom API Key (or press Enter to skip)",
    };

    let allow_empty = provider == TtsProvider::Custom && !targets_openrouter;
    let input: String = Input::new()
        .with_prompt(prompt)
        .allow_empty(allow_empty)
        .interact_text()
        .context("Failed to read API key from prompt")?;
    let trimmed = input.trim().to_string();

    if !trimmed.is_empty() {
        let save_provider = if targets_openrouter {
            TtsProvider::OpenRouter
        } else {
            provider
        };
        config.set_api_key(save_provider, trimmed.clone());
        if let Err(e) = config.save() {
            eprintln!(
                "Warning: Failed to save API key to config file ({}): {}",
                CONFIG_FILE_NAME, e
            );
        } else {
            println!(
                "API key saved to config file ({}) for future use.",
                CONFIG_FILE_NAME
            );
        }
    }

    Ok(trimmed)
}

async fn query_models_with_spinner(
    client: &Client,
    models_url: &str,
    api_key: &str,
) -> Result<Vec<SpeechModelInfo>> {
    let pb = ProgressBar::new_spinner();
    pb.set_style(
        ProgressStyle::default_spinner()
            .tick_chars("⠁⠂⠄⡀⢀⠠⠐⠈ ")
            .template("{spinner:.cyan} {msg}")?,
    );
    pb.enable_steady_tick(Duration::from_millis(80));
    pb.set_message(format!(
        "Querying available TTS models & voices from {}...",
        models_url
    ));

    let res = fetch_speech_models(client, models_url, api_key).await;
    match &res {
        Ok(models) => {
            pb.finish_with_message(format!("✓ Discovered {} TTS model(s).", models.len()))
        }
        Err(_) => pb.finish_and_clear(),
    }
    res
}

struct SelectedCustomEndpoint {
    endpoint_url: String,
    models_url: Option<String>,
    default_model: Option<String>,
    default_voice: Option<String>,
    default_format: Option<String>,
    headers: Vec<(String, String)>,
}

fn select_custom_endpoint_interactively(config: &Config) -> Result<SelectedCustomEndpoint> {
    let profiles = config.all_custom_profiles();
    let mut labels: Vec<String> = profiles
        .iter()
        .map(|p| format!("{}  ({})", p.name, p.endpoint_url))
        .collect();
    labels.push("Enter custom endpoint URL manually...".to_string());

    let choice = Select::new()
        .with_prompt("Select a Custom TTS API preset")
        .items(&labels)
        .default(0)
        .interact()?;

    if let Some(profile) = profiles.get(choice) {
        return Ok(SelectedCustomEndpoint {
            endpoint_url: profile.endpoint_url.clone(),
            models_url: profile.models_url.clone(),
            default_model: profile.default_model.clone(),
            default_voice: profile.default_voice.clone(),
            default_format: profile.default_format.clone(),
            headers: profile.headers.clone(),
        });
    }

    let endpoint: String = Input::new()
        .with_prompt("Enter the custom API endpoint URL")
        .interact_text()?;
    let models_url: String = Input::new()
        .with_prompt("Enter optional models discovery URL (or press Enter to auto-derive / skip)")
        .allow_empty(true)
        .interact_text()?;
    let models_url = if models_url.trim().is_empty() {
        None
    } else {
        Some(models_url.trim().to_string())
    };
    Ok(SelectedCustomEndpoint {
        endpoint_url: endpoint.trim().to_string(),
        models_url,
        default_model: None,
        default_voice: None,
        default_format: None,
        headers: Vec::new(),
    })
}

#[tokio::main]
async fn main() -> Result<()> {
    let mut args = Args::parse();
    let mut config = Config::load().unwrap_or_default();

    let client = Client::builder()
        .connect_timeout(Duration::from_secs(15))
        .timeout(Duration::from_secs(180))
        .build()
        .context("Failed to initialize HTTP client")?;

    // Handle --list-models directly without launching TUI.
    if args.list_models {
        let provider: TtsProvider = args.provider.parse()?;
        let endpoint_hint = args.endpoint_url.as_deref().or(match provider {
            TtsProvider::OpenRouter => Some(OPENROUTER_SPEECH_ENDPOINT),
            _ => None,
        });
        let Some(models_url) =
            derive_models_url(provider, endpoint_hint, args.models_url.as_deref())
        else {
            bail!(
                "--list-models is supported for OpenRouter and custom endpoints (pass --models-url or --endpoint-url)."
            );
        };
        let api_key = resolve_api_key(&args, provider, endpoint_hint, &mut config, true)?;
        let models = query_models_with_spinner(&client, &models_url, &api_key).await?;
        print!("{}", format_models_table(&models));
        return Ok(());
    }

    let launch_tui = !args.cli || args.tui;
    if launch_tui {
        match tui::run_tui(&mut config, &client).await? {
            Some(tui_args) => {
                args = tui_args;
            }
            None => {
                println!("TUI cancelled.");
                return Ok(());
            }
        }
    }

    let provider: TtsProvider = args.provider.parse()?;
    let mut custom_headers = args.profile_headers.clone();
    custom_headers.extend(parse_custom_headers(&args.custom_header)?);

    // Resolve API endpoint (and preset defaults for interactive Custom CLI mode)
    let mut preset_default_model: Option<String> = None;
    let mut preset_default_voice: Option<String> = None;
    let mut preset_default_format: Option<String> = None;
    let mut models_url_override = args.models_url.clone();

    let api_endpoint = if let Some(custom_url) = args.endpoint_url.as_deref() {
        custom_url.trim().to_string()
    } else {
        match provider {
            TtsProvider::OpenAI => "https://api.openai.com/v1/audio/speech".to_string(),
            TtsProvider::OpenRouter => OPENROUTER_SPEECH_ENDPOINT.to_string(),
            TtsProvider::Custom => {
                let selected = select_custom_endpoint_interactively(&config)?;
                if models_url_override.is_none() {
                    models_url_override = selected.models_url;
                }
                preset_default_model = selected.default_model;
                preset_default_voice = selected.default_voice;
                preset_default_format = selected.default_format;
                if custom_headers.is_empty() {
                    custom_headers = selected.headers;
                }
                selected.endpoint_url
            }
            TtsProvider::ElevenLabs => String::new(), // finalized after voice_id is known
        }
    };

    let api_key = resolve_api_key(
        &args,
        provider,
        if provider == TtsProvider::Custom {
            Some(api_endpoint.as_str())
        } else {
            None
        },
        &mut config,
        !args.from_tui,
    )?;

    // Step-by-step discovery in CLI mode for OpenRouter & Custom endpoints when parameters are omitted
    let needs_discovery = !args.from_tui
        && matches!(provider, TtsProvider::OpenRouter | TtsProvider::Custom)
        && (args.model.is_none() || args.voice.is_none() || args.format.is_none());

    let discovered_models = if needs_discovery {
        if let Some(models_url) = derive_models_url(
            provider,
            Some(&api_endpoint),
            models_url_override.as_deref(),
        ) {
            match query_models_with_spinner(&client, &models_url, &api_key).await {
                Ok(models) => models,
                Err(e) => {
                    eprintln!(
                        "Warning: Could not query models from {}: {}\nContinuing with manual input.",
                        models_url, e
                    );
                    Vec::new()
                }
            }
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    // Resolve model
    let model = if let Some(explicit_model) = args.model.clone() {
        explicit_model
    } else if args.from_tui
        || provider == TtsProvider::OpenAI
        || provider == TtsProvider::ElevenLabs
    {
        preset_default_model.unwrap_or_else(|| provider.default_model().to_string())
    } else if !discovered_models.is_empty() {
        let mut items: Vec<String> = discovered_models
            .iter()
            .map(|m| format!("{} — {} ({} voices)", m.id, m.name, m.voices.len()))
            .collect();
        items.push("[Enter custom model ID manually]".to_string());
        let selection = Select::new()
            .with_prompt("Select a TTS model")
            .items(&items)
            .default(0)
            .interact()?;
        if let Some(selected) = discovered_models.get(selection) {
            selected.id.clone()
        } else {
            Input::new()
                .with_prompt("Enter model ID")
                .default(
                    preset_default_model
                        .clone()
                        .unwrap_or_else(|| provider.default_model().to_string()),
                )
                .interact_text()?
        }
    } else {
        Input::new()
            .with_prompt("Enter TTS model ID")
            .default(
                preset_default_model
                    .clone()
                    .unwrap_or_else(|| provider.default_model().to_string()),
            )
            .interact_text()?
    };

    let selected_model_info = discovered_models.iter().find(|m| m.id == model);

    // Resolve voice / ElevenLabs voice ID
    let mut elevenlabs_voice_id = args.elevenlabs_voice_id.clone();
    let voice = if provider == TtsProvider::ElevenLabs {
        if elevenlabs_voice_id.is_none() {
            let input: String = Input::new()
                .with_prompt("Enter the ElevenLabs voice ID (or run with --elevenlabs-voice-id)")
                .interact_text()?;
            elevenlabs_voice_id = Some(input.trim().to_string());
        }
        String::new()
    } else if let Some(explicit_voice) = args.voice.clone() {
        explicit_voice
    } else if provider == TtsProvider::OpenAI {
        let items: Vec<String> = OPENAI_VOICES
            .iter()
            .map(|(name, desc)| format!("{} - {}", name, desc))
            .collect();
        let selection = Select::new()
            .with_prompt("Select a voice")
            .items(&items)
            .default(0)
            .interact()?;
        OPENAI_VOICES[selection].0.to_string()
    } else if let Some(info) = selected_model_info.filter(|m| !m.voices.is_empty()) {
        let mut items = info.voices.clone();
        items.push("[Enter custom voice manually]".to_string());
        let selection = Select::new()
            .with_prompt(format!("Select a voice for {}", info.id))
            .items(&items)
            .default(0)
            .interact()?;
        if let Some(chosen) = info.voices.get(selection) {
            chosen.clone()
        } else {
            Input::new()
                .with_prompt("Enter voice identifier")
                .interact_text()?
        }
    } else {
        Input::new()
            .with_prompt("Enter the voice identifier")
            .default(preset_default_voice.unwrap_or_else(|| provider.default_voice().to_string()))
            .interact_text()?
    };

    // Resolve output format
    let format = if let Some(explicit_format) = args.format.clone() {
        explicit_format
    } else {
        let formats: Vec<String> =
            if let Some(info) = selected_model_info.filter(|m| !m.formats.is_empty()) {
                info.formats.clone()
            } else {
                provider
                    .default_formats()
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect()
            };
        let default_idx = preset_default_format
            .as_deref()
            .and_then(|d| formats.iter().position(|f| f == d))
            .or_else(|| formats.iter().position(|f| f == provider.default_format()))
            .unwrap_or(0);
        let selection = Select::new()
            .with_prompt("Select an output format")
            .items(&formats)
            .default(default_idx)
            .interact()?;
        formats[selection].clone()
    };

    // Validate numeric parameters
    let include_speed = match args.include_speed {
        Some(flag) => flag,
        None => match provider {
            TtsProvider::OpenAI => true,
            TtsProvider::ElevenLabs => false,
            TtsProvider::OpenRouter | TtsProvider::Custom => selected_model_info
                .map(|m| m.supports_speed())
                .unwrap_or(true),
        },
    };

    if provider == TtsProvider::ElevenLabs {
        validate_unit_float("elevenlabs-stability", args.elevenlabs_stability)?;
        validate_unit_float("elevenlabs-similarity", args.elevenlabs_similarity)?;
    } else if include_speed {
        let speed_range = selected_model_info.and_then(|m| m.speed_range);
        validate_speed(args.speed, speed_range)?;
    }

    // Finalize ElevenLabs endpoint URL now that voice_id is guaranteed
    let final_endpoint = if provider == TtsProvider::ElevenLabs && api_endpoint.is_empty() {
        let voice_id = elevenlabs_voice_id
            .as_deref()
            .filter(|v| !v.is_empty())
            .context(
                "ElevenLabs voice ID is required when using ElevenLabs provider. Use --elevenlabs-voice-id",
            )?;
        format!("https://api.elevenlabs.io/v1/text-to-speech/{}", voice_id)
    } else {
        api_endpoint
    };

    // Resolve input file
    let input_file = match args.input_file.clone() {
        Some(path) if !path.trim().is_empty() => path,
        _ => Input::new()
            .with_prompt("Enter the path to the input text file")
            .interact_text()
            .context("Input file not provided.")?,
    };

    let input_file_path = Path::new(&input_file);
    let text_content = read_text_file(input_file_path)?;
    let chunks = chunk_text(&text_content)?;
    if chunks.is_empty() {
        bail!(
            "Input file '{}' contains no non-empty text to convert.",
            input_file
        );
    }

    let input_file_name = input_file_path
        .file_stem()
        .context("Invalid input file")?
        .to_str()
        .context("Invalid input file name")?;
    println!(
        "Now creating a folder called {} for you.",
        green_text(input_file_name)
    );
    let output_dir = Path::new("./").join(input_file_name);
    fs::create_dir_all(&output_dir)?;

    let gen_config = AudioGenConfig {
        model: &model,
        voice: &voice,
        format: &format,
        api_key: &api_key,
        speed: args.speed,
        include_speed,
        api_endpoint: &final_endpoint,
        provider,
        elevenlabs_model: &args.elevenlabs_model,
        elevenlabs_stability: args.elevenlabs_stability,
        elevenlabs_similarity: args.elevenlabs_similarity,
        custom_headers: &custom_headers,
    };

    let (timestamp, voice_tag, pcm_parameters) =
        generate_audio_files(&chunks, &output_dir, &client, &gen_config).await?;

    println!(
        "Chunk {} files are already in [ ./{} ] for combining.\n",
        format,
        green_text(input_file_name)
    );

    let input_ext = format_to_extension(&format);
    let output_ext = output_extension_for_input(input_ext);
    combine_audio_files(
        &output_dir,
        input_ext,
        &timestamp,
        &voice_tag,
        pcm_parameters,
    )?;
    remove_tmp(&output_dir, input_ext, &timestamp, &voice_tag)?;

    println!(
        "\nThe File [ {}/output.{} ] is ready for you.\n",
        green_text(input_file_name),
        output_ext
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_custom_headers_valid_and_invalid() {
        let headers = vec![
            "X-Test: value".to_string(),
            "Authorization: Bearer abc:def".to_string(),
        ];
        let parsed = parse_custom_headers(&headers).unwrap();
        assert_eq!(
            parsed,
            vec![
                ("X-Test".to_string(), "value".to_string()),
                ("Authorization".to_string(), "Bearer abc:def".to_string()),
            ]
        );
        assert!(parse_custom_headers(&["MissingColon".to_string()]).is_err());
        assert!(parse_custom_headers(&[": no-name".to_string()]).is_err());
    }
}
