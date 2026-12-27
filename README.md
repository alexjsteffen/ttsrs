# ttsrs

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Rust](https://img.shields.io/badge/Rust-1.85%2B-orange.svg)](https://www.rust-lang.org/)
[![GitHub Release](https://img.shields.io/github/v/release/alexjsteffen/ttsrs)](https://github.com/alexjsteffen/ttsrs/releases)

A fast, feature-rich command-line tool for converting text to speech using [OpenAI](https://platform.openai.com/docs/guides/text-to-speech), [ElevenLabs](https://elevenlabs.io/), [OpenRouter](https://openrouter.ai/models?output_modalities=speech), or custom OpenAI-compatible TTS APIs. Includes an interactive async TUI with live model & voice discovery and a built-in Vim-inspired text editor.

## Features

- Interactive **TUI** (default) with scrollable form, inline validation, and live model/voice discovery
- Step-by-step **CLI** mode (`--cli`) with dynamic prompts and scriptable non-interactive flags
- **Custom TTS API** support with built-in presets — including **OpenRouter TTS API (Example)** and **LocalAI / LM Studio (Local)** — plus saved profiles in `.ttsrs_config.json` and `--custom-header` support
- **Automatic OpenRouter model & voice discovery**: enter an OpenRouter API key to query `GET /api/v1/audio/speech/models`, browse available models, pick each model's supported voices and formats, or inspect them with `--list-models`
- Built-in Vim-inspired text editor for creating input files on the fly
- Automatic token-based chunking (`tiktoken-rs` `cl100k_base`, ~500 tokens per chunk)
- Reliable audio combining (FFmpeg concat demuxer for container formats; header-validated PCM-to-MP3 conversion via FFmpeg)
- Persistent API key storage with restrictive Unix permissions (`0600`) in `.ttsrs_config.json`

## Prerequisites

- [Rust](https://www.rust-lang.org/tools/install) (1.85+) — only needed when building from source
- An API key for [OpenAI](https://platform.openai.com/api-keys), [ElevenLabs](https://elevenlabs.io/), [OpenRouter](https://openrouter.ai/settings/keys), or your custom TTS endpoint (optional for local endpoints)

## Installation

### From Source

```bash
git clone https://github.com/alexjsteffen/ttsrs.git
cd ttsrs
cargo build --release
```

The compiled binary will be at `target/release/ttsrs`. Optionally copy it into your `PATH`:

```bash
cp target/release/ttsrs /usr/local/bin/
```

### Pre-built Binaries

Download the latest binary for your platform from the [Releases](https://github.com/alexjsteffen/ttsrs/releases) page.

## Quick Start

```bash
# 1. Set your API key (optional — you can also enter it in the TUI/CLI prompt)
export OPENAI_API_KEY='sk-...'        # OpenAI
export OPENROUTER_API_KEY='sk-or-...' # OpenRouter (also picked up by the Custom OpenRouter preset)
export ELEVENLABS_API_KEY='...'       # ElevenLabs

# 2. Launch interactive TUI (default)
ttsrs

# 3. Inspect available OpenRouter TTS models and voices
ttsrs --provider openrouter --list-models

# 4. Run classic step-by-step CLI mode
ttsrs --cli --provider openrouter input.txt
```

## Usage

### TUI Mode

Launch the interactive terminal UI by running `ttsrs` (or `ttsrs --tui`):

```bash
ttsrs
```

**Navigation:**

| Key | Action |
|-----|--------|
| `↑` / `↓` / `Tab` / `Shift+Tab` | Move between fields (form scrolls automatically) |
| `←` / `→` | Cycle providers, presets, discovered models, voices, and formats |
| `Enter` | Edit text fields, open searchable model/voice picker, open editor, query models, or submit |
| `r` / `F5` | Query / refresh available models & voices (OpenRouter & Custom) |
| `Esc` / `q` | Close modal/cancel edit, or quit when not editing |

#### Step-by-Step OpenRouter Discovery (TUI)

1. Run `ttsrs`.
2. Leave **TTS Provider** on `OpenRouter` (or choose `Custom` → **OpenRouter TTS API (Example)**).
3. Move to **OpenRouter API Key**, press `Enter`, paste your `sk-or-...` key, and press `Enter`.
   - The key is saved to `.ttsrs_config.json` (mode `0600` on Unix).
   - `ttsrs` immediately queries `https://openrouter.ai/api/v1/audio/speech/models` in the background.
4. Once loaded, move to **TTS Model**:
   - Press `←` / `→` to cycle through discovered models, or `Enter` to open the **searchable model picker** (type to filter, `↑` / `↓` to move, `Enter` to choose).
5. Move to **Voice Selection**:
   - Available voices automatically update to match the selected model.
   - Press `←` / `→` to cycle or `Enter` to open the **searchable voice picker** (with manual entry always available at the bottom).
6. Select **Audio Output Format** (scoped to the model's supported formats) and **Speaking Speed** (shows the model's supported range; automatically omitted from requests for models that do not advertise `speed`).
7. Set **Input Text File** (or press `Enter` on **Create Text File** to use the built-in Vim editor).
8. Select **[ Generate Audio ]** and press `Enter`. Inline validation catches missing files, invalid speed ranges, or missing voice IDs without closing the TUI.

#### Built-in Text Editor

1. Navigate to **Create Text File** and press `Enter`.
2. Use Vim keybindings (`i` for insert, `Esc` for normal mode, `h/j/k/l` to move).
3. Press `F2` to save and exit, or `Esc` in normal mode to cancel.
4. Enter a filename (`.txt` is appended automatically if omitted) — the file is automatically set as the input.

### Command-Line Arguments

```
ttsrs [OPTIONS] [INPUT_FILE]
```

| Argument | Description | Default |
|----------|-------------|---------|
| `INPUT_FILE` | Path to the input text file | _(prompted)_ |
| `--cli` | Use step-by-step command-line mode instead of TUI | `false` |
| `--tui` | Force interactive TUI mode | `true` when `--cli` is not used |
| `--provider` | TTS provider (`openai`, `elevenlabs`, `openrouter`, or `custom`) | `openai` |
| `-m`, `--model` | TTS model ID | _(prompted / provider default)_ |
| `-v`, `--voice` | Voice name or identifier (case-preserved for OpenRouter/Custom) | _(prompted)_ |
| `-f`, `--format` | Output audio format | _(prompted / provider default)_ |
| `--speed` | Speaking speed (`0.25`–`4.0`, OpenAI and compatible models) | `1.0` |
| `-a`, `--apikey` | API key | _(env var, config, or prompt)_ |
| `--endpoint-url` | Custom API endpoint URL | _(provider/preset default)_ |
| `--models-url` | Custom models discovery URL | _(auto-derived when possible)_ |
| `--custom-header` | Extra HTTP header `"Name: Value"` for custom endpoints (repeatable) | — |
| `--list-models` | Query and print available models & voices, then exit | `false` |
| `--elevenlabs-voice-id` | ElevenLabs voice ID | — |
| `--elevenlabs-model` | ElevenLabs model ID | `eleven_turbo_v2_5` |
| `--elevenlabs-stability` | Voice stability (`0.0`–`1.0`) | `0.5` |
| `--elevenlabs-similarity` | Voice similarity boost (`0.0`–`1.0`) | `0.75` |

### Voice Options

#### OpenAI Voices

| Voice | Description |
|-------|-------------|
| **alloy** | Versatile, well-balanced |
| **ash** | Clear and conversational |
| **ballad** | Warm and engaging |
| **cedar** | Clear and measured |
| **coral** | Warm and friendly |
| **echo** | Clear and professional, ideal for announcements |
| **fable** | Warm and engaging, great for storytelling |
| **marin** | Calm and measured |
| **nova** | Young and energetic |
| **onyx** | Deep and authoritative |
| **sage** | Calm and measured |
| **shimmer** | Soft and soothing |
| **verse** | Dynamic and expressive |

#### ElevenLabs Voices

ElevenLabs uses unique voice IDs. Find available voices in the [ElevenLabs Voice Library](https://elevenlabs.io/voice-library) or via the API:

```bash
curl https://api.elevenlabs.io/v1/voices -H "xi-api-key: YOUR_KEY"
```

Pass the voice ID with `--elevenlabs-voice-id`.

#### OpenRouter Voices

OpenRouter voices are model-specific and discovered automatically when you enter your API key in the TUI or CLI, or when you run:

```bash
ttsrs --provider openrouter --list-models
```

Voice casing is preserved exactly as advertised by the model (some providers are case-sensitive).

### Audio Formats

#### OpenAI / Custom (default)

`mp3` · `flac` (OpenAI default) · `wav` · `pcm` · `opus` · `aac`

#### ElevenLabs

`mp3_44100_64` · `mp3_44100_96` · `mp3_44100_128` (default) · `mp3_44100_192` · `pcm_16000` · `pcm_22050` · `pcm_24000` · `pcm_44100` · `ulaw_8000`

#### OpenRouter

Discovered per model (typically `mp3` (default) · `pcm`).

PCM chunks are combined into `output.mp3`. For OpenRouter and Custom endpoints, each response must provide positive `rate` and `channels` parameters in `Content-Type: audio/pcm;rate=44100;channels=1`, and they must match across chunks. If the parameters are missing, invalid, or mismatched, `ttsrs` stops without invoking FFmpeg and keeps the downloaded chunks for recovery. For ElevenLabs `pcm_<rate>` and OpenAI `pcm`, `ttsrs` falls back to the provider's documented sample rate (mono) when response headers omit those parameters.

## Custom TTS API & OpenRouter Examples

See [docs/CUSTOM_TTS_API.md](docs/CUSTOM_TTS_API.md) for a full step-by-step guide covering presets, custom headers, models discovery, and saved profiles.

### OpenRouter (Built-in Example Preset)

```bash
# List all available OpenRouter TTS models, voices, formats, and speed ranges
ttsrs --provider openrouter --list-models

# Step-by-step CLI flow (queries models -> pick model -> pick voice -> pick format)
ttsrs --cli --provider openrouter input.txt

# Same flow through the Custom TTS API provider (select "OpenRouter TTS API (Example)")
ttsrs --cli --provider custom input.txt

# Fully non-interactive OpenRouter command
ttsrs --cli --provider openrouter \
  --model openai/gpt-4o-mini-tts \
  --voice alloy \
  --format mp3 \
  input.txt
```

### LocalAI / LM Studio / Self-Hosted Endpoints

```bash
# Interactive Custom preset selection
ttsrs --cli --provider custom input.txt

# Explicit endpoint with automatic /v1/models discovery and custom header
ttsrs --cli --provider custom \
  --endpoint-url "http://localhost:1234/v1/audio/speech" \
  --custom-header "X-Client: ttsrs" \
  input.txt

# Non-interactive custom endpoint
ttsrs --cli --provider custom \
  --endpoint-url "http://localhost:1234/v1/audio/speech" \
  --model tts-1 \
  --voice my_custom_voice \
  --format wav \
  input.txt
```

### OpenAI

```bash
ttsrs --cli input.txt
ttsrs --cli --voice nova --format mp3 --speed 1.2 input.txt
```

### ElevenLabs

```bash
ttsrs --cli --provider elevenlabs \
  --elevenlabs-voice-id "21m00Tcm4TlvDq8ikWAM" \
  --elevenlabs-model "eleven_turbo_v2_5" \
  --elevenlabs-stability 0.6 \
  --elevenlabs-similarity 0.8 \
  --format mp3_44100_192 \
  input.txt
```

## Configuration

### API Key Resolution Order

1. `--apikey` flag
2. Environment variable (`OPENAI_API_KEY`, `ELEVENLABS_API_KEY`, or `OPENROUTER_API_KEY` — also checked when `--provider custom` targets `openrouter.ai`)
3. Configuration file (`.ttsrs_config.json` in the current directory)
4. Interactive prompt (saves the key to `.ttsrs_config.json` for future use with `0600` permissions on Unix)

### Configuration File (`.ttsrs_config.json`)

Existing config files with only the original three keys remain fully compatible. You can also save `custom_api_key` and custom endpoint profiles in `custom_apis`:

```json
{
  "openai_api_key": "sk-...",
  "elevenlabs_api_key": "...",
  "openrouter_api_key": "sk-or-...",
  "custom_api_key": "...",
  "custom_apis": [
    {
      "name": "OpenRouter TTS API (Custom Profile)",
      "endpoint_url": "https://openrouter.ai/api/v1/audio/speech",
      "models_url": "https://openrouter.ai/api/v1/audio/speech/models",
      "default_model": "openai/gpt-4o-mini-tts",
      "default_voice": "alloy",
      "default_format": "mp3",
      "headers": [
        ["X-Example-Header", "example-value"]
      ]
    }
  ]
}
```

## Technical Details

- Modular codebase under `src/`: `main.rs`, `provider.rs`, `config.rs`, `discovery.rs`, `tts.rs`, `audio.rs`, `tui.rs`, `editor.rs`.
- Text is chunked into ~500-token segments using `tiktoken-rs` (`0.12`, `cl100k_base`).
- Temporary chunk filenames sanitize voice identifiers so IDs containing `/`, spaces, or special characters cannot cause path traversal or invalid filenames.
- ElevenLabs requests include `?output_format=<format>` on the request URL.
- OpenRouter and Custom requests preserve voice casing and omit `speed` when a discovered model does not advertise it.
- Raw `pcm` chunks are joined byte-for-byte into a temporary input file and encoded to `output.mp3` via `ffmpeg-sidecar` (`2.7`) using validated `rate`/`channels` from `Content-Type: audio/pcm;rate=...;channels=...` (with provider-format fallback only for ElevenLabs `pcm_<rate>` and OpenAI `pcm`). Container formats (`mp3`, `flac`, `wav`, `opus`, `aac`) are combined safely with escaped concat list entries.
- Temporary chunk files are cleaned up automatically after combining succeeds.

## Development

```bash
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
```

### Code Signing (macOS)

macOS builds are automatically code-signed and notarized in GitHub Actions. See [docs/CODESIGNING_SETUP.md](docs/CODESIGNING_SETUP.md) for details.

## Contributing

Contributions are welcome! Please open an issue or submit a pull request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/my-feature`)
3. Commit your changes (`git commit -am 'Add my feature'`)
4. Push to the branch (`git push origin feature/my-feature`)
5. Open a Pull Request

## License

This project is licensed under the [MIT License](LICENSE).

## Acknowledgments

Based on the [unofficial-openai-tts-cli](https://github.com/tom-huntington/unofficial-openai-tts-cli) Python project.
