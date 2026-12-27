# AGENTS.md

Guide for AI coding agents working in `ttsrs`.

## Project Overview

`ttsrs` is a Rust CLI/TUI tool for converting text files to speech using OpenAI, ElevenLabs, OpenRouter, or custom OpenAI-compatible TTS APIs. It features an interactive async TUI (with live model & voice discovery), step-by-step CLI prompts, a built-in Vim-inspired editor, token-based chunking, and `ffmpeg` / raw PCM audio concatenation.

- **MSRV**: Rust `1.85+` (edition `2021`).
- **Config file**: `.ttsrs_config.json` (gitignored, written with mode `0600` on Unix).

## Module Map

| File | Responsibility |
|------|----------------|
| `src/main.rs` | Clap `Args` definition, `--list-models` handler, step-by-step CLI flow, orchestrates synthesis and combining |
| `src/provider.rs` | `TtsProvider` enum, `OPENAI_VOICES`, default formats, `validate_speed`, `validate_unit_float`, `sanitize_filename_component` |
| `src/config.rs` | `Config`, `CustomApiProfile`, `builtin_custom_presets()` (includes OpenRouter TTS API example & LocalAI), `0600` save logic, env/config key resolution |
| `src/discovery.rs` | OpenRouter & OpenAI-compatible model/voice discovery (`derive_models_url`, `parse_speech_models_json`, `fetch_speech_models`, `format_models_table`) |
| `src/tts.rs` | `AudioGenConfig`, pure `build_tts_request()` builder, `generate_audio_files()` streaming HTTP client |
| `src/audio.rs` | `read_text_file`, `chunk_text` (`tiktoken-rs` `cl100k_base`), `PcmParameters` (`Content-Type` parser + ElevenLabs/OpenAI fallback), `quote_ffmpeg_filename`, `join_pcm_files`, `build_ffmpeg_combine_args`, `combine_audio_files`, `remove_tmp` |
| `src/tui.rs` | Async `ratatui` TUI with `TerminalGuard` RAII cleanup, scrollable form, live background discovery via `tokio::sync::mpsc`, searchable model/voice picker modal, inline validation |
| `src/editor.rs` | Built-in Vim-inspired editor (`edtui`) with `TerminalGuard` and `normalize_txt_filename` |

## Development Commands

```bash
cargo fmt --all
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
cargo build --release
```

Note on sandboxed environments: run `cargo update` / `cargo fetch` and `git push` only when needed; use `--offline` for builds/tests/clippy once dependencies are cached locally.

## Key Invariants & Coding Standards

1. **No `.unwrap()` in production code**: use `anyhow::Context` / `?` / `bail!`. `.unwrap()` is allowed only inside `#[cfg(test)]` modules.
2. **Preserve voice casing for OpenRouter & Custom**: only OpenAI lowercases `voice`. Some OpenRouter providers are case-sensitive.
3. **Sanitize temp filenames**: always run voice identifiers through `sanitize_filename_component()` before constructing `tmp_{ts}_{voice_tag}_chunk{:06}.{ext}` so `/` or `..` cannot cause path traversal.
4. **Keep ffmpeg concat & PCM conversion safe**: always pass chunk filenames through `quote_ffmpeg_filename()` (rejects `\r`/`\n`, escapes `\` and `'`). Raw `pcm` chunks are validated via `PcmParameters::from_content_type` (with fallback only for ElevenLabs `pcm_<rate>` and OpenAI `pcm`), saved before failing on invalid/mismatched metadata so audio can be recovered, joined byte-for-byte, and encoded to `output.mp3` with explicit `-f s16le -ar <rate> -ac <channels>`.
5. **Never silently succeed on zero audio**: `generate_audio_files` must error if `succeeded == 0`, and `combine_audio_files` must error if no temp chunk files exist.
6. **Optional `speed` for OpenRouter/Custom**: omit `speed` from JSON body when a discovered model does not advertise a `speed` range (`include_speed == false`).
7. **ElevenLabs format query param**: append `?output_format=<format>` (or `&output_format=<format>`) when not already present on the endpoint URL.
8. **Zero-panic TUI state**: always clamp format/model/voice indices after switching providers or refreshing discovered models; keep the form scrollable using dynamic `visible_slots`; restore terminal state via `TerminalGuard` on every exit path.
9. **Backward-compatible config**: keep `#[serde(default)]` on `Config` and optional fields on `CustomApiProfile` so legacy `.ttsrs_config.json` files still load.
10. **Dependency compatibility**: keep `ratatui = "0.30"`, `crossterm = "0.29"`, and `edtui = "0.11"` aligned (verify compatibility before bumping any of those three).

## Provider API Contracts

- **OpenAI**: `POST https://api.openai.com/v1/audio/speech` — `Authorization: Bearer <key>`, lowercased `voice`, includes `model`, `voice`, `input`, `speed`, `response_format`.
- **ElevenLabs**: `POST https://api.elevenlabs.io/v1/text-to-speech/{voice_id}?output_format={format}` — `xi-api-key: <key>`, body `{ text, model_id, voice_settings: { stability, similarity_boost } }`.
- **OpenRouter**:
  - Discovery: `GET https://openrouter.ai/api/v1/audio/speech/models` — reads `data[]` and extracts `voice.values`, `response_format.values`, and `speed.{min,max}` from both `output_modalities` and `endpoints[].output_modalities`.
  - Synthesis: `POST https://openrouter.ai/api/v1/audio/speech` — `Authorization: Bearer <key>`, `HTTP-Referer`, `X-Title`, exact-case `voice`, conditional `speed`.
- **Custom**: OpenAI-compatible `POST` endpoint; built-in presets include OpenRouter TTS API (Example) and LocalAI / LM Studio (Local). Optional `models_url` (auto-derived for `openrouter.ai` or `/audio/speech` → `/models`). Optional auth header when `api_key` is empty; supports custom headers.

## Testing Conventions

- Place unit tests in `#[cfg(test)] mod tests` within each module.
- Use `tokio::net::TcpListener` bound to `127.0.0.1:0` for mock-HTTP tests (no extra mock-server crates required).
- Write config/audio test artifacts to unique directories under `std::env::temp_dir()` and clean them up at the end of the test. Never mutate `.ttsrs_config.json` in the repo root.
