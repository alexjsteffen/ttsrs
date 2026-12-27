# Custom TTS API Guide (with OpenRouter Example)

`ttsrs` supports any OpenAI-compatible text-to-speech API through the `custom` provider. It ships with two built-in presets:

1. **OpenRouter TTS API (Example)**
   - Endpoint: `https://openrouter.ai/api/v1/audio/speech`
   - Models Discovery: `https://openrouter.ai/api/v1/audio/speech/models`
   - Default Model: `openai/gpt-4o-mini-tts`
   - Default Voice: `alloy`
   - Default Format: `mp3`
2. **LocalAI / LM Studio (Local)**
   - Endpoint: `http://localhost:1234/v1/audio/speech`
   - Models Discovery: `http://localhost:1234/v1/models`
   - Default Model: `tts-1`
   - Default Voice: `alloy`
   - Default Format: `wav`

You can also add your own reusable profiles under `custom_apis` in `.ttsrs_config.json`, or pass `--endpoint-url`, `--models-url`, and `--custom-header` on the command line.

---

## Step-by-Step: OpenRouter TTS API in the TUI

1. Start `ttsrs`.
2. On **TTS Provider**, press `←` / `→` to select **OpenRouter** (or **Custom** with preset **OpenRouter TTS API (Example)**).
3. Move to **API Key** (press `↓` or `Tab`), press `Enter`, paste your OpenRouter key (`sk-or-...`), and press `Enter`.
   - `ttsrs` saves the key to `.ttsrs_config.json` (permissions `0600` on Unix).
   - `ttsrs` automatically queries `GET https://openrouter.ai/api/v1/audio/speech/models` in the background.
   - To refresh later at any time, highlight **Model & Voice Discovery** and press `Enter`, or press `r` / `F5`.
4. Move to **TTS Model**:
   - Press `←` / `→` to cycle discovered models, or press `Enter` to open a searchable model picker.
   - When you change models, the **Voice Selection**, **Audio Output Format**, and **Speaking Speed** range update automatically to match that model.
5. Move to **Voice Selection**:
   - Press `←` / `→` to cycle the voices supported by the selected model, or press `Enter` to search/filter them.
   - If a model does not enumerate voices (or you want a custom voice), choose `[ Enter custom value manually... ]` at the bottom of the picker.
6. Choose your **Audio Output Format** and adjust **Speaking Speed** (if supported by the model; otherwise `speed` is omitted from the JSON request body so providers will not reject the call).
7. Enter your **Input Text File** path (or select **Create Text File** to write one in the built-in Vim editor).
8. Select **[ Generate Audio ]** and press `Enter`.

---

## Step-by-Step: OpenRouter TTS API in the CLI

### Option A: List available models & voices first

```bash
export OPENROUTER_API_KEY="sk-or-..."
ttsrs --provider openrouter --list-models
```

Or via the Custom provider pointing at OpenRouter:

```bash
ttsrs --provider custom \
  --endpoint-url "https://openrouter.ai/api/v1/audio/speech" \
  --models-url "https://openrouter.ai/api/v1/audio/speech/models" \
  --list-models
```

### Option B: Interactive step-by-step CLI

```bash
ttsrs --cli --provider custom input.txt
```

`ttsrs` walks you through:
1. Selecting a preset (`OpenRouter TTS API (Example)`, `LocalAI / LM Studio (Local)`, any saved profile, or manual URL).
2. Resolving or prompting for the API key (and saving it to `.ttsrs_config.json`).
3. Querying available models and voices from the discovery URL.
4. Picking a model from the returned list (or typing one manually).
5. Picking a voice supported by that exact model (or typing one manually).
6. Picking an output format supported by that model.
7. Synthesizing, combining, and cleaning up temporary chunks.

### Option C: Non-interactive scriptable CLI

```bash
ttsrs --cli --provider custom \
  --endpoint-url "https://openrouter.ai/api/v1/audio/speech" \
  --apikey "$OPENROUTER_API_KEY" \
  --model "openai/gpt-4o-mini-tts" \
  --voice "alloy" \
  --format "mp3" \
  input.txt
```

---

## How Model & Voice Discovery Works

`ttsrs` resolves the discovery URL in the following order:

1. Explicit `--models-url` (or `models_url` in a saved profile / TUI field).
2. For `openrouter` provider: `https://openrouter.ai/api/v1/audio/speech/models`.
3. For `custom` provider targeting `openrouter.ai`: `https://openrouter.ai/api/v1/audio/speech/models`.
4. For `custom` provider whose endpoint ends in `/audio/speech`: sibling `/models` URL (for example, `http://localhost:1234/v1/audio/speech` → `http://localhost:1234/v1/models`).

Supported JSON formats:

- **OpenRouter Speech Models API**: extracts `id`, `name`, `description`, plus `supported_parameters` (`voice.values`, `response_format.values`, and `speed.{min,max}`) from both top-level `output_modalities` and `endpoints[].output_modalities` (deduplicated).
- **Standard OpenAI-compatible `/v1/models`**: extracts model `id` values and leaves voices open for manual input with standard formats (`mp3`, `flac`, `wav`, `pcm`, `opus`, `aac`).

---

## Saving Custom API Profiles in `.ttsrs_config.json`

Add any number of profiles under `custom_apis`:

```json
{
  "openrouter_api_key": "sk-or-...",
  "custom_apis": [
    {
      "name": "My Self-Hosted Kokoro",
      "endpoint_url": "http://localhost:8880/v1/audio/speech",
      "models_url": "http://localhost:8880/v1/models",
      "api_key": null,
      "default_model": "kokoro",
      "default_voice": "af_heart",
      "default_format": "mp3",
      "headers": [
        ["X-Client", "ttsrs"]
      ]
    }
  ]
}
```

### Passing Extra Headers on the CLI

Use `--custom-header` (repeatable):

```bash
ttsrs --cli --provider custom \
  --endpoint-url "https://my-gateway.example.com/v1/audio/speech" \
  --custom-header "X-Org-Id: my-org" \
  --custom-header "X-Client: ttsrs" \
  input.txt
```

### Security Notes

- When `ttsrs` writes `.ttsrs_config.json`, Unix permissions are restricted to `0600` (owner read/write only).
- `.ttsrs_config.json` is listed in `.gitignore` — never commit API keys to version control.
- For `custom` endpoints targeting `openrouter.ai`, `OPENROUTER_API_KEY` and `openrouter_api_key` are checked automatically if no separate custom key is set.
- Voice casing is preserved verbatim for OpenRouter and Custom providers because some backend voices are case-sensitive.
