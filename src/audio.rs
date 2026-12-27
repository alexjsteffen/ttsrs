use anyhow::{anyhow, bail, Context, Result};
use ffmpeg_sidecar::command::FfmpegCommand;
use ffmpeg_sidecar::download::auto_download;
use std::ffi::OsString;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use tiktoken_rs::cl100k_base;

use crate::provider::TtsProvider;

pub const MAX_TOKENS_PER_CHUNK: usize = 500;
pub const PCM_PARAMETER_ERROR: &str = "PCM parameters could not be found or accurately parsed from Content-Type; ffmpeg cannot be called to produce mp3.";

/// Validated sample rate and channel count for signed 16-bit little-endian raw PCM audio.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PcmParameters {
    pub sample_rate: u32,
    pub channels: u32,
}

impl PcmParameters {
    /// Strictly parses `rate` and `channels` parameters from an HTTP `Content-Type` header.
    /// Requires media type `audio/pcm` and positive integer values fitting in `i32`.
    pub fn from_content_type(content_type: Option<&str>) -> Result<Self> {
        let invalid = || anyhow!(PCM_PARAMETER_ERROR);
        let mut parts = content_type.ok_or_else(invalid)?.split(';');
        if !parts
            .next()
            .unwrap_or_default()
            .trim()
            .eq_ignore_ascii_case("audio/pcm")
        {
            return Err(invalid());
        }

        let mut sample_rate = None;
        let mut channels = None;
        for part in parts {
            let (name, value) = part.trim().split_once('=').ok_or_else(invalid)?;
            let value = value.trim();
            let value = if let Some(quoted) = value.strip_prefix('"') {
                quoted.strip_suffix('"').ok_or_else(invalid)?
            } else {
                value
            };
            let target = match name.trim().to_ascii_lowercase().as_str() {
                "rate" => &mut sample_rate,
                "channels" => &mut channels,
                _ => continue,
            };
            if value.is_empty() || !value.bytes().all(|b| b.is_ascii_digit()) {
                return Err(invalid());
            }
            let number = value
                .parse::<u32>()
                .ok()
                .filter(|n| *n > 0 && *n <= i32::MAX as u32)
                .ok_or_else(invalid)?;
            if target.replace(number).is_some() {
                return Err(invalid());
            }
        }

        Ok(Self {
            sample_rate: sample_rate.ok_or_else(invalid)?,
            channels: channels.ok_or_else(invalid)?,
        })
    }

    /// Returns documented PCM parameters for providers whose format string determines them
    /// (ElevenLabs `pcm_<rate>` and OpenAI `pcm`). OpenRouter and Custom return `None`
    /// so they strictly require `Content-Type: audio/pcm;rate=...;channels=...`.
    pub fn from_provider_format_fallback(provider: TtsProvider, format: &str) -> Option<Self> {
        match provider {
            TtsProvider::ElevenLabs => {
                let rate_str = format.strip_prefix("pcm_")?;
                let sample_rate = rate_str
                    .parse::<u32>()
                    .ok()
                    .filter(|n| *n > 0 && *n <= i32::MAX as u32)?;
                Some(Self {
                    sample_rate,
                    channels: 1,
                })
            }
            TtsProvider::OpenAI if format.eq_ignore_ascii_case("pcm") => Some(Self {
                sample_rate: 24_000,
                channels: 1,
            }),
            TtsProvider::OpenAI | TtsProvider::OpenRouter | TtsProvider::Custom => None,
        }
    }
}

/// Returns the file extension for the given audio format string.
pub fn format_to_extension(format: &str) -> &str {
    if format.starts_with("mp3") {
        "mp3"
    } else if format.starts_with("pcm") {
        "pcm"
    } else if format.starts_with("ulaw") {
        "wav"
    } else {
        format
    }
}

/// Returns the final output file extension for a downloaded chunk extension.
/// Raw PCM chunks are encoded into MP3.
pub fn output_extension_for_input(input_ext: &str) -> &str {
    if input_ext == "pcm" {
        "mp3"
    } else {
        input_ext
    }
}

/// Returns the ffmpeg encoder name for the given output format.
pub fn encoder_for_format(format: &str) -> &str {
    match format {
        "mp3" => "libmp3lame",
        "flac" => "flac",
        "wav" | "pcm" => "pcm_s16le",
        "opus" => "libopus",
        "aac" => "aac",
        _ => "libmp3lame",
    }
}

/// Returns up to `max_chars` Unicode scalar values from `input`.
pub fn preview_prefix(input: &str, max_chars: usize) -> String {
    input.chars().take(max_chars).collect()
}

/// Reads a text file and returns its content as a single string.
pub fn read_text_file(file_path: &Path) -> Result<String> {
    fs::read_to_string(file_path)
        .with_context(|| format!("Failed to read input text file {}", file_path.display()))
}

/// Chunks the input text into smaller pieces, each containing up to `MAX_TOKENS_PER_CHUNK` tokens.
pub fn chunk_text(text: &str) -> Result<Vec<String>> {
    let bpe = cl100k_base().context("Failed to initialize cl100k_base tokenizer")?;
    let mut chunks = Vec::new();
    let mut current_chunk = String::new();
    let mut current_token_count = 0;

    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let line_token_count = bpe.encode_ordinary(line).len();

        if line_token_count > MAX_TOKENS_PER_CHUNK {
            if !current_chunk.is_empty() {
                chunks.push(std::mem::take(&mut current_chunk));
            }
            chunks.push(line.to_string());
            current_token_count = 0;
            continue;
        }

        if current_token_count + line_token_count > MAX_TOKENS_PER_CHUNK {
            if !current_chunk.is_empty() {
                chunks.push(std::mem::take(&mut current_chunk));
            }
            current_token_count = 0;
        }

        if !current_chunk.is_empty() {
            current_chunk.push(' ');
        }
        current_chunk.push_str(line);
        current_token_count += line_token_count;
    }

    if !current_chunk.is_empty() {
        chunks.push(current_chunk);
    }

    Ok(chunks)
}

/// Safely quotes a filename for use in an ffmpeg concat list file.
/// According to FFmpeg concat demuxer documentation:
/// "special characters and spaces must be escaped with backslash or single quotes."
pub fn quote_ffmpeg_filename(filename: &str) -> Result<String> {
    if filename.contains('\n') || filename.contains('\r') {
        bail!(
            "Filename contains newline characters, which are not supported in ffmpeg concat lists"
        );
    }
    let escaped = filename.replace('\\', "\\\\").replace('\'', "\\'");
    Ok(format!("'{}'", escaped))
}

fn collect_temp_files(
    output_dir: &Path,
    format: &str,
    timestamp: &str,
    voice_tag: &str,
) -> Result<Vec<PathBuf>> {
    let mut input_files = Vec::new();
    let prefix = format!("tmp_{}_{}_", timestamp, voice_tag);
    for entry in fs::read_dir(output_dir)
        .with_context(|| format!("Failed to read output directory {}", output_dir.display()))?
    {
        let entry = entry?;
        let path = entry.path();
        if path.is_file()
            && path.extension().and_then(|ext| ext.to_str()) == Some(format)
            && path
                .file_name()
                .and_then(|name| name.to_str())
                .map(|name_str| name_str.starts_with(&prefix))
                .unwrap_or(false)
        {
            input_files.push(path);
        }
    }
    input_files.sort();
    Ok(input_files)
}

/// Concatenates raw PCM chunk files byte-for-byte into `output_path`.
pub fn join_pcm_files(input_files: &[PathBuf], output_path: &Path) -> Result<()> {
    let out_file = File::create(output_path)
        .with_context(|| format!("Failed to create {}", output_path.display()))?;
    let mut writer = BufWriter::new(out_file);
    for input_file in input_files {
        let in_file = File::open(input_file)
            .with_context(|| format!("Failed to open chunk {}", input_file.display()))?;
        let mut reader = BufReader::new(in_file);
        io::copy(&mut reader, &mut writer)
            .with_context(|| format!("Failed to concatenate {}", input_file.display()))?;
    }
    writer.flush().context("Failed to flush joined PCM file")?;
    Ok(())
}

/// Builds the FFmpeg CLI arguments for combining either raw s16le PCM or a concat demuxer list.
pub fn build_ffmpeg_combine_args(
    input_file_path: &Path,
    output_file_path: &Path,
    output_format: &str,
    pcm_parameters: Option<PcmParameters>,
) -> Vec<OsString> {
    let encoder = encoder_for_format(output_format);
    let mut args = Vec::new();
    if let Some(parameters) = pcm_parameters {
        // Raw PCM contract (OpenRouter / OpenAI / ElevenLabs): signed 16-bit little-endian.
        args.push(OsString::from("-f"));
        args.push(OsString::from("s16le"));
        args.push(OsString::from("-ar"));
        args.push(OsString::from(parameters.sample_rate.to_string()));
        args.push(OsString::from("-ac"));
        args.push(OsString::from(parameters.channels.to_string()));
        args.push(OsString::from("-i"));
    } else {
        args.push(OsString::from("-f"));
        args.push(OsString::from("concat"));
        args.push(OsString::from("-safe"));
        args.push(OsString::from("0"));
        args.push(OsString::from("-i"));
    }
    args.push(input_file_path.as_os_str().to_owned());
    args.push(OsString::from("-c:a"));
    args.push(OsString::from(encoder));
    args.push(OsString::from("-y"));
    args.push(output_file_path.as_os_str().to_owned());
    args
}

/// Combines all generated temporary audio files into a single output file using FFmpeg.
/// Raw PCM chunks require validated `pcm_parameters`, are joined byte-for-byte into a
/// temporary input file (since the concat demuxer cannot probe headerless PCM), and are
/// encoded into `output.mp3`.
pub fn combine_audio_files(
    output_dir: &Path,
    format: &str,
    timestamp: &str,
    voice_tag: &str,
    pcm_parameters: Option<PcmParameters>,
) -> Result<PathBuf> {
    let pcm_parameters = if format == "pcm" {
        Some(pcm_parameters.context(PCM_PARAMETER_ERROR)?)
    } else {
        None
    };

    let input_files = collect_temp_files(output_dir, format, timestamp, voice_tag)?;
    if input_files.is_empty() {
        bail!(
            "No temporary audio files found to combine for format '{}'.",
            format
        );
    }

    println!(
        "Combining {} temporary {} files...",
        input_files.len(),
        format
    );

    let input_file_path = if pcm_parameters.is_some() {
        // Raw PCM can be joined byte-for-byte; the concat demuxer cannot probe it.
        let path = output_dir.join("ffmpeg_input.pcm");
        join_pcm_files(&input_files, &path)?;
        path
    } else {
        let path = output_dir.join("ffmpeg_list.txt");
        let mut list_file = File::create(&path)?;
        for input_file in &input_files {
            let filename = input_file
                .file_name()
                .and_then(|name| name.to_str())
                .context("Failed to get filename")?;
            writeln!(list_file, "file {}", quote_ffmpeg_filename(filename)?)?;
        }
        path
    };

    let output_format = output_extension_for_input(format);
    let output_file_path = output_dir.join(format!("output.{}", output_format));

    println!("Checking for internal ffmpeg...");
    if let Err(e) = auto_download() {
        eprintln!(
            "Warning: Failed to ensure internal ffmpeg is available: {}",
            e
        );
        eprintln!("It will fallback to attempting to use a system-installed ffmpeg.");
    }

    println!("Running internal ffmpeg command...");
    let mut ffmpeg_command = FfmpegCommand::new();
    let ffmpeg_args = build_ffmpeg_combine_args(
        &input_file_path,
        &output_file_path,
        output_format,
        pcm_parameters,
    );
    ffmpeg_command.as_inner_mut().args(ffmpeg_args);

    let ffmpeg_output = ffmpeg_command
        .as_inner_mut()
        .output()
        .context("Failed to execute ffmpeg command. Is ffmpeg available?")?;

    let _ = fs::remove_file(&input_file_path);

    if !ffmpeg_output.status.success() {
        eprintln!(
            "ffmpeg stderr: {}",
            String::from_utf8_lossy(&ffmpeg_output.stderr)
        );
        bail!(
            "ffmpeg command failed with status: {}. Check ffmpeg output above for details.",
            ffmpeg_output.status
        );
    }

    println!("ffmpeg command successful.");
    Ok(output_file_path)
}

/// Removes temporary files from the output directory matching the specified format, timestamp, and voice tag.
pub fn remove_tmp(
    output_dir: &Path,
    format: &str,
    timestamp: &str,
    voice_tag: &str,
) -> Result<usize> {
    let mut removed_count = 0;
    let temp_files = collect_temp_files(output_dir, format, timestamp, voice_tag)?;
    for path in temp_files {
        match fs::remove_file(&path) {
            Ok(_) => removed_count += 1,
            Err(e) => eprintln!(
                "Warning: Failed to remove temporary file {}: {}",
                path.display(),
                e
            ),
        }
    }
    if removed_count > 0 {
        println!("Removed {} temporary {} files.", removed_count, format);
    }
    Ok(removed_count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn token_count(text: &str) -> usize {
        cl100k_base().unwrap().encode_ordinary(text).len()
    }

    fn build_line_with_tokens(exact_tokens: usize) -> String {
        // " word" is reliably 1 token in cl100k_base after the leading "word" token.
        let mut line = String::from("word");
        if exact_tokens > 1 {
            for _ in 1..exact_tokens {
                line.push_str(" word");
            }
        }
        line
    }

    fn unique_temp_dir(name: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "ttsrs_audio_test_{}_{}_{}",
            name,
            std::process::id(),
            nanos
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn parses_pcm_content_type_parameters() {
        for (header, sample_rate, channels) in [
            ("audio/pcm;rate=44100;channels=1", 44_100, 1),
            (" Audio/PCM ; CHANNELS = 2 ; RATE = 24000 ", 24_000, 2),
            ("audio/pcm;rate=\"48000\";channels=\"1\"", 48_000, 1),
            ("audio/pcm;codec=s16le;rate=16000;channels=1", 16_000, 1),
        ] {
            assert_eq!(
                PcmParameters::from_content_type(Some(header)).unwrap(),
                PcmParameters {
                    sample_rate,
                    channels
                }
            );
        }
    }

    #[test]
    fn rejects_missing_malformed_or_ambiguous_pcm_parameters() {
        let invalid = [
            None,
            Some("audio/pcm"),
            Some("audio/mpeg;rate=44100;channels=1"),
            Some("audio/pcm;channels=1"),
            Some("audio/pcm;rate=44100"),
            Some("audio/pcm;rate=0;channels=1"),
            Some("audio/pcm;rate=44100;channels=0"),
            Some("audio/pcm;rate=-44100;channels=1"),
            Some("audio/pcm;rate=44100;channels=+1"),
            Some("audio/pcm;rate=44.1kHz;channels=1"),
            Some("audio/pcm;rate=44100;channels=mono"),
            Some("audio/pcm;rate=2147483648;channels=1"),
            Some("audio/pcm;rate=44100;channels=999999999999999"),
            Some("audio/pcm;rate=44100;rate=24000;channels=1"),
            Some("audio/pcm;rate=44100;channels=1;channels=1"),
            Some("audio/pcm;rate=\"44100;channels=1"),
            Some("audio/pcm;other=\"unfinished;rate=44100;channels=1"),
        ];
        for header in invalid {
            let error = PcmParameters::from_content_type(header).unwrap_err();
            assert_eq!(error.to_string(), PCM_PARAMETER_ERROR, "{header:?}");
        }
    }

    #[test]
    fn provider_pcm_fallbacks_are_scoped_to_known_formats() {
        assert_eq!(
            PcmParameters::from_provider_format_fallback(TtsProvider::ElevenLabs, "pcm_24000"),
            Some(PcmParameters {
                sample_rate: 24_000,
                channels: 1
            })
        );
        assert_eq!(
            PcmParameters::from_provider_format_fallback(TtsProvider::OpenAI, "pcm"),
            Some(PcmParameters {
                sample_rate: 24_000,
                channels: 1
            })
        );
        assert_eq!(
            PcmParameters::from_provider_format_fallback(TtsProvider::OpenRouter, "pcm"),
            None
        );
        assert_eq!(
            PcmParameters::from_provider_format_fallback(TtsProvider::Custom, "pcm"),
            None
        );
        assert_eq!(
            PcmParameters::from_provider_format_fallback(TtsProvider::ElevenLabs, "mp3_44100_128"),
            None
        );
    }

    #[test]
    fn build_ffmpeg_args_handles_pcm_and_concat() {
        let pcm_args = build_ffmpeg_combine_args(
            Path::new("/tmp/ffmpeg_input.pcm"),
            Path::new("/tmp/output.mp3"),
            "mp3",
            Some(PcmParameters {
                sample_rate: 44_100,
                channels: 1,
            }),
        );
        let pcm_strings: Vec<String> = pcm_args
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            pcm_strings,
            vec![
                "-f",
                "s16le",
                "-ar",
                "44100",
                "-ac",
                "1",
                "-i",
                "/tmp/ffmpeg_input.pcm",
                "-c:a",
                "libmp3lame",
                "-y",
                "/tmp/output.mp3",
            ]
        );

        let mp3_args = build_ffmpeg_combine_args(
            Path::new("/tmp/ffmpeg_list.txt"),
            Path::new("/tmp/output.flac"),
            "flac",
            None,
        );
        let mp3_strings: Vec<String> = mp3_args
            .into_iter()
            .map(|a| a.to_string_lossy().into_owned())
            .collect();
        assert_eq!(
            mp3_strings,
            vec![
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                "/tmp/ffmpeg_list.txt",
                "-c:a",
                "flac",
                "-y",
                "/tmp/output.flac",
            ]
        );
    }

    #[test]
    fn chunk_text_starts_new_chunk_at_token_boundary() {
        let line1 = build_line_with_tokens(200);
        let line2 = build_line_with_tokens(200);
        let line3 = build_line_with_tokens(200);
        let input = format!("{}\n{}\n{}", line1, line2, line3);

        let chunks = chunk_text(&input).unwrap();

        assert_eq!(chunks, vec![format!("{} {}", line1, line2), line3]);
        assert!(token_count(&chunks[0]) <= MAX_TOKENS_PER_CHUNK);
        assert!(token_count(&chunks[1]) <= MAX_TOKENS_PER_CHUNK);
    }

    #[test]
    fn chunk_text_skips_blank_lines_and_joins_with_spaces() {
        let input = "first line\n\n   \nsecond line\n\t\nthird line";
        let chunks = chunk_text(input).unwrap();
        assert_eq!(chunks, vec!["first line second line third line"]);
    }

    #[test]
    fn chunk_text_empty_input_returns_empty_vec() {
        assert!(chunk_text("").unwrap().is_empty());
        assert!(chunk_text("   \n\t\n ").unwrap().is_empty());
    }

    #[test]
    fn chunk_text_keeps_oversized_line_as_its_own_chunk() {
        let prefix = build_line_with_tokens(100);
        let oversized = build_line_with_tokens(MAX_TOKENS_PER_CHUNK + 1);
        let suffix = build_line_with_tokens(100);
        let input = format!("{}\n{}\n{}", prefix, oversized, suffix);

        let chunks = chunk_text(&input).unwrap();

        assert_eq!(chunks, vec![prefix, oversized.clone(), suffix]);
        assert!(token_count(&oversized) > MAX_TOKENS_PER_CHUNK);
        assert!(token_count(&chunks[0]) <= MAX_TOKENS_PER_CHUNK);
        assert!(token_count(&chunks[2]) <= MAX_TOKENS_PER_CHUNK);
    }

    #[test]
    fn test_quote_ffmpeg_filename() {
        assert_eq!(quote_ffmpeg_filename("normal.mp3").unwrap(), "'normal.mp3'");
        assert_eq!(
            quote_ffmpeg_filename("file'with'quote.mp3").unwrap(),
            "'file\\'with\\'quote.mp3'"
        );
        assert_eq!(
            quote_ffmpeg_filename("file with spaces.mp3").unwrap(),
            "'file with spaces.mp3'"
        );
        assert_eq!(
            quote_ffmpeg_filename("file\\with\\backslash.mp3").unwrap(),
            "'file\\\\with\\\\backslash.mp3'"
        );
        assert!(quote_ffmpeg_filename("file\nwith\nnewline.mp3").is_err());
        assert!(quote_ffmpeg_filename("file\rwith\rreturn.mp3").is_err());
    }

    #[test]
    fn test_encoder_selection() {
        let test_cases = vec![
            ("mp3", "libmp3lame"),
            ("flac", "flac"),
            ("wav", "pcm_s16le"),
            ("pcm", "pcm_s16le"),
            ("opus", "libopus"),
            ("aac", "aac"),
            ("unknown", "libmp3lame"),
            ("mp3_44100_128", "libmp3lame"),
        ];

        for (format, expected_encoder) in test_cases {
            assert_eq!(encoder_for_format(format), expected_encoder);
        }
    }

    #[test]
    fn test_format_to_extension_and_output_ext() {
        assert_eq!(format_to_extension("mp3"), "mp3");
        assert_eq!(format_to_extension("mp3_44100_128"), "mp3");
        assert_eq!(format_to_extension("pcm_16000"), "pcm");
        assert_eq!(format_to_extension("ulaw_8000"), "wav");
        assert_eq!(format_to_extension("flac"), "flac");
        assert_eq!(format_to_extension("opus"), "opus");

        assert_eq!(output_extension_for_input("pcm"), "mp3");
        assert_eq!(output_extension_for_input("flac"), "flac");
    }

    #[test]
    fn test_preview_prefix_handles_multibyte_characters() {
        let text = "Lord Durham’s report – Québec et Montréal 😊";
        assert_eq!(preview_prefix(text, 10), "Lord Durha");
    }

    #[test]
    fn join_pcm_files_concatenates_bytes_and_remove_tmp_cleans_up() {
        let dir = unique_temp_dir("pcm");
        let ts = "20261227120000";
        let voice = "alloy";
        let c1 = dir.join(format!("tmp_{}_{}_chunk000001.pcm", ts, voice));
        let c2 = dir.join(format!("tmp_{}_{}_chunk000002.pcm", ts, voice));
        fs::write(&c1, b"ABCD").unwrap();
        fs::write(&c2, b"EFGH").unwrap();

        let joined = dir.join("ffmpeg_input.pcm");
        join_pcm_files(&[c1, c2], &joined).unwrap();
        assert_eq!(fs::read(&joined).unwrap(), b"ABCDEFGH");

        let removed = remove_tmp(&dir, "pcm", ts, voice).unwrap();
        assert_eq!(removed, 2);
        assert!(joined.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn combine_pcm_without_parameters_errors_and_preserves_chunks() {
        let dir = unique_temp_dir("pcm_missing_params");
        let ts = "20261227120000";
        let voice = "alloy";
        let chunk = dir.join(format!("tmp_{}_{}_chunk000001.pcm", ts, voice));
        fs::write(&chunk, b"RAW").unwrap();

        let err = combine_audio_files(&dir, "pcm", ts, voice, None).unwrap_err();
        assert_eq!(err.to_string(), PCM_PARAMETER_ERROR);
        assert!(chunk.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn combine_audio_files_errors_when_no_chunks_exist() {
        let dir = unique_temp_dir("empty");
        let err = combine_audio_files(&dir, "mp3", "20261227120000", "alloy", None).unwrap_err();
        assert!(err.to_string().contains("No temporary audio files found"));
        let _ = fs::remove_dir_all(&dir);
    }
}
