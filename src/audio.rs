use anyhow::{bail, Context, Result};
use ffmpeg_sidecar::command::FfmpegCommand;
use ffmpeg_sidecar::download::auto_download;
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use tiktoken_rs::cl100k_base;

pub const MAX_TOKENS_PER_CHUNK: usize = 500;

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

/// Combines all the generated temporary audio files into a single output file.
/// Raw headerless PCM chunks are concatenated directly; all container formats use ffmpeg.
pub fn combine_audio_files(
    output_dir: &Path,
    format: &str,
    timestamp: &str,
    voice_tag: &str,
) -> Result<PathBuf> {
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

    let output_file_path = output_dir.join(format!("output.{}", format));

    if format == "pcm" {
        let out_file = File::create(&output_file_path)
            .with_context(|| format!("Failed to create {}", output_file_path.display()))?;
        let mut writer = BufWriter::new(out_file);
        for input_file in &input_files {
            let in_file = File::open(input_file)
                .with_context(|| format!("Failed to open chunk {}", input_file.display()))?;
            let mut reader = BufReader::new(in_file);
            io::copy(&mut reader, &mut writer)
                .with_context(|| format!("Failed to concatenate {}", input_file.display()))?;
        }
        writer.flush().context("Failed to flush output PCM file")?;
        println!("Raw PCM concatenation successful.");
        return Ok(output_file_path);
    }

    let list_file_path = output_dir.join("ffmpeg_list.txt");
    {
        let mut list_file = File::create(&list_file_path)?;
        for input_file in &input_files {
            let filename = input_file
                .file_name()
                .and_then(|name| name.to_str())
                .context("Failed to get filename")?;
            writeln!(list_file, "file {}", quote_ffmpeg_filename(filename)?)?;
        }
    }

    let encoder = encoder_for_format(format);

    println!("Checking for internal ffmpeg...");
    if let Err(e) = auto_download() {
        eprintln!(
            "Warning: Failed to ensure internal ffmpeg is available: {}",
            e
        );
        eprintln!("It will fallback to attempting to use a system-installed ffmpeg.");
    }

    let ffmpeg_args = vec![
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        list_file_path
            .to_str()
            .context("Invalid UTF-8 in list file path")?,
        "-c:a",
        encoder,
        "-y",
        output_file_path
            .to_str()
            .context("Invalid UTF-8 in output file path")?,
    ];

    println!("Running internal ffmpeg command...");
    let mut ffmpeg_command = FfmpegCommand::new();
    ffmpeg_command.args(&ffmpeg_args);

    let ffmpeg_output = ffmpeg_command
        .as_inner_mut()
        .output()
        .context("Failed to execute ffmpeg command. Is ffmpeg available?")?;

    let _ = fs::remove_file(&list_file_path);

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
    fn test_format_to_extension() {
        assert_eq!(format_to_extension("mp3"), "mp3");
        assert_eq!(format_to_extension("mp3_44100_128"), "mp3");
        assert_eq!(format_to_extension("pcm_16000"), "pcm");
        assert_eq!(format_to_extension("ulaw_8000"), "wav");
        assert_eq!(format_to_extension("flac"), "flac");
        assert_eq!(format_to_extension("opus"), "opus");
    }

    #[test]
    fn test_preview_prefix_handles_multibyte_characters() {
        let text = "Lord Durham’s report – Québec et Montréal 😊";
        assert_eq!(preview_prefix(text, 10), "Lord Durha");
    }

    #[test]
    fn combine_pcm_concatenates_raw_bytes_and_remove_tmp_cleans_up() {
        let dir = unique_temp_dir("pcm");
        let ts = "20261227120000";
        let voice = "alloy";
        fs::write(
            dir.join(format!("tmp_{}_{}_chunk000001.pcm", ts, voice)),
            b"ABCD",
        )
        .unwrap();
        fs::write(
            dir.join(format!("tmp_{}_{}_chunk000002.pcm", ts, voice)),
            b"EFGH",
        )
        .unwrap();

        let out_path = combine_audio_files(&dir, "pcm", ts, voice).unwrap();
        assert_eq!(out_path, dir.join("output.pcm"));
        assert_eq!(fs::read(&out_path).unwrap(), b"ABCDEFGH");

        let removed = remove_tmp(&dir, "pcm", ts, voice).unwrap();
        assert_eq!(removed, 2);
        assert!(out_path.exists());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn combine_audio_files_errors_when_no_chunks_exist() {
        let dir = unique_temp_dir("empty");
        let err = combine_audio_files(&dir, "mp3", "20261227120000", "alloy").unwrap_err();
        assert!(err.to_string().contains("No temporary audio files found"));
        let _ = fs::remove_dir_all(&dir);
    }
}
