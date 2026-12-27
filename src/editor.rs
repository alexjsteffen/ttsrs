use anyhow::{Context, Result};
use crossterm::{
    event::{self, DisableMouseCapture, EnableMouseCapture, Event, KeyCode, KeyEventKind},
    execute,
    terminal::{disable_raw_mode, enable_raw_mode, EnterAlternateScreen, LeaveAlternateScreen},
};
use edtui::{EditorEventHandler, EditorMode, EditorState, EditorTheme, EditorView, Lines};
use ratatui::{
    backend::CrosstermBackend,
    layout::{Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    widgets::{Block, Borders, Clear, Paragraph, Widget, Wrap},
    Frame, Terminal,
};
use std::fs::File;
use std::io::{self, Write};
use std::path::PathBuf;

/// Editor application state.
pub struct EditorApp {
    pub editor_state: EditorState,
    pub event_handler: EditorEventHandler,
    pub should_quit: bool,
    pub should_save: bool,
    pub show_help_modal: bool,
}

impl EditorApp {
    pub fn new(show_help: bool) -> Self {
        Self {
            editor_state: EditorState::new(Lines::from("")),
            event_handler: EditorEventHandler::default(),
            should_quit: false,
            should_save: false,
            show_help_modal: show_help,
        }
    }
}

/// Result of the editor session.
pub enum EditorResult {
    /// User saved the file with this content.
    Saved(String),
    /// User cancelled without saving.
    Cancelled,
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

/// Normalizes a user-entered filename for saving editor content as a `.txt` file.
/// Returns `None` if blank, and appends `.txt` only when not already present (case-insensitive).
pub fn normalize_txt_filename(input: &str) -> Option<String> {
    let trimmed = input.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.to_ascii_lowercase().ends_with(".txt") {
        Some(trimmed.to_string())
    } else {
        Some(format!("{}.txt", trimmed))
    }
}

/// Run the text editor and return the result.
/// `show_help_modal` indicates whether to show the help modal at startup.
pub fn run_editor(show_help_modal: bool) -> Result<EditorResult> {
    let _guard = TerminalGuard;
    let mut terminal = TerminalGuard::enter()?;

    let mut app = EditorApp::new(show_help_modal);
    run_editor_app(&mut terminal, &mut app)?;

    if app.should_save {
        let content = app.editor_state.lines.to_string();
        Ok(EditorResult::Saved(content))
    } else {
        Ok(EditorResult::Cancelled)
    }
}

fn run_editor_app<B: ratatui::backend::Backend>(
    terminal: &mut Terminal<B>,
    app: &mut EditorApp,
) -> Result<()>
where
    B::Error: Send + Sync + 'static,
{
    loop {
        terminal.draw(|f| editor_ui(f, app))?;

        if let Event::Key(key) = event::read()? {
            if key.kind != KeyEventKind::Press {
                continue;
            }

            // If showing help modal, dismiss it with any key
            if app.show_help_modal {
                app.show_help_modal = false;
                continue;
            }

            match key.code {
                KeyCode::Esc => {
                    if app.editor_state.mode == EditorMode::Normal {
                        app.should_quit = true;
                        app.should_save = false;
                        return Ok(());
                    } else {
                        app.event_handler.on_key_event(key, &mut app.editor_state);
                    }
                }
                KeyCode::F(2) => {
                    app.should_quit = true;
                    app.should_save = true;
                    return Ok(());
                }
                _ => {
                    app.event_handler.on_key_event(key, &mut app.editor_state);
                }
            }
        }
    }
}

fn editor_ui(f: &mut Frame, app: &mut EditorApp) {
    let chunks = Layout::default()
        .direction(Direction::Vertical)
        .margin(1)
        .constraints([
            Constraint::Length(3), // Title
            Constraint::Min(10),   // Editor
            Constraint::Length(3), // Help bar
        ])
        .split(f.area());

    let title = Paragraph::new("Text Editor - Create your text file")
        .style(
            Style::default()
                .fg(Color::Cyan)
                .add_modifier(Modifier::BOLD),
        )
        .block(Block::default().borders(Borders::ALL));
    f.render_widget(title, chunks[0]);

    let editor_theme = EditorTheme::default()
        .block(Block::default().borders(Borders::ALL).title("Editor"))
        .base(Style::default().bg(Color::Black).fg(Color::White))
        .cursor_style(Style::default().bg(Color::White).fg(Color::Black))
        .selection_style(Style::default().bg(Color::Yellow).fg(Color::Black));

    EditorView::new(&mut app.editor_state)
        .theme(editor_theme)
        .wrap(true)
        .render(chunks[1], f.buffer_mut());

    let mode_name = app.editor_state.mode.name();
    let help_text = format!(
        "Mode: {} | Vim keybindings: i=insert, Esc=normal | F2=Save and Exit | Esc (in normal mode)=Cancel",
        mode_name
    );
    let help = Paragraph::new(help_text)
        .style(Style::default().fg(Color::Gray))
        .block(Block::default().borders(Borders::ALL).title("Help"));
    f.render_widget(help, chunks[2]);

    if app.show_help_modal {
        render_help_modal(f);
    }
}

fn render_help_modal(f: &mut Frame) {
    let area = f.area();

    let popup_width = 60.min(area.width.saturating_sub(4));
    let popup_height = 16.min(area.height.saturating_sub(4));
    let popup_x = (area.width.saturating_sub(popup_width)) / 2;
    let popup_y = (area.height.saturating_sub(popup_height)) / 2;

    let popup_area = Rect::new(popup_x, popup_y, popup_width, popup_height);

    f.render_widget(Clear, popup_area);

    let help_text = r#"Welcome to the Text Editor!

This is a Vim-inspired text editor.

BASIC USAGE:
• Press 'i' to enter Insert mode (type text)
• Press 'Esc' to return to Normal mode
• Navigate with h/j/k/l or arrow keys
• Press 'w' to move forward by word
• Press 'b' to move backward by word

SAVING:
• Press F2 to save and exit
• Press Esc (in Normal mode) to cancel

Press any key to continue..."#;

    let modal = Paragraph::new(help_text)
        .style(Style::default().fg(Color::White).bg(Color::DarkGray))
        .block(
            Block::default()
                .borders(Borders::ALL)
                .border_style(Style::default().fg(Color::Cyan))
                .title("Editor Instructions")
                .title_style(
                    Style::default()
                        .fg(Color::Yellow)
                        .add_modifier(Modifier::BOLD),
                ),
        )
        .wrap(Wrap { trim: false });

    f.render_widget(modal, popup_area);
}

/// Prompts the user for a filename and saves editor content (terminal is already restored by `run_editor`).
pub fn save_file_with_prompt(content: &str) -> Result<Option<PathBuf>> {
    println!("\n📝 Save your text file");
    println!("Enter filename (.txt is added automatically if omitted), or press Enter to cancel:");
    print!("> ");
    io::stdout().flush()?;

    let mut filename = String::new();
    io::stdin().read_line(&mut filename)?;

    let Some(filename_with_ext) = normalize_txt_filename(&filename) else {
        println!("Save cancelled.");
        return Ok(None);
    };

    let path = PathBuf::from(&filename_with_ext);
    let mut file = File::create(&path)
        .with_context(|| format!("Failed to create file: {}", filename_with_ext))?;
    file.write_all(content.as_bytes())
        .with_context(|| format!("Failed to write to file: {}", filename_with_ext))?;

    println!("✅ File saved as: {}", filename_with_ext);

    Ok(Some(path))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_editor_app_new() {
        let app = EditorApp::new(true);
        assert!(app.show_help_modal);
        assert!(!app.should_quit);
        assert!(!app.should_save);
    }

    #[test]
    fn test_editor_app_new_without_help() {
        let app = EditorApp::new(false);
        assert!(!app.show_help_modal);
    }

    #[test]
    fn test_normalize_txt_filename() {
        assert_eq!(
            normalize_txt_filename("notes"),
            Some("notes.txt".to_string())
        );
        assert_eq!(
            normalize_txt_filename("notes.txt"),
            Some("notes.txt".to_string())
        );
        assert_eq!(
            normalize_txt_filename("  Story.TXT  "),
            Some("Story.TXT".to_string())
        );
        assert_eq!(normalize_txt_filename("   "), None);
        assert_eq!(normalize_txt_filename(""), None);
    }
}
