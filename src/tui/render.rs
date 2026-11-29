use ratatui::{
    Frame,
    layout::Rect,
    style::{Color, Modifier, Style},
    text::{Line, Span},
    widgets::{Block, Borders, Clear, Paragraph},
};
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use super::state::InputLine;
use super::types::{ChatItem, ConfigRow};

pub(crate) const THEME_COLORS: &[&str] = &[
    "white", "gray", "blue", "cyan", "magenta", "green", "yellow", "red", "pink",
];

pub(crate) fn theme_color(name: &str) -> Color {
    match name {
        "white" => Color::White,
        "gray" => Color::DarkGray,
        "blue" => Color::Blue,
        "cyan" => Color::Cyan,
        "magenta" => Color::LightMagenta,
        "green" => Color::Green,
        "yellow" => Color::Yellow,
        "red" => Color::Red,
        "pink" => Color::LightRed,
        _ => Color::White,
    }
}

fn centered_popup(area: Rect, w: u16, h: u16) -> Rect {
    let x = area.x + (area.width.saturating_sub(w)) / 2;
    let y = area.y + (area.height.saturating_sub(h)) / 2;
    Rect::new(x, y, w, h)
}

fn highlight_row(label: &str, inner_w: usize) -> Line<'static> {
    let truncated: String = label.chars().take(inner_w).collect();
    let padding = " ".repeat(inner_w.saturating_sub(truncated.chars().count()));
    Line::styled(
        format!("{truncated}{padding}"),
        Style::default()
            .fg(Color::Black)
            .bg(Color::White)
            .add_modifier(Modifier::BOLD),
    )
}

pub(crate) fn build_lines(items: &[ChatItem], width: u16, theme: Color) -> Vec<Line<'static>> {
    let inner_w = width.saturating_sub(2) as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();

    for (idx, item) in items.iter().enumerate() {
        match item {
            ChatItem::UserMessage(text) => {
                lines.extend(user_bubble(text, width, theme));
            }
            ChatItem::AssistantMessage(text) => {
                for wl in word_wrap(text, inner_w) {
                    if wl.chars().count() <= inner_w {
                        lines.push(Line::from(Span::styled(
                            format!("  {wl}"),
                            Style::default().fg(Color::White),
                        )));
                    } else {
                        let chars: Vec<char> = wl.chars().collect();
                        for chunk in chars.chunks(inner_w.max(1)) {
                            let s: String = chunk.iter().collect();
                            lines.push(Line::from(Span::styled(
                                format!("  {s}"),
                                Style::default().fg(Color::White),
                            )));
                        }
                    }
                }
                lines.push(Line::default());
            }
            ChatItem::Thinking(text) => {
                // Show thinking as a dimmed, indented block prefixed with a marker.
                let prefix_len = 4; // "  ≫ " length
                let wrap_w = inner_w.saturating_sub(prefix_len);
                for (i, wl) in word_wrap(text, wrap_w).iter().enumerate() {
                    let prefix = if i == 0 { "  ≫ " } else { "     " };
                    lines.push(Line::from(vec![
                        Span::styled(prefix.to_string(), Style::default().fg(Color::DarkGray)),
                        Span::styled(wl.clone(), Style::default().fg(Color::DarkGray)),
                    ]));
                }
                lines.push(Line::default());
            }
            ChatItem::ToolCall { name, args } => {
                let used = 4 + name.chars().count();
                let preview_w = inner_w.saturating_sub(used + 1);
                let preview: String = args.chars().take(preview_w).collect();
                let preview = if args.chars().count() > preview_w {
                    format!("{preview}…")
                } else {
                    preview
                };
                let call_color = match items.get(idx + 1) {
                    Some(ChatItem::ToolResult {
                        is_error: false, ..
                    }) => Color::Green,
                    Some(ChatItem::ToolResult { is_error: true, .. }) => Color::Red,
                    _ => theme,
                };
                lines.push(Line::from(vec![
                    Span::raw("  "),
                    Span::styled("⚙ ", Style::default().fg(call_color)),
                    Span::styled(
                        name.clone(),
                        Style::default().fg(call_color).add_modifier(Modifier::BOLD),
                    ),
                    Span::raw(" "),
                    Span::styled(preview, Style::default().fg(Color::DarkGray)),
                ]));
            }
            ChatItem::ToolResult { result, .. } => {
                let flat: String = result
                    .chars()
                    .take(200)
                    .map(|c| if c == '\n' { ' ' } else { c })
                    .collect();
                lines.push(Line::from(vec![
                    Span::raw("    "),
                    Span::styled("→ ", Style::default().fg(Color::DarkGray)),
                    Span::styled(
                        flat.trim().to_string(),
                        Style::default().fg(Color::DarkGray),
                    ),
                ]));
            }
            ChatItem::SystemInfo(text) => {
                for line in text.lines() {
                    lines.push(Line::from(Span::styled(
                        format!("  {line}"),
                        Style::default().fg(theme),
                    )));
                }
                lines.push(Line::default());
            }
            ChatItem::Err(text) => {
                lines.push(Line::from(Span::styled(
                    format!("  error: {text}"),
                    Style::default().fg(Color::Red),
                )));
                lines.push(Line::default());
            }
        }
    }

    lines
}

// Right-aligned chat bubble for user messages.
//
//                             ╭──────────────────╮
//                             │ list files in    │
//                             │ src/             │
//                             ╰──────────────────╯
fn user_bubble(text: &str, width: u16, theme: Color) -> Vec<Line<'static>> {
    let content_max = 50usize.min(width.saturating_sub(8) as usize).max(1);

    let wrapped = {
        let mut out = Vec::new();
        for line in word_wrap(text, content_max) {
            if line.chars().count() <= content_max {
                out.push(line);
            } else {
                let chars: Vec<char> = line.chars().collect();
                for chunk in chars.chunks(content_max) {
                    out.push(chunk.iter().collect());
                }
            }
        }
        out
    };
    let content_w = wrapped
        .iter()
        .map(|l| l.chars().count())
        .max()
        .unwrap_or(0)
        .max(1);

    let border = Style::default().fg(theme);
    let text_style = Style::default().fg(theme);
    let mut out: Vec<Line<'static>> = Vec::new();

    out.push(Line::from(vec![
        Span::raw("  "),
        Span::styled(format!("╭{}╮", "─".repeat(content_w + 2)), border),
    ]));

    for content_line in &wrapped {
        let gap = " ".repeat(content_w - content_line.chars().count());
        out.push(Line::from(vec![
            Span::raw("  "),
            Span::styled("│ ".to_string(), border),
            Span::styled(content_line.clone(), text_style),
            Span::styled(gap, text_style),
            Span::styled(" │".to_string(), border),
        ]));
    }

    out.push(Line::from(vec![
        Span::raw("  "),
        Span::styled(format!("╰{}╯", "─".repeat(content_w + 2)), border),
    ]));

    out.push(Line::default());
    out
}

/// The commands listed on the welcome screen: every command `:help` lists.
pub(crate) const WELCOME_COMMANDS: &[(&str, &str)] = &[
    (":help", "show all commands"),
    (":new", "start a new session"),
    (":sessions", "browse and restore saved sessions"),
    (":config", "current config"),
    (":models", "list available models"),
    (":models <name>", "switch model mid-session"),
    (":mode", "current mode"),
    (":mode <name>", "switch mode (execute, plan)"),
    (":effort", "current effort level"),
    (":effort <level>", "set effort (default, low, medium, high)"),
    (":skills", "available skills (● pinned)"),
    (":skill add <name>", "pin a skill to this session"),
    (":skill rm <name>", "unpin a skill"),
    (":mcp", "MCP servers"),
    (":theme", "change accent color"),
    (":theme <name>", "apply color directly"),
    (":q / :quit", "exit"),
];

pub(crate) fn render_welcome(
    f: &mut Frame,
    area: Rect,
    model: &str,
    provider: &str,
    skills: &[String],
    theme: Color,
) {
    const VERSION: &str = env!("CARGO_PKG_VERSION");

    let subtitle = if skills.is_empty() {
        format!("{model}  ·  {provider}")
    } else {
        format!("{model}  ·  {provider}  ·  skills: {}", skills.join(", "))
    };
    let hint = "type a message to start";

    // title + blank + subtitle + blank*2 + hint + blank + commands
    let content_h = 1 + 1 + 1 + 2 + 1 + 1 + WELCOME_COMMANDS.len();
    let top_pad = (area.height as usize).saturating_sub(content_h) / 2;
    let w = area.width as usize;

    let center = |text_w: usize| " ".repeat(w.saturating_sub(text_w) / 2);

    let title = format!("openheim  v{VERSION}");
    let title_pad = center(title.chars().count());
    let mut lines: Vec<Line<'static>> = (0..top_pad).map(|_| Line::default()).collect();
    lines.push(Line::from(vec![
        Span::raw(title_pad),
        Span::styled(
            "openheim".to_string(),
            Style::default()
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        ),
        Span::styled(format!("  v{VERSION}"), Style::default().fg(theme)),
    ]));

    lines.push(Line::default());

    let sub_pad = center(subtitle.chars().count());
    lines.push(Line::styled(
        format!("{sub_pad}{subtitle}"),
        Style::default().fg(theme),
    ));

    lines.push(Line::default());
    lines.push(Line::default());

    let hint_pad = center(hint.chars().count());
    lines.push(Line::styled(
        format!("{hint_pad}{hint}"),
        Style::default().fg(theme),
    ));

    lines.push(Line::default());

    let cmd_key_w = WELCOME_COMMANDS
        .iter()
        .map(|(k, _)| k.chars().count())
        .max()
        .unwrap_or(0);
    let cmd_desc_w = WELCOME_COMMANDS
        .iter()
        .map(|(_, d)| d.chars().count())
        .max()
        .unwrap_or(0);
    let cmd_block_w = cmd_key_w + 6 + cmd_desc_w;
    let cmd_pad = center(cmd_block_w);

    for &(key, desc) in WELCOME_COMMANDS {
        let gap = " ".repeat(cmd_key_w - key.chars().count() + 6);
        lines.push(Line::from(vec![
            Span::raw(cmd_pad.clone()),
            Span::styled(key.to_string(), Style::default().fg(Color::White)),
            Span::raw(gap),
            Span::styled(desc.to_string(), Style::default().fg(theme)),
        ]));
    }

    f.render_widget(Paragraph::new(lines), area);
}

/// The two labels on the input bar's top border: the activity spinner on the
/// left (absent when idle) and the provider/model/context summary on the right.
pub(crate) struct FooterLabels {
    pub(crate) left: Option<String>,
    pub(crate) right: String,
}

/// Draws the input bar; `show_cursor` is false while a popup or permission
/// prompt has focus.
pub(crate) fn render_input_bar(
    f: &mut Frame,
    area: Rect,
    input: &InputLine,
    labels: &FooterLabels,
    show_cursor: bool,
    theme: Color,
) {
    let dim = Style::default().fg(theme);
    let mut block = Block::default().borders(Borders::TOP).border_style(dim);

    if let Some(left) = &labels.left {
        block =
            block.title_top(Line::from(Span::styled(format!("─── {left} "), dim)).left_aligned());
    }
    block = block
        .title_top(Line::from(Span::styled(format!(" {} ───", labels.right), dim)).right_aligned());
    let (input, cursor) = (input.text(), input.cursor());

    let inner = block.inner(area);
    f.render_widget(block, area);

    let prompt_prefix = "  › ";
    // A line wider than the box scrolls, like a line editor, so the cursor
    // stays visible.
    let visible_width = inner.width.saturating_sub(prompt_prefix.width() as u16) as usize;
    let (visible, cursor_col_offset) = scroll_input_line(input, cursor, visible_width);

    f.render_widget(
        Paragraph::new(format!("{prompt_prefix}{visible}"))
            .style(Style::default().fg(Color::White)),
        inner,
    );

    if show_cursor {
        let cursor_col = inner.x
            + prompt_prefix.width() as u16
            + cursor_col_offset.min(u16::MAX as usize) as u16;
        f.set_cursor_position((
            cursor_col.min(inner.x + inner.width.saturating_sub(1)),
            inner.y,
        ));
    }
}

/// How a grapheme of the input shows in the one-line input bar: a newline
/// (from a paste) as `↵`, a tab as a space.
fn input_display(grapheme: &str) -> &str {
    match grapheme {
        "\n" => "↵",
        "\t" => " ",
        other => other,
    }
}

/// The slice of `input` that fits in `visible_width` terminal cells with the
/// cursor (a byte offset into `input`) visible, plus the cursor's column in
/// it, as displayed by [`input_display`]. Measured in grapheme clusters and
/// cell widths, so combining marks aren't split and wide characters (CJK,
/// emoji) take two columns.
///
/// Only the graphemes around the cursor are visited, so a long pasted
/// prompt costs no more to draw than a short one.
fn scroll_input_line(input: &str, cursor: usize, visible_width: usize) -> (String, usize) {
    // Walk backwards from the cursor (always on a grapheme boundary),
    // accumulating cell width, to find the earliest cluster that still fits
    // in `visible_width - 1` cells (the last column is reserved for the
    // cursor itself) — this both scrolls the line and gives the cursor's
    // column within the scrolled slice.
    let budget = visible_width.saturating_sub(1);
    let mut start = cursor;
    let mut cursor_col = 0usize;
    for (byte_idx, g) in input[..cursor].grapheme_indices(true).rev() {
        let w = input_display(g).width();
        if cursor_col + w > budget {
            break;
        }
        cursor_col += w;
        start = byte_idx;
    }

    let mut visible = String::new();
    let mut used = 0usize;
    for g in input[start..].graphemes(true).map(input_display) {
        let w = g.width();
        if used + w > visible_width.max(1) {
            break;
        }
        visible.push_str(g);
        used += w;
    }

    (visible, cursor_col)
}

pub(crate) fn render_model_picker(
    f: &mut Frame,
    area: Rect,
    items: &[(String, String)],
    selected: usize,
    theme: Color,
) {
    let max_label = items
        .iter()
        .map(|(p, m)| p.chars().count() + 2 + m.chars().count())
        .max()
        .unwrap_or(20);

    let popup_w = ((max_label + 6) as u16)
        .max(32)
        .min(area.width.saturating_sub(4));
    let popup_h = ((items.len() + 2) as u16)
        .max(5)
        .min(area.height.saturating_sub(4));
    let popup_rect = centered_popup(area, popup_w, popup_h);

    f.render_widget(Clear, popup_rect);

    let dim = Style::default().fg(theme);
    let block = Block::default()
        .title(
            Line::from(Span::styled(
                " models ",
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ))
            .centered(),
        )
        .title_bottom(Line::from(Span::styled(" ↑/↓  enter  esc ", dim)).centered())
        .borders(Borders::ALL)
        .border_style(dim);

    let inner = block.inner(popup_rect);
    f.render_widget(block, popup_rect);

    let visible_h = inner.height as usize;
    if visible_h == 0 {
        return;
    }
    let start = selected.saturating_sub(visible_h.saturating_sub(1));
    let end = (start + visible_h).min(items.len());
    let start = start.min(end);
    let inner_w = inner.width as usize;

    let lines: Vec<Line<'static>> = items[start..end]
        .iter()
        .enumerate()
        .map(|(i, (provider, model))| {
            let idx = start + i;
            if idx == selected {
                highlight_row(&format!("  {provider}  {model}"), inner_w)
            } else {
                Line::from(vec![
                    Span::raw("  "),
                    Span::styled(provider.clone(), Style::default().fg(theme)),
                    Span::raw("  "),
                    Span::styled(model.clone(), Style::default().fg(Color::White)),
                ])
            }
        })
        .collect();

    f.render_widget(Paragraph::new(lines), inner);
}

pub(crate) fn render_session_picker(
    f: &mut Frame,
    area: Rect,
    items: &[crate::memory::ConversationMeta],
    selected: usize,
    theme: Color,
) {
    if items.is_empty() {
        return;
    }

    let max_title = items
        .iter()
        .map(|m| m.title.as_deref().unwrap_or("(untitled)").chars().count())
        .max()
        .unwrap_or(10);

    let max_meta = items
        .iter()
        .map(|m| {
            let date = m.updated_at.format("%Y-%m-%d %H:%M").to_string();
            let model = m.model.as_deref().unwrap_or("?");
            date.len() + 5 + model.len()
        })
        .max()
        .unwrap_or(20);

    let content_w = max_title + 4 + max_meta;
    let popup_w = ((content_w + 6) as u16)
        .max(40)
        .min(area.width.saturating_sub(4));
    let popup_h = ((items.len() + 2) as u16)
        .max(5)
        .min(area.height.saturating_sub(4));
    let popup_rect = centered_popup(area, popup_w, popup_h);

    f.render_widget(Clear, popup_rect);

    let dim = Style::default().fg(theme);
    let block = Block::default()
        .title(
            Line::from(Span::styled(
                " sessions ",
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ))
            .centered(),
        )
        .title_bottom(Line::from(Span::styled(" ↑/↓  enter  esc ", dim)).centered())
        .borders(Borders::ALL)
        .border_style(dim);

    let inner = block.inner(popup_rect);
    f.render_widget(block, popup_rect);

    let visible_h = inner.height as usize;
    if visible_h == 0 {
        return;
    }

    let start = selected.saturating_sub(visible_h.saturating_sub(1));
    let end = (start + visible_h).min(items.len());
    let start = start.min(end);
    let inner_w = inner.width as usize;

    let lines: Vec<Line<'static>> = items[start..end]
        .iter()
        .enumerate()
        .map(|(i, meta)| {
            let idx = start + i;
            let title = meta.title.as_deref().unwrap_or("(untitled)").to_string();
            let date = meta.updated_at.format("%Y-%m-%d %H:%M").to_string();
            let model = meta.model.as_deref().unwrap_or("?").to_string();
            let meta_str = format!("{date}  ·  {model}");

            if idx == selected {
                highlight_row(&format!("  {title}  {meta_str}"), inner_w)
            } else {
                let gap = " ".repeat(max_title.saturating_sub(title.chars().count()) + 4);
                Line::from(vec![
                    Span::raw("  "),
                    Span::styled(title, Style::default().fg(Color::White)),
                    Span::raw(gap),
                    Span::styled(meta_str, Style::default().fg(theme)),
                ])
            }
        })
        .collect();

    f.render_widget(Paragraph::new(lines), inner);
}

pub(crate) fn render_config_viewer(
    f: &mut Frame,
    area: Rect,
    rows: &[ConfigRow],
    scroll: usize,
    theme: Color,
) {
    const STYLE: RowsPopupStyle = RowsPopupStyle {
        title: " config ",
        min_width: 36,
        entry_prefix: "  ",
    };
    render_rows_popup(f, area, rows, scroll, &STYLE, theme);
}

pub(crate) fn render_mcp_viewer(
    f: &mut Frame,
    area: Rect,
    rows: &[ConfigRow],
    scroll: usize,
    theme: Color,
) {
    const STYLE: RowsPopupStyle = RowsPopupStyle {
        title: " mcp servers ",
        min_width: 40,
        entry_prefix: "    ",
    };
    render_rows_popup(f, area, rows, scroll, &STYLE, theme);
}

/// What differs between the popups `render_rows_popup` draws.
struct RowsPopupStyle {
    title: &'static str,
    min_width: u16,
    /// Indent before each `ConfigRow::Entry` key.
    entry_prefix: &'static str,
}

fn render_rows_popup(
    f: &mut Frame,
    area: Rect,
    rows: &[ConfigRow],
    scroll: usize,
    style: &RowsPopupStyle,
    theme: Color,
) {
    let RowsPopupStyle {
        title,
        min_width: min_popup_w,
        entry_prefix,
    } = *style;
    let (entry_key_w, entry_val_w, item_w, header_w) =
        rows.iter()
            .fold((0, 0, 0, 0), |(ek, ev, iw, hw), row| match row {
                ConfigRow::Entry { key, val } => (
                    ek.max(key.chars().count()),
                    ev.max(val.chars().count()),
                    iw,
                    hw,
                ),
                ConfigRow::Item(s) => (ek, ev, iw.max(s.chars().count() + 4), hw),
                ConfigRow::Header(h) => (ek, ev, iw, hw.max(h.chars().count() + 2)),
                ConfigRow::Blank => (ek, ev, iw, hw),
            });

    let content_w = (entry_key_w + 4 + entry_val_w).max(item_w).max(header_w);
    let popup_w = ((content_w + 6) as u16)
        .max(min_popup_w)
        .min(area.width.saturating_sub(4));
    let popup_h = ((rows.len() + 2) as u16)
        .max(6)
        .min(area.height.saturating_sub(4));
    let popup_rect = centered_popup(area, popup_w, popup_h);

    f.render_widget(Clear, popup_rect);

    let dim = Style::default().fg(theme);
    let block = Block::default()
        .title(
            Line::from(Span::styled(
                title,
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ))
            .centered(),
        )
        .title_bottom(Line::from(Span::styled(" ↑/↓  esc ", dim)).centered())
        .borders(Borders::ALL)
        .border_style(dim);

    let inner = block.inner(popup_rect);
    f.render_widget(block, popup_rect);

    let visible_h = inner.height as usize;
    if visible_h == 0 {
        return;
    }
    let scroll = scroll.min(rows.len().saturating_sub(visible_h));
    let end = (scroll + visible_h).min(rows.len());

    let lines: Vec<Line<'static>> = rows[scroll..end]
        .iter()
        .map(|row| match row {
            ConfigRow::Blank => Line::default(),
            ConfigRow::Header(h) => Line::from(Span::styled(
                format!("  {h}"),
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            )),
            ConfigRow::Entry { key, val } => {
                let gap = " ".repeat(entry_key_w.saturating_sub(key.chars().count()) + 2);
                Line::from(vec![
                    Span::raw(entry_prefix),
                    Span::styled(key.clone(), Style::default().fg(theme)),
                    Span::raw(gap),
                    Span::styled(val.clone(), Style::default().fg(Color::White)),
                ])
            }
            ConfigRow::Item(s) => Line::from(vec![
                Span::raw("    "),
                Span::styled(s.clone(), Style::default().fg(Color::White)),
            ]),
        })
        .collect();

    f.render_widget(Paragraph::new(lines), inner);
}

pub(crate) fn render_skills_viewer(
    f: &mut Frame,
    area: Rect,
    items: &[crate::SkillInfo],
    pinned: &[String],
    scroll: usize,
    theme: Color,
) {
    const HINT: &str = " ● pinned · :skill add|rm <name> · ↑/↓  esc ";
    let name_w = items.iter().map(|s| s.name.width()).max().unwrap_or(10);
    let desc_w = items
        .iter()
        .filter_map(|s| s.description.as_deref())
        .map(|d| d.width() + 2)
        .max()
        .unwrap_or(0);
    let content_w = name_w + desc_w + 4;
    let popup_w = ((content_w + 6).max(HINT.width() + 4) as u16).min(area.width.saturating_sub(4));
    let popup_h = ((items.len() + 4) as u16)
        .max(6)
        .min(area.height.saturating_sub(4));
    let popup_rect = centered_popup(area, popup_w, popup_h);

    f.render_widget(Clear, popup_rect);

    let dim = Style::default().fg(theme);
    let block = Block::default()
        .title(
            Line::from(Span::styled(
                " skills ",
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ))
            .centered(),
        )
        .title_bottom(Line::from(Span::styled(HINT, dim)).centered())
        .borders(Borders::ALL)
        .border_style(dim);

    let inner = block.inner(popup_rect);
    f.render_widget(block, popup_rect);

    let visible_h = inner.height as usize;
    if visible_h == 0 || items.is_empty() {
        return;
    }
    let scroll = scroll.min(items.len().saturating_sub(visible_h));
    let end = (scroll + visible_h).min(items.len());

    let desc_room = (inner.width as usize).saturating_sub(name_w + 6);
    let lines: Vec<Line<'static>> = items[scroll..end]
        .iter()
        .map(|skill| {
            let marker = if pinned.contains(&skill.name) {
                Span::styled("● ", Style::default().fg(theme))
            } else {
                Span::raw("  ")
            };
            let mut spans = vec![
                marker,
                Span::styled(skill.name.clone(), Style::default().fg(Color::White)),
            ];
            if let Some(desc) = &skill.description
                && desc_room > 0
            {
                let pad = name_w - skill.name.width() + 2;
                spans.push(Span::raw(" ".repeat(pad)));
                spans.push(Span::styled(head_within(desc, desc_room), dim));
            }
            Line::from(spans)
        })
        .collect();

    f.render_widget(Paragraph::new(lines), inner);
}

pub(crate) fn render_theme_picker(
    f: &mut Frame,
    area: Rect,
    selected: usize,
    current_name: &str,
    theme: Color,
) {
    let max_w = THEME_COLORS.iter().map(|n| n.len()).max().unwrap_or(10);
    let popup_w = ((max_w + 8) as u16)
        .max(24)
        .min(area.width.saturating_sub(4));
    let popup_h = (THEME_COLORS.len() as u16 + 2)
        .max(5)
        .min(area.height.saturating_sub(4));
    let popup_rect = centered_popup(area, popup_w, popup_h);

    f.render_widget(Clear, popup_rect);

    let dim = Style::default().fg(theme);
    let block = Block::default()
        .title(
            Line::from(Span::styled(
                " theme ",
                Style::default()
                    .fg(Color::White)
                    .add_modifier(Modifier::BOLD),
            ))
            .centered(),
        )
        .title_bottom(Line::from(Span::styled(" ↑/↓  enter  esc ", dim)).centered())
        .borders(Borders::ALL)
        .border_style(dim);

    let inner = block.inner(popup_rect);
    f.render_widget(block, popup_rect);

    if inner.height == 0 {
        return;
    }

    let lines: Vec<Line<'static>> = THEME_COLORS
        .iter()
        .enumerate()
        .map(|(i, &name)| {
            let color = theme_color(name);
            let is_selected = i == selected;
            let is_current = name == current_name;
            let marker = if is_current { "·" } else { " " };
            if is_selected {
                Line::from(vec![
                    Span::styled("> ", Style::default().fg(Color::White)),
                    Span::styled(
                        format!("{name} {marker}"),
                        Style::default().fg(color).add_modifier(Modifier::BOLD),
                    ),
                ])
            } else {
                Line::from(vec![
                    Span::raw("  "),
                    Span::styled(format!("{name} {marker}"), Style::default().fg(color)),
                ])
            }
        })
        .collect();

    f.render_widget(Paragraph::new(lines), inner);
}

pub(crate) fn render_permission_prompt(
    f: &mut Frame,
    area: Rect,
    tool_name: &str,
    subagent: Option<&str>,
    arguments: &str,
    selected: usize,
    theme: Color,
) {
    use super::permission::PERMISSION_OPTIONS;

    const MAX_ARG_LINES: usize = 6;

    let popup_w = area.width.saturating_sub(8).clamp(40, 70);
    let inner_w = (popup_w.saturating_sub(2)) as usize;

    let mut arg_lines = word_wrap(arguments, inner_w.max(1));
    let truncated = arg_lines.len() > MAX_ARG_LINES;
    arg_lines.truncate(MAX_ARG_LINES);
    if truncated {
        arg_lines.push("…".to_string());
    }

    let body_h = 1 /* tool name */
        + subagent.is_some() as u16
        + 1 /* blank */
        + arg_lines.len() as u16
        + 1 /* blank */
        + PERMISSION_OPTIONS.len() as u16;
    let popup_h = (body_h + 2).min(area.height.saturating_sub(4));
    let popup_rect = centered_popup(area, popup_w, popup_h);

    f.render_widget(Clear, popup_rect);

    let warn = Style::default().fg(Color::Yellow);
    let block = Block::default()
        .title(
            Line::from(Span::styled(
                " permission requested ",
                warn.add_modifier(Modifier::BOLD),
            ))
            .centered(),
        )
        .title_bottom(Line::from(Span::styled(" y/a/n/r  ↑/↓ enter ", warn)).centered())
        .borders(Borders::ALL)
        .border_style(warn);

    let inner = block.inner(popup_rect);
    f.render_widget(block, popup_rect);
    if inner.height == 0 {
        return;
    }

    let mut lines: Vec<Line<'static>> = Vec::new();
    lines.push(Line::from(vec![
        Span::styled("tool  ", Style::default().fg(theme)),
        Span::styled(
            tool_name.to_string(),
            Style::default()
                .fg(Color::White)
                .add_modifier(Modifier::BOLD),
        ),
    ]));
    // A subagent's calls aren't in the transcript; say whose call this is.
    if let Some(subagent) = subagent {
        lines.push(Line::from(vec![
            Span::styled("from  ", Style::default().fg(theme)),
            Span::styled(
                format!("subagent '{subagent}'"),
                Style::default().fg(Color::White),
            ),
        ]));
    }
    lines.push(Line::raw(""));
    for arg_line in arg_lines {
        lines.push(Line::styled(arg_line, Style::default().fg(Color::DarkGray)));
    }
    lines.push(Line::raw(""));

    let inner_w = inner.width as usize;
    for (i, (label, _)) in PERMISSION_OPTIONS.iter().enumerate() {
        if i == selected {
            lines.push(highlight_row(&format!("  {label}"), inner_w));
        } else {
            lines.push(Line::styled(
                format!("  {label}"),
                Style::default().fg(Color::White),
            ));
        }
    }

    f.render_widget(Paragraph::new(lines), inner);
}

/// The question on screen: its text, its options (ticked boxes for a
/// multi-select question), and a free-text row last. Long text keeps the
/// end in view, where the user is typing.
pub(crate) fn render_question_prompt(
    f: &mut Frame,
    area: Rect,
    view: &super::question::QuestionView<'_>,
    theme: Color,
) {
    let question = view.question;
    let popup_w = area.width.saturating_sub(8).clamp(40, 76);
    let inner_w = popup_w.saturating_sub(2) as usize;

    let text_lines = word_wrap(&question.question, inner_w.max(1));
    let body_h = text_lines.len() as u16 + 1 /* blank */ + question.options.len() as u16 + 1;
    let popup_h = (body_h + 2).min(area.height.saturating_sub(4));
    let popup_rect = centered_popup(area, popup_w, popup_h);
    f.render_widget(Clear, popup_rect);

    let accent = Style::default().fg(theme);
    let title = if view.total > 1 {
        format!(" question {}/{} ", view.number, view.total)
    } else {
        " question ".to_string()
    };
    let hints = if question.multi_select {
        " ↑/↓ space: tick  type: own answer  enter  esc: dismiss "
    } else {
        " ↑/↓  type: own answer  enter  esc: dismiss "
    };
    let block = Block::default()
        .title(Line::from(Span::styled(title, accent.add_modifier(Modifier::BOLD))).centered())
        .title_bottom(Line::from(Span::styled(hints, accent)).centered())
        .borders(Borders::ALL)
        .border_style(accent);
    let inner = block.inner(popup_rect);
    f.render_widget(block, popup_rect);
    if inner.height == 0 {
        return;
    }

    let bold_white = Style::default()
        .fg(Color::White)
        .add_modifier(Modifier::BOLD);
    let text_lines_len = text_lines.len();
    let mut lines: Vec<Line<'static>> = text_lines
        .into_iter()
        .map(|line| Line::styled(line, bold_white))
        .collect();
    lines.push(Line::raw(""));

    let inner_w = inner.width as usize;
    for (i, option) in question.options.iter().enumerate() {
        let marker = match (question.multi_select, view.checked.get(i).copied()) {
            (true, Some(true)) => "[x]",
            (true, _) => "[ ]",
            (false, _) => " • ",
        };
        let label = format!(" {marker} {}", option.label);
        if i == view.cursor {
            let row = match &option.description {
                Some(description) => format!("{label} — {description}"),
                None => label,
            };
            lines.push(highlight_row(&row, inner_w));
        } else {
            let mut spans = vec![Span::styled(label, Style::default().fg(Color::White))];
            if let Some(description) = &option.description {
                spans.push(Span::styled(
                    format!(" — {description}"),
                    Style::default().fg(Color::DarkGray),
                ));
            }
            lines.push(Line::from(spans));
        }
    }

    let free_text_selected = view.cursor >= question.options.len();
    let prefix = if question.options.is_empty() {
        " answer: "
    } else {
        " other: "
    };
    let cursor = if free_text_selected { "▏" } else { "" };
    // Keep the end of a long answer in view.
    let room = inner_w.saturating_sub(prefix.width() + cursor.width());
    let typed = tail_within(view.text, room).to_string();
    if free_text_selected {
        lines.push(highlight_row(&format!("{prefix}{typed}{cursor}"), inner_w));
    } else {
        lines.push(Line::from(vec![
            Span::styled(prefix, Style::default().fg(Color::DarkGray)),
            Span::styled(typed, Style::default().fg(Color::White)),
        ]));
    }

    // When the popup is too short for every row, scroll just enough to keep
    // the selected row in view.
    let active_line = text_lines_len + 1 + view.cursor.min(question.options.len());
    let scroll = (active_line + 1).saturating_sub(inner.height as usize);
    let scroll = u16::try_from(scroll).unwrap_or(u16::MAX);
    f.render_widget(Paragraph::new(lines).scroll((scroll, 0)), inner);
}

/// `text` cut at a grapheme boundary to fit in `width` terminal cells, ending
/// in `…` when cut.
fn head_within(text: &str, width: usize) -> String {
    if text.width() <= width {
        return text.to_string();
    }
    let mut used = 0;
    let mut out = String::new();
    for grapheme in text.graphemes(true) {
        used += grapheme.width();
        if used + 1 > width {
            break;
        }
        out.push_str(grapheme);
    }
    if width > 0 {
        out.push('…');
    }
    out
}

/// The longest suffix of `text` that fits in `width` terminal cells, cut at
/// grapheme boundaries.
fn tail_within(text: &str, width: usize) -> &str {
    let mut used = 0;
    let mut start = text.len();
    for (index, grapheme) in text.grapheme_indices(true).rev() {
        used += grapheme.width();
        if used > width {
            break;
        }
        start = index;
    }
    &text[start..]
}

fn word_wrap(text: &str, width: usize) -> Vec<String> {
    if width == 0 {
        return text.lines().map(String::from).collect();
    }
    let mut out = Vec::new();
    for para in text.split('\n') {
        if para.trim().is_empty() {
            out.push(String::new());
            continue;
        }
        let mut current = String::new();
        let mut current_len = 0usize;
        for word in para.split_whitespace() {
            let wlen = word.chars().count();
            if current.is_empty() {
                current.push_str(word);
                current_len = wlen;
            } else if current_len + 1 + wlen <= width {
                current.push(' ');
                current.push_str(word);
                current_len += 1 + wlen;
            } else {
                out.push(current);
                current = word.to_string();
                current_len = wlen;
            }
        }
        if !current.is_empty() {
            out.push(current);
        }
    }
    out
}

#[cfg(test)]
mod input_scroll_tests {
    use super::{scroll_input_line, tail_within};

    #[test]
    fn answer_tail_is_measured_in_cells() {
        assert_eq!(tail_within("hello", 3), "llo");
        assert_eq!(tail_within("hi", 5), "hi");
        assert_eq!(tail_within("漢字かなx", 5), "かなx");
        assert_eq!(tail_within("漢字x", 2), "x");
    }

    #[test]
    fn ascii_fits_without_scrolling() {
        let (visible, cursor_col) = scroll_input_line("hello", 5, 20);
        assert_eq!(visible, "hello");
        assert_eq!(cursor_col, 5);
    }

    #[test]
    fn ascii_scrolls_to_keep_cursor_visible() {
        // Cursor at the end of a line wider than the visible window: the
        // window should scroll so the cursor lands on the last column.
        let input = "0123456789";
        let (visible, cursor_col) = scroll_input_line(input, input.len(), 5);
        assert_eq!(visible, "6789");
        assert_eq!(cursor_col, 4);
    }

    #[test]
    fn wide_characters_take_two_cells() {
        // Each CJK character is 2 cells wide, so 3 of them need 6 columns —
        // a byte/char-counting version would (wrongly) fit all 3 in a
        // 4-column window and place the cursor one column past its edge.
        let input = "中文字";
        let (visible, cursor_col) = scroll_input_line(input, input.len(), 4);
        // The window reserves its last column for the cursor (budget = 3
        // cells), so only "字" (2 cells) fits before it; "中文" scroll off.
        assert_eq!(visible, "字");
        assert_eq!(cursor_col, 2);
    }

    #[test]
    fn wide_character_not_split_when_window_too_narrow() {
        // A visible width of 1 can't fit a 2-wide character at all; the
        // slice must stay empty rather than emit half a character.
        let (visible, _) = scroll_input_line("中", 0, 1);
        assert_eq!(visible, "");
    }

    #[test]
    fn combining_characters_stay_with_their_base() {
        // "e" + combining acute accent (U+0301) is one grapheme cluster
        // occupying a single cell; the cursor sitting after it must count
        // as one column, not two.
        let input = "e\u{0301}"; // é as two chars, one grapheme
        let (visible, cursor_col) = scroll_input_line(input, input.len(), 20);
        assert_eq!(visible, input);
        assert_eq!(cursor_col, 1);
    }

    #[test]
    fn cursor_in_middle_of_wide_text() {
        let input = "中文";
        // Cursor right after the first (2-cell-wide) character.
        let cursor = "中".len();
        let (visible, cursor_col) = scroll_input_line(input, cursor, 20);
        assert_eq!(visible, input);
        assert_eq!(cursor_col, 2);
    }

    #[test]
    fn newlines_and_tabs_take_one_cell_each() {
        let input = "a\nb\tc";
        let (visible, cursor_col) = scroll_input_line(input, input.len(), 20);
        assert_eq!(visible, "a↵b c");
        assert_eq!(cursor_col, 5);

        // Scrolling counts them the same way.
        let (visible, cursor_col) = scroll_input_line(input, "a\nb".len(), 3);
        assert_eq!(visible, "↵b ");
        assert_eq!(cursor_col, 2);
    }

    #[test]
    fn input_bar_shows_pasted_newlines() {
        use super::{FooterLabels, render_input_bar};
        use crate::tui::state::InputLine;
        use ratatui::{Terminal, backend::TestBackend, style::Color};

        let mut input = InputLine::default();
        input.insert_str("one\ntwo");
        let labels = FooterLabels {
            left: None,
            right: "model".into(),
        };
        let mut terminal = Terminal::new(TestBackend::new(30, 3)).unwrap();
        terminal
            .draw(|f| render_input_bar(f, f.area(), &input, &labels, true, Color::Gray))
            .unwrap();

        let buffer = terminal.backend().buffer();
        let row: String = (0..30).map(|x| buffer[(x, 1)].symbol()).collect();
        assert_eq!(row.trim_end(), "  › one↵two");
        // Right after "two": the 4-cell prefix plus 7 cells of text.
        assert_eq!(terminal.get_cursor_position().unwrap().x, 11);
    }
}
