//! [`UserInteraction`] that asks the user in the terminal UI: `ask()` sends
//! a [`PendingQuestions`] to the UI loop and waits for `App` to answer it,
//! one question at a time, in a [`QuestionQueue`].

use std::collections::VecDeque;

use async_trait::async_trait;
use crossterm::event::{KeyCode, KeyEvent};
use tokio::sync::{mpsc, oneshot};

use crate::core::interaction::{
    Question, QuestionAnswer, QuestionOutcome, QuestionRequest, UserInteraction,
};

/// One `ask`, sent from the agent task to the UI loop.
pub(crate) struct PendingQuestions {
    pub(crate) questions: Vec<Question>,
    pub(crate) respond_to: oneshot::Sender<QuestionOutcome>,
}

pub(crate) struct TuiInteraction {
    tx: mpsc::UnboundedSender<PendingQuestions>,
}

impl TuiInteraction {
    pub(crate) fn new(tx: mpsc::UnboundedSender<PendingQuestions>) -> Self {
        Self { tx }
    }
}

#[async_trait]
impl UserInteraction for TuiInteraction {
    async fn ask(&self, request: &QuestionRequest) -> QuestionOutcome {
        let (respond_to, rx) = oneshot::channel();
        let pending = PendingQuestions {
            questions: request.questions.clone(),
            respond_to,
        };
        // The UI loop is gone (shutting down): nobody is left to ask.
        if self.tx.send(pending).is_err() {
            return QuestionOutcome::Unavailable;
        }
        // Dropped unanswered: the app exited with the questions on screen.
        rx.await.unwrap_or(QuestionOutcome::Dismissed)
    }
}

/// What a key did to the questions on screen, for the transcript.
#[derive(Debug, PartialEq)]
pub(crate) enum Resolved {
    /// Every question was answered: each question's text with the answer
    /// as shown to the user.
    Answered(Vec<(String, String)>),
    Dismissed,
}

/// The front request's progress: which question is on screen, the row
/// highlighted (its options, then the free-text row), the options ticked
/// (multi-select) and the text typed so far, plus the answers already given.
#[derive(Default)]
struct Progress {
    index: usize,
    cursor: usize,
    checked: Vec<bool>,
    text: String,
    answers: Vec<QuestionAnswer>,
}

/// Question requests waiting on the user, shown one at a time on top of
/// the chat. A queue: tools run concurrently, so a second `ask_user` (or a
/// subagent's) can arrive while the first is on screen.
#[derive(Default)]
pub(crate) struct QuestionQueue {
    pending: VecDeque<PendingQuestions>,
    progress: Progress,
}

/// What `render` needs to draw the question on screen.
pub(crate) struct QuestionView<'a> {
    pub(crate) question: &'a Question,
    /// 1-based position and count, for the title.
    pub(crate) number: usize,
    pub(crate) total: usize,
    pub(crate) cursor: usize,
    pub(crate) checked: &'a [bool],
    pub(crate) text: &'a str,
}

impl QuestionQueue {
    pub(crate) fn push(&mut self, request: PendingQuestions) {
        let first = self.pending.is_empty();
        self.pending.push_back(request);
        if first {
            self.reset_progress();
        }
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.pending.is_empty()
    }

    /// The question on screen, if any.
    pub(crate) fn view(&self) -> Option<QuestionView<'_>> {
        let request = self.pending.front()?;
        let question = request.questions.get(self.progress.index)?;
        Some(QuestionView {
            question,
            number: self.progress.index + 1,
            total: request.questions.len(),
            cursor: self.progress.cursor,
            checked: &self.progress.checked,
            text: &self.progress.text,
        })
    }

    /// Drops requests nobody is waiting on any more (the turn was
    /// cancelled), resetting the progress if the one on screen was one.
    pub(crate) fn prune_stale(&mut self) {
        let mut is_front = true;
        let mut front_is_stale = false;
        self.pending.retain(|request| {
            let keep = !request.respond_to.is_closed();
            if is_front {
                front_is_stale = !keep;
                is_front = false;
            }
            keep
        });
        if front_is_stale {
            self.reset_progress();
        }
    }

    /// Types `text` into the free-text answer, newlines as spaces.
    pub(crate) fn paste(&mut self, text: &str) {
        let Some(question) = self.current() else {
            return;
        };
        let free_text_row = question.options.len();
        self.progress.cursor = free_text_row;
        let text = text.replace("\r\n", "\n").replace('\r', "\n");
        self.progress.text.extend(
            text.chars()
                .map(|c| if c == '\n' || c == '\t' { ' ' } else { c })
                .filter(|c| !c.is_control()),
        );
    }

    /// Up/Down move between rows, Space ticks an option of a multi-select
    /// question, typing goes into the free-text row, Enter answers and moves
    /// on, Esc dismisses the whole request.
    pub(crate) fn handle_key(&mut self, key: KeyEvent) -> Option<Resolved> {
        let question = self.current()?;
        let options = question.options.len();
        let multi = question.multi_select;
        let on_option = self.progress.cursor < options;
        match key.code {
            KeyCode::Esc => return self.finish(QuestionOutcome::Dismissed),
            KeyCode::Up => self.progress.cursor = self.progress.cursor.saturating_sub(1),
            KeyCode::Down => self.progress.cursor = (self.progress.cursor + 1).min(options),
            KeyCode::Char(' ') if multi && on_option => {
                let ticked = &mut self.progress.checked[self.progress.cursor];
                *ticked = !*ticked;
            }
            KeyCode::Char(c) => {
                self.progress.cursor = options;
                self.progress.text.push(c);
            }
            KeyCode::Backspace if !on_option => {
                self.progress.text.pop();
            }
            KeyCode::Enter => return self.answer(),
            _ => {}
        }
        None
    }

    fn current(&self) -> Option<&Question> {
        self.pending.front()?.questions.get(self.progress.index)
    }

    /// Records the answer to the question on screen and moves to the next
    /// one, or sends every answer once the last is in.
    fn answer(&mut self) -> Option<Resolved> {
        let question = self.current()?;
        let labels = question.options.iter().map(|o| o.label.clone());
        let selected: Vec<String> = if question.multi_select {
            labels
                .zip(&self.progress.checked)
                .filter(|(_, ticked)| **ticked)
                .map(|(label, _)| label)
                .collect()
        } else {
            labels.skip(self.progress.cursor).take(1).collect()
        };
        let text = self.progress.text.trim();
        let other = (!text.is_empty()).then(|| text.to_string());
        let request_len = self.pending.front()?.questions.len();
        self.progress
            .answers
            .push(QuestionAnswer::new(selected, other));
        if self.progress.answers.len() < request_len {
            let answers = std::mem::take(&mut self.progress.answers);
            self.progress = Progress {
                index: self.progress.index + 1,
                answers,
                ..Progress::default()
            };
            self.size_checks();
            return None;
        }
        let answers = std::mem::take(&mut self.progress.answers);
        self.finish(QuestionOutcome::Answered(answers))
    }

    /// Sends `outcome` for the front request and moves on to the next one.
    /// A failed send means the tool already gave up waiting.
    fn finish(&mut self, outcome: QuestionOutcome) -> Option<Resolved> {
        let request = self.pending.pop_front()?;
        let resolved = match &outcome {
            QuestionOutcome::Answered(answers) => Resolved::Answered(
                request
                    .questions
                    .iter()
                    .zip(answers)
                    .map(|(q, a)| (q.question.clone(), describe(a)))
                    .collect(),
            ),
            _ => Resolved::Dismissed,
        };
        let _ = request.respond_to.send(outcome);
        self.reset_progress();
        Some(resolved)
    }

    fn reset_progress(&mut self) {
        self.progress = Progress::default();
        self.size_checks();
    }

    fn size_checks(&mut self) {
        let options = self.current().map_or(0, |q| q.options.len());
        self.progress.checked = vec![false; options];
    }
}

/// An answer as the transcript shows it.
fn describe(answer: &QuestionAnswer) -> String {
    let mut parts = answer.selected.clone();
    parts.extend(answer.other.clone());
    if parts.is_empty() {
        "(no answer)".to_string()
    } else {
        parts.join(", ")
    }
}

#[cfg(test)]
mod tests {
    use crossterm::event::KeyModifiers;

    use super::*;
    use crate::core::interaction::QuestionOption;

    fn key(code: KeyCode) -> KeyEvent {
        KeyEvent::new(code, KeyModifiers::NONE)
    }

    fn type_text(queue: &mut QuestionQueue, text: &str) {
        for c in text.chars() {
            queue.handle_key(key(KeyCode::Char(c)));
        }
    }

    fn options(labels: &[&str]) -> Vec<QuestionOption> {
        labels.iter().map(|l| QuestionOption::new(*l)).collect()
    }

    fn queued(questions: Vec<Question>) -> (QuestionQueue, oneshot::Receiver<QuestionOutcome>) {
        let (respond_to, rx) = oneshot::channel();
        let mut queue = QuestionQueue::default();
        queue.push(PendingQuestions {
            questions,
            respond_to,
        });
        (queue, rx)
    }

    #[test]
    fn each_question_is_answered_in_turn_and_all_answers_go_back_together() {
        let (mut queue, mut rx) = queued(vec![
            Question::new("Which database?").with_options(options(&["Postgres", "SQLite"])),
            Question::new("Which features?")
                .with_options(options(&["Auth", "Billing", "Search"]))
                .with_multi_select(true),
            Question::new("Project name?"),
        ]);

        queue.handle_key(key(KeyCode::Down));
        assert_eq!(queue.handle_key(key(KeyCode::Enter)), None);
        assert_eq!(queue.view().unwrap().number, 2);
        queue.handle_key(key(KeyCode::Char(' ')));
        queue.handle_key(key(KeyCode::Down));
        queue.handle_key(key(KeyCode::Down));
        queue.handle_key(key(KeyCode::Char(' ')));
        type_text(&mut queue, "logs");
        queue.handle_key(key(KeyCode::Enter));
        type_text(&mut queue, "heimx");
        queue.handle_key(key(KeyCode::Backspace));
        let resolved = queue.handle_key(key(KeyCode::Enter));

        assert_eq!(
            resolved,
            Some(Resolved::Answered(vec![
                ("Which database?".into(), "SQLite".into()),
                ("Which features?".into(), "Auth, Search, logs".into()),
                ("Project name?".into(), "heim".into()),
            ]))
        );
        assert_eq!(
            rx.try_recv().unwrap(),
            QuestionOutcome::Answered(vec![
                QuestionAnswer::new(["SQLite"], None),
                QuestionAnswer::new(["Auth", "Search"], Some("logs".into())),
                QuestionAnswer::new(Vec::<String>::new(), Some("heim".into())),
            ])
        );
        assert!(queue.is_empty());
    }

    #[test]
    fn esc_dismisses_the_whole_request() {
        let (mut queue, mut rx) = queued(vec![
            Question::new("a?").with_options(options(&["x", "y"])),
            Question::new("b?"),
        ]);
        queue.handle_key(key(KeyCode::Enter));
        assert_eq!(
            queue.handle_key(key(KeyCode::Esc)),
            Some(Resolved::Dismissed)
        );
        assert_eq!(rx.try_recv().unwrap(), QuestionOutcome::Dismissed);
    }

    #[test]
    fn a_cancelled_request_leaves_the_screen() {
        let (mut queue, rx) = queued(vec![Question::new("a?")]);
        drop(rx);
        queue.prune_stale();
        assert!(queue.view().is_none());
    }

    #[test]
    fn pasted_line_breaks_become_spaces() {
        let (mut queue, mut rx) = queued(vec![Question::new("a?")]);
        queue.paste("alpha\rbeta\r\ngamma\ndelta");
        queue.handle_key(key(KeyCode::Enter));
        assert_eq!(
            rx.try_recv().unwrap(),
            QuestionOutcome::Answered(vec![QuestionAnswer::new(
                Vec::<String>::new(),
                Some("alpha beta gamma delta".into()),
            )])
        );
    }
}
