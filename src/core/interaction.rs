//! Mid-turn questions to the user: a channel a tool uses to ask the user
//! something and get structured answers back, next to (and independent of)
//! the [`PermissionGate`](crate::core::permission::PermissionGate).
//!
//! The built-in `ask_user` tool is built on it. The ACP implementation
//! (backed by the `_openheim/ask_user` extension request) lives in
//! `crate::acp` (feature `acp`), and the terminal UI has its own.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

/// One choice offered for a [`Question`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct QuestionOption {
    pub label: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

impl QuestionOption {
    pub fn new(label: impl Into<String>) -> Self {
        Self {
            label: label.into(),
            description: None,
        }
    }

    pub fn with_description(mut self, description: impl Into<String>) -> Self {
        self.description = Some(description.into());
        self
    }
}

/// One question: its text, the choices offered (none for a free-text
/// question) and whether more than one may be picked. The user can always
/// answer in their own words instead of, or as well as, picking.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct Question {
    pub question: String,
    #[serde(default)]
    pub options: Vec<QuestionOption>,
    #[serde(default)]
    pub multi_select: bool,
}

impl Question {
    /// A free-text question with no choices.
    pub fn new(question: impl Into<String>) -> Self {
        Self {
            question: question.into(),
            options: Vec::new(),
            multi_select: false,
        }
    }

    pub fn with_options(mut self, options: impl IntoIterator<Item = QuestionOption>) -> Self {
        self.options = options.into_iter().collect();
        self
    }

    pub fn with_multi_select(mut self, multi_select: bool) -> Self {
        self.multi_select = multi_select;
        self
    }
}

/// The questions one [`UserInteraction::ask`] puts to the user, answered
/// together.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct QuestionRequest {
    pub questions: Vec<Question>,
}

impl QuestionRequest {
    pub fn new(questions: impl IntoIterator<Item = Question>) -> Self {
        Self {
            questions: questions.into_iter().collect(),
        }
    }
}

/// The user's answer to one [`Question`]: the labels of the options they
/// picked, plus anything they typed.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub struct QuestionAnswer {
    #[serde(default)]
    pub selected: Vec<String>,
    #[serde(default)]
    pub other: Option<String>,
}

impl QuestionAnswer {
    pub fn new(
        selected: impl IntoIterator<Item = impl Into<String>>,
        other: Option<String>,
    ) -> Self {
        Self {
            selected: selected.into_iter().map(Into::into).collect(),
            other,
        }
    }
}

/// How a [`UserInteraction::ask`] ended.
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum QuestionOutcome {
    /// One answer per question, in the questions' order.
    Answered(Vec<QuestionAnswer>),
    /// The user saw the questions and closed them without answering.
    Dismissed,
    /// Nobody can be asked: a headless run, or a client that doesn't
    /// support questions.
    Unavailable,
}

/// Asks the user questions mid-turn, handed to every tool through
/// [`TurnContext::interaction`](crate::core::turn::TurnContext::interaction).
///
/// Separate from the permission gate: `always_allowed_tools` and remembered
/// approvals never answer a question. A question waits until the user
/// answers or dismisses it; a tool that must stop on cancellation races
/// `ask` against the turn's cancel token.
#[async_trait]
pub trait UserInteraction: Send + Sync {
    async fn ask(&self, request: &QuestionRequest) -> QuestionOutcome;
}

/// Default for contexts with nobody to ask (`openheim run`, embedders that
/// don't set one): every `ask` is [`QuestionOutcome::Unavailable`].
pub struct NoInteraction;

#[async_trait]
impl UserInteraction for NoInteraction {
    async fn ask(&self, _request: &QuestionRequest) -> QuestionOutcome {
        QuestionOutcome::Unavailable
    }
}
