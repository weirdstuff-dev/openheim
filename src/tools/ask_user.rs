//! Built-in tool: `ask_user` — puts one or more questions to the user
//! mid-turn through the turn's
//! [`UserInteraction`](crate::core::interaction::UserInteraction) and returns
//! their answers.

use std::collections::HashSet;
use std::fmt::Write as _;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use crate::core::interaction::{
    Question, QuestionAnswer, QuestionOption, QuestionOutcome, QuestionRequest,
};
use crate::core::models::Tool;
use crate::core::turn::TurnContext;
use crate::error::{Error, Result};

use super::ToolHandler;
use super::args::{NonEmptyString, parse};
use super::capabilities::{ApprovalScope, ToolCapabilities};

const MAX_QUESTIONS: usize = 4;
const MIN_OPTIONS: usize = 2;
const MAX_OPTIONS: usize = 6;

/// The result when the user closed the questions without answering.
const DISMISSED: &str = "The user dismissed the questions without answering. Don't ask them \
     again right away: carry on with your best judgment, or say what you need from them.";

/// The result when nobody can be asked.
const UNAVAILABLE: &str = "The user can't be asked questions here. Carry on with your best \
     judgment and state the assumptions you make.";

/// Asks the user 1 to 4 questions, each free-text or with 2 to 6 options,
/// and returns their answers. Read-only and never needs approval: asking
/// already puts the user in the loop.
pub struct AskUserTool;

#[derive(Deserialize)]
struct AskUserArgs {
    questions: Vec<QuestionArg>,
}

#[derive(Deserialize)]
struct QuestionArg {
    question: NonEmptyString,
    #[serde(default)]
    options: Vec<OptionArg>,
    #[serde(default)]
    multi_select: bool,
}

#[derive(Deserialize)]
struct OptionArg {
    label: NonEmptyString,
    #[serde(default)]
    description: Option<String>,
}

/// The [`QuestionRequest`] `args` describe, or an error naming what's wrong
/// with them (the message the model sees, so it can call again).
fn question_request(args: AskUserArgs) -> Result<QuestionRequest> {
    let count = args.questions.len();
    if count == 0 || count > MAX_QUESTIONS {
        return Err(Error::ToolExecutionError(format!(
            "ask_user takes 1 to {MAX_QUESTIONS} questions, got {count}"
        )));
    }
    let mut questions = Vec::with_capacity(count);
    for (index, arg) in args.questions.into_iter().enumerate() {
        let number = index + 1;
        let option_count = arg.options.len();
        if option_count != 0 && !(MIN_OPTIONS..=MAX_OPTIONS).contains(&option_count) {
            return Err(Error::ToolExecutionError(format!(
                "question {number} has {option_count} options; give none (a free-text \
                 question) or {MIN_OPTIONS} to {MAX_OPTIONS}"
            )));
        }
        let mut labels = HashSet::new();
        if let Some(duplicate) = arg.options.iter().find(|o| !labels.insert(&*o.label)) {
            return Err(Error::ToolExecutionError(format!(
                "question {number} offers the option '{}' twice",
                &*duplicate.label
            )));
        }
        let options = arg.options.into_iter().map(|option| {
            let base = QuestionOption::new(option.label.into_inner());
            match option.description.filter(|d| !d.trim().is_empty()) {
                Some(description) => base.with_description(description),
                None => base,
            }
        });
        questions.push(
            Question::new(arg.question.into_inner())
                .with_options(options)
                // With no options there is nothing to pick several of.
                .with_multi_select(arg.multi_select && option_count > 0),
        );
    }
    Ok(QuestionRequest::new(questions))
}

/// The answers as the model reads them: each question followed by what the
/// user picked and wrote. A question the client sent no answer for reads as
/// unanswered.
fn format_answers(request: &QuestionRequest, answers: &[QuestionAnswer]) -> String {
    let mut out = String::from("The user answered:");
    for (index, question) in request.questions.iter().enumerate() {
        let answer = answers.get(index);
        let picked = answer.map(|a| a.selected.join(", ")).unwrap_or_default();
        let typed = answer
            .and_then(|a| a.other.as_deref())
            .map(str::trim)
            .filter(|t| !t.is_empty());
        let reply = match (picked.is_empty(), typed) {
            (true, None) => "(no answer)".to_string(),
            (true, Some(typed)) => typed.to_string(),
            (false, None) => picked,
            (false, Some(typed)) => format!("{picked}; they also wrote: {typed}"),
        };
        let _ = write!(
            out,
            "\n\n{}. {}\nAnswer: {reply}",
            index + 1,
            question.question
        );
    }
    out
}

#[async_trait]
impl ToolHandler for AskUserTool {
    fn definition(&self) -> Tool {
        Tool::function(
            "ask_user",
            "Ask the user one or more questions and wait for their answers. Use it when \
             you need a decision or information only the user has (a preference, a choice \
             between approaches, a missing detail) and guessing would waste work. Don't use \
             it for things you can find out yourself. Give 2 to 6 short options when the \
             likely answers are known; the user can always answer in their own words \
             instead.",
            json!({
                "type": "object",
                "properties": {
                    "questions": {
                        "type": "array",
                        "description": "1 to 4 questions, asked together.",
                        "minItems": 1,
                        "maxItems": MAX_QUESTIONS,
                        "items": {
                            "type": "object",
                            "properties": {
                                "question": {
                                    "type": "string",
                                    "description": "The question, as the user will read it."
                                },
                                "options": {
                                    "type": "array",
                                    "description": "None for a free-text question, or 2 to 6 choices.",
                                    "maxItems": MAX_OPTIONS,
                                    "items": {
                                        "type": "object",
                                        "properties": {
                                            "label": {
                                                "type": "string",
                                                "description": "Short choice text, unique within the question."
                                            },
                                            "description": {
                                                "type": "string",
                                                "description": "Optional detail on what the choice means."
                                            }
                                        },
                                        "required": ["label"]
                                    }
                                },
                                "multi_select": {
                                    "type": "boolean",
                                    "description": "Whether the user may pick more than one option. Defaults to false."
                                }
                            },
                            "required": ["question"]
                        }
                    }
                },
                "required": ["questions"]
            }),
        )
    }

    async fn execute(&self, args: &str, turn: &TurnContext<'_>) -> Result<String> {
        let request = question_request(parse(args)?)?;
        let outcome = tokio::select! {
            _ = turn.cancel.cancelled() => {
                return Err(Error::ToolExecutionError("ask_user cancelled".to_string()));
            }
            outcome = turn.interaction.ask(&request) => outcome,
        };
        Ok(match outcome {
            QuestionOutcome::Answered(answers) => format_answers(&request, &answers),
            QuestionOutcome::Dismissed => DISMISSED.to_string(),
            QuestionOutcome::Unavailable => UNAVAILABLE.to_string(),
        })
    }

    fn capabilities(&self) -> ToolCapabilities {
        ToolCapabilities::default()
            .with_read_only(true)
            .with_approval_scope(ApprovalScope::NotRequired)
    }
}
