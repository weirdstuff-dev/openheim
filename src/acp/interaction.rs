//! [`UserInteraction`] backed by the `_openheim/ask_user` extension request.
//!
//! A client opts in at `initialize` with
//! `clientCapabilities._meta.openheim.askUser = true`; with any other client
//! every question is [`QuestionOutcome::Unavailable`].

use std::sync::Arc;

use agent_client_protocol::{
    Client, ConnectionTo, JsonRpcRequest, JsonRpcResponse, schema::v1::ClientCapabilities,
};
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;

use crate::core::interaction::{
    Question, QuestionAnswer, QuestionOutcome, QuestionRequest, UserInteraction,
};

/// The method name of the request sent to the client.
pub const ASK_USER_METHOD: &str = "_openheim/ask_user";

/// `_openheim/ask_user`'s params: the questions for one session.
#[derive(Debug, Clone, Serialize, Deserialize, JsonRpcRequest)]
#[request(method = "_openheim/ask_user", response = AskUserResponse)]
#[serde(rename_all = "camelCase")]
pub(super) struct AskUserRequest {
    session_id: String,
    questions: Vec<Question>,
}

/// The client's reply: `{"outcome": "answered", "answers": [...]}` or
/// `{"outcome": "dismissed"}`.
#[derive(Debug, Clone, Serialize, Deserialize, JsonRpcResponse)]
#[serde(tag = "outcome", rename_all = "camelCase")]
pub(super) enum AskUserResponse {
    Answered { answers: Vec<QuestionAnswer> },
    Dismissed,
}

/// Whether `capabilities` opt in to `_openheim/ask_user`.
fn supports_ask_user(capabilities: &ClientCapabilities) -> bool {
    capabilities
        .meta
        .as_ref()
        .and_then(|meta| meta.get("openheim"))
        .and_then(|openheim| openheim.get("askUser"))
        .and_then(serde_json::Value::as_bool)
        .unwrap_or(false)
}

pub(super) struct AcpInteraction {
    pub(super) cx: ConnectionTo<Client>,
    pub(super) session_id: String,
    pub(super) client_capabilities: Arc<RwLock<ClientCapabilities>>,
}

#[async_trait::async_trait]
impl UserInteraction for AcpInteraction {
    async fn ask(&self, request: &QuestionRequest) -> QuestionOutcome {
        if !supports_ask_user(&*self.client_capabilities.read().await) {
            return QuestionOutcome::Unavailable;
        }
        let response = self
            .cx
            .send_request(AskUserRequest {
                session_id: self.session_id.clone(),
                questions: request.questions.clone(),
            })
            .block_task()
            .await;
        match response {
            Ok(AskUserResponse::Answered { answers }) => QuestionOutcome::Answered(answers),
            Ok(AskUserResponse::Dismissed) => QuestionOutcome::Dismissed,
            Err(e) => {
                tracing::warn!("{ASK_USER_METHOD} failed: {e}");
                QuestionOutcome::Unavailable
            }
        }
    }
}
