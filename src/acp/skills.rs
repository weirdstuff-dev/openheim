//! The `_openheim/set_skills` extension request: a client replaces the
//! skills pinned to one of its sessions.

use agent_client_protocol::{JsonRpcRequest, JsonRpcResponse};
use serde::{Deserialize, Serialize};

/// The method name of the request a client sends.
pub const SET_SKILLS_METHOD: &str = "_openheim/set_skills";

/// `_openheim/set_skills`'s params: the session's whole new pinned list.
#[derive(Debug, Clone, Serialize, Deserialize, JsonRpcRequest)]
#[request(method = "_openheim/set_skills", response = SetSkillsResponse)]
#[serde(rename_all = "camelCase")]
pub(super) struct SetSkillsRequest {
    pub(super) session_id: String,
    pub(super) skills: Vec<String>,
}

/// The reply: the pinned list now in effect, deduplicated.
#[derive(Debug, Clone, Serialize, Deserialize, JsonRpcResponse)]
pub(super) struct SetSkillsResponse {
    pub(super) skills: Vec<String>,
}

/// `{"skills": [...]}`, the `_meta` that `session/new` and `session/load`
/// responses carry.
pub(super) fn skills_meta(skills: Vec<String>) -> serde_json::Map<String, serde_json::Value> {
    let mut meta = serde_json::Map::new();
    meta.insert("skills".to_string(), serde_json::Value::from(skills));
    meta
}
