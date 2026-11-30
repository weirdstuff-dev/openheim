//! Agent Client Protocol (ACP) adapter over an [`OpenheimClient`](crate::OpenheimClient).
//!
//! - `permission`, `client_io`: ACP's `session/request_permission` and
//!   `fs/*` as `core`'s `PermissionGate` and `ClientIo`.
//! - `interaction`: the `_openheim/ask_user` extension request (see
//!   [`ASK_USER_METHOD`]) as `core`'s `UserInteraction`, for clients that
//!   set `clientCapabilities._meta.openheim.askUser` at `initialize`.
//! - `skills`: the `_openheim/set_skills` extension request (see
//!   [`SET_SKILLS_METHOD`]), which replaces a session's pinned skills.
//! - `convert`: ACP prompt content to `core::models::ContentBlock`.
//! - `util`: shared ACP vocabulary, history replay, and the
//!   `StreamEvent → SessionUpdate` mapping (also behind
//!   `SessionHandle::acp_updates`).
//! - [`serve`]: the connection loop.
//!
//! This module's API is built on `agent-client-protocol`'s types ([`serve`]
//! takes its transports, [`schema`] is its wire vocabulary), so moving to a
//! new major version of that crate is a breaking release of openheim's
//! `acp` feature. An embedder that also depends on `agent-client-protocol`
//! directly (to be an ACP client, say) must ask for the same major version,
//! so that one copy of it resolves.

pub(crate) mod convert;
pub(crate) mod util;

mod client_io;
mod interaction;
mod permission;
mod serve;
mod skills;

pub use interaction::ASK_USER_METHOD;
pub use serve::serve;
#[cfg(feature = "server")]
pub(crate) use serve::serve_state;
pub use skills::SET_SKILLS_METHOD;

// ACP's own wire vocabulary, for library users of the ACP adapters
// (`SessionHandle::acp_updates`, `SessionHandle::acp_replay`) without a
// direct `agent-client-protocol` dependency.
pub use agent_client_protocol::schema::v1 as schema;
