//! Agent memory: persisted conversation history, skill files, the system
//! identity, and the prompt assembly that stitches them into an LLM request.
//!
//! Nothing here embeds or searches; tool-driven long-term memory
//! (`remember`, `search_memory`, …) is `crate::rag` (feature `rag`).
//!
//! | Submodule | Responsibility |
//! |-----------|----------------|
//! | `history` | `HistoryManager` — conversation persistence (`~/.openheim/history/`) |
//! | `lease`   | Advisory cross-process write lease per conversation |
//! | `skills`  | `SkillsManager` — skill folders and files (`~/.openheim/skills/`) |
//! | `system`  | `SystemLoader` — the `~/.openheim/system.md` identity (a default one if it's missing) |
//! | `prompt`  | [`PromptBuilder`] — assembles the structured system message |
//!
//! Only the data types ([`Conversation`], [`ConversationMeta`]) and
//! [`PromptBuilder`] are public; the rest is reached through
//! [`crate::OpenheimClient`].

mod history;
mod lease;
mod prompt;
mod skills;
mod system;

pub(crate) use history::HistoryManager;
pub use history::{Conversation, ConversationMeta};
pub use prompt::PromptBuilder;
pub use skills::SkillInfo;
pub(crate) use skills::SkillsManager;
pub(crate) use system::{DEFAULT_SYSTEM_MD, SystemLoader};

use crate::error::Result;
use std::path::Path;
use uuid::Uuid;

/// Holds the conversation history store and skill definitions used to build agent prompts.
#[derive(Clone)]
pub(crate) struct MemoryContext {
    /// Persisted conversation history.
    pub history: HistoryManager,
    /// Named skills loaded from `~/.openheim/skills/`.
    pub skills: SkillsManager,
    /// System identity loaded from `~/.openheim/system.md`.
    pub system: SystemLoader,
    /// Skills included in every new session (from `default_skills` in config).
    default_skills: Vec<String>,
}

impl MemoryContext {
    /// Initialise history, skills, and system identity under `data_dir`.
    ///
    /// `default_skills` start every new session's pinned skills (see
    /// [`Self::session_skills`]).
    pub fn new(default_skills: Vec<String>, data_dir: &Path) -> Result<Self> {
        let history_dir = data_dir.join("history");
        let skills_dir = data_dir.join("skills");
        std::fs::create_dir_all(&history_dir)?;
        std::fs::create_dir_all(&skills_dir)?;
        Ok(Self::from_parts(
            HistoryManager::with_dir(history_dir),
            SkillsManager::with_dir(skills_dir),
            SystemLoader::with_dir(data_dir.to_path_buf()),
            default_skills,
        ))
    }

    /// Assembles a `MemoryContext` from already-built parts, which may point
    /// at directories that don't share a common parent.
    pub fn from_parts(
        history: HistoryManager,
        skills: SkillsManager,
        system: SystemLoader,
        default_skills: Vec<String>,
    ) -> Self {
        Self {
            history,
            skills,
            system,
            default_skills,
        }
    }

    /// Load or create a conversation and build the prompt context for an agent turn.
    ///
    /// Returns the resolved [`Conversation`] and a [`PromptBuilder`] already populated
    /// with the system identity, the requested skills that load (a missing
    /// one is logged and left out), and the catalog of the other skills.
    ///
    /// `pinned` is the session's whole pinned-skill list (see
    /// [`Self::session_skills`]); it replaces the one the conversation was
    /// saved with.
    pub fn prepare(
        &self,
        chat_id: Option<Uuid>,
        pinned: &[String],
        model: Option<String>,
        provider: Option<String>,
    ) -> Result<(Conversation, PromptBuilder)> {
        let mut conversation =
            self.history
                .resolve_conversation(chat_id, model, provider, pinned.to_vec())?;
        conversation.meta.skills = pinned.to_vec();

        let mut builder = PromptBuilder::new();

        // Always inject the system identity as the first layer.
        let system_content = self.system.load()?;
        tracing::debug!(chars = system_content.len(), "prepare: loaded system.md");
        builder.set_system(system_content);

        // A skill that no longer loads (deleted or renamed since) is left out
        // rather than failing this and every later turn.
        for name in &conversation.meta.skills {
            match self.skills.load_skill(name) {
                Ok(content) => {
                    tracing::debug!(skill = %name, "prepare: loaded skill");
                    builder.add_skill(name, &content);
                }
                Err(e) => tracing::warn!(skill = %name, "prepare: skipping skill: {e}"),
            }
        }

        // Read every turn, so a skill installed mid-session is offered on
        // the next one.
        match self.skills.catalog(&conversation.meta.skills) {
            Ok(catalog) => builder.set_catalog(catalog),
            Err(e) => tracing::warn!("prepare: no skill catalog: {e}"),
        }

        Ok((conversation, builder))
    }

    /// A new session's pinned skills: `default_skills` followed by
    /// `requested`, deduplicated.
    pub fn session_skills(&self, requested: &[String]) -> Vec<String> {
        dedup_skills(self.default_skills.iter().chain(requested))
    }
}

/// `skills` in order, each name kept only the first time it appears.
pub(crate) fn dedup_skills<'a>(skills: impl IntoIterator<Item = &'a String>) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in skills {
        if !out.contains(s) {
            out.push(s.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    // A conversation whose stored skill has since been deleted still gets
    // its turns, with the skills that remain.
    #[test]
    fn prepare_skips_a_skill_that_no_longer_loads() {
        let dir = tempfile::tempdir().unwrap();
        let ctx = MemoryContext::new(vec![], dir.path()).unwrap();
        std::fs::write(dir.path().join("system.md"), "I am the agent.").unwrap();
        std::fs::write(dir.path().join("skills/kept.md"), "KEPT SKILL").unwrap();
        let skills = vec!["gone".to_string(), "kept".to_string()];

        let (_, builder) = ctx.prepare(None, &skills, None, None).unwrap();

        let system = builder.build(&[])[0].text().unwrap();
        assert!(system.contains("KEPT SKILL"), "{system}");
    }
}
