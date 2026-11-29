//! Built-in tool: `skill` — loads an installed skill's instructions, or one
//! of the files in its folder, so the model can pull in a skill listed in
//! the system prompt's catalog when a task calls for it.

use std::fmt::Write as _;

use async_trait::async_trait;
use serde::Deserialize;
use serde_json::json;

use crate::core::models::Tool;
use crate::core::turn::TurnContext;
use crate::error::{Error, Result};
use crate::memory::SkillsManager;

use super::ToolHandler;
use super::args::{NonEmptyString, parse};
use super::capabilities::{ApprovalScope, ToolCapabilities, ToolKindHint};

/// Reads skills through [`SkillsManager`], confined to the skills directory
/// (and, for `path`, to the skill's own folder) rather than the work
/// directory. Read-only and never needs approval.
pub(crate) struct SkillTool {
    skills: SkillsManager,
    /// Whether `execute_command` is registered, so a skill's scripts can run.
    allow_shell: bool,
}

impl SkillTool {
    pub(crate) fn new(skills: SkillsManager, allow_shell: bool) -> Self {
        Self {
            skills,
            allow_shell,
        }
    }
}

/// How to run a skill's scripts, after its file list.
const SCRIPTS_RUN: &str = "To run one of its scripts, call `execute_command` with the script's \
     full path (under the skill folder above), using the interpreter it needs, e.g. \
     `sh <path>` or `python3 <path>` (not in Plan mode, which can't run commands).";

/// Why a skill's scripts can't run, after its file list.
const SCRIPTS_UNAVAILABLE: &str = "Running commands is disabled here, so its scripts can't be \
     run: do what you can without them, and tell the user if the task needs one.";

#[derive(Deserialize)]
struct SkillArgs {
    name: NonEmptyString,
    #[serde(default)]
    path: Option<NonEmptyString>,
}

/// The tool result for loading skill `name`: its instructions, then for a
/// folder skill the folder's path, the files in it, and whether its scripts
/// can run.
fn render_skill(skills: &SkillsManager, name: &str, allow_shell: bool) -> Result<String> {
    let skill = skills.load(name)?;
    let mut out = format!(
        "Skill '{name}' loaded. Follow these instructions:\n\n{}",
        skill.body.trim_end()
    );
    if let Some(root) = &skill.root {
        let (files, truncated) = SkillsManager::skill_files(root);
        let _ = write!(out, "\n\n---\n\nSkill folder: {}", root.display());
        if !files.is_empty() {
            out.push_str(
                "\nFiles in it, relative to the folder (read one by calling `skill` with \
                 this name and `path`):",
            );
            for file in &files {
                let _ = write!(out, "\n- {file}");
            }
            if truncated {
                out.push_str("\n- … (more not listed)");
            }
            out.push_str("\n\n");
            out.push_str(if allow_shell {
                SCRIPTS_RUN
            } else {
                SCRIPTS_UNAVAILABLE
            });
        }
    }
    Ok(out)
}

#[async_trait]
impl ToolHandler for SkillTool {
    fn definition(&self) -> Tool {
        Tool::function(
            "skill",
            "Load an installed skill. Without `path`, returns the skill's instructions and, \
             for a skill with a folder, the folder's location and the files in it. Call it \
             with a name from the system prompt's list of available skills when a task \
             matches that skill's description, then follow the instructions. With `path`, \
             returns that file from the skill's folder, e.g. a reference its instructions \
             point to.",
            json!({
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "The skill's name, as listed in the system prompt."
                    },
                    "path": {
                        "type": "string",
                        "description": "A file in the skill's folder, relative to it (e.g. \"reference.md\"). Omit to load the skill's instructions."
                    }
                },
                "required": ["name"]
            }),
        )
    }

    async fn execute(&self, args: &str, _turn: &TurnContext<'_>) -> Result<String> {
        let args: SkillArgs = parse(args)?;
        let skills = self.skills.clone();
        let allow_shell = self.allow_shell;
        let name = args.name.into_inner();
        let path = args.path.map(NonEmptyString::into_inner);
        tokio::task::spawn_blocking(move || match path {
            Some(path) => skills.read_skill_file(&name, &path),
            None => render_skill(&skills, &name, allow_shell),
        })
        .await
        .map_err(Error::from)?
        .map_err(|e| Error::ToolExecutionError(e.to_string()))
    }

    fn capabilities(&self) -> ToolCapabilities {
        ToolCapabilities::default()
            .with_read_only(true)
            .with_kind(ToolKindHint::Read)
            .with_approval_scope(ApprovalScope::NotRequired)
    }
}
