//! [`AgentState`]: the process-wide, per-connection-shared state behind every
//! entry point — session bookkeeping plus the methods `acp::serve()` and the
//! other transports dispatch into.

use std::{
    collections::{HashMap, HashSet},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
    time::{Duration, Instant},
};

use tokio::sync::{Mutex, RwLock};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::{
    config::{AgentConfig, AppConfig, HttpClients, RuntimePaths, create_client, same_client},
    core::{
        agent::run_agent,
        client_io::ClientIo,
        interaction::UserInteraction,
        llm::LlmClient,
        models::{ContentBlock, Effort, Message, Role, StopReason as CoreStopReason, StreamEvent},
        permission::{Approvals, PermissionGate, RememberingGate},
        turn::TurnContext,
    },
    error::{Error, Result},
    memory::{ConversationMeta, HistoryManager, MemoryContext},
    subagents::SubagentLoader,
    tools::{
        DelegateTool, OverlayExecutor, ScopedExecutor, SkillTool, SystemToolExecutor, ToolExecutor,
        ToolHandler,
    },
};

use super::{
    AgentMode,
    session::{
        MAX_LIVE_SESSIONS, SESSION_IDLE_EVICTION_AFTER, SessionState, evict_idle_sessions,
        insert_or_keep_live, prompt_in_flight,
    },
};

type Sessions = Arc<RwLock<HashMap<String, SessionState>>>;

pub struct AgentState {
    /// Client for `config`. Private, together with `config`: sessions on the
    /// same model use this client (their `SessionState::llm` is `None`), so
    /// the two must never be changed separately.
    llm: Arc<dyn LlmClient>,
    /// The `reqwest::Client`s every LLM client here is built on, one per
    /// timeout, shared with `delegate`.
    http: Arc<HttpClients>,
    pub executor: Arc<dyn ToolExecutor>,
    /// The default model/provider new sessions start on (read it via
    /// [`Self::config`]).
    config: AgentConfig,
    pub app_config: AppConfig,
    pub memory: MemoryContext,
    /// Long-term memory behind the `remember` / `search_memory` /
    /// `edit_memory` / `forget` tools (keyword-only unless `[memory]` names
    /// an embedding provider).
    #[cfg(feature = "rag")]
    pub long_term_memory: Arc<crate::rag::LongTermMemory>,
    pub mcp_statuses: Vec<crate::mcp::McpServerStatus>,
    /// Resolved work directory used as the sandbox boundary for every session.
    pub work_dir: PathBuf,
    /// Resolved data directory and config file (read via [`Self::paths`]).
    #[cfg_attr(not(feature = "tui"), allow(dead_code))]
    paths: RuntimePaths,
    sessions: Sessions,
    /// The `delegate_task` registered in `executor`, bound to the startup
    /// model. `prompt` rebinds a copy to the session's live model each turn
    /// (see [`DelegateTool::for_session`]).
    delegate: DelegateTool,
    /// `app_config.always_allowed_tools`, handed to every turn's `RememberingGate`.
    always_allowed_tools: Arc<HashSet<String>>,
}

impl AgentState {
    /// `custom_tools` are registered alongside the built-in and MCP tools.
    /// `paths` says where subagent profiles and (by default) the memory
    /// database live; `memory` should already be rooted at `paths.data_dir`.
    /// `long_term_memory` backs the memory tools; `None` builds it from
    /// `app_config`.
    pub async fn new(
        config: AgentConfig,
        app_config: AppConfig,
        paths: RuntimePaths,
        memory: MemoryContext,
        custom_tools: Vec<Box<dyn ToolHandler>>,
        #[cfg(feature = "rag")] long_term_memory: Option<crate::rag::LongTermMemory>,
    ) -> Result<Self> {
        let http = Arc::new(HttpClients::default());
        let llm = create_client(&config, &http.get(config.timeout_secs, &config.api_base)?);
        let allow_shell = app_config.allow_shell;
        let work_dir = match app_config.work_dir.clone() {
            Some(wd) => wd,
            None => std::env::current_dir().map_err(|e| {
                crate::error::Error::ConfigError(format!(
                    "failed to determine current directory for work_dir: {e}"
                ))
            })?,
        };
        let (mut sys_executor, mcp_statuses) =
            SystemToolExecutor::build(&app_config.mcp_servers, allow_shell).await;
        // Always registered, so a skill installed while running can be
        // loaded without a restart. Before the custom tools, so one named
        // `skill` replaces it.
        sys_executor.register(Box::new(SkillTool::new(memory.skills.clone(), allow_shell)));
        for tool in custom_tools {
            sys_executor.register(tool);
        }
        #[cfg(feature = "rag")]
        let long_term_memory = Arc::new(match long_term_memory {
            Some(memory) => memory,
            None => crate::rag::LongTermMemory::from_config(&app_config, &paths.data_dir)?,
        });
        #[cfg(feature = "rag")]
        {
            let m = &long_term_memory;
            sys_executor.register(Box::new(crate::rag::RememberTool::new(m.clone())));
            sys_executor.register(Box::new(crate::rag::SearchMemoryTool::new(m.clone())));
            sys_executor.register(Box::new(crate::rag::EditMemoryTool::new(m.clone())));
            sys_executor.register(Box::new(crate::rag::ForgetTool::new(m.clone())));
        }

        // `delegate_task` is always registered (a subagent can be defined
        // inline). Subagents get the registry as it was before it was added,
        // so they can't delegate recursively.
        let profiles = SubagentLoader::with_dir(paths.data_dir.join("agents")).load()?;
        let base: Arc<dyn ToolExecutor> = Arc::new(sys_executor.clone());
        let delegate = DelegateTool::new(
            base,
            profiles,
            llm.clone(),
            app_config.clone(),
            config.clone(),
            http.clone(),
            memory.skills.clone(),
        );
        sys_executor.register(Box::new(delegate.clone()));
        let executor = Arc::new(sys_executor) as Arc<dyn ToolExecutor>;
        let always_allowed_tools =
            Arc::new(app_config.always_allowed_tools.iter().cloned().collect());

        Ok(Self {
            llm,
            http,
            executor,
            config,
            app_config,
            memory,
            #[cfg(feature = "rag")]
            long_term_memory,
            mcp_statuses,
            work_dir,
            paths,
            sessions: Arc::new(RwLock::new(HashMap::new())),
            delegate,
            always_allowed_tools,
        })
    }

    /// The default model/provider new sessions start on.
    #[cfg_attr(not(feature = "tui"), allow(dead_code))]
    pub fn config(&self) -> &AgentConfig {
        &self.config
    }

    /// The data directory and config file this client resolved at build time.
    #[cfg_attr(not(feature = "tui"), allow(dead_code))]
    pub fn paths(&self) -> &RuntimePaths {
        &self.paths
    }

    /// The client for a session on `config` ([`SessionState::llm`]): `None`
    /// on the default model, otherwise a new client on the shared
    /// `reqwest::Client`. Call it before taking the sessions lock.
    fn session_llm(&self, config: &AgentConfig) -> Result<Option<Arc<dyn LlmClient>>> {
        if same_client(config, &self.config) {
            return Ok(None);
        }
        let http_client = self.http.get(config.timeout_secs, &config.api_base)?;
        Ok(Some(create_client(config, &http_client)))
    }

    /// Starts a session in [`AgentMode::Execute`] at its provider's effort
    /// level; [`Self::set_session_mode`] and [`Self::set_session_effort`]
    /// change them.
    pub async fn new_session(
        &self,
        model: Option<&str>,
        skills: Vec<String>,
        cwd: PathBuf,
    ) -> Result<String> {
        let chat_id = Uuid::new_v4();
        let session_key = chat_id.to_string();
        let config = match model {
            Some(m) => self.app_config.resolve(Some(m))?,
            None => self.config.clone(),
        };
        let llm = self.session_llm(&config)?;
        // An unknown skill is the caller's mistake, so it's reported here
        // rather than silently left out of every turn.
        let skills_manager = self.memory.skills.clone();
        // A missing default skill is only logged at each turn, as before.
        let requested = skills.clone();
        tokio::task::spawn_blocking(move || skills_manager.load_skills(&requested))
            .await
            .map_err(Error::from)??;
        let skills = self.memory.session_skills(&skills);
        let cwd = normalize_cwd(cwd);
        let tool_cwd = tool_cwd(&cwd, &self.work_dir);
        // No write lease: only a running turn (`Self::prompt`) takes one.
        {
            let mut sessions = self.sessions.write().await;
            sessions.insert(
                session_key.clone(),
                SessionState {
                    chat_id,
                    config,
                    llm,
                    effort: None,
                    cwd,
                    tool_cwd,
                    skills,
                    cancel: CancellationToken::new(),
                    approved_tools: Approvals::default(),
                    mode: AgentMode::Execute,
                    prompt_lock: Arc::new(Mutex::new(())),
                    last_active: Instant::now(),
                },
            );
            // Bound the map on every insert; a brand-new session has the
            // freshest `last_active`, so the sweep can only claim others.
            evict_idle_sessions(
                &mut sessions,
                Instant::now(),
                SESSION_IDLE_EVICTION_AFTER,
                MAX_LIVE_SESSIONS,
            );
        }
        Ok(session_key)
    }

    /// Cancels the currently active prompt turn for `session_id`, if any.
    /// No-op if the session doesn't exist or has no turn in flight.
    pub async fn cancel_session(&self, session_id: &str) {
        // Write lock: bumping `last_active` marks the session as recently
        // used so the eviction sweep can't claim an actively used session.
        if let Some(s) = self.sessions.write().await.get_mut(session_id) {
            s.last_active = Instant::now();
            s.cancel.cancel();
        }
    }

    /// Permanently deletes session `session_id`: its live state and its
    /// saved history. A turn in flight in this process is cancelled first,
    /// and the delete waits up to `grace` for it to end, so it can't write
    /// the session back afterwards. Fails with [`Error::SessionBusy`] if it
    /// doesn't end in time (the session is then left as it was, live and on
    /// disk, and a retry cancels and waits again), with
    /// [`Error::SessionLocked`] if another process is running a turn on it,
    /// and with [`Error::NotFound`] if it was never saved.
    pub async fn delete_session(&self, session_id: &str, grace: Duration) -> Result<()> {
        let uuid = Uuid::parse_str(session_id)
            .map_err(|_| Error::InvalidArgument("invalid session id".to_string()))?;
        // The session stays in the map until its turn has ended, so a retry
        // after a timeout cancels and waits again.
        let prompt_lock = self.sessions.read().await.get(session_id).map(|s| {
            s.cancel.cancel();
            s.prompt_lock.clone()
        });
        // A turn holds this until it has ended, lease released; holding it
        // here keeps a new turn from starting.
        let _no_turn = match prompt_lock {
            Some(lock) => Some(
                tokio::time::timeout(grace, lock.lock_owned())
                    .await
                    .map_err(|_| Error::SessionBusy {
                        session_id: session_id.to_string(),
                    })?,
            ),
            None => None,
        };
        // Held across the delete, so the session can't be loaded back in
        // meanwhile.
        let mut sessions = self.sessions.write().await;
        let history = self.memory.history.clone();
        tokio::task::spawn_blocking(move || {
            // Held across the delete, so another process can't be mid-turn.
            let _lease = history.acquire_lease(&uuid)?;
            history.delete_conversation(&uuid)
        })
        .await??;
        sessions.remove(session_id);
        Ok(())
    }

    /// Cancels every turn in flight and waits up to `grace` for them to end,
    /// so each releases its write lease and kills its shell commands on the
    /// way out. Returns early once all have ended; a turn still running
    /// after `grace` is left to the caller (dropping the runtime drops it,
    /// which releases its lease too).
    #[cfg(any(feature = "server", test))]
    pub(crate) async fn shutdown(&self, grace: Duration) {
        let turns: Vec<_> = {
            let sessions = self.sessions.read().await;
            sessions
                .values()
                .map(|s| {
                    s.cancel.cancel();
                    s.prompt_lock.clone()
                })
                .collect()
        };
        let all_ended = async {
            for lock in turns {
                drop(lock.lock_owned().await);
            }
        };
        if tokio::time::timeout(grace, all_ended).await.is_err() {
            tracing::warn!("turns still running {grace:?} after shutdown was requested");
        }
    }

    /// Replaces a live session's config and chosen effort level with
    /// what `update` makes of the current ones, along with its client.
    ///
    /// The client is built outside the sessions lock, so the update is
    /// retried if another call changed the session meanwhile; otherwise a
    /// concurrent model switch and effort change could each undo the
    /// other.
    async fn update_session_config(
        &self,
        session_id: &str,
        update: impl Fn(&AgentConfig, Option<Effort>) -> (AgentConfig, Option<Effort>),
    ) -> Result<AgentConfig> {
        let not_found = || Error::NotFound(format!("session not found: {session_id}"));
        loop {
            let (current, current_effort) = {
                let sessions = self.sessions.read().await;
                let s = sessions.get(session_id).ok_or_else(not_found)?;
                (s.config.clone(), s.effort)
            };
            let (config, effort) = update(&current, current_effort);
            let llm = self.session_llm(&config)?;
            let mut sessions = self.sessions.write().await;
            let s = sessions.get_mut(session_id).ok_or_else(not_found)?;
            if !same_client(&s.config, &current) || s.effort != current_effort {
                continue;
            }
            s.config = config.clone();
            s.llm = llm;
            s.effort = effort;
            s.last_active = Instant::now();
            return Ok(config);
        }
    }

    /// Switches a live session to `new_config`'s model, keeping the
    /// session's effort level if one was chosen. Returns the session's
    /// `(provider, model)`. Shared by the two public model-switch entry
    /// points below.
    async fn apply_session_config(
        &self,
        session_id: &str,
        new_config: AgentConfig,
    ) -> Result<(String, String)> {
        let config = self
            .update_session_config(session_id, |_, effort| {
                (with_effort(new_config.clone(), effort), effort)
            })
            .await?;
        Ok((config.provider_name, config.model))
    }

    pub async fn switch_model(
        &self,
        session_id: &str,
        provider: &str,
        model: &str,
    ) -> Result<(String, String)> {
        let new_config = self.app_config.resolve_with_provider(provider, model)?;
        self.apply_session_config(session_id, new_config).await
    }

    #[cfg_attr(not(feature = "acp"), allow(dead_code))]
    pub async fn set_session_model(
        &self,
        session_id: &str,
        model_id: &str,
    ) -> Result<(String, String)> {
        let new_config = self.app_config.resolve(Some(model_id))?;
        self.apply_session_config(session_id, new_config).await
    }

    /// A live session's model, mode and the effort level it runs at.
    pub async fn session_settings(&self, session_id: &str) -> Result<SessionSettings> {
        let sessions = self.sessions.read().await;
        let s = sessions
            .get(session_id)
            .ok_or_else(|| Error::NotFound(format!("session not found: {session_id}")))?;
        Ok(SessionSettings {
            provider: s.config.provider_name.clone(),
            model: s.config.model.clone(),
            mode: s.mode,
            effort: s.config.effort,
            skills: s.skills.clone(),
        })
    }

    /// Replaces a live session's pinned skills with `skills` (deduplicated,
    /// in order) and returns the new list; the next turn uses them, and
    /// saves them with the conversation.
    ///
    /// Fails if a skill that isn't already pinned doesn't load. One that is
    /// pinned but has since been deleted may stay, as it does at each turn.
    pub async fn set_session_skills(
        &self,
        session_id: &str,
        skills: Vec<String>,
    ) -> Result<Vec<String>> {
        self.update_session_skills(session_id, |_| Ok(skills.clone()))
            .await
    }

    /// Pins `name` to a live session, after the skills already pinned; see
    /// [`Self::set_session_skills`]. Already pinned is not an error.
    pub async fn add_session_skill(&self, session_id: &str, name: &str) -> Result<Vec<String>> {
        self.update_session_skills(session_id, |current| {
            let mut skills = current.to_vec();
            skills.push(name.to_string());
            Ok(skills)
        })
        .await
    }

    /// Unpins `name` from a live session; see [`Self::set_session_skills`].
    /// Fails if it isn't pinned.
    pub async fn remove_session_skill(&self, session_id: &str, name: &str) -> Result<Vec<String>> {
        self.update_session_skills(session_id, |current| {
            if !current.iter().any(|s| s == name) {
                return Err(Error::NotFound(format!(
                    "skill '{name}' isn't pinned to this session"
                )));
            }
            Ok(current.iter().filter(|s| *s != name).cloned().collect())
        })
        .await
    }

    /// Sets a live session's pinned skills to what `change` makes of the
    /// current ones, validating any it adds.
    ///
    /// Validation reads the skills from disk without holding the session
    /// lock, so the list is committed only if it hasn't changed meanwhile;
    /// otherwise `change` runs again on the new list.
    async fn update_session_skills(
        &self,
        session_id: &str,
        change: impl Fn(&[String]) -> Result<Vec<String>>,
    ) -> Result<Vec<String>> {
        let not_found = || Error::NotFound(format!("session not found: {session_id}"));
        let mut current = self
            .sessions
            .read()
            .await
            .get(session_id)
            .ok_or_else(not_found)?
            .skills
            .clone();
        loop {
            let skills = crate::memory::dedup_skills(&change(&current)?);
            let added: Vec<String> = skills
                .iter()
                .filter(|s| !current.contains(s))
                .cloned()
                .collect();
            if !added.is_empty() {
                let skills_manager = self.memory.skills.clone();
                tokio::task::spawn_blocking(move || skills_manager.load_skills(&added))
                    .await
                    .map_err(Error::from)??;
            }
            let mut sessions = self.sessions.write().await;
            let s = sessions.get_mut(session_id).ok_or_else(not_found)?;
            if s.skills != current {
                current = s.skills.clone();
                continue;
            }
            s.skills = skills.clone();
            s.last_active = Instant::now();
            return Ok(skills);
        }
    }

    /// Sets a live session's mode; the next turn runs under it.
    pub async fn set_session_mode(&self, session_id: &str, mode: AgentMode) -> Result<()> {
        let mut sessions = self.sessions.write().await;
        let s = sessions
            .get_mut(session_id)
            .ok_or_else(|| Error::NotFound(format!("session not found: {session_id}")))?;
        s.mode = mode;
        s.last_active = Instant::now();
        Ok(())
    }

    /// Sets a live session's effort level; the next turn runs at it, and
    /// it stays through later model switches.
    pub async fn set_session_effort(&self, session_id: &str, effort: Effort) -> Result<()> {
        self.update_session_config(session_id, |config, _| {
            (config.clone().with_effort(effort), Some(effort))
        })
        .await?;
        Ok(())
    }

    /// Runs the history write `write` off the async runtime thread, logging
    /// (not propagating) any failure — history durability is best-effort and
    /// must never fail a turn that otherwise succeeded. Returns whether it
    /// succeeded. `context` names the write in the warning log line.
    async fn persist(
        &self,
        context: &str,
        write: impl FnOnce(&HistoryManager) -> Result<()> + Send + 'static,
    ) -> bool {
        let history = self.memory.history.clone();
        match tokio::task::spawn_blocking(move || write(&history))
            .await
            .unwrap_or_else(|e| Err(Error::from(e)))
        {
            Ok(()) => true,
            Err(e) => {
                tracing::warn!("failed to {context}: {e}");
                false
            }
        }
    }

    /// Runs one prompt turn to completion and returns why it stopped.
    ///
    /// `on_update` sees every [`StreamEvent`] the turn produces; mapping them
    /// to a transport's own messages is the caller's job (see
    /// `acp::util::stream_event_to_session_update`).
    pub async fn prompt<F>(
        &self,
        session_id: &str,
        prompt: Vec<ContentBlock>,
        permission_gate: Arc<dyn PermissionGate>,
        client_io: Arc<dyn ClientIo>,
        interaction: Arc<dyn UserInteraction>,
        mut on_update: F,
    ) -> Result<CoreStopReason>
    where
        F: FnMut(StreamEvent) + Send,
    {
        let uuid = Uuid::parse_str(session_id)
            .map_err(|_| Error::InvalidArgument("invalid session id format".to_string()))?;

        let (
            llm,
            executor,
            config,
            chat_id,
            skills,
            cwd,
            tool_cwd,
            cancel,
            approvals,
            mode,
            effort,
            _prompt_guard,
        ) = {
            // Write lock: each turn gets a fresh cancellation token, since a
            // cancelled token stays cancelled.
            let mut sessions = self.sessions.write().await;
            let s = sessions
                .get_mut(session_id)
                .ok_or_else(|| Error::NotFound(format!("session not found: {session_id}")))?;
            // Held for the whole turn, so an overlapping prompt on this
            // session fails instead of racing it. Taken before the
            // cross-process lease below: a rejected call that already held a
            // lease guard would delete the running turn's lockfile when the
            // guard dropped.
            let prompt_guard = s.try_acquire_prompt_lock(session_id)?;
            s.cancel = CancellationToken::new();
            s.last_active = Instant::now();
            let llm = s.llm.clone().unwrap_or_else(|| self.llm.clone());
            let executor: Arc<dyn ToolExecutor> = if s.mode == AgentMode::Plan {
                // Plan mode gets every tool that declares itself
                // read-only, built-in or custom.
                let read_only: Vec<String> = self
                    .executor
                    .list_tools()
                    .into_iter()
                    .map(|t| t.function.name)
                    .filter(|name| self.executor.capabilities(name).read_only)
                    .collect();
                Arc::new(ScopedExecutor::new(self.executor.clone(), read_only))
            } else {
                // Subagents without a model of their own run on this
                // session's model. (Plan mode has no `delegate_task`:
                // it isn't read-only.)
                let delegate = self.delegate.for_session(llm.clone(), s.config.clone());
                Arc::new(OverlayExecutor::new(
                    self.executor.clone(),
                    Arc::new(delegate),
                ))
            };
            (
                llm,
                executor,
                s.config.clone(),
                s.chat_id,
                s.skills.clone(),
                s.cwd.clone(),
                s.tool_cwd.clone(),
                s.cancel.clone(),
                s.approved_tools.clone(),
                s.mode,
                s.effort,
                prompt_guard,
            )
        };
        // The caller's gate only asks; `always_allowed_tools` and remembering
        // `*Always` answers for the rest of the session happen here, the same
        // for every front-end.
        let permission_gate: Arc<dyn PermissionGate> = Arc::new(RememberingGate::new(
            permission_gate,
            approvals,
            self.always_allowed_tools.clone(),
            executor.clone(),
        ));

        // Cross-process write lease (see `memory::lease`), held for the whole
        // turn, so a prompt on this session from another process fails
        // instead of racing its history writes. Only a running turn takes it.
        let _lease = self.memory.history.acquire_lease(&uuid)?;

        // Loads the conversation, `system.md` and skills from disk, so it runs
        // off the async runtime like every other history read.
        let memory = self.memory.clone();
        let (model, provider) = (config.model.clone(), config.provider_name.clone());
        let (mut conversation, prompt_builder) = tokio::task::spawn_blocking(move || {
            memory.prepare(Some(chat_id), &skills, Some(model), Some(provider))
        })
        .await
        .map_err(Error::from)??;

        conversation.meta.cwd = Some(cwd);
        // `prepare` only sets model/provider on a new conversation. Set the
        // session's live values so a mid-session switch is saved.
        conversation.meta.model = Some(config.model.clone());
        conversation.meta.provider = Some(config.provider_name.clone());
        conversation.meta.mode = Some(mode);
        conversation.meta.effort = effort;
        let user_message = Message {
            role: Role::User,
            content: prompt,
        };
        conversation.meta.fill_title_from(&user_message);
        conversation.messages.push(user_message.clone());

        // Record the turn's metadata and user message before the turn starts,
        // so both survive a crash mid-turn. Everything earlier is already in
        // the log, so this appends rather than rewriting it.
        let meta = conversation.meta.clone();
        let started_ok = self
            .persist("record turn start", move |history| {
                history.save_meta(&meta)?;
                history.append_message(&chat_id, &user_message)
            })
            .await;

        // Set once any write fails; from then on nothing more is appended and
        // the end of the turn rewrites the whole log instead. Appending past
        // a failure could leave a gap or a half-written line mid-file, which
        // the log can't recover from.
        let write_failed = AtomicBool::new(!started_ok);
        let write_failed_flag = &write_failed;
        let history_for_append = self.memory.history.clone();
        let turn = TurnContext {
            cancel: &cancel,
            permission_gate: &permission_gate,
            work_dir: &self.work_dir,
            cwd: &tool_cwd,
            client_io: &*client_io,
            interaction: &*interaction,
        };
        let run_result = run_agent(
            &*llm,
            &*executor,
            &config,
            &mut conversation.messages,
            Some(&prompt_builder),
            &turn,
            move |event| {
                // Blocking on purpose (not `spawn_blocking`): appends must
                // land in the order messages are produced, and this closure
                // runs in that order. Each append is a small local write.
                if let StreamEvent::MessageAppended { message } = &event
                    && !write_failed_flag.load(Ordering::Relaxed)
                    && let Err(e) = history_for_append.append_message(&chat_id, message)
                {
                    tracing::warn!("failed to append message to history: {e}");
                    write_failed_flag.store(true, Ordering::Relaxed);
                }
                on_update(event);
            },
        )
        .await;

        // Saved even for a cancelled turn, which still made LLM calls. A turn
        // with no successful call keeps the previous snapshot.
        if let Ok(r) = &run_result
            && r.context_usage.is_some()
        {
            conversation.meta.context_usage = r.context_usage;
        }

        // Every message is normally in the log by now, so only the metadata
        // needs writing. If a write above failed, rewrite the whole log from
        // memory instead (refused if another process wrote to it meanwhile).
        if !write_failed.load(Ordering::Relaxed) {
            let meta = conversation.meta.clone();
            self.persist("save conversation metadata", move |history| {
                history.save_meta(&meta)
            })
            .await;
        } else {
            self.persist(
                "rewrite conversation after a failed write",
                move |history| history.save_conversation(&conversation),
            )
            .await;
        }

        run_result.map(|r| r.stop_reason)
    }

    /// Persisted session metadata (all or filtered by `cwd`); the ACP
    /// `SessionInfo` shape is the caller's concern. Both sides of the filter
    /// are normalized, so sessions saved before cwds were stored canonical
    /// still match.
    pub async fn list_sessions(&self, cwd: Option<&Path>) -> Result<Vec<ConversationMeta>> {
        let history = self.memory.history.clone();
        let filter = cwd.map(|cwd| normalize_cwd(cwd.to_path_buf()));
        tokio::task::spawn_blocking(move || {
            let metas = history.list_conversations()?;
            let Some(filter) = filter else {
                return Ok(metas);
            };
            Ok(metas
                .into_iter()
                .filter(|m| m.cwd.clone().map(normalize_cwd).as_ref() == Some(&filter))
                .collect())
        })
        .await
        .map_err(Error::from)?
    }

    /// Makes the persisted session `session_id` live and returns what the
    /// caller needs to show it (see [`LoadedSession`]).
    pub async fn load_session(&self, session_id: &str, cwd: PathBuf) -> Result<LoadedSession> {
        let uuid = Uuid::parse_str(session_id)
            .map_err(|_| Error::InvalidArgument("invalid session id format".to_string()))?;

        let history = self.memory.history.clone();
        let conversation = tokio::task::spawn_blocking(move || history.load_conversation(&uuid))
            .await
            .map_err(Error::from)??;

        let mut session_config = self.config.clone();
        let mut warning = None;
        if let Some(provider_name) = &conversation.meta.provider {
            // Same resolution (and validation) as every other config path;
            // a session whose saved provider/model no longer resolves —
            // removed from the config, model dropped from the allowlist —
            // falls back to the default provider rather than failing the load.
            let resolved = match &conversation.meta.model {
                Some(model) => self.app_config.resolve_with_provider(provider_name, model),
                None => self.app_config.resolve_provider_default(provider_name),
            };
            match resolved {
                Ok(config) => session_config = config,
                Err(e) => {
                    warning = Some(format!(
                        "[warning] Could not restore this session's provider '{}' ({e}). Falling back to the default provider '{}'.",
                        provider_name, session_config.provider_name
                    ));
                }
            }
        } else if let Some(model) = &conversation.meta.model {
            session_config.model = model.clone();
        }
        // A chosen effort level is kept even when the provider fell back.
        let effort = conversation.meta.effort;
        let session_config = with_effort(session_config, effort);

        let llm = self.session_llm(&session_config)?;
        let cwd = normalize_cwd(cwd);
        let tool_cwd = tool_cwd(&cwd, &self.work_dir);
        let (mode, effort, provider, model) = {
            let mut sessions = self.sessions.write().await;
            // An already-live session keeps its control state (see
            // `insert_or_keep_live`). Loading takes no write lease.
            if !insert_or_keep_live(&mut sessions, session_id, || {
                Ok(SessionState {
                    chat_id: uuid,
                    config: session_config,
                    llm,
                    effort,
                    cwd,
                    tool_cwd,
                    skills: conversation.meta.skills.clone(),
                    cancel: CancellationToken::new(),
                    approved_tools: Approvals::default(),
                    mode: conversation.meta.mode.unwrap_or_default(),
                    prompt_lock: Arc::new(Mutex::new(())),
                    last_active: Instant::now(),
                })
            })? {
                tracing::debug!("session {session_id} is already live; keeping live control state");
            }
            evict_idle_sessions(
                &mut sessions,
                Instant::now(),
                SESSION_IDLE_EVICTION_AFTER,
                MAX_LIVE_SESSIONS,
            );
            // The entry was just touched above (inserted or kept live), so it
            // survives the idle sweep.
            let live = sessions
                .get(session_id)
                .ok_or_else(|| Error::NotFound(format!("session not found: {session_id}")))?;
            // A running turn streams only to the connection that started it,
            // so the history loaded above is already stale and would never
            // catch up.
            if prompt_in_flight(live) {
                return Err(Error::SessionBusy {
                    session_id: session_id.to_string(),
                });
            }
            // The live session's mode, effort level, provider and model,
            // which may differ from the saved ones (e.g. after
            // `session/set_config_option`).
            (
                live.mode,
                live.config.effort,
                live.config.provider_name.clone(),
                live.config.model.clone(),
            )
        };

        Ok(LoadedSession {
            mode,
            effort,
            messages: conversation.messages,
            provider,
            model,
            warning,
        })
    }
}

/// `config` at `effort` when a session chose one, as its provider set it
/// otherwise.
fn with_effort(config: AgentConfig, effort: Option<Effort>) -> AgentConfig {
    match effort {
        Some(effort) => config.with_effort(effort),
        None => config,
    }
}

/// `cwd` canonicalized (absolute, symlinks followed) when it exists on this
/// machine, so one directory is saved and filtered under one spelling; as
/// given otherwise (e.g. a client's own path).
fn normalize_cwd(cwd: PathBuf) -> PathBuf {
    cwd.canonicalize().unwrap_or(cwd)
}

/// Where a session's tools work: `cwd` when it's a directory inside
/// `work_dir`, otherwise `work_dir` (e.g. for a client's own path that
/// doesn't exist on this machine).
fn tool_cwd(cwd: &Path, work_dir: &Path) -> PathBuf {
    match (cwd.canonicalize(), work_dir.canonicalize()) {
        (Ok(cwd), Ok(root)) if cwd.is_dir() && cwd.starts_with(&root) => cwd,
        _ => work_dir.to_path_buf(),
    }
}

/// What a live session currently runs on (see
/// [`SessionHandle::settings`](crate::SessionHandle::settings)).
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct SessionSettings {
    pub provider: String,
    pub model: String,
    pub mode: AgentMode,
    /// The level chosen for the session, or its provider's.
    pub effort: Effort,
    /// The skills pinned to the session, in order: their instructions are
    /// in every turn's system prompt.
    pub skills: Vec<String>,
}

/// What [`OpenheimClient::resume_session`](crate::OpenheimClient::resume_session)
/// loaded.
#[non_exhaustive]
pub struct LoadedSession {
    /// The mode the session is live under.
    pub mode: AgentMode,
    /// The effort level the session runs at: the one chosen for it, or
    /// its provider's.
    pub effort: Effort,
    /// The full saved conversation, for the caller to replay in its own form
    /// (`acp::util::replay_history_messages` for ACP).
    pub messages: Vec<Message>,
    /// The session's active provider (the default one if the saved one no
    /// longer resolves; see `warning`).
    pub provider: String,
    /// The session's active model (the default provider's if the saved one
    /// no longer resolves; see `warning`).
    pub model: String,
    /// Set if the session's saved provider/model no longer resolves and the
    /// load fell back to the default provider.
    pub warning: Option<String>,
}

#[cfg(test)]
mod prompt_lease_ordering_tests {
    use tempfile::tempdir;

    use crate::memory::HistoryManager;

    use super::*;

    fn sample_session_state(chat_id: Uuid) -> SessionState {
        SessionState {
            chat_id,
            config: AgentConfig::new(
                "mock".into(),
                "https://example.com".into(),
                "key".into(),
                "mock-model".into(),
                5,
            ),
            llm: None,
            effort: None,
            cwd: PathBuf::from("/tmp"),
            tool_cwd: PathBuf::from("/tmp"),
            skills: vec![],
            cancel: CancellationToken::new(),
            approved_tools: Approvals::default(),
            mode: AgentMode::Execute,
            prompt_lock: Arc::new(Mutex::new(())),
            last_active: Instant::now(),
        }
    }

    // `Self::prompt` takes the in-process `prompt_lock` before the
    // cross-process `SessionLease`, so an overlapping call is rejected
    // before it holds a lease guard whose drop would delete the running
    // turn's lockfile.
    #[test]
    fn overlapping_prompt_in_same_process_never_touches_the_accepted_turns_lease() {
        let dir = tempdir().unwrap();
        let history = HistoryManager::with_dir(dir.path().to_path_buf());
        let chat_id = Uuid::new_v4();
        let lock_path = dir.path().join(format!("{chat_id}.lock"));
        let state = sample_session_state(chat_id);

        // Turn A: accepted, in the order `Self::prompt` uses.
        let _prompt_guard_a = state.try_acquire_prompt_lock("s1").unwrap();
        let _lease_a = history.acquire_lease(&chat_id).unwrap();
        assert!(lock_path.exists());

        // Turn B: an overlapping `session/prompt` for the same session, same
        // process. Must be rejected via the prompt lock...
        let turn_b = state.try_acquire_prompt_lock("s1");
        assert!(turn_b.is_err());

        // ...which means it never got as far as calling `acquire_lease`, so
        // there's no second `SessionLease` guard to drop here. Turn A's
        // lease must still be on disk, untouched.
        assert!(
            lock_path.exists(),
            "an overlapping, rejected prompt must not delete the accepted turn's lease"
        );

        drop(_lease_a);
        assert!(
            !lock_path.exists(),
            "turn A's own lease still releases normally"
        );
    }
}

#[cfg(test)]
mod new_session_tests {
    use tempfile::tempdir;

    use crate::config::ProviderConfig;

    use super::*;

    /// A minimal, network-free `AgentState`: one provider/model, empty MCP
    /// servers, everything rooted at a temp `data_dir`.
    async fn sample_state(dir: &std::path::Path) -> AgentState {
        let mut app_config = AppConfig::new("mock");
        app_config.max_iterations = 5;
        app_config.work_dir = Some(dir.to_path_buf());
        app_config.providers.insert(
            "mock".to_string(),
            ProviderConfig::for_tests("https://example.com", &["mock-model", "other-model"]),
        );
        let paths = RuntimePaths {
            data_dir: dir.to_path_buf(),
            config_path: dir.join("config.toml"),
        };
        let agent_config = AgentConfig::new(
            "mock".into(),
            "https://example.com".into(),
            "key".into(),
            "mock-model".into(),
            5,
        );
        let memory = MemoryContext::new(vec![], dir).unwrap();
        AgentState::new(
            agent_config,
            app_config,
            paths,
            memory,
            vec![],
            #[cfg(feature = "rag")]
            None,
        )
        .await
        .unwrap()
    }

    // A session's cwd is saved canonical, so listing by another spelling of
    // the same directory (`..`, a trailing slash) still finds it.
    #[tokio::test]
    async fn list_sessions_matches_any_spelling_of_the_cwd() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("system.md"), "You are a test agent.").unwrap();
        std::fs::create_dir(dir.path().join("project")).unwrap();
        let mut state = sample_state(dir.path()).await;
        state.llm = Arc::new(EndTurnLlm);

        let session_id = state
            .new_session(None, vec![], dir.path().join("project/../project"))
            .await
            .unwrap();
        run_turn(&state, &session_id).await;

        let canonical = dir.path().join("project").canonicalize().unwrap();
        let saved = state.list_sessions(None).await.unwrap();
        assert_eq!(saved[0].cwd.as_deref(), Some(canonical.as_path()));

        let spelled = format!("{}/", dir.path().join("project").display());
        let found = state
            .list_sessions(Some(Path::new(&spelled)))
            .await
            .unwrap();
        assert_eq!(found.len(), 1);
        assert!(
            state
                .list_sessions(Some(dir.path()))
                .await
                .unwrap()
                .is_empty()
        );
    }

    /// Always answers with a final text reply, so a turn completes in one
    /// LLM call without touching the network.
    struct EndTurnLlm;

    #[async_trait::async_trait]
    impl LlmClient for EndTurnLlm {
        async fn send(
            &self,
            _messages: &[Message],
            _tools: &[crate::core::models::Tool],
        ) -> Result<crate::core::models::Choice> {
            Ok(crate::core::models::Choice {
                message: Message::assistant("ok"),
                finish_reason: Some(crate::core::models::FinishReason::Stop),
                usage: None,
            })
        }
    }

    /// Never answers, so a turn stays in flight until it's cancelled.
    struct HangingLlm;

    #[async_trait::async_trait]
    impl LlmClient for HangingLlm {
        async fn send(
            &self,
            _messages: &[Message],
            _tools: &[crate::core::models::Tool],
        ) -> Result<crate::core::models::Choice> {
            std::future::pending().await
        }
    }

    // `shutdown` cancels a turn in flight and returns once it has ended,
    // with its write lease released.
    #[tokio::test]
    async fn shutdown_ends_live_turns_and_releases_their_leases() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("system.md"), "You are a test agent.").unwrap();
        let mut state = sample_state(dir.path()).await;
        state.llm = Arc::new(HangingLlm);
        let state = Arc::new(state);
        let session_id = state
            .new_session(None, vec![], dir.path().to_path_buf())
            .await
            .unwrap();
        let lockfile = dir
            .path()
            .join("history")
            .join(format!("{session_id}.lock"));

        let turn = tokio::spawn({
            let state = state.clone();
            let session_id = session_id.clone();
            async move { run_turn(&state, &session_id).await }
        });
        tokio::time::timeout(Duration::from_secs(5), async {
            while !lockfile.exists() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("the turn took its lease");

        tokio::time::timeout(
            Duration::from_secs(5),
            state.shutdown(Duration::from_secs(5)),
        )
        .await
        .expect("shutdown returned once the turn ended");
        assert!(!lockfile.exists());
        turn.await.unwrap();
    }

    /// The session's meta file, message log and lockfile under `dir`.
    fn session_files(dir: &std::path::Path, session_id: &str) -> [std::path::PathBuf; 3] {
        let history = dir.join("history");
        ["json", "jsonl", "lock"].map(|ext| history.join(format!("{session_id}.{ext}")))
    }

    // A turn that doesn't end within the grace leaves the session on disk.
    #[tokio::test]
    async fn delete_session_is_busy_if_the_turn_does_not_end_in_time() {
        let dir = tempdir().unwrap();
        std::fs::write(dir.path().join("system.md"), "You are a test agent.").unwrap();
        let mut state = sample_state(dir.path()).await;
        state.llm = Arc::new(EndTurnLlm);
        let session_id = state
            .new_session(None, vec![], dir.path().to_path_buf())
            .await
            .unwrap();
        run_turn(&state, &session_id).await;
        // Stands in for a turn that ignores cancellation.
        let held = state.sessions.read().await[&session_id]
            .prompt_lock
            .clone()
            .lock_owned()
            .await;
        let [meta, log, _] = session_files(dir.path(), &session_id);

        // A retry waits for the turn again rather than deleting under it.
        for _ in 0..2 {
            let err = state
                .delete_session(&session_id, Duration::from_millis(50))
                .await
                .unwrap_err();
            assert!(matches!(err, Error::SessionBusy { .. }), "{err}");
            assert!(meta.exists() && log.exists());
            assert!(state.sessions.read().await.contains_key(&session_id));
        }

        drop(held);
        state
            .delete_session(&session_id, Duration::from_millis(50))
            .await
            .unwrap();
        assert!(!meta.exists() && !log.exists());
        assert!(!state.sessions.read().await.contains_key(&session_id));
    }

    /// Runs one "hi" turn on `session_id`, allowing every tool call.
    async fn run_turn(state: &AgentState, session_id: &str) {
        state
            .prompt(
                session_id,
                vec![ContentBlock::from("hi")],
                Arc::new(crate::core::permission::AllowAll),
                Arc::new(crate::core::client_io::NoClientIo),
                Arc::new(crate::core::interaction::NoInteraction),
                |_| {},
            )
            .await
            .unwrap();
    }

    /// A state answering every turn with `EndTurnLlm`, plus a fresh session.
    async fn state_with_session(dir: &std::path::Path) -> (AgentState, String) {
        std::fs::write(dir.join("system.md"), "You are a test agent.").unwrap();
        let mut state = sample_state(dir).await;
        state.llm = Arc::new(EndTurnLlm);
        let session_id = state
            .new_session(None, vec![], dir.to_path_buf())
            .await
            .unwrap();
        (state, session_id)
    }

    // If an append fails, the end of the turn rewrites the whole log from
    // memory, so the history still ends up complete.
    #[cfg(unix)]
    #[tokio::test]
    async fn failed_append_falls_back_to_a_full_rewrite() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().unwrap();
        let (state, session_id) = state_with_session(dir.path()).await;
        let log = dir
            .path()
            .join("history")
            .join(format!("{session_id}.jsonl"));

        run_turn(&state, &session_id).await;
        // Appends open the log for writing, so they now fail; the rewrite
        // replaces the file through its (still writable) directory.
        std::fs::set_permissions(&log, std::fs::Permissions::from_mode(0o444)).unwrap();
        run_turn(&state, &session_id).await;

        let uuid = Uuid::parse_str(&session_id).unwrap();
        let saved = state.memory.history.load_conversation(&uuid).unwrap();
        let texts: Vec<_> = saved.messages.iter().filter_map(Message::text).collect();
        assert_eq!(texts, ["hi", "ok", "hi", "ok"]);
    }

    /// Makes the message log writable again, then replies "ok": a write
    /// failure that clears up partway through a turn.
    #[cfg(unix)]
    struct RestoreLogPermissionsLlm(std::path::PathBuf);

    #[cfg(unix)]
    #[async_trait::async_trait]
    impl LlmClient for RestoreLogPermissionsLlm {
        async fn send(
            &self,
            messages: &[Message],
            tools: &[crate::core::models::Tool],
        ) -> Result<crate::core::models::Choice> {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&self.0, std::fs::Permissions::from_mode(0o644)).unwrap();
            EndTurnLlm.send(messages, tools).await
        }
    }

    // After one failed write nothing more is appended. Here the user
    // message's append fails but the reply's would succeed; appending it
    // would leave a gap the end-of-turn rewrite can't repair.
    #[cfg(unix)]
    #[tokio::test]
    async fn a_transient_write_failure_still_ends_with_a_complete_log() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempdir().unwrap();
        let (mut state, session_id) = state_with_session(dir.path()).await;
        let log = dir
            .path()
            .join("history")
            .join(format!("{session_id}.jsonl"));

        run_turn(&state, &session_id).await;
        std::fs::set_permissions(&log, std::fs::Permissions::from_mode(0o444)).unwrap();
        state.llm = Arc::new(RestoreLogPermissionsLlm(log.clone()));
        run_turn(&state, &session_id).await;

        let uuid = Uuid::parse_str(&session_id).unwrap();
        let saved = state.memory.history.load_conversation(&uuid).unwrap();
        let texts: Vec<_> = saved.messages.iter().filter_map(Message::text).collect();
        assert_eq!(texts, ["hi", "ok", "hi", "ok"]);
    }
}
