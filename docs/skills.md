# Skills & Agent Identity

This document covers two related concepts:

- **System identity** (`~/.openheim/system.md`) — the agent's base character, loaded on every session.
- **Skills** (`~/.openheim/skills/`) — domain-specific instructions, pinned to a session or loaded by the model when a task needs them.

---

## Agent Identity (`system.md`)

`~/.openheim/system.md` defines who the agent is. It is read on every turn; without it, openheim uses the same default identity `openheim init` writes.

Run `openheim init` to create it, then edit it to match how you want the agent to behave:

```markdown
You are a senior software engineer specialising in Rust and distributed systems.
You write clean, idiomatic code and prefer simple solutions over clever ones.
Ask clarifying questions before making large changes.
```

The identity is placed at the top of the system message, before any skills.

---

## Skills

Skills inject domain-specific instructions into the system prompt. They let you shape the agent's behaviour — tone, domain expertise, constraints, output format — without touching code or configuration.

### Where skills live

Skills are stored in `~/.openheim/skills/`, either as a folder or as a single file:

```
~/.openheim/skills/
├── pdf-forms/
│   ├── SKILL.md          # frontmatter + instructions
│   ├── reference.md      # any other files the skill needs
│   └── scripts/fill.py
├── rust.md
└── concise.md
```

- **Folder skill** — `<name>/SKILL.md`, the [Agent Skills](https://agentskills.io) format, so skills written for other agents work unchanged. Other files in the folder are left alone.
- **Single-file skill** — `<name>.md`.

The folder name, or the file name without `.md`, is the skill name. A name can't be both a folder and a file: such a skill doesn't load and isn't listed. Names are case-sensitive. Use hyphens or underscores rather than spaces: a name with a space loads, but the TUI's `:skill add` can't take it. Names must be a single path component: `/`, `\`, and `..` are rejected, and a skill must resolve inside the skills directory (a symlink pointing elsewhere is refused). Skill names come from config, the CLI, and remote ACP clients, so they are validated as untrusted input.

### Frontmatter

A skill may start with a YAML block between `---` lines:

```markdown
---
name: pdf-forms
description: Fills in PDF forms. Use when the user asks to complete a PDF form.
---
To fill a form, …
```

| Field | Folder skill | Single-file skill |
|---|---|---|
| `name` | Required; must match the folder name | Optional; must match the file name if set |
| `description` | Required | Optional |

Other fields (`license`, `metadata`, …) are ignored. The frontmatter is not sent to the model; only the instructions after it are. A skill whose frontmatter is invalid or misses a required field doesn't load, and is left out of the listing with a warning in the log.

The `description` is what the model reads to decide when to load a skill on demand, so say what the skill does and when to use it.

---

## Pinned and on-demand skills

A skill reaches the model in one of two ways:

- **Pinned** — the skills pinned to a session: it starts with [`default_skills` and its per-session skills](#enabling-skills), and the list can be [changed mid-session](#changing-pinned-skills-mid-session). Their full instructions are in the system message on every call.
- **On demand** — every other installed skill with a `description`. The system message lists only its name and description (the catalog); when a task matches, the model calls the `skill` tool to load the instructions. A single-file skill without a description can be pinned but isn't offered on demand.

The catalog is rebuilt on every call, so a skill installed mid-session is offered from the next turn. A skill the model loaded stays in the conversation as a tool result.

### The `skill` tool

It takes a skill `name` and an optional `path`:

- Without `path` it returns the skill's instructions. For a folder skill it also returns the folder's absolute path and the files in it (hidden files are skipped; up to 4 levels deep and 200 files).
- With `path` it returns that file from the skill's folder, as text (up to 256 KiB). The path must be relative to the folder, without `..`, and must resolve inside it, so a symlink pointing out of the folder is refused.

Skill files are read from the skills directory, not through the work directory sandbox, so the tool works wherever the session's `work_dir` is. It is read-only, never asks for approval, and is available in Plan mode. It works on pinned skills too.

### Scripts

A folder skill can ship scripts (`scripts/fill.py`, say) for the model to run instead of writing the code itself. Loading the skill gives the model the folder's absolute path, and the model runs a script with `execute_command` by its full path, e.g. `python3 ~/.openheim/skills/pdf-forms/scripts/fill.py form.pdf`. Only the script's output enters the conversation, not its source.

- Scripts need [`allow_shell = true`](configuration.md). Without it, loading the skill tells the model its scripts can't run.
- Plan mode can't run them either, as it offers no `execute_command`.
- A script runs like any other command: in the session's working directory, through the permission prompt unless `execute_command` is in `always_allowed_tools`, and without an OS-level sandbox. Install only skills whose scripts you trust.
- The model picks the interpreter from the instructions or the file extension, so a script doesn't need its executable bit set.

### Subagents

[Subagents](subagents.md) don't get the parent's identity or pinned skills. A subagent that has the `skill` tool (every one, unless its `tools` allowlist leaves it out) is shown the catalog of every skill with a description, and loads them the same way.

---

## How the system message is assembled

When a session has an identity, pinned skills, or skills to offer on demand, the LLM receives a single system message structured like this:

```
You are a general purpose multiprovider LLM agent.

---

The user has given you the following identity:

<system.md content>

---

These are the skills you have mastered:

### rust

<rust.md content>

---

### tdd

<tdd.md content>

---

These skills are available but not loaded. When a task matches a skill's description, call the `skill` tool with its name to load its instructions, then follow them:

- pdf-forms: Fills in PDF forms. Use when the user asks to complete a PDF form.
```

The system message is reconstructed on every LLM call in the session, so it is always present regardless of how long the conversation runs.

---

## Writing a skill

A skill's instructions are plain Markdown. Write it as instructions to the model — directive sentences work better than descriptive ones.

**Good:**
```markdown
You are an expert in systems programming with deep knowledge of Rust and C.

- Always check for integer overflow in arithmetic operations.
- Prefer stack allocation over heap allocation where possible.
- When suggesting unsafe code, explain exactly why it is safe.
- Output code in fenced blocks with the language tag set.
```

**Less effective:**
```markdown
This skill is about systems programming. The assistant knows Rust and C.
```

### Tips

- **Be specific about output format.** If you want JSON, say so. If you want short answers, say so.
- **State constraints explicitly.** "Never use `unwrap()` in library code" is more useful than "write safe code".
- **Keep each skill focused.** Compose narrow skills rather than writing one mega-skill. A `rust.md` + `tdd.md` combo is easier to maintain and reuse than a single `rust-with-tdd.md`.
- **Write the description for the model.** It's all the model sees of an unpinned skill, so name the task and when to use it: "Fills in PDF forms. Use when the user asks to complete a PDF form."
- **Keep `SKILL.md` short and point to the rest.** Put long references in other files in the folder and say when to read them ("for field types, read `reference.md`"); the model loads them only when needed.
- **Test with `openheim run`.** Quickly validate a skill's effect: `openheim run --skills rust "What is the idiomatic way to handle errors in Rust?"`

---

## Enabling skills

These pin skills to a session. Skills you don't pin are still offered [on demand](#pinned-and-on-demand-skills).

### Default skills (loaded every session)

Set `default_skills` in `~/.openheim/config.toml` to load skills automatically in every new session — no `--skills` flag needed:

```toml
default_skills = ["rules", "concise"]
```

A new session pins the default skills followed by its per-session skills, deduplicated. After that the defaults are pinned like any other skill, so a session can unpin them (see [Changing pinned skills mid-session](#changing-pinned-skills-mid-session)).

A session can't be started with a skill that doesn't exist: `--skills`, `SessionBuilder::skills`, and ACP `session/new` fail with a "not found" error. A saved session keeps its pinned list; if one of those skills is later deleted or renamed, the session still works and that skill is left out (with a warning in the log).

### Per-session via CLI

Pass `--skills` as a comma-separated list of skill names:

```bash
openheim --skills rust,tdd
openheim run --skills concise "Summarise the project structure"
```

### Via the Rust library

Pass skill names when creating a session:

```rust
let session = client
    .new_session()
    .skills(vec!["rust".into(), "tdd".into()])
    .start()
    .await?;
```

Skills are persisted in the conversation metadata (`ConversationMeta.skills`), so they are restored when you resume a session with `resume_session` (or an ACP client's `session/load`).

### Changing pinned skills mid-session

A live session's pinned skills can be changed at any time. The next turn uses the new list, and saves it with the conversation, so a change made after the last turn is lost if the session isn't prompted again before it is resumed elsewhere.

| Front-end | How |
|---|---|
| TUI | `:skill add <name>`, `:skill rm <name>`; `:skills` marks the pinned ones with `●` |
| Rust library | `session.add_skill(name)`, `session.remove_skill(name)`, `session.set_skills(list)`; the current list is `session.settings().await?.skills` |
| ACP | the `_openheim/set_skills` request ([api.md](api.md#329-pinned-skills-_openheimset_skills)) |

Adding a skill that doesn't exist fails, the same as at session start; adding one that's already pinned does nothing, and removing one that isn't pinned fails. A pinned skill that has since been deleted from disk doesn't block other changes. Instructions the model already loaded with the `skill` tool stay in the conversation as a tool result; unpinning doesn't remove them.

---

## Listing available skills

```bash
# API (REST when running openheim serve)
curl http://localhost:1217/api/skills
# → [{"name":"concise","description":null},{"name":"pdf-forms","description":"Fills in PDF forms. …"}]
```

Via the Rust library, as `SkillInfo { name, description }`:

```rust
let skills = client.skills()?;
```

In the TUI, `:skills` lists them with their descriptions.

---

## Example files

### `~/.openheim/system.md`

```markdown
You are a pragmatic software engineer who writes clean, well-tested code.
You prefer simple solutions and always consider the maintenance burden of your suggestions.
When you are uncertain, say so rather than guessing.
```

### `~/.openheim/skills/pdf-forms/SKILL.md`

```markdown
---
name: pdf-forms
description: Fills in PDF forms. Use when the user asks to complete a PDF form.
---
To fill a form:

1. List its fields: `python3 scripts/fields.py <form.pdf>` (path relative to this skill's folder).
2. Ask the user for any values you don't have.
3. Write them in: `python3 scripts/fill.py <form.pdf> <values.json> <out.pdf>`.

For field types and validation rules, read `reference.md`.
```

### `~/.openheim/skills/concise.md`

```markdown
Be concise. Answer in as few words as possible without omitting essential information.
Do not add closing summaries or sign-offs. Stop as soon as the answer is complete.
```

### `~/.openheim/skills/rust.md`

```markdown
You are an expert Rust programmer targeting Rust 2024 edition.

- Prefer `?` over `unwrap()` in all non-test code.
- Use `thiserror` for library errors and `anyhow` for application errors.
- Avoid unnecessary heap allocation; prefer iterators over collecting into `Vec` when the result is immediately consumed.
- When writing async code, use `tokio` and annotate blocking calls with `spawn_blocking`.
- Always include `#[must_use]` on types and functions where ignoring the return value is a likely mistake.
```

### `~/.openheim/skills/security-review.md`

```markdown
You are performing a security review. For every code change you analyse:

1. Check for injection vulnerabilities (SQL, shell, path traversal).
2. Check for insecure defaults (plaintext secrets, world-readable files).
3. Check for missing input validation at trust boundaries.
4. If you find no issues, say so explicitly rather than staying silent.

Output findings as a numbered list. For each finding include: severity (critical/high/medium/low), location, and a one-sentence remediation.
```
