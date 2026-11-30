use crate::error::{Error, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::{Component, Path, PathBuf};

/// Checks that `name` is safe to interpolate into a skills-directory path.
/// Skill names are untrusted input — they arrive from remote ACP clients
/// (`session/new` `_meta.skills`), from `default_skills` in the config file,
/// and from persisted conversation metadata — so a name must be exactly one
/// normal path component. This rejects `""`, `.`/`..`, any `/` or `\`
/// separator (platform-specific parsing), Windows drive prefixes (`C:evil`),
/// and any `..` substring.
fn validate_skill_name(name: &str) -> Result<()> {
    let mut components = Path::new(name).components();
    let is_single_normal_component =
        matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none();
    if !is_single_normal_component || name.contains("..") || name.contains('\0') {
        return Err(Error::NotFound(format!(
            "Invalid skill name '{name}': must be a single path component without '..'"
        )));
    }
    Ok(())
}

/// The file inside a skill folder that holds its frontmatter and instructions.
const SKILL_FILE: &str = "SKILL.md";

/// An installed skill, as listed by [`crate::OpenheimClient::skills`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct SkillInfo {
    /// The skill's name: its folder name, or its file name without `.md`.
    pub name: String,
    /// What the skill is for, from its frontmatter. Always set for a folder
    /// skill; optional for a single-file one.
    pub description: Option<String>,
}

/// The YAML frontmatter fields openheim reads. Other fields of the Agent
/// Skills format (`license`, `metadata`, …) are accepted and ignored.
#[derive(Debug, Default, Deserialize)]
struct Frontmatter {
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    description: Option<String>,
}

/// A skill read from disk: its listing entry and its instructions with the
/// frontmatter removed.
pub(crate) struct Skill {
    pub info: SkillInfo,
    pub body: String,
    /// The canonical skill folder; `None` for a single-file skill.
    pub root: Option<PathBuf>,
}

/// The most files [`SkillsManager::skill_files`] lists.
const MAX_LISTED_FILES: usize = 200;
/// How many folders deep [`SkillsManager::skill_files`] looks.
const MAX_LIST_DEPTH: usize = 4;
/// The largest file [`SkillsManager::read_skill_file`] returns.
const MAX_SKILL_FILE_BYTES: u64 = 256 * 1024;

/// Splits a leading `---`-delimited YAML block from `content`, returning
/// `(frontmatter, body)`. Content that doesn't start with a `---` line has no
/// frontmatter; one that opens a block without closing it is an error.
fn split_frontmatter(content: &str) -> Result<(Option<&str>, &str)> {
    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let Some(rest) = content
        .strip_prefix("---")
        .and_then(|r| r.strip_prefix('\n').or_else(|| r.strip_prefix("\r\n")))
    else {
        return Ok((None, content));
    };
    let mut offset = 0;
    for line in rest.split_inclusive('\n') {
        if line.trim_end_matches(['\r', '\n']) == "---" {
            let body = rest[offset + line.len()..].trim_start_matches(['\r', '\n']);
            return Ok((Some(&rest[..offset]), body));
        }
        offset += line.len();
    }
    Err(Error::ParseError(
        "frontmatter opened with '---' is never closed".to_string(),
    ))
}

fn parse_frontmatter(yaml: Option<&str>) -> Result<Frontmatter> {
    match yaml {
        Some(yaml) if !yaml.trim().is_empty() => serde_saphyr::from_str(yaml)
            .map_err(|e| Error::ParseError(format!("invalid frontmatter: {e}"))),
        _ => Ok(Frontmatter::default()),
    }
}

/// Manages the skills stored in `~/.openheim/skills/`.
///
/// A skill is either a folder, `{name}/SKILL.md`, which may hold other files
/// next to it, or a single Markdown file, `{name}.md`. Either may start with
/// YAML frontmatter; a folder skill's must give `name` (matching the folder)
/// and `description`. The instructions after the frontmatter are added to the
/// system message (see [`crate::memory::prompt::PromptBuilder::add_skill`]).
///
/// # Example skill: `~/.openheim/skills/rust/SKILL.md`
///
/// ```markdown
/// ---
/// name: rust
/// description: Idiomatic Rust guidelines. Use when writing or reviewing Rust.
/// ---
/// You are an expert Rust programmer. Always prefer idiomatic Rust.
/// Avoid unsafe code unless strictly necessary.
/// ```
#[derive(Clone)]
pub struct SkillsManager {
    skills_dir: PathBuf,
}

impl SkillsManager {
    /// Loads the instructions of a single skill by name, without its
    /// frontmatter.
    ///
    /// Fails if the skill doesn't exist, the name is invalid (see
    /// `validate_skill_name`), both `{name}/` and `{name}.md` exist, the
    /// frontmatter is invalid, or a symlink points it outside the skills
    /// directory.
    pub fn load_skill(&self, name: &str) -> Result<String> {
        Ok(self.load(name)?.body)
    }

    /// Loads multiple skills by name, returning `(name, content)` pairs in the same order.
    ///
    /// Returns an error on the first skill that fails to load.
    pub fn load_skills(&self, names: &[String]) -> Result<Vec<(String, String)>> {
        let mut skills = Vec::new();
        for name in names {
            let content = self.load_skill(name)?;
            skills.push((name.clone(), content));
        }
        Ok(skills)
    }

    /// Returns every loadable skill, sorted by name.
    ///
    /// A candidate that fails to load (invalid frontmatter, both layouts
    /// present, a symlink out of the directory) is skipped with a warning,
    /// so every skill returned is loadable.
    pub fn list_skills(&self) -> Result<Vec<SkillInfo>> {
        let mut names = BTreeSet::new();
        for entry in std::fs::read_dir(&self.skills_dir)? {
            let path = entry?.path();
            let candidate = if path.join(SKILL_FILE).is_file() {
                path.file_name().and_then(|s| s.to_str())
            } else if path.extension().and_then(|e| e.to_str()) == Some("md") {
                path.file_stem().and_then(|s| s.to_str())
            } else {
                None
            };
            if let Some(name) = candidate
                && validate_skill_name(name).is_ok()
            {
                names.insert(name.to_string());
            }
        }
        let mut skills = Vec::new();
        for name in names {
            match self.load(&name) {
                Ok(skill) => skills.push(skill.info),
                Err(e) => tracing::warn!(skill = %name, "skipping skill: {e}"),
            }
        }
        Ok(skills)
    }

    /// Creates a `SkillsManager` backed by a caller-chosen directory, e.g.
    /// for an injected `AppConfig::data_dir` or in tests. Does not create
    /// the directory; the caller is responsible for it existing.
    pub fn with_dir(dir: PathBuf) -> Self {
        Self { skills_dir: dir }
    }

    /// The skills that can be loaded on demand: every loadable skill with a
    /// description that isn't in `pinned`, sorted by name.
    pub(crate) fn catalog(&self, pinned: &[String]) -> Result<Vec<SkillInfo>> {
        let mut skills = self.list_skills()?;
        skills.retain(|s| s.description.is_some() && !pinned.contains(&s.name));
        Ok(skills)
    }

    /// Reads `rel`, a path relative to folder skill `name`, as text.
    ///
    /// Fails for a single-file skill, an absolute path or one with `..`, a
    /// path that resolves (through a symlink) outside the skill's folder, a
    /// directory, a file over 256 KiB, or one that isn't UTF-8.
    pub(crate) fn read_skill_file(&self, name: &str, rel: &str) -> Result<String> {
        let Some(root) = self.load(name)?.root else {
            return Err(Error::InvalidArgument(format!(
                "Skill '{name}' is a single file and has no other files"
            )));
        };
        let rel_path = Path::new(rel);
        if rel.is_empty()
            || !rel_path
                .components()
                .all(|c| matches!(c, Component::Normal(_) | Component::CurDir))
        {
            return Err(Error::InvalidArgument(format!(
                "Invalid path '{rel}': give a path relative to the skill's folder, without '..'"
            )));
        }
        let path = root.join(rel_path);
        let canonical = path
            .canonicalize()
            .map_err(|e| Error::NotFound(format!("Skill '{name}' has no file '{rel}': {e}")))?;
        if !canonical.starts_with(&root) {
            return Err(Error::InvalidArgument(format!(
                "'{rel}' resolves outside skill '{name}'"
            )));
        }
        let meta = std::fs::metadata(&canonical)?;
        if !meta.is_file() {
            return Err(Error::InvalidArgument(format!(
                "'{rel}' in skill '{name}' is not a file"
            )));
        }
        if meta.len() > MAX_SKILL_FILE_BYTES {
            return Err(Error::InvalidArgument(format!(
                "'{rel}' in skill '{name}' is {} bytes, over the {MAX_SKILL_FILE_BYTES}-byte limit",
                meta.len()
            )));
        }
        let bytes = std::fs::read(&canonical)?;
        String::from_utf8(bytes).map_err(|_| {
            Error::InvalidArgument(format!(
                "'{rel}' in skill '{name}' is not a text file; its full path is {}",
                canonical.display()
            ))
        })
    }

    /// The files in a skill folder other than `SKILL.md`, as sorted paths
    /// relative to `root`: those [`Self::read_skill_file`] can read. Hidden
    /// entries are skipped, symlinked folders aren't followed, a symlink is
    /// listed only if it resolves to a file inside `root`, and the walk stops
    /// at 4 levels and 200 files; the flag says whether it stopped early.
    pub(crate) fn skill_files(root: &Path) -> (Vec<String>, bool) {
        struct Walk<'a> {
            root: &'a Path,
            files: Vec<String>,
            truncated: bool,
        }
        fn walk(dir: &Path, prefix: &str, depth: usize, w: &mut Walk<'_>) {
            let Ok(entries) = std::fs::read_dir(dir) else {
                return;
            };
            let mut entries: Vec<_> = entries.flatten().collect();
            entries.sort_by_key(|e| e.file_name());
            for entry in entries {
                let Some(file_name) = entry.file_name().to_str().map(str::to_string) else {
                    continue;
                };
                if file_name.starts_with('.') || (depth == 0 && file_name == SKILL_FILE) {
                    continue;
                }
                let Ok(kind) = entry.file_type() else {
                    continue;
                };
                if kind.is_symlink()
                    && !entry
                        .path()
                        .canonicalize()
                        .is_ok_and(|target| target.starts_with(w.root) && target.is_file())
                {
                    continue;
                }
                let rel = format!("{prefix}{file_name}");
                if kind.is_dir() {
                    if depth + 1 < MAX_LIST_DEPTH {
                        walk(&entry.path(), &format!("{rel}/"), depth + 1, w);
                    } else {
                        w.truncated = true;
                    }
                } else if w.files.len() < MAX_LISTED_FILES {
                    w.files.push(rel);
                } else {
                    w.truncated = true;
                    return;
                }
            }
        }
        let mut w = Walk {
            root,
            files: Vec::new(),
            truncated: false,
        };
        walk(root, "", 0, &mut w);
        (w.files, w.truncated)
    }

    /// Finds the file holding skill `name`, canonicalized and checked to lie
    /// inside the skills directory, and for a folder skill the canonical
    /// folder.
    fn locate(&self, name: &str) -> Result<(PathBuf, Option<PathBuf>)> {
        validate_skill_name(name)?;
        let folder_file = self.skills_dir.join(name).join(SKILL_FILE);
        let single_file = self.skills_dir.join(format!("{name}.md"));
        let (path, is_folder) = match (folder_file.is_file(), single_file.is_file()) {
            (true, true) => {
                return Err(Error::ConfigError(format!(
                    "Skill '{name}' is defined twice, as {name}/{SKILL_FILE} and {name}.md; remove one"
                )));
            }
            (true, false) => (folder_file, true),
            (false, true) => (single_file, false),
            (false, false) => {
                return Err(Error::NotFound(format!(
                    "Skill '{}' not found in {}",
                    name,
                    self.skills_dir.display()
                )));
            }
        };
        // Both sides are canonicalized: the file to follow symlinks (and
        // read what was checked), the directory because it may sit behind a
        // symlink itself (macOS `/var` → `/private/var`).
        // A folder skill's `SKILL.md` must also stay inside its own folder,
        // the same boundary the `skill` tool reads its other files within.
        let dir_canonical = self.skills_dir.canonicalize().map_err(Error::IoError)?;
        let root = if is_folder {
            Some(self.skills_dir.join(name).canonicalize()?)
        } else {
            None
        };
        let boundary = root.as_deref().unwrap_or(&dir_canonical);
        let canonical = path.canonicalize().map_err(Error::IoError)?;
        if !boundary.starts_with(&dir_canonical) || !canonical.starts_with(boundary) {
            return Err(Error::NotFound(format!(
                "Skill '{}' resolves outside the skills directory",
                name
            )));
        }
        Ok((canonical, root))
    }

    /// Reads and parses skill `name`, checking its frontmatter: its listing
    /// entry, its instructions, and for a folder skill the canonical folder.
    pub(crate) fn load(&self, name: &str) -> Result<Skill> {
        let (path, root) = self.locate(name)?;
        let is_folder = root.is_some();
        let content = std::fs::read_to_string(&path)?;
        let invalid = |reason: String| Error::ParseError(format!("Skill '{name}': {reason}"));
        let (yaml, body) = split_frontmatter(&content).map_err(|e| invalid(e.to_string()))?;
        let meta = parse_frontmatter(yaml).map_err(|e| invalid(e.to_string()))?;

        if is_folder && meta.name.is_none() {
            return Err(invalid(format!("{SKILL_FILE} frontmatter must set `name`")));
        }
        if let Some(declared) = &meta.name
            && declared != name
        {
            return Err(invalid(format!(
                "frontmatter `name: {declared}` doesn't match the skill's name"
            )));
        }
        let description = meta
            .description
            .map(|d| d.trim().to_string())
            .filter(|d| !d.is_empty());
        if is_folder && description.is_none() {
            return Err(invalid(format!(
                "{SKILL_FILE} frontmatter must set `description`"
            )));
        }
        Ok(Skill {
            info: SkillInfo {
                name: name.to_string(),
                description,
            },
            body: body.to_string(),
            root,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_traversal_even_when_target_exists() {
        // Without name validation, `../secret` joined to `<dir>/skills/`
        // would reach `<dir>/secret.md` and return its content.
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("skills")).unwrap();
        std::fs::write(dir.path().join("secret.md"), "TOP SECRET").unwrap();
        let mgr = SkillsManager::with_dir(dir.path().join("skills"));
        let err = mgr.load_skill("../secret").unwrap_err();
        assert!(err.to_string().contains("Invalid skill name"), "{err}");
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlink_escaping_skills_dir() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("skills")).unwrap();
        let outside = dir.path().join("outside.md");
        std::fs::write(&outside, "secret").unwrap();
        std::os::unix::fs::symlink(&outside, dir.path().join("skills/link.md")).unwrap();
        let mgr = SkillsManager::with_dir(dir.path().join("skills"));
        let err = mgr.load_skill("link").unwrap_err();
        assert!(
            err.to_string().contains("outside the skills directory"),
            "{err}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn rejects_skill_folder_symlinked_outside() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("skills")).unwrap();
        std::fs::create_dir(dir.path().join("outside")).unwrap();
        std::fs::write(
            dir.path().join("outside/SKILL.md"),
            "---\nname: link\ndescription: d\n---\nsecret",
        )
        .unwrap();
        std::os::unix::fs::symlink(dir.path().join("outside"), dir.path().join("skills/link"))
            .unwrap();
        let mgr = SkillsManager::with_dir(dir.path().join("skills"));
        let err = mgr.load_skill("link").unwrap_err();
        assert!(
            err.to_string().contains("outside the skills directory"),
            "{err}"
        );
        assert!(mgr.list_skills().unwrap().is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn allows_symlink_inside_skills_dir() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("skills")).unwrap();
        std::fs::write(dir.path().join("skills/real.md"), "real").unwrap();
        std::os::unix::fs::symlink("real.md", dir.path().join("skills/link.md")).unwrap();
        let mgr = SkillsManager::with_dir(dir.path().join("skills"));
        assert_eq!(mgr.load_skill("link").unwrap(), "real");
    }

    #[test]
    fn frontmatter_splits_off_the_body() {
        assert_eq!(split_frontmatter("plain").unwrap(), (None, "plain"));
        assert_eq!(
            split_frontmatter("---\nname: a\n---\n\nbody\n").unwrap(),
            (Some("name: a\n"), "body\n")
        );
        assert_eq!(
            split_frontmatter("\u{feff}---\r\nname: a\r\n---\r\nbody").unwrap(),
            (Some("name: a\r\n"), "body")
        );
        assert_eq!(split_frontmatter("---\n---").unwrap(), (Some(""), ""));
        assert!(split_frontmatter("---\nname: a\nbody").is_err());
    }
}
