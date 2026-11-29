//! Skills a session pins and changes mid-session, and on-demand skills: the
//! catalog in the system prompt and the `skill` tool.

use serde_json::json;

use crate::common::bin::Acp;
use crate::common::{Env, Kind, text, tool};

/// A default skill `base`, and `extra` and `plain` to pin.
async fn pinning_env() -> Env {
    let env = Env::with(Kind::OpenAi, "default_skills = [\"base\"]").await;
    skill(
        &env,
        "base/SKILL.md",
        "---\nname: base\ndescription: BASE-DESC\n---\nBASE-BODY",
    );
    skill(
        &env,
        "extra.md",
        "---\ndescription: EXTRA-DESC\n---\nEXTRA-BODY",
    );
    skill(&env, "plain.md", "PLAIN-BODY");
    env
}

/// The system message of the last request.
fn last_system(env: &Env) -> String {
    env.llm.last()["messages"][0]["content"].to_string()
}

#[tokio::test]
async fn pinned_skills_change_mid_session_and_are_saved() {
    let env = pinning_env().await;
    env.script([text("a"), text("b"), text("c")]);
    let client = env.client().await;
    let session = client
        .new_session()
        .skills(vec!["plain".into()])
        .cwd(&env.work)
        .start()
        .await
        .unwrap();
    let pinned = |list: &[&str]| list.iter().map(|s| s.to_string()).collect::<Vec<_>>();
    assert_eq!(
        session.settings().await.unwrap().skills,
        pinned(&["base", "plain"])
    );

    // Unpinning a default before the first turn sticks.
    assert_eq!(
        session.remove_skill("base").await.unwrap(),
        pinned(&["plain"])
    );
    assert!(session.remove_skill("base").await.is_err());
    assert!(session.add_skill("missing").await.is_err());
    assert!(session.set_skills(vec!["../plain".into()]).await.is_err());
    assert_eq!(
        session.add_skill("extra").await.unwrap(),
        pinned(&["plain", "extra"])
    );
    assert_eq!(
        session.add_skill("extra").await.unwrap(),
        pinned(&["plain", "extra"])
    );

    session.prompt("one", |_| {}).await.unwrap();
    let system = last_system(&env);
    assert!(
        system.contains("PLAIN-BODY")
            && system.contains("EXTRA-BODY")
            && !system.contains("BASE-BODY")
            && system.contains("- base: BASE-DESC")
            && !system.contains("EXTRA-DESC"),
        "{system}"
    );

    assert_eq!(
        session.remove_skill("plain").await.unwrap(),
        pinned(&["extra"])
    );
    session.prompt("two", |_| {}).await.unwrap();
    assert!(!last_system(&env).contains("PLAIN-BODY"));

    // The list is saved with each turn, so a resume picks it up.
    let other = env.client().await;
    let (resumed, _) = other
        .resume_session(session.id(), env.work.clone())
        .await
        .unwrap();
    assert_eq!(resumed.settings().await.unwrap().skills, pinned(&["extra"]));
    resumed.prompt("three", |_| {}).await.unwrap();
    let system = last_system(&env);
    assert!(
        system.contains("EXTRA-BODY") && !system.contains("BASE-BODY"),
        "{system}"
    );

    // A pinned skill deleted since doesn't block other changes.
    std::fs::remove_file(env.data().join("skills/extra.md")).unwrap();
    assert_eq!(
        resumed.add_skill("plain").await.unwrap(),
        pinned(&["extra", "plain"])
    );
}

#[tokio::test]
async fn acp_clients_see_and_set_pinned_skills() {
    let env = pinning_env().await;
    env.script([text("a")]);
    let mut acp = Acp::stdio(&env).await;
    let created = acp
        .call(
            "session/new",
            json!({"cwd": env.work, "mcpServers": [], "_meta": {"skills": ["plain"]}}),
        )
        .await
        .unwrap();
    assert_eq!(created["_meta"]["skills"], json!(["base", "plain"]));
    let id = created["sessionId"].as_str().unwrap().to_string();

    let set = |skills: serde_json::Value| json!({"sessionId": id, "skills": skills});
    assert_eq!(
        acp.call("_openheim/set_skills", set(json!(["extra", "extra"])))
            .await
            .unwrap(),
        json!({"skills": ["extra"]})
    );
    assert!(
        acp.call("_openheim/set_skills", set(json!(["missing"])))
            .await
            .is_err()
    );
    assert!(
        acp.call(
            "_openheim/set_skills",
            json!({"sessionId": "00000000-0000-0000-0000-000000000000", "skills": []}),
        )
        .await
        .is_err()
    );

    acp.prompt(&id, "go").await;
    let system = last_system(&env);
    assert!(
        system.contains("EXTRA-BODY")
            && !system.contains("PLAIN-BODY")
            && !system.contains("BASE-BODY"),
        "{system}"
    );

    let mut fresh = Acp::stdio(&env).await;
    let loaded = fresh
        .call(
            "session/load",
            json!({"sessionId": id, "cwd": env.work, "mcpServers": []}),
        )
        .await
        .unwrap();
    assert_eq!(loaded["_meta"]["skills"], json!(["extra"]));
}

/// Writes `body` to `rel` under the data directory's `skills/`.
fn skill(env: &Env, rel: &str, body: &str) {
    let path = env.data().join("skills").join(rel);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(path, body).unwrap();
}

#[tokio::test]
async fn the_model_loads_cataloged_skills_and_their_files() {
    let env = Env::with(
        Kind::OpenAi,
        "default_skills = [\"base\"]\nmax_iterations = 20",
    )
    .await;
    skill(
        &env,
        "base/SKILL.md",
        "---\nname: base\ndescription: BASE-DESC\n---\nBASE-BODY",
    );
    skill(
        &env,
        "review/SKILL.md",
        "---\nname: review\ndescription: Reviews\n  diffs.\n---\nREVIEW-BODY",
    );
    skill(&env, "review/reference.md", "REF-CONTENT");
    skill(&env, "review/scripts/check.sh", "echo ok");
    skill(&env, "review/.hidden", "x");
    std::fs::write(env.data().join("skills/review/bin.dat"), [0xff, 0xfe]).unwrap();
    skill(
        &env,
        "tagged.md",
        "---\ndescription: Tagged.\n---\nTAGGED-BODY",
    );
    skill(&env, "plain.md", "PLAIN-BODY");
    std::fs::write(env.data().join("secret.txt"), "SECRET").unwrap();
    std::os::unix::fs::symlink(
        env.data().join("secret.txt"),
        env.data().join("skills/review/leak"),
    )
    .unwrap();
    // One call per reply, so the results come back in this order.
    let calls = [
        json!({"name": "review"}),
        json!({"name": "review", "path": "reference.md"}),
        json!({"name": "plain"}),
        json!({"name": "base"}),
        json!({"name": "review", "path": "../tagged.md"}),
        json!({"name": "review", "path": "/etc/hosts"}),
        json!({"name": "review", "path": "leak"}),
        json!({"name": "review", "path": "scripts"}),
        json!({"name": "review", "path": "bin.dat"}),
        json!({"name": "tagged", "path": "x.md"}),
        json!({"name": "missing"}),
    ];
    env.script(
        calls
            .into_iter()
            .map(|args| tool("skill", args))
            .chain([text("done")]),
    );
    let session = env.session().await;
    let turn = session.say("go").await;

    let first = &env.llm.requests()[0].body;
    let system = first["messages"][0]["content"].to_string();
    assert!(
        system.contains("BASE-BODY")
            && system.contains("- review: Reviews diffs.")
            && system.contains("- tagged: Tagged."),
        "{system}"
    );
    for absent in [
        "REVIEW-BODY",
        "BASE-DESC",
        "- base",
        "- plain",
        "PLAIN-BODY",
    ] {
        assert!(!system.contains(absent), "{absent} in {system}");
    }

    let results = turn.results();
    assert_eq!(results.len(), 11, "{results:?}");
    let ok = |i: usize| {
        let (_, result, is_error) = &results[i];
        assert!(!is_error, "call {i} failed: {result}");
        result.as_str()
    };
    let review = ok(0);
    let folder = env.data().join("skills/review").canonicalize().unwrap();
    assert!(
        review.contains("REVIEW-BODY")
            && review.contains(&folder.display().to_string())
            && review.contains("- reference.md")
            && review.contains("- scripts/check.sh"),
        "{review}"
    );
    assert!(
        !review.contains(".hidden")
            && !review.contains("- leak")
            && !review.contains("- SKILL.md")
            && !review.contains("Reviews"),
        "{review}"
    );
    assert_eq!(ok(1), "REF-CONTENT");
    assert!(ok(2).contains("PLAIN-BODY") && !ok(2).contains("Skill folder"));
    assert!(ok(3).contains("BASE-BODY"));
    for (i, (_, result, is_error)) in results.iter().enumerate().skip(4) {
        assert!(is_error, "call {i} succeeded: {result}");
        assert!(!result.contains("SECRET"), "{result}");
    }
}

#[tokio::test]
async fn the_catalog_tracks_skills_installed_mid_session() {
    let env = Env::new().await;
    env.script([text("a"), text("b")]);
    let session = env.session().await;
    session.say("one").await;
    assert!(
        !env.llm.last()["messages"]
            .to_string()
            .contains("available but not loaded")
    );

    skill(
        &env,
        "fresh/SKILL.md",
        "---\nname: fresh\ndescription: Added later.\n---\nx",
    );
    session.say("two").await;
    let system = env.llm.last()["messages"][0].to_string();
    assert!(system.contains("- fresh: Added later."), "{system}");
}

#[tokio::test]
async fn plan_mode_can_load_skills() {
    let env = Env::new().await;
    skill(
        &env,
        "review/SKILL.md",
        "---\nname: review\ndescription: d\n---\nREVIEW-BODY",
    );
    env.script([tool("skill", json!({"name": "review"})), text("done")]);
    let session = env.session().await;
    session
        .handle
        .set_mode(openheim::AgentMode::Plan)
        .await
        .unwrap();
    let turn = session.say("go").await;
    assert!(turn.ok_result().contains("REVIEW-BODY"));
}

#[tokio::test]
async fn subagents_see_the_catalog_but_not_the_parents_pinned_skills() {
    let env = pinning_env().await;
    let delegate = |args: serde_json::Value| tool("delegate_task", args);
    env.script([
        delegate(json!({"system_prompt": "You are SUB-A.", "task": "t"})),
        tool("skill", json!({"name": "extra"})),
        text("A"),
        delegate(json!({"system_prompt": "You are SUB-B.", "task": "t", "tools": ["read_file"]})),
        text("B"),
        text("done"),
    ]);
    env.session().await.say("go").await;

    let requests = env.llm.requests();
    // The subagent's next call carries its `skill` result.
    let sub_a_after = requests[2].body["messages"].to_string();
    assert!(sub_a_after.contains("EXTRA-BODY"), "{sub_a_after}");
    let parent = requests[0].body["messages"][0].to_string();
    assert!(parent.contains("BASE-BODY"), "{parent}");
    let sub_a = requests[1].body["messages"][0].to_string();
    assert!(
        sub_a.contains("SUB-A")
            && sub_a.contains("- base: BASE-DESC")
            && sub_a.contains("- extra: EXTRA-DESC")
            && !sub_a.contains("BASE-BODY"),
        "{sub_a}"
    );
    let sub_b = requests[4].body["messages"][0].to_string();
    assert!(
        sub_b.contains("SUB-B") && !sub_b.contains("available but not loaded"),
        "{sub_b}"
    );
}

/// A folder skill `gen` with a script that echoes its argument.
fn script_skill(env: &Env) {
    skill(
        env,
        "gen/SKILL.md",
        "---\nname: gen\ndescription: Generates.\n---\nRun scripts/hello.sh <word>.",
    );
    skill(env, "gen/scripts/hello.sh", "echo \"SCRIPT-RAN-$1\"");
}

#[tokio::test]
async fn the_model_runs_a_skill_script_by_its_full_path() {
    let env = Env::with(Kind::OpenAi, "allow_shell = true").await;
    script_skill(&env);
    let script = env
        .data()
        .join("skills/gen/scripts/hello.sh")
        .canonicalize()
        .unwrap();
    env.script([
        tool("skill", json!({"name": "gen"})),
        tool(
            "execute_command",
            json!({"command": format!("sh {} ok", script.display())}),
        ),
        text("done"),
    ]);
    let results = env.session().await.say("go").await.results();
    assert_eq!(results.len(), 2, "{results:?}");
    let (_, loaded, _) = &results[0];
    assert!(
        loaded.contains("- scripts/hello.sh") && loaded.contains("`execute_command`"),
        "{loaded}"
    );
    let (_, ran, is_error) = &results[1];
    assert!(!is_error && ran.contains("SCRIPT-RAN-ok"), "{ran}");
}

#[tokio::test]
async fn without_a_shell_the_skill_says_its_scripts_cannot_run() {
    let env = Env::new().await;
    script_skill(&env);
    let loaded = env.ok("skill", json!({"name": "gen"})).await;
    assert!(
        loaded.contains("Running commands is disabled") && !loaded.contains("`execute_command`"),
        "{loaded}"
    );
}
