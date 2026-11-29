//! On-demand skills: the catalog in the system prompt and the `skill` tool.

use serde_json::json;

use crate::common::{Env, Kind, text, tool};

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
