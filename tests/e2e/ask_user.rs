//! `ask_user` and the user-interaction channel: answers back to the model,
//! bad input, dismissal, nobody to ask, cancellation, Plan mode, subagents,
//! the permission gate staying out of it, and ACP's `_openheim/ask_user`.

use std::sync::{Arc, Mutex};

use openheim::core::interaction::{
    QuestionAnswer, QuestionOutcome, QuestionRequest, UserInteraction,
};
use openheim::core::permission::PermissionDecision;
use openheim::{AgentMode, StopReason};
use serde_json::{Value, json};

use crate::common::bin::Acp;
use crate::common::{Env, Gate, Session, eventually, text, tool};

/// Answers every question with `outcome` (or never, if `None`) and keeps
/// the requests.
struct Asker {
    outcome: Option<QuestionOutcome>,
    asked: Mutex<Vec<QuestionRequest>>,
}

impl Asker {
    fn new(outcome: QuestionOutcome) -> Arc<Self> {
        Arc::new(Self {
            outcome: Some(outcome),
            asked: Mutex::new(vec![]),
        })
    }

    fn hang() -> Arc<Self> {
        Arc::new(Self {
            outcome: None,
            asked: Mutex::new(vec![]),
        })
    }

    fn asked(&self) -> Vec<QuestionRequest> {
        self.asked.lock().unwrap().clone()
    }
}

#[async_trait::async_trait]
impl UserInteraction for Asker {
    async fn ask(&self, request: &QuestionRequest) -> QuestionOutcome {
        self.asked.lock().unwrap().push(request.clone());
        match &self.outcome {
            Some(outcome) => outcome.clone(),
            None => std::future::pending().await,
        }
    }
}

fn asking(session: Session, asker: &Arc<Asker>) -> Session {
    Session {
        handle: session.handle.interaction(asker.clone()),
        ..session
    }
}

fn ask(questions: Value) -> crate::common::Reply {
    tool("ask_user", json!({ "questions": questions }))
}

fn database_question() -> Value {
    json!([{"question": "Which database?", "options": [
        {"label": "Postgres"},
        {"label": "SQLite", "description": "Single file"}
    ]}])
}

#[tokio::test]
async fn answers_reach_the_model_without_asking_the_permission_gate() {
    let env = Env::with(
        crate::common::Kind::OpenAi,
        r#"always_allowed_tools = ["ask_user"]"#,
    )
    .await;
    env.script([
        ask(json!([
            {"question": "Which database?", "options": [
                {"label": "Postgres"},
                {"label": "SQLite", "description": "Single file"}
            ]},
            {"question": "Which features?", "multi_select": true, "options": [
                {"label": "Auth"}, {"label": "Billing"}, {"label": "Search"}
            ]},
            {"question": "Project name?", "multi_select": true},
            {"question": "Anything else?"}
        ])),
        text("thanks"),
    ]);
    let asker = Asker::new(QuestionOutcome::Answered(vec![
        QuestionAnswer::new(["SQLite"], None),
        QuestionAnswer::new(["Auth", "Billing"], Some("and logging".into())),
        QuestionAnswer::new(Vec::<String>::new(), Some("  heim  ".into())),
    ]));
    // Rejects everything it's asked: `ask_user` must never reach it.
    let gate = Gate::new([PermissionDecision::RejectAlways; 4]);
    let session = asking(env.session().await.gate(&gate), &asker);

    let result = session.say("set it up").await.ok_result();

    assert_eq!(
        result,
        "The user answered:\n\n\
         1. Which database?\nAnswer: SQLite\n\n\
         2. Which features?\nAnswer: Auth, Billing; they also wrote: and logging\n\n\
         3. Project name?\nAnswer: heim\n\n\
         4. Anything else?\nAnswer: (no answer)"
    );
    assert!(gate.asked().is_empty(), "{:?}", gate.asked());
    let asked = asker.asked();
    assert_eq!(asked.len(), 1);
    let questions = &asked[0].questions;
    assert_eq!(
        questions[0].options[1].description.as_deref(),
        Some("Single file")
    );
    assert!(questions[1].multi_select);
    // No options, so nothing to pick several of.
    assert!(!questions[2].multi_select);
}

#[tokio::test]
async fn bad_questions_go_back_to_the_model_without_asking() {
    let env = Env::new().await;
    let option = |label: &str| json!({"label": label});
    let cases = [
        (json!([]), "1 to 4 questions"),
        (json!(vec![json!({"question": "q"}); 5]), "got 5"),
        (
            json!([{"question": "q", "options": [option("a")]}]),
            "question 1 has 1 options",
        ),
        (
            json!([{"question": "q", "options": vec![option("a"); 7]}]),
            "has 7 options",
        ),
        (
            json!([{"question": "q"}, {"question": "r", "options": [option("a"), option("a")]}]),
            "question 2 offers the option 'a' twice",
        ),
        (json!([{"question": "  "}]), "failed to parse"),
    ];
    let asker = Asker::new(QuestionOutcome::Dismissed);
    for (questions, expected) in cases {
        env.script([ask(questions), text("ok")]);
        let session = asking(env.session().await, &asker);
        let error = session.say("go").await.err_result();
        assert!(error.contains(expected), "{error}");
    }
    assert!(asker.asked().is_empty());
}

#[tokio::test]
async fn dismissal_and_nobody_to_ask_tell_the_model_to_carry_on() {
    let env = Env::new().await;

    env.script([ask(database_question()), text("ok")]);
    let dismissed = asking(env.session().await, &Asker::new(QuestionOutcome::Dismissed))
        .say("go")
        .await
        .ok_result();
    assert!(dismissed.contains("dismissed") && dismissed.contains("Don't ask them again"));

    // A session nobody set an interaction on, as in `openheim run`.
    env.script([ask(database_question()), text("ok")]);
    let unavailable = env.session().await.say("go").await.ok_result();
    assert!(unavailable.contains("can't be asked"), "{unavailable}");
}

#[tokio::test]
async fn cancelling_the_turn_ends_a_pending_question() {
    let env = Env::new().await;
    env.script([ask(database_question())]);
    let asker = Asker::hang();
    let session = asking(env.session().await, &asker);

    let (turn, ()) = tokio::join!(session.say("x"), async {
        eventually("the question", || !asker.asked().is_empty()).await;
        session.handle.cancel().await;
    });

    assert_eq!(turn.stop, StopReason::Cancelled);
}

#[tokio::test]
async fn plan_mode_keeps_ask_user() {
    let env = Env::new().await;
    env.script([text("a")]);
    let client = env.client().await;
    let handle = client
        .new_session()
        .cwd(&env.work)
        .mode(AgentMode::Plan)
        .start()
        .await
        .unwrap();
    Session { client, handle }.say("x").await;

    let tools = env.llm.last()["tools"].to_string();
    assert!(
        tools.contains("ask_user") && !tools.contains("write_file"),
        "{tools}"
    );
}

#[tokio::test]
async fn a_subagents_questions_reach_the_same_user() {
    let env = Env::new().await;
    env.script([
        tool(
            "delegate_task",
            json!({"system_prompt": "You are INLINE.", "tools": ["ask_user"], "task": "t"}),
        ),
        ask(database_question()),
        text("sub done"),
        text("done"),
    ]);
    let asker = Asker::new(QuestionOutcome::Answered(vec![QuestionAnswer::new(
        ["Postgres"],
        None,
    )]));
    let gate = Gate::new([]);
    let session = asking(env.session().await.gate(&gate), &asker);

    session.say("go").await;

    assert_eq!(asker.asked().len(), 1);
    assert!(
        env.llm.requests()[2]
            .body
            .to_string()
            .contains("Answer: Postgres")
    );
    // Only the delegation itself needed approval.
    assert_eq!(gate.asked(), ["delegate_task"]);
}

#[tokio::test]
async fn acp_clients_that_opt_in_get_an_ask_user_request() {
    let env = Env::new().await;
    env.script([
        ask(
            json!([{"question": "Which?", "multi_select": true, "options": [
                {"label": "A", "description": "first"}, {"label": "B"}
            ]}]),
        ),
        text("one"),
        ask(database_question()),
        text("two"),
    ]);
    let caps = json!({"_meta": {"openheim": {"askUser": true}}});
    let mut acp = Acp::stdio_with(&env, caps).await;
    acp.ask_user_reply = json!({"outcome": "answered", "answers": [
        {"selected": ["A", "B"], "other": "both"}
    ]});
    let id = acp.new_session(&env).await;

    acp.prompt(&id, "go").await;
    acp.ask_user_reply = json!({"outcome": "dismissed"});
    acp.prompt(&id, "again").await;

    assert_eq!(acp.ask_user_requests.len(), 2);
    assert_eq!(
        acp.ask_user_requests[0],
        json!({"sessionId": id, "questions": [{"question": "Which?", "multiSelect": true, "options": [
            {"label": "A", "description": "first"}, {"label": "B"}
        ]}]})
    );
    // `ask_user` never needs approval, so the client is never asked for it.
    assert!(acp.permission_requests.is_empty());
    let requests = env.llm.requests();
    assert!(
        requests[1]
            .body
            .to_string()
            .contains("Answer: A, B; they also wrote: both")
    );
    assert!(requests[3].body.to_string().contains("dismissed"));
}

#[tokio::test]
async fn acp_clients_that_dont_opt_in_are_never_sent_one() {
    let env = Env::new().await;
    env.script([ask(database_question()), text("ok")]);
    let mut acp = Acp::stdio(&env).await;
    let id = acp.new_session(&env).await;

    acp.prompt(&id, "go").await;

    assert!(acp.ask_user_requests.is_empty());
    assert!(
        env.llm.requests()[1]
            .body
            .to_string()
            .contains("can't be asked")
    );
}
