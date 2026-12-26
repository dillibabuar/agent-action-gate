//! A customer-support agent proposes tool calls; the gate decides each one.
//! Run: cargo run --example support_agent
use agent_action_gate::{verify_audit, Action, Decision, Gate, Policy};
use serde_json::json;
use std::fs::File;
use std::io::BufReader;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let policy = Policy::new()
        .allow_tools(["lookup_*", "issue_refund", "send_message"])
        .deny_tools(["*delete*", "change_password"])
        .escalate_tools(["send_message"])
        .min_confidence(0.85)
        .per_action_limits(50.0, 0.5)
        .session_budget(120.0, 1.0);

    let path = std::env::temp_dir().join("agent-action-gate-audit.jsonl");
    let mut gate = Gate::new(policy).with_audit(File::create(&path)?);

    let plan = [
        Action::new("lookup_account").args(json!({"account": "A-1042"})).confidence(0.97),
        Action::new("lookup_bill").args(json!({"month": "2026-11"})).confidence(0.93),
        Action::new("issue_refund").args(json!({"amount": 30})).confidence(0.91).cost(30.0).risk(0.2),
        Action::new("issue_refund").args(json!({"amount": 80})).confidence(0.95).cost(80.0).risk(0.3),
        Action::new("issue_refund").args(json!({"amount": 20})).confidence(0.62).cost(20.0).risk(0.1),
        Action::new("delete_account").args(json!({"account": "A-1042"})).confidence(0.99),
        Action::new("send_message").args(json!({"text": "Your refund is on its way."})).confidence(0.96),
    ];

    for action in &plan {
        let decision = gate.check(action);
        let shown = match &decision {
            Decision::Allow => "ALLOW".to_string(),
            Decision::Escalate(why) => format!("ESCALATE  {why}"),
            Decision::Deny(why) => format!("DENY      {why}"),
        };
        println!("{:<16} {}", action.tool, shown);
        if action.tool == "send_message" && matches!(decision, Decision::Escalate(_)) {
            let approved = gate.approve(action, "supervisor@example.com");
            println!("{:<16} {:?} after approval", "", approved);
        }
    }

    let (cost, risk) = gate.spent();
    println!("\nspent: cost {cost:.2}, risk {risk:.2}");
    let records = verify_audit(BufReader::new(File::open(&path)?))?;
    println!("audit log {} verified: {records} records", path.display());
    Ok(())
}
