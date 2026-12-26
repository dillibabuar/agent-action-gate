# agent-action-gate

A policy gate that sits between an AI agent and the tools it can call. Each proposed action is **allowed**, **escalated** to a person, or **denied** before it runs, and every decision is written to a tamper-evident audit log.

- **Fail-closed**: a tool no rule allows is denied.
- **Deny wins**: a denied tool stays denied, even if a person approves it.
- **Confidence gating**: low-confidence actions go to a person.
- **Per-action and session budgets**: many small actions cannot add up to more cost or risk than the session allows.
- **Hash-chained audit log**: editing, deleting or reordering a past record fails `verify_audit`.

```rust
use agent_action_gate::{Action, Decision, Gate, Policy};
use serde_json::json;

let policy = Policy::new()
    .allow_tools(["lookup_*", "issue_refund", "send_message"])
    .deny_tools(["*delete*"])
    .escalate_tools(["send_message"])
    .min_confidence(0.85)
    .per_action_limits(50.0, 0.5)
    .session_budget(120.0, 1.0);

let mut gate = Gate::new(policy).with_audit(std::fs::File::create("audit.jsonl")?);

let refund = Action::new("issue_refund").args(json!({"amount": 30})).confidence(0.91).cost(30.0).risk(0.2);
match gate.check(&refund) {
    Decision::Allow => { /* run the tool */ }
    Decision::Escalate(why) => { /* ask a person; then gate.approve(&refund, "supervisor") */ }
    Decision::Deny(why) => { /* refuse and tell the agent why */ }
}
```

Run the full example:

```
$ cargo run --example support_agent
lookup_account   ALLOW
lookup_bill      ALLOW
issue_refund     ALLOW
issue_refund     ESCALATE  cost 80.00 is above the per-action limit 50.00
issue_refund     ESCALATE  confidence 0.62 is below 0.85
delete_account   DENY      tool 'delete_account' is denied by policy
send_message     ESCALATE  tool 'send_message' requires human approval
                 Allow after approval

spent: cost 30.00, risk 0.20
audit log /tmp/agent-action-gate-audit.jsonl verified: 8 records
```

## Order of rules

1. Deny list, then the allow list (anything not allowed is denied).
2. Invalid numbers (negative cost or risk, confidence outside 0 to 1) are denied.
3. Session budget: an action that would exceed it is denied.
4. Escalate list, then confidence below `min_confidence`, then per-action cost and risk limits.
5. Otherwise allow. Only allowed or approved actions spend budget.

Tool patterns accept a leading and/or trailing `*`: `search_*`, `*_admin`, `*delete*`, `*`.

## Audit log

One JSON object per line: sequence number, timestamp, action, decision, budget spent, the previous record's hash and this record's SHA-256. Check a log with `verify_audit(BufReader::new(File::open("audit.jsonl")?))`. If writing the log fails, the gate panics instead of continuing unaudited.

The hash chain detects changes to records already written. It does not stop someone from deleting the whole file or its newest lines; for that, ship the log to write-once storage and keep the latest hash somewhere separate.

## Develop and publish

```bash
cargo test
cargo clippy --all-targets
cargo run --example support_agent
```

Publish to crates.io:

1. Create an account at crates.io (sign in with GitHub), then run `cargo login` with an API token from your account settings.
2. Replace `YOUR-USERNAME` in `Cargo.toml` and push the code to that GitHub repository.
3. Check the package: `cargo publish --dry-run`.
4. Publish: `cargo publish`. Versions can't be overwritten, so bump `version` in `Cargo.toml` for each release and tag it (`git tag v0.1.0 && git push --tags`).

Documentation appears on docs.rs automatically after publishing.

## Background

This crate implements ideas from published work on governing machine-learning outputs in enterprise pipelines: confidence-threshold routing, audited overrides, designed escalation paths, and cumulative (session) risk alongside per-action risk.

## License

MIT
