//! # agent-action-gate
//!
//! A policy gate that sits between an AI agent and the tools it can call.
//! Every proposed action gets one of three decisions before it runs:
//!
//! * **Allow**: the action may run.
//! * **Escalate**: a person must approve it first (low confidence, high cost, sensitive tool).
//! * **Deny**: the action must not run.
//!
//! The gate is **fail-closed**: a tool that no rule allows is denied. It also tracks a
//! **session budget**, so many small actions cannot add up to more cost or risk than one
//! large action would be allowed, and it writes a **hash-chained audit log** in which any
//! edit to a past record breaks verification.
//!
//! ```
//! use agent_action_gate::{Action, Decision, Gate, Policy};
//!
//! let policy = Policy::new()
//!     .allow_tools(["search_*", "read_file", "send_email"])
//!     .deny_tools(["delete_*"])
//!     .escalate_tools(["send_email"])
//!     .min_confidence(0.8)
//!     .session_budget(10.0, 1.0);
//! let mut gate = Gate::new(policy);
//!
//! assert_eq!(gate.check(&Action::new("search_docs").confidence(0.95)), Decision::Allow);
//! assert!(matches!(gate.check(&Action::new("delete_user")), Decision::Deny(_)));
//! assert!(matches!(gate.check(&Action::new("send_email").confidence(0.99)), Decision::Escalate(_)));
//! assert!(matches!(gate.check(&Action::new("read_file").confidence(0.5)), Decision::Escalate(_)));
//! ```

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{self, BufRead, Write};
use std::time::{SystemTime, UNIX_EPOCH};

/// A tool call an agent wants to make.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Action {
    /// Tool name, for example `"send_email"`.
    pub tool: String,
    /// Arguments as JSON. Recorded in the audit log; not interpreted by the gate.
    pub args: serde_json::Value,
    /// The agent's confidence in this action, from 0.0 to 1.0. `None` means unknown.
    pub confidence: Option<f64>,
    /// Estimated cost of the action (money, tokens or any unit you choose).
    pub cost: f64,
    /// Estimated risk of the action, from 0.0 (none) upward.
    pub risk: f64,
}

impl Action {
    pub fn new(tool: impl Into<String>) -> Self {
        Action { tool: tool.into(), args: serde_json::Value::Null, confidence: None, cost: 0.0, risk: 0.0 }
    }
    pub fn args(mut self, args: serde_json::Value) -> Self {
        self.args = args;
        self
    }
    pub fn confidence(mut self, c: f64) -> Self {
        self.confidence = Some(c);
        self
    }
    pub fn cost(mut self, c: f64) -> Self {
        self.cost = c;
        self
    }
    pub fn risk(mut self, r: f64) -> Self {
        self.risk = r;
        self
    }
}

/// The gate's verdict for one action.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "decision", content = "reason", rename_all = "lowercase")]
pub enum Decision {
    Allow,
    Escalate(String),
    Deny(String),
}

/// Rules the gate applies, built with chained methods.
#[derive(Debug, Clone, Default)]
pub struct Policy {
    allow: Vec<String>,
    deny: Vec<String>,
    escalate: Vec<String>,
    min_confidence: Option<f64>,
    escalate_unknown_confidence: bool,
    max_action_cost: Option<f64>,
    max_action_risk: Option<f64>,
    session_cost: Option<f64>,
    session_risk: Option<f64>,
}

impl Policy {
    pub fn new() -> Self {
        Self::default()
    }
    /// Tools that may run. Patterns may start and/or end with `*`. Anything else is denied.
    pub fn allow_tools<I: IntoIterator<Item = S>, S: Into<String>>(mut self, tools: I) -> Self {
        self.allow.extend(tools.into_iter().map(Into::into));
        self
    }
    /// Tools that never run. Deny wins over every other rule.
    pub fn deny_tools<I: IntoIterator<Item = S>, S: Into<String>>(mut self, tools: I) -> Self {
        self.deny.extend(tools.into_iter().map(Into::into));
        self
    }
    /// Tools that always need human approval.
    pub fn escalate_tools<I: IntoIterator<Item = S>, S: Into<String>>(mut self, tools: I) -> Self {
        self.escalate.extend(tools.into_iter().map(Into::into));
        self
    }
    /// Escalate actions whose confidence is below this value.
    pub fn min_confidence(mut self, c: f64) -> Self {
        self.min_confidence = Some(c);
        self
    }
    /// Also escalate actions that report no confidence at all.
    pub fn escalate_unknown_confidence(mut self, yes: bool) -> Self {
        self.escalate_unknown_confidence = yes;
        self
    }
    /// Escalate any single action above this cost or risk.
    pub fn per_action_limits(mut self, max_cost: f64, max_risk: f64) -> Self {
        self.max_action_cost = Some(max_cost);
        self.max_action_risk = Some(max_risk);
        self
    }
    /// Deny actions that would take the session's total cost or risk past these limits.
    pub fn session_budget(mut self, max_cost: f64, max_risk: f64) -> Self {
        self.session_cost = Some(max_cost);
        self.session_risk = Some(max_risk);
        self
    }
}

/// Matches `name` against a pattern with an optional leading and/or trailing `*`.
pub fn pattern_matches(pattern: &str, name: &str) -> bool {
    match (pattern.strip_prefix('*'), pattern.strip_suffix('*')) {
        _ if pattern == "*" => true,
        (Some(rest), _) if rest.ends_with('*') => name.contains(&rest[..rest.len() - 1]),
        (Some(suffix), _) => name.ends_with(suffix),
        (None, Some(prefix)) => name.starts_with(prefix),
        (None, None) => pattern == name,
    }
}

fn any_match(patterns: &[String], name: &str) -> bool {
    patterns.iter().any(|p| pattern_matches(p, name))
}

/// One line of the audit log.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AuditRecord {
    pub seq: u64,
    pub ts: u64,
    pub action: Action,
    #[serde(flatten)]
    pub decision: Decision,
    pub spent_cost: f64,
    pub spent_risk: f64,
    /// Hash of the previous record (64 zeros for the first one).
    pub prev: String,
    /// SHA-256 of this record's other fields plus `prev`.
    pub hash: String,
}

impl AuditRecord {
    fn compute_hash(&self) -> String {
        let mut unsigned = self.clone();
        unsigned.hash = String::new();
        let body = serde_json::to_vec(&unsigned).expect("audit record serializes");
        hex(&Sha256::digest(&body))
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

const GENESIS: &str = "0000000000000000000000000000000000000000000000000000000000000000";

/// The gate: applies a [`Policy`], tracks the session budget and writes the audit log.
pub struct Gate {
    policy: Policy,
    spent_cost: f64,
    spent_risk: f64,
    seq: u64,
    last_hash: String,
    audit: Option<Box<dyn Write + Send>>,
    clock: fn() -> u64,
}

fn now() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

impl Gate {
    pub fn new(policy: Policy) -> Self {
        Gate { policy, spent_cost: 0.0, spent_risk: 0.0, seq: 0, last_hash: GENESIS.into(), audit: None, clock: now }
    }

    /// Write one JSON line per decision to `out` (a file, a socket, a `Vec<u8>`).
    pub fn with_audit(mut self, out: impl Write + Send + 'static) -> Self {
        self.audit = Some(Box::new(out));
        self
    }

    /// Replace the clock (for tests and replay).
    pub fn with_clock(mut self, clock: fn() -> u64) -> Self {
        self.clock = clock;
        self
    }

    /// Cost and risk spent so far by allowed actions.
    pub fn spent(&self) -> (f64, f64) {
        (self.spent_cost, self.spent_risk)
    }

    /// Decide without recording or spending anything.
    pub fn evaluate(&self, a: &Action) -> Decision {
        let p = &self.policy;
        if any_match(&p.deny, &a.tool) {
            return Decision::Deny(format!("tool '{}' is denied by policy", a.tool));
        }
        if !any_match(&p.allow, &a.tool) {
            return Decision::Deny(format!("tool '{}' is not on the allow list", a.tool));
        }
        if !(a.cost >= 0.0 && a.risk >= 0.0) {
            return Decision::Deny("cost and risk must be non-negative numbers".into());
        }
        if let Some(max) = p.session_cost {
            if self.spent_cost + a.cost > max {
                return Decision::Deny(format!(
                    "session cost budget exceeded ({:.2} + {:.2} > {:.2})",
                    self.spent_cost, a.cost, max
                ));
            }
        }
        if let Some(max) = p.session_risk {
            if self.spent_risk + a.risk > max {
                return Decision::Deny(format!(
                    "session risk budget exceeded ({:.2} + {:.2} > {:.2})",
                    self.spent_risk, a.risk, max
                ));
            }
        }
        if any_match(&p.escalate, &a.tool) {
            return Decision::Escalate(format!("tool '{}' requires human approval", a.tool));
        }
        match (a.confidence, p.min_confidence) {
            (Some(c), _) if !(0.0..=1.0).contains(&c) => {
                return Decision::Deny(format!("confidence {c} is outside 0..=1"));
            }
            (Some(c), Some(min)) if c < min => {
                return Decision::Escalate(format!("confidence {c:.2} is below {min:.2}"));
            }
            (None, _) if p.escalate_unknown_confidence => {
                return Decision::Escalate("confidence not reported".into());
            }
            _ => {}
        }
        if let Some(max) = p.max_action_cost {
            if a.cost > max {
                return Decision::Escalate(format!("cost {:.2} is above the per-action limit {:.2}", a.cost, max));
            }
        }
        if let Some(max) = p.max_action_risk {
            if a.risk > max {
                return Decision::Escalate(format!("risk {:.2} is above the per-action limit {:.2}", a.risk, max));
            }
        }
        Decision::Allow
    }

    /// Decide, record the decision, and spend budget if the action is allowed.
    pub fn check(&mut self, a: &Action) -> Decision {
        let d = self.evaluate(a);
        if d == Decision::Allow {
            self.spend(a);
        }
        self.record(a, &d);
        d
    }

    /// Record that a person approved an escalated action, and spend its budget.
    /// Budget and deny rules still apply: an approval cannot override them.
    pub fn approve(&mut self, a: &Action, approver: &str) -> Decision {
        let d = match self.evaluate(a) {
            Decision::Escalate(_) => {
                self.spend(a);
                Decision::Allow
            }
            other => other,
        };
        let mut noted = a.clone();
        noted.args = serde_json::json!({ "args": a.args, "approved_by": approver });
        self.record(&noted, &d);
        d
    }

    fn spend(&mut self, a: &Action) {
        self.spent_cost += a.cost;
        self.spent_risk += a.risk;
    }

    fn record(&mut self, a: &Action, d: &Decision) {
        self.seq += 1;
        let mut rec = AuditRecord {
            seq: self.seq,
            ts: (self.clock)(),
            action: a.clone(),
            decision: d.clone(),
            spent_cost: self.spent_cost,
            spent_risk: self.spent_risk,
            prev: self.last_hash.clone(),
            hash: String::new(),
        };
        rec.hash = rec.compute_hash();
        self.last_hash = rec.hash.clone();
        if let Some(out) = self.audit.as_mut() {
            // An audit write failure must not silently pass: surface it loudly.
            let line = serde_json::to_string(&rec).expect("audit record serializes");
            if let Err(e) = writeln!(out, "{line}").and_then(|_| out.flush()) {
                panic!("agent-action-gate: audit log write failed: {e}");
            }
        }
    }
}

/// Why an audit log failed verification.
#[derive(Debug, PartialEq)]
pub enum VerifyError {
    Io(String),
    Parse { line: usize, error: String },
    BrokenChain { line: usize },
    BadHash { line: usize },
    BadSequence { line: usize },
}

impl std::fmt::Display for VerifyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VerifyError::Io(e) => write!(f, "could not read audit log: {e}"),
            VerifyError::Parse { line, error } => write!(f, "line {line}: not a valid record ({error})"),
            VerifyError::BrokenChain { line } => write!(f, "line {line}: does not follow the previous record"),
            VerifyError::BadHash { line } => write!(f, "line {line}: contents were changed after writing"),
            VerifyError::BadSequence { line } => write!(f, "line {line}: sequence number out of order"),
        }
    }
}

impl std::error::Error for VerifyError {}

/// Check a JSON-lines audit log: every record's hash must match its contents and link to
/// the previous record. Returns the number of records on success.
pub fn verify_audit(reader: impl BufRead) -> Result<u64, VerifyError> {
    let mut prev = GENESIS.to_string();
    let mut count = 0u64;
    for (i, line) in reader.lines().enumerate() {
        let n = i + 1;
        let line = line.map_err(|e: io::Error| VerifyError::Io(e.to_string()))?;
        if line.trim().is_empty() {
            continue;
        }
        let rec: AuditRecord =
            serde_json::from_str(&line).map_err(|e| VerifyError::Parse { line: n, error: e.to_string() })?;
        if rec.seq != count + 1 {
            return Err(VerifyError::BadSequence { line: n });
        }
        if rec.prev != prev {
            return Err(VerifyError::BrokenChain { line: n });
        }
        if rec.compute_hash() != rec.hash {
            return Err(VerifyError::BadHash { line: n });
        }
        prev = rec.hash;
        count += 1;
    }
    Ok(count)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{Arc, Mutex};

    #[derive(Clone, Default)]
    struct Shared(Arc<Mutex<Vec<u8>>>);
    impl Write for Shared {
        fn write(&mut self, b: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().write(b)
        }
        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }
    impl Shared {
        fn text(&self) -> String {
            String::from_utf8(self.0.lock().unwrap().clone()).unwrap()
        }
    }

    fn policy() -> Policy {
        Policy::new()
            .allow_tools(["search_*", "read_file", "send_email", "pay_*"])
            .deny_tools(["*delete*"])
            .escalate_tools(["send_email"])
            .min_confidence(0.8)
            .per_action_limits(5.0, 0.5)
            .session_budget(10.0, 1.0)
    }

    #[test]
    fn patterns() {
        assert!(pattern_matches("*", "anything"));
        assert!(pattern_matches("search_*", "search_docs"));
        assert!(pattern_matches("*_admin", "user_admin"));
        assert!(pattern_matches("*delete*", "bulk_delete_rows"));
        assert!(pattern_matches("read_file", "read_file"));
        assert!(!pattern_matches("read_file", "read_files"));
        assert!(!pattern_matches("search_*", "web_search"));
    }

    #[test]
    fn fail_closed_and_deny_wins() {
        let g = Gate::new(policy());
        assert!(matches!(g.evaluate(&Action::new("shell_exec")), Decision::Deny(_)));
        let both = Gate::new(Policy::new().allow_tools(["*"]).deny_tools(["drop_table"]));
        assert!(matches!(both.evaluate(&Action::new("drop_table")), Decision::Deny(_)));
        assert!(matches!(Gate::new(policy()).evaluate(&Action::new("search_delete_log")), Decision::Deny(_)));
    }

    #[test]
    fn escalation_rules() {
        let g = Gate::new(policy());
        assert_eq!(g.evaluate(&Action::new("search_docs").confidence(0.9)), Decision::Allow);
        assert!(matches!(g.evaluate(&Action::new("search_docs").confidence(0.5)), Decision::Escalate(_)));
        assert!(matches!(g.evaluate(&Action::new("send_email").confidence(0.99)), Decision::Escalate(_)));
        assert!(matches!(g.evaluate(&Action::new("pay_invoice").confidence(0.9).cost(6.0)), Decision::Escalate(_)));
        assert!(matches!(g.evaluate(&Action::new("pay_invoice").confidence(0.9).risk(0.6)), Decision::Escalate(_)));
        assert_eq!(g.evaluate(&Action::new("read_file")), Decision::Allow, "unknown confidence allowed by default");
        let strict = Gate::new(policy().escalate_unknown_confidence(true));
        assert!(matches!(strict.evaluate(&Action::new("read_file")), Decision::Escalate(_)));
    }

    #[test]
    fn bad_numbers_are_denied() {
        let g = Gate::new(policy());
        assert!(matches!(g.evaluate(&Action::new("search_x").confidence(1.5)), Decision::Deny(_)));
        assert!(matches!(g.evaluate(&Action::new("search_x").cost(-1.0)), Decision::Deny(_)));
        assert!(matches!(g.evaluate(&Action::new("search_x").risk(f64::NAN)), Decision::Deny(_)));
    }

    #[test]
    fn session_budget_stops_many_small_actions() {
        let mut g = Gate::new(policy());
        for _ in 0..3 {
            assert_eq!(g.check(&Action::new("pay_fee").confidence(0.9).cost(3.0).risk(0.1)), Decision::Allow);
        }
        assert_eq!(g.spent().0, 9.0);
        let d = g.check(&Action::new("pay_fee").confidence(0.9).cost(3.0).risk(0.1));
        assert!(matches!(d, Decision::Deny(ref r) if r.contains("session cost budget")), "{d:?}");
        assert_eq!(g.spent().0, 9.0, "denied actions spend nothing");
    }

    #[test]
    fn escalated_actions_spend_only_when_approved() {
        let mut g = Gate::new(policy());
        let mail = Action::new("send_email").confidence(0.95).cost(1.0);
        assert!(matches!(g.check(&mail), Decision::Escalate(_)));
        assert_eq!(g.spent().0, 0.0);
        assert_eq!(g.approve(&mail, "alice@example.com"), Decision::Allow);
        assert_eq!(g.spent().0, 1.0);
        assert!(matches!(g.approve(&Action::new("bulk_delete"), "alice"), Decision::Deny(_)), "approval cannot override deny");
    }

    #[test]
    fn audit_log_is_tamper_evident() {
        let out = Shared::default();
        let mut g = Gate::new(policy()).with_audit(out.clone()).with_clock(|| 1_700_000_000);
        g.check(&Action::new("search_docs").confidence(0.9).args(serde_json::json!({"q": "refund policy"})));
        g.check(&Action::new("shell_exec"));
        let mail = Action::new("send_email").confidence(0.9);
        g.check(&mail);
        g.approve(&mail, "alice");
        let log = out.text();
        assert_eq!(log.lines().count(), 4);
        assert_eq!(verify_audit(log.as_bytes()), Ok(4));
        assert!(log.contains("\"decision\":\"deny\""));
        assert!(log.contains("approved_by"));

        let edited = log.replacen("refund policy", "refund everything", 1);
        assert_eq!(verify_audit(edited.as_bytes()), Err(VerifyError::BadHash { line: 1 }));

        let mut lines: Vec<&str> = log.lines().collect();
        lines.remove(1);
        let dropped = lines.join("\n");
        assert_eq!(verify_audit(dropped.as_bytes()), Err(VerifyError::BadSequence { line: 2 }));
    }

    #[test]
    fn decision_serializes_compactly() {
        let j = serde_json::to_string(&Decision::Escalate("why".into())).unwrap();
        assert_eq!(j, r#"{"decision":"escalate","reason":"why"}"#);
        assert_eq!(serde_json::to_string(&Decision::Allow).unwrap(), r#"{"decision":"allow"}"#);
    }
}
