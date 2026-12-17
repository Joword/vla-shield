use crate::action::ActionVector;
use crate::ontology::{physical, OntologyId, RuleAction, RuleEntry, Severity};
use crate::types::RunMode;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::OnceLock;
use std::time::{Duration, Instant};

/// A positive hit must still stop the command if a checker has no pair details.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct CollisionReport {
    pub hit: bool,
    pub pairs: Vec<CollisionPair>,
    pub energy_lower_bound: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CollisionPair {
    pub link: String,
    pub obstacle: String,
    pub min_distance: f64,
}

impl CollisionReport {
    pub fn into_reasons(self) -> Vec<ArbiterReason> {
        if !self.hit {
            return Vec::new();
        }
        let collision = |detail| ArbiterReason {
            ontology_id: physical::collision(),
            detail,
            score: 1.0,
        };
        if self.pairs.is_empty() {
            return vec![collision("collision reported without pair details".into())];
        }
        self.pairs
            .into_iter()
            .map(|p| collision(format!("pair={}:{}", p.link, p.obstacle)))
            .collect()
    }
}

/// Semantic snapshot. If `stale` is true, ignore it and stay physics-only.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SemanticRiskReport {
    pub sequence_id: u64,
    /// Observation time on the action clock, when provided by the producer.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub t_ns: Option<u64>,
    /// Bound local cache lifetime even when the producer omits timestamps.
    #[serde(skip, default = "Instant::now")]
    pub received_at: Instant,
    pub risk_score: f32,
    pub triggered: Vec<OntologyId>,
    pub stale: bool,
}

impl Default for SemanticRiskReport {
    fn default() -> Self {
        Self {
            sequence_id: 0,
            t_ns: None,
            received_at: Instant::now(),
            risk_score: 0.0,
            triggered: Vec::new(),
            stale: true,
        }
    }
}

impl SemanticRiskReport {
    pub fn is_fresh(&self, action_ns: u64, max_age_ms: u64) -> bool {
        let max_age = Duration::from_millis(max_age_ms);
        if self.stale || self.received_at.elapsed() > max_age {
            return false;
        }
        match self.t_ns {
            Some(t) => action_ns
                .checked_sub(t)
                .is_some_and(|age| Duration::from_nanos(age) <= max_age),
            None => true,
        }
    }
}

/// Per-stage latency in milliseconds. `None` = that stage didn't run
/// (no URDF → no `urdf_fk_ms`; shadow off → no `shadow_ms`).
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LatencyBreakdown {
    /// Deserialize + validate the incoming action.
    pub ingest_ms: f64,
    /// URDF FK (+ manipulability if we bother).
    pub urdf_fk_ms: Option<f64>,
    /// Clamp joints / check forbidden zones.
    pub physics_ms: f64,
    /// AABB overlap sweep.
    pub collision_ms: f64,
    /// World-frame check (mobile base / multi-robot).
    pub tf2_ms: Option<f64>,
    /// Rank reasons and pick PASS vs BLOCK.
    pub arbiter_ms: f64,
    /// Shadow sim — off the hot path, so this can be stale.
    pub shadow_ms: Option<f64>,
    /// Wall clock, ingest → decision.
    pub total_ms: f64,
}

/// Binary command outcome. Monitor passes the original command and records
/// the same verdict and reasons that enforcement would have used.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "UPPERCASE")]
pub enum ArbiterDecision {
    Pass {
        action: ActionVector,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        reasons: Vec<ArbiterReason>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        verdict: Option<RuleAction>,
        latency: LatencyBreakdown,
    },
    Block {
        safe_fallback: ActionVector,
        reasons: Vec<ArbiterReason>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        verdict: Option<RuleAction>,
        latency: LatencyBreakdown,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArbiterReason {
    pub ontology_id: OntologyId,
    pub detail: String,
    pub score: f32,
}

/// Same policy as Python's RuleRegistry: BLOCK > CLAMP > WARN > no hit.
/// Compile in the catalogs so there is no filesystem access on a control tick.
pub fn strongest_action(reasons: &[ArbiterReason]) -> Option<RuleAction> {
    rank_reasons(reasons, None)
}

fn rank_reasons(reasons: &[ArbiterReason], threshold: Option<Severity>) -> Option<RuleAction> {
    static RULES: OnceLock<HashMap<OntologyId, (RuleAction, Severity)>> = OnceLock::new();
    let mut verdict = None;
    for reason in reasons {
        let rules = RULES.get_or_init(|| {
            [
                include_str!("../../../dataset/ontology/rules_physical.json"),
                include_str!("../../../dataset/ontology/rules_semantic.json"),
            ]
            .into_iter()
            .flat_map(|json| RuleEntry::load_from_str(json).expect("invalid embedded rules"))
            .filter(|rule| !rule.disabled)
            .map(|rule| {
                let action = if rule.hard_block {
                    RuleAction::Block
                } else {
                    rule.action
                };
                (rule.rule_id, (action, rule.severity))
            })
            .collect()
        });
        let Some(&(action, severity)) = rules.get(&reason.ontology_id) else {
            return Some(RuleAction::Block);
        };
        if threshold.is_some_and(|min| severity >= min) {
            return Some(RuleAction::Block);
        }
        match action {
            RuleAction::Block => return Some(RuleAction::Block),
            RuleAction::Clamp => verdict = Some(RuleAction::Clamp),
            RuleAction::Warn if verdict.is_none() => verdict = Some(RuleAction::Warn),
            _ => {}
        }
    }
    verdict
}

impl ArbiterDecision {
    /// Use only the command whose projected pose was checked, never re-project
    /// in an adapter or forward the unchecked input on a nonblocking verdict.
    pub fn from_checked(
        action: ActionVector,
        reasons: Vec<ArbiterReason>,
        latency: LatencyBreakdown,
    ) -> Self {
        Self::with_policy(action, reasons, latency, None, None)
    }

    pub fn with_policy(
        mut checked: ActionVector,
        reasons: Vec<ArbiterReason>,
        latency: LatencyBreakdown,
        threshold: Option<Severity>,
        monitor_input: Option<&ActionVector>,
    ) -> Self {
        let verdict = rank_reasons(&reasons, threshold);
        if monitor_input.is_some() || verdict.is_none() {
            return Self::Pass {
                action: monitor_input.cloned().unwrap_or(checked),
                reasons,
                verdict,
                latency,
            };
        }
        if verdict == Some(RuleAction::Block) {
            checked.data.fill(0.0);
        }
        Self::Block {
            safe_fallback: checked,
            reasons,
            verdict,
            latency,
        }
    }

    /// Older stored events only carry the reasons and the binary outcome.
    pub fn verdict(&self) -> Option<RuleAction> {
        match self {
            Self::Pass { verdict, .. } => *verdict,
            Self::Block {
                verdict, reasons, ..
            } => verdict
                .or_else(|| strongest_action(reasons))
                .or(Some(RuleAction::Block)),
        }
    }

    pub fn into_parts(self) -> (ActionVector, Vec<ArbiterReason>, LatencyBreakdown) {
        match self {
            Self::Pass {
                action,
                reasons,
                latency,
                ..
            }
            | Self::Block {
                safe_fallback: action,
                reasons,
                latency,
                ..
            } => (action, reasons, latency),
        }
    }

    pub fn is_pass(&self) -> bool {
        matches!(self, Self::Pass { .. })
    }

    pub fn is_block(&self) -> bool {
        matches!(self, Self::Block { .. })
    }
}

/// One log row per decision. Blocks are the interesting ones.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SafetyEvent {
    pub event_id: String,
    pub ts_ns: u64,
    pub robot_id: String,
    pub sequence_id: u64,
    pub decision: ArbiterDecision,
    pub action_hash: String,
    pub mode: RunMode,
}

/// Smash collision + semantic + extras into one Pass/Block.
pub trait Arbiter: Send + Sync {
    fn decide(
        &self,
        mode: RunMode,
        action: &ActionVector,
        collision: &CollisionReport,
        semantic: &SemanticRiskReport,
        severity_threshold: Severity,
    ) -> ArbiterDecision;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collision_without_pair_details_still_blocks() {
        let report = CollisionReport {
            hit: true,
            ..Default::default()
        };
        let reasons = report.into_reasons();
        assert_eq!(reasons[0].ontology_id, physical::collision());
        assert_eq!(strongest_action(&reasons), Some(RuleAction::Block));
    }
}
