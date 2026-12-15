use crate::action::ActionVector;
use crate::ontology::{physical, OntologyId, RuleAction, RuleEntry, Severity};
use crate::types::RunMode;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::sync::OnceLock;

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
    pub risk_score: f32,
    pub triggered: Vec<OntologyId>,
    pub stale: bool,
}

impl Default for SemanticRiskReport {
    fn default() -> Self {
        Self {
            sequence_id: 0,
            risk_score: 0.0,
            triggered: Vec::new(),
            stale: true,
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

/// Binary audit format. An intercepted command carries its replacement;
/// ROS and Python distinguish BLOCK / CLAMP / WARN from the reasons.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "decision", rename_all = "UPPERCASE")]
pub enum ArbiterDecision {
    Pass {
        action: ActionVector,
        latency: LatencyBreakdown,
    },
    Block {
        safe_fallback: ActionVector,
        reasons: Vec<ArbiterReason>,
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
    static RULES: OnceLock<HashMap<OntologyId, RuleAction>> = OnceLock::new();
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
                (rule.rule_id, action)
            })
            .collect()
        });
        match rules.get(&reason.ontology_id) {
            Some(RuleAction::Block) | None => return Some(RuleAction::Block),
            Some(RuleAction::Clamp) => verdict = Some(RuleAction::Clamp),
            Some(RuleAction::Warn) if verdict.is_none() => verdict = Some(RuleAction::Warn),
            _ => {}
        }
    }
    verdict
}

impl ArbiterDecision {
    /// Use only the command whose projected pose was checked, never re-project
    /// in an adapter or forward the unchecked input on a nonblocking verdict.
    pub fn from_checked(
        mut action: ActionVector,
        reasons: Vec<ArbiterReason>,
        latency: LatencyBreakdown,
    ) -> Self {
        match strongest_action(&reasons) {
            None => return Self::Pass { action, latency },
            Some(RuleAction::Block) => action.data.fill(0.0),
            Some(RuleAction::Clamp | RuleAction::Warn) => {}
        }
        Self::Block {
            safe_fallback: action,
            reasons,
            latency,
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
