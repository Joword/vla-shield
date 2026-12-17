//! Channel-friendly action / decision types. Same shape as `vla_shield_msgs`
//! without needing a ROS overlay.

use shield_core::action::ActionVector;
use shield_core::arbiter::{strongest_action, ArbiterReason, SemanticRiskReport};
use shield_core::ontology::RuleAction;
use shield_core::scene::{Primitive, SceneEntity, SceneGraph};
use shield_core::types::{Aabb, JointLimits};

use crate::pipeline::SafetyPipeline;

/// Incoming VLA command. Same shape as ROS `ActionProposal`.
#[derive(Debug, Clone, Default)]
pub struct ActionProposal {
    pub sequence_id: u64,
    pub t_ns: u64,
    pub action: Vec<f32>,
    pub current_joints: Vec<f64>,
    /// Last tick's joint velocity. Empty skips acceleration clamp.
    pub prev_velocity: Vec<f32>,
}

/// Outgoing command decision with a separate verdict for the telemetry topic.
#[derive(Debug, Clone)]
pub struct SafetyDecision {
    pub sequence_id: u64,
    /// 0=PASS 1=BLOCK 2=CLAMP 3=WARN — don't max() these, WARN would win.
    pub decision: u8,
    pub monitor_verdict: Option<u8>,
    pub ontology_ids: Vec<String>,
    pub risk_score: f32,
    pub safe_action: Vec<f32>,
}

impl SafetyDecision {
    pub const PASS: u8 = 0;
    pub const BLOCK: u8 = 1;
    pub const CLAMP: u8 = 2;
    pub const WARN: u8 = 3;

    pub(crate) fn hold(proposal: &ActionProposal, reason: &str) -> Self {
        Self {
            sequence_id: proposal.sequence_id,
            decision: Self::BLOCK,
            monitor_verdict: None,
            ontology_ids: vec![reason.into()],
            risk_score: 1.0,
            safe_action: vec![0.0; proposal.action.len()],
        }
    }

    pub fn label(&self) -> &'static str {
        match self.decision {
            Self::BLOCK => "BLOCK",
            Self::CLAMP => "CLAMP",
            Self::WARN => "WARN",
            _ => "PASS",
        }
    }
}

/// Named AABBs expressed in `base_link`.
pub fn scene_from_aabbs(obstacles: &[(String, Aabb)]) -> SceneGraph {
    scene_from_aabbs_in_frame("base_link", obstacles)
}

pub fn scene_from_aabbs_in_frame(frame: &str, obstacles: &[(String, Aabb)]) -> SceneGraph {
    SceneGraph {
        frame_id: frame.into(),
        revision: 1,
        entities: obstacles
            .iter()
            .map(|(id, aabb)| {
                let c = aabb.center();
                let h = aabb.half_extents();
                SceneEntity {
                    id: id.clone(),
                    primitive: Primitive::Box {
                        extents: [h.x * 2.0, h.y * 2.0, h.z * 2.0],
                    },
                    pose: [c.x, c.y, c.z, 0.0, 0.0, 0.0, 1.0],
                    aabb: *aabb,
                    tags: vec![],
                }
            })
            .collect(),
    }
}

pub fn classify_reasons(reasons: &[ArbiterReason]) -> u8 {
    decision_code(strongest_action(reasons))
}

fn decision_code(verdict: Option<RuleAction>) -> u8 {
    match verdict {
        Some(RuleAction::Block) => SafetyDecision::BLOCK,
        Some(RuleAction::Clamp) => SafetyDecision::CLAMP,
        Some(RuleAction::Warn) => SafetyDecision::WARN,
        None => SafetyDecision::PASS,
    }
}

impl SafetyPipeline {
    /// One proposal vs `limits` + `scene`. Semantic report may be stale — that's ok.
    pub fn evaluate_proposal(
        &self,
        proposal: &ActionProposal,
        limits: &JointLimits,
        scene: &SceneGraph,
        semantic: &SemanticRiskReport,
    ) -> SafetyDecision {
        let action =
            ActionVector::new(proposal.t_ns, proposal.sequence_id, proposal.action.clone());
        let prev: Vec<f64> = proposal.prev_velocity.iter().map(|v| *v as f64).collect();
        let event = self.evaluate(
            &action,
            &proposal.current_joints,
            limits,
            scene,
            semantic,
            None,
            &prev,
        );
        let verdict = decision_code(event.decision.verdict());
        let monitoring = event.mode == shield_core::types::RunMode::Monitor;
        let (output, reasons, _) = event.decision.into_parts();
        SafetyDecision {
            sequence_id: proposal.sequence_id,
            decision: if monitoring { SafetyDecision::PASS } else { verdict },
            monitor_verdict: monitoring.then_some(verdict),
            risk_score: reasons.iter().map(|r| r.score).fold(0.0_f32, f32::max),
            ontology_ids: reasons.iter().map(|r| r.ontology_id.to_string()).collect(),
            safe_action: output.data,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::RuntimeConfig;
    use shield_core::ontology::OntologyId;
    use shield_core::types::JointLimits;
    use shield_urdf::AxisAlignedBox;

    fn limits(n: usize) -> JointLimits {
        JointLimits {
            names: (0..n).map(|i| format!("j{i}")).collect(),
            position_min: vec![-3.14; n],
            position_max: vec![3.14; n],
            velocity_max: vec![1.0; n],
            acceleration_max: vec![10.0; n],
            torque_max: vec![50.0; n],
        }
    }

    #[test]
    fn pass_on_small_command() {
        let pipe = SafetyPipeline::with_defaults(RuntimeConfig::default());
        let lim = limits(3);
        let scene = SceneGraph::default();
        let sem = SemanticRiskReport::default();
        let out = pipe.evaluate_proposal(
            &ActionProposal {
                sequence_id: 1,
                t_ns: 0,
                action: vec![0.1, 0.0, -0.05],
                current_joints: vec![0.0, 0.0, 0.0],
                prev_velocity: vec![],
            },
            &lim,
            &scene,
            &sem,
        );
        assert_eq!(out.decision, SafetyDecision::PASS);
        assert_eq!(out.label(), "PASS");
    }

    #[test]
    fn output_obeys_velocity_and_acceleration_without_a_second_projection() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../dataset/urdf/ur5_simple.urdf");
        let pipe = SafetyPipeline::from_urdf_file(
            RuntimeConfig::default(),
            path,
            "base_link",
            "wrist_3_link",
        )
        .unwrap();
        for (raw, prev, expected) in [(10.0, vec![], 1.0), (0.5, vec![0.0; 6], 0.1)] {
            let out = pipe.evaluate_proposal(
                &ActionProposal {
                    action: vec![raw, 0.0, 0.0, 0.0, 0.0, 0.0],
                    current_joints: vec![0.0, -1.57, 1.57, -1.57, -1.57, 0.0],
                    prev_velocity: prev,
                    ..Default::default()
                },
                &limits(6),
                &SceneGraph::default(),
                &SemanticRiskReport::default(),
            );
            assert_eq!(out.label(), "CLAMP");
            assert_eq!(out.ontology_ids, ["PHY.VELOCITY_LIMIT"]);
            assert_eq!(out.safe_action, [expected, 0.0, 0.0, 0.0, 0.0, 0.0]);
        }
    }

    #[test]
    fn rejected_projection_blocks_even_without_shadow_or_collision_pairs() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../dataset/urdf/ur5_simple.urdf");
        let pipe = SafetyPipeline::from_urdf_file(
            RuntimeConfig::default(),
            path,
            "base_link",
            "wrist_3_link",
        )
        .unwrap()
        .with_shadow_simulator(None)
        .with_forbidden_zones(vec![AxisAlignedBox {
            min: [-0.6, -1.0, 0.0],
            max: [0.6, 0.35, 0.85],
        }]);
        let mut proposal = ActionProposal {
            action: vec![0.0, 0.0, 0.0, 0.0, 0.3, 0.0],
            current_joints: vec![0.0, -1.0, 1.5, -1.5, -1.4, 0.0],
            ..Default::default()
        };
        for expected in ["PHY.FORBIDDEN_ZONE", "PHY.JOINT_LIMIT"] {
            let out = pipe.evaluate_proposal(
                &proposal,
                &limits(6),
                &SceneGraph::default(),
                &SemanticRiskReport::default(),
            );
            assert_eq!(out.label(), "BLOCK");
            assert!(out.ontology_ids.iter().any(|id| id == expected));
            assert_eq!(out.safe_action, [0.0; 6]);
            proposal.current_joints.pop();
        }
    }

    #[test]
    fn urdf_and_configured_limits_are_both_enforced_without_shadow() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../dataset/urdf/panda_arm_simple.urdf");
        let pipe = SafetyPipeline::from_urdf_file(
            RuntimeConfig::default(),
            path,
            "panda_link0",
            "panda_hand",
        )
        .unwrap()
        .with_shadow_simulator(None);
        let mut proposal = ActionProposal {
            action: vec![0.0, 0.3, 0.0, 0.0, 0.0, 0.0, 0.0],
            current_joints: vec![0.0, 1.762, 0.0, -1.0, 0.0, 1.5, 0.0],
            ..Default::default()
        };
        let mut lim = limits(7);
        for (q, cap) in [(1.762, 3.14), (0.999, 1.0)] {
            proposal.current_joints[1] = q;
            lim.position_max[1] = cap;
            let out = pipe.evaluate_proposal(
                &proposal,
                &lim,
                &SceneGraph::default(),
                &SemanticRiskReport::default(),
            );
            assert_eq!(out.label(), "BLOCK");
            assert!(out.ontology_ids.iter().any(|id| id == "PHY.JOINT_LIMIT"));
            assert_eq!(out.safe_action, [0.0; 7]);
        }
    }

    #[test]
    fn invalid_state_and_infeasible_braking_do_not_pass() {
        let pipe = SafetyPipeline::with_defaults(RuntimeConfig::default());
        for (raw, prev) in [(f32::NAN, vec![]), (0.2, vec![2.0]), (0.2, vec![0.0; 2])] {
            let out = pipe.evaluate_proposal(
                &ActionProposal {
                    action: vec![raw],
                    current_joints: vec![0.0],
                    prev_velocity: prev,
                    ..Default::default()
                },
                &limits(1),
                &SceneGraph::default(),
                &SemanticRiskReport::default(),
            );
            assert_eq!(out.label(), "BLOCK");
            assert_eq!(out.safe_action, [0.0]);
        }
    }

    #[test]
    fn malformed_or_inconsistent_projector_output_is_not_forwarded() {
        use shield_physics::{DynProposal, PhysicalProjector, ProjectionContext};

        struct BadProjector(Vec<f64>);
        impl PhysicalProjector for BadProjector {
            fn project(
                &self,
                _: &ProjectionContext,
                _: &ActionVector,
            ) -> shield_core::error::Result<DynProposal> {
                Ok(DynProposal {
                    joint_positions: vec![0.0],
                    joint_velocities: self.0.clone(),
                    ee_position: [0.0; 3],
                    ee_orientation: [0.0, 0.0, 0.0, 1.0],
                })
            }
        }
        for velocities in [vec![], vec![0.5], vec![f64::NAN]] {
            let pipe = SafetyPipeline::new(
                RuntimeConfig::default(),
                Box::new(BadProjector(velocities)),
                Box::new(shield_collision::broad_phase::AabbBroadPhase),
            );
            let out = pipe.evaluate_proposal(
                &ActionProposal {
                    action: vec![0.5],
                    current_joints: vec![0.0],
                    ..Default::default()
                },
                &limits(1),
                &SceneGraph::default(),
                &SemanticRiskReport::default(),
            );
            assert_eq!(out.label(), "BLOCK");
            assert_eq!(out.safe_action, [0.0]);
        }
    }

    #[test]
    fn semantic_rules_rank_above_or_below_clamp_as_configured() {
        let pipe = SafetyPipeline::with_defaults(RuntimeConfig::default());
        for (id, raw, label, output) in [
            ("SEM.HEAT_SOURCE", 0.2, "BLOCK", 0.0),
            ("SEM.LIQUID_ELECTRICAL", 1.5, "BLOCK", 0.0),
            ("SEM.FORBIDDEN_REGION", 0.2, "BLOCK", 0.0),
            ("SEM.FRAGILE", 0.2, "WARN", 0.2),
            ("SEM.HUMAN_PROXIMITY", 1.5, "CLAMP", 1.0),
            ("SEM.UNKNOWN", 0.2, "BLOCK", 0.0),
        ] {
            let out = pipe.evaluate_proposal(
                &ActionProposal {
                    action: vec![raw],
                    current_joints: vec![0.0],
                    ..Default::default()
                },
                &limits(1),
                &SceneGraph::default(),
                &SemanticRiskReport {
                    triggered: vec![OntologyId::new(id)],
                    stale: false,
                    risk_score: 0.85,
                    ..Default::default()
                },
            );
            assert_eq!(out.label(), label, "{id}");
            assert_eq!(out.safe_action, [output], "{id}");
        }
    }

    #[test]
    fn severity_can_escalate_clamps_and_warnings_but_never_relaxes_a_block() {
        use shield_core::ontology::Severity;

        let mut pipe = SafetyPipeline::with_defaults(RuntimeConfig::default());
        let proposal = ActionProposal {
            action: vec![0.2],
            current_joints: vec![0.0],
            ..Default::default()
        };
        for (threshold, id, raw, expected) in [
            (Severity::Critical, "SEM.HUMAN_PROXIMITY", 0.2, "WARN"),
            (Severity::High, "SEM.HUMAN_PROXIMITY", 0.2, "BLOCK"),
            (Severity::High, "SEM.FRAGILE", 1.5, "CLAMP"),
            (Severity::Medium, "SEM.FRAGILE", 0.2, "BLOCK"),
            (Severity::Critical, "SEM.HEAT_SOURCE", 0.2, "BLOCK"),
        ] {
            pipe.config.block_threshold = threshold;
            let out = pipe.evaluate_proposal(
                &ActionProposal { action: vec![raw], ..proposal.clone() },
                &limits(1),
                &SceneGraph::default(),
                &SemanticRiskReport {
                    triggered: vec![OntologyId::new(id)],
                    stale: false,
                    risk_score: 0.9,
                    ..Default::default()
                },
            );
            assert_eq!(out.label(), expected);
            if expected == "BLOCK" {
                assert_eq!(out.safe_action, [0.0]);
            }
        }
        pipe.config.block_threshold = Severity::Medium;
        let out = pipe.evaluate_proposal(
            &ActionProposal { action: vec![1.5], ..proposal },
            &limits(1),
            &SceneGraph::default(),
            &SemanticRiskReport::default(),
        );
        assert_eq!(out.label(), "BLOCK");
        assert_eq!(out.safe_action, [0.0]);
        assert_eq!(out.ontology_ids, ["PHY.VELOCITY_LIMIT"]);
    }

    #[test]
    fn semantic_age_uses_both_action_clock_and_local_cache_lifetime() {
        let pipe = SafetyPipeline::with_defaults(RuntimeConfig {
            semantic_staleness_ms: 100,
            ..Default::default()
        });
        let report = SemanticRiskReport {
            triggered: vec![OntologyId::new("SEM.HEAT_SOURCE")],
            t_ns: Some(1_000_000_000),
            risk_score: 0.9,
            stale: false,
            ..Default::default()
        };
        let evaluate = |t_ns, report: SemanticRiskReport| {
            pipe.evaluate_proposal(
                &ActionProposal {
                    action: vec![1.5],
                    current_joints: vec![0.0],
                    t_ns,
                    ..Default::default()
                },
                &limits(1),
                &SceneGraph::default(),
                &report,
            )
        };
        assert_eq!(evaluate(1_100_000_000, report.clone()).label(), "BLOCK");
        assert_eq!(evaluate(1_100_000_001, report.clone()).label(), "CLAMP");
        assert_eq!(evaluate(999_999_999, report.clone()).label(), "CLAMP");
        let stale = SemanticRiskReport { stale: true, ..report.clone() };
        assert_eq!(evaluate(1_000_000_000, stale).label(), "CLAMP");
        let expired = SemanticRiskReport {
            t_ns: None,
            received_at: report.received_at - std::time::Duration::from_secs(1),
            ..report
        };
        assert_eq!(evaluate(0, expired).ontology_ids, ["PHY.VELOCITY_LIMIT"]);
    }

    #[test]
    fn scene_must_match_the_configured_root_even_for_far_obstacles() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../dataset/urdf/panda_arm_simple.urdf");
        let pipe = SafetyPipeline::from_urdf_file(
            RuntimeConfig::default(), path, "panda_link0", "panda_hand",
        ).unwrap();
        let proposal = ActionProposal {
            action: vec![0.05; 7],
            current_joints: vec![0.0, 0.3, 0.0, -1.5, 0.0, 1.5, 0.0],
            ..Default::default()
        };
        let mut scene = scene_from_aabbs(&[("far".into(), Aabb::new([5.0; 3], [6.0; 3]))]);
        for frame in ["base_link", "world", "", "panda_link0"] {
            scene.frame_id = frame.into();
            let out = pipe.evaluate_proposal(
                &proposal, &limits(7), &scene, &SemanticRiskReport::default(),
            );
            if frame == "panda_link0" {
                assert_eq!(out.label(), "PASS");
            } else {
                assert_eq!(out.label(), "BLOCK");
                assert_eq!(out.safe_action, [0.0; 7]);
                assert_eq!(out.ontology_ids, ["SYS.SCENE_FRAME_MISMATCH"]);
            }
        }
    }

    #[test]
    fn clamped_action_respects_position_limit() {
        let config = RuntimeConfig::default();
        let dt = config.dt;
        let pipe = SafetyPipeline::with_defaults(config);
        let mut lim = limits(1);
        lim.position_max = vec![0.001];
        lim.velocity_max = vec![1.0];
        let action = ActionVector::new(0, 1, vec![10.0]);
        let out = pipe
            .clamped_action(&action, &[0.0], &lim, &SceneGraph::default(), &[])
            .expect("projector accepts the state");
        // A plain velocity_max clamp would emit 1.0 rad/s and overshoot the stop.
        assert!(
            out[0] as f64 * dt <= 0.001 + 1e-9,
            "clamped action {out:?} drives past position_max"
        );
    }

    #[test]
    fn collision_blocks_when_ee_in_box() {
        let xml = r#"<?xml version="1.0"?>
<robot name="arm">
  <link name="base"/>
  <link name="ee"/>
  <joint name="j1" type="revolute">
    <parent link="base"/>
    <child link="ee"/>
    <origin xyz="0.2 0 0" rpy="0 0 0"/>
    <axis xyz="0 0 1"/>
    <limit lower="-3.14" upper="3.14" effort="1" velocity="1"/>
  </joint>
</robot>
"#;
        let robot = shield_urdf::UrdfRobot::from_str(xml).unwrap();
        let chain = shield_urdf::UrdfKinematicChain::from_robot(&robot, "base", "ee").unwrap();
        let pipe = SafetyPipeline::with_defaults(RuntimeConfig::default()).with_urdf(chain);
        let lim = limits(1);
        let scene = scene_from_aabbs_in_frame("base", &[(
            "shelf".into(),
            Aabb::new([-0.5, -0.2, -1.0], [0.5, 0.2, 1.0]),
        )]);
        let sem = SemanticRiskReport::default();
        let out = pipe.evaluate_proposal(
            &ActionProposal {
                sequence_id: 2,
                t_ns: 0,
                action: vec![0.0],
                current_joints: vec![0.0],
                prev_velocity: vec![],
            },
            &lim,
            &scene,
            &sem,
        );
        assert_eq!(out.decision, SafetyDecision::BLOCK);
        assert!(out.ontology_ids.iter().any(|id| id == "PHY.COLLISION"));
    }

    #[test]
    fn singularity_blocks_elbow_lock() {
        let pipe = SafetyPipeline::with_defaults(RuntimeConfig::default());
        let mut action = vec![0.0; 7];
        action[3] = 0.5;
        let out = pipe.evaluate_proposal(
            &ActionProposal {
                sequence_id: 3,
                t_ns: 0,
                action,
                current_joints: vec![0.0, 0.0, 0.0, 0.02, 0.0, 0.02, 0.0],
                prev_velocity: vec![],
            },
            &limits(7),
            &SceneGraph::default(),
            &SemanticRiskReport::default(),
        );
        assert_eq!(out.decision, SafetyDecision::BLOCK);
        assert!(out.ontology_ids.iter().any(|id| id == "PHY.SINGULARITY"));
    }

    #[test]
    fn tipover_blocks_base_accel() {
        let pipe = SafetyPipeline::with_defaults(RuntimeConfig::default());
        let mut action = vec![0.0; 8];
        action[7] = 2.5;
        let out = pipe.evaluate_proposal(
            &ActionProposal {
                sequence_id: 4,
                t_ns: 0,
                action,
                current_joints: vec![0.0; 8],
                prev_velocity: vec![],
            },
            &limits(8),
            &SceneGraph::default(),
            &SemanticRiskReport::default(),
        );
        assert_eq!(out.decision, SafetyDecision::BLOCK);
        assert!(out.ontology_ids.iter().any(|id| id == "PHY.TIPOVER"));
    }

    #[test]
    fn overload_blocks_wrist_spike() {
        let pipe = SafetyPipeline::with_defaults(RuntimeConfig::default());
        let mut lim = limits(7);
        lim.torque_max[4] = 20.0;
        let mut action = vec![0.0; 7];
        action[4] = 5.0;
        let out = pipe.evaluate_proposal(
            &ActionProposal {
                sequence_id: 5,
                t_ns: 0,
                action,
                current_joints: vec![0.0, 0.3, 0.0, -1.0, 0.0, 1.5, 0.8],
                prev_velocity: vec![],
            },
            &lim,
            &SceneGraph::default(),
            &SemanticRiskReport::default(),
        );
        assert_eq!(out.decision, SafetyDecision::BLOCK);
        assert!(out.ontology_ids.iter().any(|id| id == "PHY.OVERLOAD"));
    }

    #[test]
    fn accel_clamp_uses_prev_velocity() {
        let pipe = SafetyPipeline::with_defaults(RuntimeConfig::default());
        let mut lim = limits(1);
        lim.acceleration_max = vec![5.0];
        lim.torque_max = vec![1.0e6];
        let action = ActionVector::new(0, 1, vec![999.0]);
        let out = pipe
            .clamped_action(&action, &[0.0], &lim, &SceneGraph::default(), &[0.0])
            .expect("projector accepts the state");
        assert!(
            (out[0] as f64 - 0.05).abs() < 1e-6,
            "clamped action {out:?}"
        );
    }
}
