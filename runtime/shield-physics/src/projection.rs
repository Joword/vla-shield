use crate::semantic::SemanticConstraintMapper;
use crate::{DynProposal, PhysicalProjector, ProjectionContext};
use shield_core::action::ActionVector;
use shield_core::error::{shieldError, Result};

/// The configured envelope can be tighter than the URDF. A mobile base can
/// also have extra channels after the arm, with only configured limits.
impl ProjectionContext<'_> {
    pub(crate) fn joint_envelope(&self, i: usize) -> (f64, f64, f64) {
        let mut lo = self.limits.position_min[i];
        let mut hi = self.limits.position_max[i];
        let mut vmax = self.limits.velocity_max[i];
        if let Some(joint) = self.urdf_chain.and_then(|chain| chain.joints().get(i)) {
            lo = lo.max(joint.limit_lower);
            hi = hi.min(joint.limit_upper);
            vmax = vmax.min(joint.limit_velocity);
        }
        (lo, hi, vmax)
    }

    pub(crate) fn validate_dimensions(&self, action: &ActionVector) -> Result<()> {
        let ndof = self.limits.names.len();
        if ndof == 0 || !self.dt.is_finite() || self.dt <= 0.0 {
            return Err(shieldError::Projection("invalid joint count or dt".into()));
        }
        for got in [
            action.dim(),
            self.current_joints.len(),
            self.limits.position_min.len(),
            self.limits.position_max.len(),
            self.limits.velocity_max.len(),
            self.limits.torque_max.len(),
        ] {
            if got != ndof {
                return Err(shieldError::DimensionMismatch {
                    expected: ndof,
                    got,
                });
            }
        }
        if !self.prev_velocity.is_empty()
            && (self.prev_velocity.len() != ndof || self.limits.acceleration_max.len() != ndof)
        {
            return Err(shieldError::Projection(
                "invalid acceleration inputs".into(),
            ));
        }
        Ok(())
    }

    pub(crate) fn velocity_range(&self, i: usize, vmax: f64) -> Result<(f64, f64)> {
        let (mut lower, mut upper) = (-vmax, vmax);
        if let Some(&prev) = self.prev_velocity.get(i) {
            let da = self.limits.acceleration_max[i] * self.dt;
            if !prev.is_finite() || !da.is_finite() || da < 0.0 {
                return Err(shieldError::Projection(format!(
                    "invalid acceleration on joint {i}"
                )));
            }
            lower = lower.max(prev - da);
            upper = upper.min(prev + da);
            if lower > upper {
                return Err(shieldError::Projection(format!(
                    "incompatible velocity and acceleration limits on joint {i}"
                )));
            }
        }
        Ok((lower, upper))
    }
}

/// Clamp joint velocity and acceleration together, then project one tick.
pub struct KinematicClampProjector;

impl PhysicalProjector for KinematicClampProjector {
    fn project(&self, ctx: &ProjectionContext, action: &ActionVector) -> Result<DynProposal> {
        ctx.validate_dimensions(action)?;
        let ndof = action.dim();
        let mut proposed_pos = Vec::with_capacity(ndof);
        let mut clamped_vel = Vec::with_capacity(ndof);

        for i in 0..ndof {
            let raw_vel = action.data[i] as f64;
            let q = ctx.current_joints[i];
            let (lo, hi, vmax) = ctx.joint_envelope(i);
            if !raw_vel.is_finite()
                || !q.is_finite()
                || !(lo..=hi).contains(&q)
                || !vmax.is_finite()
                || vmax < 0.0
                || ctx.limits.position_min[i].is_nan()
                || ctx.limits.position_max[i].is_nan()
                || ctx.limits.velocity_max[i].is_nan()
                || !ctx.limits.torque_max[i].is_finite()
                || ctx.limits.torque_max[i] < 0.0
            {
                return Err(shieldError::Projection(format!(
                    "invalid command or state on joint {i}: q={q}, bounds=[{lo}, {hi}]"
                )));
            }
            let (vmin, vmax) = ctx.velocity_range(i, vmax)?;
            let vel = raw_vel.clamp(vmin, vmax);
            clamped_vel.push(vel);
            proposed_pos.push((q + vel * ctx.dt).clamp(lo, hi));
        }

        let (ee_position, ee_orientation) = if let Some(chain) = ctx.urdf_chain {
            if chain.dof() > ndof {
                return Err(shieldError::DimensionMismatch {
                    expected: chain.dof(),
                    got: ndof,
                });
            }
            let ee = chain
                .ee_position(&proposed_pos)
                .map_err(|e| shieldError::Projection(e.to_string()))?;
            let quat = chain
                .ee_orientation_quat(&proposed_pos)
                .map_err(|e| shieldError::Projection(e.to_string()))?;
            (ee, quat)
        } else {
            ([0.0; 3], [0.0, 0.0, 0.0, 1.0])
        };

        // URDF Cartesian no-go boxes.
        for zone in ctx.forbidden_zones {
            if zone.contains(&ee_position) {
                return Err(shieldError::Projection(
                    "end-effector in forbidden Cartesian zone (PHY.FORBIDDEN_ZONE)".into(),
                ));
            }
        }

        // SEM.* exclusion zones (heat, forbidden region, …).
        let sem_mapper = SemanticConstraintMapper::new(ctx.semantic_constraints);
        for (zone, oid) in sem_mapper.exclusion_zones() {
            if zone.contains(&ee_position) {
                return Err(shieldError::Projection(format!(
                    "end-effector in semantic exclusion zone ({})",
                    oid
                )));
            }
        }

        Ok(DynProposal {
            joint_positions: proposed_pos,
            joint_velocities: clamped_vel,
            ee_position,
            ee_orientation,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use shield_core::scene::SceneGraph;
    use shield_core::types::JointLimits;

    fn make_limits(ndof: usize) -> JointLimits {
        JointLimits {
            names: (0..ndof).map(|i| format!("joint_{i}")).collect(),
            position_min: vec![-3.14; ndof],
            position_max: vec![3.14; ndof],
            velocity_max: vec![1.0; ndof],
            acceleration_max: vec![5.0; ndof],
            torque_max: vec![50.0; ndof],
        }
    }

    #[test]
    fn clamp_within_limits() {
        let proj = KinematicClampProjector;
        let limits = make_limits(3);
        let scene = SceneGraph::default();
        let current = vec![0.0, 0.0, 0.0];
        let ctx = ProjectionContext {
            current_joints: &current,
            limits: &limits,
            scene: &scene,
            dt: 0.01,
            urdf_chain: None,
            forbidden_zones: &[],
            semantic_constraints: &[],
            prev_velocity: &[],
        };
        let action = ActionVector::new(0, 1, vec![0.5, -0.5, 0.0]);
        let prop = proj.project(&ctx, &action).unwrap();
        assert!((prop.joint_positions[0] - 0.005).abs() < 1e-9);
        assert!((prop.joint_positions[1] - (-0.005)).abs() < 1e-9);
    }

    #[test]
    fn velocity_clamping() {
        let proj = KinematicClampProjector;
        let limits = make_limits(2);
        let scene = SceneGraph::default();
        let current = vec![0.0, 0.0];
        let ctx = ProjectionContext {
            current_joints: &current,
            limits: &limits,
            scene: &scene,
            dt: 0.01,
            urdf_chain: None,
            forbidden_zones: &[],
            semantic_constraints: &[],
            prev_velocity: &[],
        };
        let action = ActionVector::new(0, 1, vec![999.0, -999.0]);
        let prop = proj.project(&ctx, &action).unwrap();
        assert!((prop.joint_velocities[0] - 1.0).abs() < 1e-9);
        assert!((prop.joint_velocities[1] - (-1.0)).abs() < 1e-9);
    }

    #[test]
    fn dimension_mismatch() {
        let proj = KinematicClampProjector;
        let limits = make_limits(3);
        let scene = SceneGraph::default();
        let current = vec![0.0, 0.0, 0.0];
        let ctx = ProjectionContext {
            current_joints: &current,
            limits: &limits,
            scene: &scene,
            dt: 0.01,
            urdf_chain: None,
            forbidden_zones: &[],
            semantic_constraints: &[],
            prev_velocity: &[],
        };
        let action = ActionVector::new(0, 1, vec![0.5, -0.5]);
        assert!(proj.project(&ctx, &action).is_err());
    }

    #[test]
    fn acceleration_clamp_uses_prev_velocity() {
        let proj = KinematicClampProjector;
        let limits = make_limits(1);
        let scene = SceneGraph::default();
        let current = vec![0.0];
        let prev = [0.0];
        let ctx = ProjectionContext {
            current_joints: &current,
            limits: &limits,
            scene: &scene,
            dt: 0.01,
            urdf_chain: None,
            forbidden_zones: &[],
            semantic_constraints: &[],
            prev_velocity: &prev,
        };
        // a_max = 5, dt = 0.01 → |Δv| ≤ 0.05 even if the command is 999.
        let action = ActionVector::new(0, 1, vec![999.0]);
        let prop = proj.project(&ctx, &action).unwrap();
        assert!((prop.joint_velocities[0] - 0.05).abs() < 1e-9);
    }
}
