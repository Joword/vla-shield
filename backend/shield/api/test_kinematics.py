"""URDF FK is a real chain, not the yaw/pitch sketch."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from shield.api.kinematics import (
    collision_pairs,
    confirm_aabb_hit,
    default_urdf_for_dof,
    fk_skeleton_for,
    load_urdf_chain,
    self_collision_pairs,
)


def test_panda_seven_dof_loads() -> None:
    """Panda fixture is 7 revolute joints, 8 skeleton points."""
    spec = default_urdf_for_dof(7)
    assert spec is not None
    path, root, ee = spec
    chain = load_urdf_chain(str(path), root, ee)
    assert chain.dof == 7
    skel = chain.skeleton([0.0] * 7)
    assert len(skel) == 8
    assert chain.joints[1].upper == 1.7628
    assert chain.joints[3].upper == -0.0698
    assert chain.joints[6].effort == 12.0


def test_proxy_wrist_does_not_mask_contacts_with_the_environment() -> None:
    spec = default_urdf_for_dof(7)
    assert spec is not None
    chain = load_urdf_chain(str(spec[0]), spec[1], spec[2])
    q = [0.0005, 0.3005, 0.0005, -1.4995, 0.0005, 1.5005, 0.0005]
    assert not collision_pairs(q, [], chain)
    ee = chain.skeleton(q)[-1]
    box = {"id": "shelf", "min": [v - 0.03 for v in ee], "max": [v + 0.03 for v in ee]}
    assert ("panda_hand", "shelf") in collision_pairs(q, [box], chain)


def test_ur5_zero_pose_reaches_forward() -> None:
    """UR5 zero pose EE is out in front; fk_skeleton_for matches the chain."""
    spec = default_urdf_for_dof(6)
    assert spec is not None
    path, root, ee = spec
    chain = load_urdf_chain(str(path), root, ee)
    assert chain.dof == 6
    skel = chain.skeleton([0.0] * 6)
    assert len(skel) == 7
    ee_xyz = skel[-1]
    # UR5 zero pose sits out in front, not at the origin.
    assert abs(ee_xyz[0]) + abs(ee_xyz[1]) + abs(ee_xyz[2]) > 0.2
    via = fk_skeleton_for([0.0] * 6, chain)
    assert via[-1] == skel[-1]


def test_adjacent_links_are_skipped() -> None:
    boxes = [
        ("l0", [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        ("l1", [0.5, 0.5, 0.5], [1.5, 1.5, 1.5]),
        ("l2", [0.4, 0.4, 0.4], [1.4, 1.4, 1.4]),
    ]
    assert self_collision_pairs(boxes) == []


def test_nonadjacent_overlap_is_self_collision() -> None:
    far = ([10.0, 10.0, 10.0], [11.0, 11.0, 11.0])
    boxes = [
        ("l0", [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]),
        ("l1", far[0], far[1]),
        ("l2", far[0], far[1]),
        ("l3", [0.2, 0.2, 0.2], [0.8, 0.8, 0.8]),
    ]
    pairs = self_collision_pairs(boxes)
    assert pairs == [("l0", "l3")]
    assert self_collision_pairs(boxes, (0, 1, 2, 3)) == pairs
    assert not self_collision_pairs(boxes, (0, 1, 1, 2))


def test_confirm_deflate_drops_grazing_hit() -> None:
    assert confirm_aabb_hit(
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.99, 0.0, 0.0],
        [2.0, 1.0, 1.0],
        0.02,
    ) is False
    assert confirm_aabb_hit(
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [0.2, 0.2, 0.2],
        [0.8, 0.8, 0.8],
        0.02,
    ) is True


def test_fixed_tool_joints_remain_in_forward_kinematics(tmp_path: Path) -> None:
    urdf = tmp_path / "fixed_tool.urdf"
    urdf.write_text(
        """<robot name="fixed_tool">
          <link name="base"/><link name="mount"/><link name="wrist"/><link name="tool"/>
          <joint name="mount_fixed" type="fixed">
            <parent link="base"/><child link="mount"/>
            <origin xyz="1 0 0" rpy="0 0 1.5707963267948966"/>
          </joint>
          <joint name="wrist_yaw" type="continuous">
            <parent link="mount"/><child link="wrist"/>
            <axis xyz="0 0 1"/><limit velocity="1"/>
          </joint>
          <joint name="tool_fixed" type="fixed">
            <parent link="wrist"/><child link="tool"/>
            <origin xyz="1 0 0"/>
          </joint>
        </robot>""",
        encoding="utf-8",
    )
    chain = load_urdf_chain(str(urdf), "base", "tool")
    assert chain.dof == 1
    assert len(chain.frames([math.pi / 2])) == 4
    assert chain.skeleton([0.0])[-1] == pytest.approx([1.0, 1.0, 0.0])
    assert chain.skeleton([math.pi / 2])[-1] == pytest.approx([0.0, 0.0, 0.0], abs=1e-9)
    assert chain.link_aabbs([math.pi / 2])[-1][0] == "tool"
