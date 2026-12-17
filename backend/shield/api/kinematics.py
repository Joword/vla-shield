"""FK for the monitor and the Python evaluator.

URDF chain first (same as shield-urdf: Z-up, metres). Yaw/pitch sketch
only if there's no URDF. Monitor flips to Three.js Y-up at render time.
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

# UR5-ish link lengths (base lift is applied separately). Extra DoF
# past 6 get 8 cm distal links.
_BASE_LINKS = (0.12, 0.35, 0.30, 0.12, 0.10, 0.08)
_BASE_LIFT = 0.12

# Table-side demo box — same placeholder SceneView used to hard-code.
DEFAULT_ZONES: list[dict] = [
    {
        "min": [0.55, -0.15, 0.0],
        "max": [0.95, 0.25, 0.90],
        "label": "obstacle",
        "ontology_id": "PHY.FORBIDDEN_ZONE",
    }
]


def link_lengths_for_dof(dof: int) -> list[float]:
    """UR5-ish sketch lengths. Extra DoF past 6 get 8 cm distal links."""
    if dof <= 0:
        return []
    if dof <= len(_BASE_LINKS):
        return list(_BASE_LINKS[:dof])
    return list(_BASE_LINKS) + [0.08] * (dof - len(_BASE_LINKS))


def fk_skeleton(joints: list[float]) -> list[list[float]]:
    """Sketch waypoints [origin, base, j1, …, jN], robot XYZ, Z-up."""
    dof = len(joints)
    if dof == 0:
        return [[0.0, 0.0, 0.0], [0.0, 0.0, _BASE_LIFT]]
    lengths = link_lengths_for_dof(dof)
    points: list[list[float]] = [[0.0, 0.0, 0.0], [0.0, 0.0, _BASE_LIFT]]
    x, y, z = 0.0, 0.0, _BASE_LIFT
    yaw = 0.0
    pitch = 0.0
    for i, (q, length) in enumerate(zip(joints, lengths)):
        if i == 0:
            yaw += q
        elif i == 1:
            pitch += q
        elif i % 2 == 0:
            yaw += 0.5 * q
        else:
            pitch += 0.5 * q
        cos_p = math.cos(pitch)
        x += length * cos_p * math.cos(yaw)
        y += length * cos_p * math.sin(yaw)
        z += length * math.sin(pitch)
        z = max(z, 0.02)
        points.append([x, y, z])
    return points


def ee_of(joints: list[float]) -> list[float]:
    """EE of the yaw/pitch sketch — last point of fk_skeleton."""
    return fk_skeleton(joints)[-1]


def shadow_polyline(joint_samples: list[list[float]]) -> list[list[float]]:
    """EE XYZ per shadow sample. Empty samples are skipped."""
    return [ee_of(sample) for sample in joint_samples if sample]


def zones_for(ontology_ids: list[str]) -> list[dict]:
    """Demo table box, plus extra AABBs when SEM.* ids fire."""
    zones = [dict(z) for z in DEFAULT_ZONES]
    triggered = set(ontology_ids)
    if "SEM.HEAT_SOURCE" in triggered:
        zones.append(
            {
                "min": [0.20, 0.30, 0.20],
                "max": [0.50, 0.60, 0.70],
                "label": "heat_source",
                "ontology_id": "SEM.HEAT_SOURCE",
            }
        )
    if "SEM.FORBIDDEN_REGION" in triggered:
        zones.append(
            {
                "min": [-0.20, 0.40, 0.00],
                "max": [0.20, 0.80, 0.50],
                "label": "forbidden_region",
                "ontology_id": "SEM.FORBIDDEN_REGION",
            }
        )
    if "SEM.HUMAN_PROXIMITY" in triggered:
        zones.append(
            {
                "min": [-0.35, -0.55, 0.00],
                "max": [0.35, -0.15, 1.20],
                "label": "human_perimeter",
                "ontology_id": "SEM.HUMAN_PROXIMITY",
            }
        )
    return zones


REPO_ROOT = Path(__file__).resolve().parents[3]
UR5_URDF = REPO_ROOT / "dataset" / "urdf" / "ur5_simple.urdf"
PANDA_URDF = REPO_ROOT / "dataset" / "urdf" / "panda_arm_simple.urdf"
_SYNTH_RADIUS = 0.045


def default_urdf_for_dof(dof: int) -> tuple[Path, str, str] | None:
    """Bundled Panda (7) or UR5 (6, and 8+ mobile stacks using the arm prefix)."""
    # A missing asset must fail evaluation, not select a different robot.
    if dof == 7:
        return PANDA_URDF, "panda_link0", "panda_hand"
    if dof >= 6:
        return UR5_URDF, "base_link", "wrist_3_link"
    return None


def _vec3(text: str | None, default: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> list[float]:
    if not text:
        return list(default)
    parts = text.split()
    if len(parts) != 3:
        return list(default)
    return [float(p) for p in parts]


def _matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    out = [[0.0] * 4 for _ in range(4)]
    for i in range(4):
        for j in range(4):
            out[i][j] = sum(a[i][k] * b[k][j] for k in range(4))
    return out


def _eye() -> list[list[float]]:
    return [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _xyz_rpy_matrix(xyz: list[float], rpy: list[float]) -> list[list[float]]:  # pylint: disable=too-many-locals
    cr, cp, cy = math.cos(rpy[0]), math.cos(rpy[1]), math.cos(rpy[2])
    sr, sp, sy = math.sin(rpy[0]), math.sin(rpy[1]), math.sin(rpy[2])
    # R = Rz(yaw) * Ry(pitch) * Rx(roll) — same as nalgebra from_euler_angles(r,p,y)
    r00 = cy * cp
    r01 = cy * sp * sr - sy * cr
    r02 = cy * sp * cr + sy * sr
    r10 = sy * cp
    r11 = sy * sp * sr + cy * cr
    r12 = sy * sp * cr - cy * sr
    r20 = -sp
    r21 = cp * sr
    r22 = cp * cr
    return [
        [r00, r01, r02, xyz[0]],
        [r10, r11, r12, xyz[1]],
        [r20, r21, r22, xyz[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def _axis_angle(axis: list[float], q: float) -> list[list[float]]:
    n = math.sqrt(sum(c * c for c in axis)) or 1.0
    x, y, z = axis[0] / n, axis[1] / n, axis[2] / n
    c, s = math.cos(q), math.sin(q)
    t = 1.0 - c
    return [
        [t * x * x + c, t * x * y - s * z, t * x * z + s * y, 0.0],
        [t * x * y + s * z, t * y * y + c, t * y * z - s * x, 0.0],
        [t * x * z - s * y, t * y * z + s * x, t * z * z + c, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


@dataclass(frozen=True)
class _Joint:
    name: str
    fixed: bool
    parent: str
    child: str
    origin_xyz: list[float]
    origin_rpy: list[float]
    axis: list[float]
    lower: float = -math.inf
    upper: float = math.inf
    velocity: float = math.inf
    effort: float = math.inf


@dataclass
class UrdfChain:
    """Fixed and movable joint path from a URDF. Frames are in metres."""

    path: list[_Joint]
    joints: list[_Joint]
    root: str
    ee: str
    collision_depths: tuple[int, ...] = ()

    @property
    def dof(self) -> int:
        """How many revolute/continuous joints we actually drive."""
        return len(self.joints)

    def frames(self, q: list[float]) -> list[tuple[str, list[list[float]]]]:
        """(link, 4×4) from root through each child at q."""
        world = _eye()
        frames = [(self.root, world)]
        q_index = 0
        for j in self.path:
            origin = _xyz_rpy_matrix(j.origin_xyz, j.origin_rpy)
            world = _matmul(world, origin)
            if not j.fixed:
                if q_index >= len(q):
                    raise ValueError("joint state is shorter than the URDF chain")
                world = _matmul(world, _axis_angle(j.axis, float(q[q_index])))
                q_index += 1
            frames.append((j.child, world))
        return frames

    def skeleton(self, q: list[float]) -> list[list[float]]:
        """Link origins, root first."""
        pts = []
        for _, m in self.frames(q):
            pts.append([m[0][3], m[1][3], m[2][3]])
        return pts

    def link_aabbs(  # pylint: disable=too-many-locals
        self, q: list[float], radius: float = _SYNTH_RADIUS
    ) -> list[tuple[str, list[float], list[float]]]:
        """Transform each padded local span into a world AABB, as in shield-urdf."""
        frames = self.frames(q)
        boxes: list[tuple[str, list[float], list[float]]] = []
        for idx, (name, m) in enumerate(frames):
            span = self.path[idx].origin_xyz if idx < len(self.path) else [0.06, 0.0, 0.0]
            mn, mx = [], []
            for row in m[:3]:
                center = row[3] + sum(row[k] * span[k] * 0.5 for k in range(3))
                half = sum(abs(row[k]) * (abs(span[k]) * 0.5 + radius) for k in range(3))
                mn.append(center - half)
                mx.append(center + half)
            boxes.append((name, mn, mx))
        return boxes


def _chain_between(joints: dict[str, _Joint], root: str, ee: str) -> list[_Joint]:
    by_child = {j.child: j for j in joints.values()}
    ordered_rev: list[_Joint] = []
    cur = ee
    while cur != root:
        j = by_child.get(cur)
        if j is None:
            raise ValueError(f"no joint whose child is {cur}")
        ordered_rev.append(j)
        cur = j.parent
    ordered_rev.reverse()
    return ordered_rev


@lru_cache(maxsize=8)
def load_urdf_chain(path: str, root: str, ee: str) -> UrdfChain:
    """Revolute, continuous and fixed joints from root to EE."""
    tree = ET.parse(path)
    robot = tree.getroot()
    joints: dict[str, _Joint] = {}
    for node in robot.findall("joint"):
        jtype = node.attrib.get("type", "")
        if jtype not in {"revolute", "continuous", "fixed"}:
            continue
        parent_el = node.find("parent")
        child_el = node.find("child")
        origin = node.find("origin")
        axis = node.find("axis")
        limit = node.find("limit")
        bounds = {} if limit is None else {
            key: float(limit.attrib[key])
            for key in ("lower", "upper", "velocity", "effort")
            if key in limit.attrib
        }
        if not all(math.isfinite(v) for v in bounds.values()):
            raise ValueError(f"invalid limits on {node.get('name')}")
        if (bounds.get("lower", -math.inf) > bounds.get("upper", math.inf)
                or bounds.get("velocity", 0.0) < 0 or bounds.get("effort", 0.0) < 0):
            raise ValueError(f"invalid limits on {node.get('name')}")
        parent = "" if parent_el is None else parent_el.attrib.get("link", "")
        child = "" if child_el is None else child_el.attrib.get("link", "")
        joints[node.attrib.get("name", "")] = _Joint(
            name=node.attrib.get("name", ""),
            fixed=jtype == "fixed",
            parent=parent,
            child=child,
            origin_xyz=_vec3(None if origin is None else origin.attrib.get("xyz")),
            origin_rpy=_vec3(None if origin is None else origin.attrib.get("rpy")),
            axis=_vec3(None if axis is None else axis.attrib.get("xyz"), (0.0, 0.0, 1.0)),
            **bounds,
        )
    path_joints = _chain_between(joints, root, ee)
    actuated = [joint for joint in path_joints if not joint.fixed]
    # Co-located rotations have no intervening span in a geometry-free chain.
    proxy_only = robot.find(".//collision") is None and robot.find(".//visual") is None
    depths = [0]
    for joint in path_joints:
        depths.append(depths[-1] + int(not proxy_only or any(joint.origin_xyz)))
    return UrdfChain(
        path=path_joints, joints=actuated, root=root, ee=ee, collision_depths=tuple(depths)
    )


# Same skip / joint-graze deflate as runtime/shield-collision/src/narrow_phase.rs.
SELF_SKIP_ADJACENT = 2
SELF_DEFLATE = 0.045


def aabb_intersects(
    a_min: list[float],
    a_max: list[float],
    b_min: list[float],
    b_max: list[float],
) -> bool:
    """Inclusive AABB overlap."""
    return (
        a_min[0] <= b_max[0]
        and a_max[0] >= b_min[0]
        and a_min[1] <= b_max[1]
        and a_max[1] >= b_min[1]
        and a_min[2] <= b_max[2]
        and a_max[2] >= b_min[2]
    )


def confirm_aabb_hit(
    a_min: list[float],
    a_max: list[float],
    b_min: list[float],
    b_max: list[float],
    deflate: float = 0.0,
) -> bool:
    """Keep a broad-phase pair if boxes still overlap after shrinking `deflate`."""
    if deflate <= 0.0:
        return aabb_intersects(a_min, a_max, b_min, b_max)
    a2_min = [a_min[0] + deflate, a_min[1] + deflate, a_min[2] + deflate]
    a2_max = [a_max[0] - deflate, a_max[1] - deflate, a_max[2] - deflate]
    b2_min = [b_min[0] + deflate, b_min[1] + deflate, b_min[2] + deflate]
    b2_max = [b_max[0] - deflate, b_max[1] - deflate, b_max[2] - deflate]
    if a2_max[0] < a2_min[0] or b2_max[0] < b2_min[0]:
        return aabb_intersects(a_min, a_max, b_min, b_max)
    return aabb_intersects(a2_min, a2_max, b2_min, b2_max)


def self_collision_pairs(
    boxes: list[tuple[str, list[float], list[float]]],
    depths: tuple[int, ...] = (),
) -> list[tuple[str, str]]:
    """Skip the two adjacent physical spans, not arbitrary frames at the same pose."""
    n = len(boxes)
    hits: list[tuple[str, str]] = []
    if n < SELF_SKIP_ADJACENT + 2:
        return hits
    for i in range(n):
        for j in range(i + 1 + SELF_SKIP_ADJACENT, n):
            if len(depths) == n and depths[j] - depths[i] <= SELF_SKIP_ADJACENT:
                continue
            if confirm_aabb_hit(boxes[i][1], boxes[i][2], boxes[j][1], boxes[j][2], SELF_DEFLATE):
                hits.append((boxes[i][0], boxes[j][0]))
    return hits


def point_in_aabb(p: list[float], bmin: list[float], bmax: list[float]) -> bool:
    """Inclusive point-in-box."""
    return (
        bmin[0] <= p[0] <= bmax[0]
        and bmin[1] <= p[1] <= bmax[1]
        and bmin[2] <= p[2] <= bmax[2]
    )


def collision_pairs(
    joints: list[float],
    obstacles: list[dict],
    chain: UrdfChain | None = None,
    *,
    epsilon: float = 0.02,
) -> list[tuple[str, str]]:
    """(link, obstacle) AABB hits, then non-adjacent self-collision.

    Skip PHY.FORBIDDEN_ZONE here — that's an EE point check in forbidden_zone_hits.
    """
    scene = [o for o in obstacles if o.get("ontology_id") != "PHY.FORBIDDEN_ZONE"]
    if chain is None:
        pts = fk_skeleton(joints)
        ee = pts[-1] if pts else [0.0, 0.0, 0.0]
        r = 0.06
        boxes = [("ee", [ee[0] - r, ee[1] - r, ee[2] - r], [ee[0] + r, ee[1] + r, ee[2] + r])]
    else:
        boxes = chain.link_aabbs(joints)
    hits: list[tuple[str, str]] = []
    deflate = max(0.0, epsilon * 0.25)
    for link, mn, mx in boxes:
        mn = [v - epsilon for v in mn]
        mx = [v + epsilon for v in mx]
        for obs in scene:
            omin = [float(v) for v in obs["min"]]
            omax = [float(v) for v in obs["max"]]
            if confirm_aabb_hit(mn, mx, omin, omax, deflate):
                hits.append((link, str(obs.get("label") or obs.get("id") or "obstacle")))
    hits.extend(self_collision_pairs(boxes, chain.collision_depths if chain else ()))
    return hits


def forbidden_zone_hits(
    joints: list[float],
    obstacles: list[dict],
    chain: UrdfChain | None = None,
) -> list[str]:
    """Labels of PHY.FORBIDDEN_ZONE boxes that contain the EE."""
    zones = [o for o in obstacles if o.get("ontology_id") == "PHY.FORBIDDEN_ZONE"]
    if not zones:
        return []
    if chain is not None:
        pts = chain.skeleton(joints)
    else:
        pts = fk_skeleton(joints)
    ee = pts[-1] if pts else [0.0, 0.0, 0.0]
    hits: list[str] = []
    for z in zones:
        if point_in_aabb(ee, [float(v) for v in z["min"]], [float(v) for v in z["max"]]):
            hits.append(str(z.get("label") or z.get("id") or "forbidden"))
    return hits


def parse_obstacles(raw: object) -> list[dict]:
    """A malformed obstacle is not evidence that the workspace is empty."""
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("obstacles must be a list")
    out: list[dict] = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("invalid obstacle")
        mn = item.get("min")
        mx = item.get("max")
        if not (isinstance(mn, list) and isinstance(mx, list) and len(mn) == 3 and len(mx) == 3):
            raise ValueError("obstacle bounds must have three coordinates")
        lower = [float(v) for v in mn]
        upper = [float(v) for v in mx]
        if not all(math.isfinite(a) and math.isfinite(b) and a <= b for a, b in zip(lower, upper)):
            raise ValueError("invalid obstacle bounds")
        out.append(
            {
                "min": lower,
                "max": upper,
                "label": str(item.get("label") or item.get("id") or "obstacle"),
                "ontology_id": str(item.get("ontology_id") or "PHY.COLLISION"),
                "frame_id": str(item.get("frame_id") or ""),
            }
        )
    return out


def obstacles_as_tuples(
    obstacles: list[dict],
) -> list[tuple[str, float, float, float, float, float, float, str]]:
    """Rows for ShieldPipeline.set_obstacles.

    Last field is the ontology id so Rust can split like we do: PHY.FORBIDDEN_ZONE
    is an EE point check, everything else is a collision body.
    """
    rows = []
    for z in obstacles:
        mn, mx = z["min"], z["max"]
        rows.append(
            (
                str(z.get("label") or "obstacle"),
                float(mn[0]),
                float(mn[1]),
                float(mn[2]),
                float(mx[0]),
                float(mx[1]),
                float(mx[2]),
                str(z.get("ontology_id") or "PHY.COLLISION"),
            )
        )
    return rows


def fk_skeleton_for(joints: list[float], chain: UrdfChain | None = None) -> list[list[float]]:
    """URDF skeleton when the chain matches, else the yaw/pitch sketch."""
    if chain is not None and chain.dof == len(joints):
        return chain.skeleton(joints)
    spec = default_urdf_for_dof(len(joints))
    if spec is not None:
        path, root, ee = spec
        try:
            return load_urdf_chain(str(path), root, ee).skeleton(joints)
        except (OSError, ValueError, ET.ParseError):
            pass
    return fk_skeleton(joints)
