#!/usr/bin/env python3
"""
Pose a body named "box" along (center, normal) samples loaded from an NPZ.
- Expects the "box" body to have a FREE joint.
- Positions the box at each voxel center and orients its +Z axis to the voxel's normal.
- Switches to the next sample every --period seconds, with visualization.
- NEW: offset the position along the normal by --offset meters.

Usage:
  python play_normals.py --xml scene.xml --npz surface_voxels_normals_nbhd.npz --period 1.0 --offset 0.02
"""

import logging
from time import sleep
from typing import Protocol
import uuid
import numpy as np
import mujoco
import mujoco.viewer
from itertools import product
from tqdm import tqdm
# import tacto
from TaximSensor import TaximSensor
# ---------- math utils ----------
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)


class SampleWriter(Protocol):
    def save_sample(self, sample: dict) -> None:
        ...


def bgr_to_rgb(bgr: np.ndarray) -> np.ndarray:
    rgb = bgr[..., ::-1]  # BGR -> RGB
    return rgb

def rgb_to_bgr(rgb: np.ndarray) -> np.ndarray:
    bgr = rgb[..., ::-1]  # RGB -> BGR
    return bgr

def _normalize(v, eps=1e-12):
    n = np.linalg.norm(v)
    return v / (n if n > eps else 1.0)


def quat_from_mat(R):
    """Convert 3x3 rotation matrix to quaternion (w, x, y, z)."""
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
    tr = m00 + m11 + m22
    if tr > 0.0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (m21 - m12) / S
        y = (m02 - m20) / S
        z = (m10 - m01) / S
    elif (m00 > m11) and (m00 > m22):
        S = np.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / S
        x = 0.25 * S
        y = (m01 + m10) / S
        z = (m02 + m20) / S
    elif m11 > m22:
        S = np.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / S
        x = (m01 + m10) / S
        y = 0.25 * S
        z = (m12 + m21) / S
    else:
        S = np.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / S
        x = (m02 + m20) / S
        y = (m12 + m21) / S
        z = 0.25 * S
    q = np.array([w, x, y, z], dtype=float)
    return q / (np.linalg.norm(q) + 1e-12)


def quat_align_z_to(n, world_up=np.array([0.0, 0.0, 1.0])):
    """
    Quaternion that maps the body's +Z axis to the given normal `n`.
    Uses a fixed world_up to resolve roll.
    """
    z = _normalize(np.asarray(n, dtype=float))
    up = _normalize(world_up.astype(float))
    z *= -1  # To make the pad face the object
    # up *= -1 # To make the digit sensor be oriented "up"
    if abs(np.dot(z, up)) > 0.95:
        up = np.array([0.0, 1.0, 0.0], dtype=float)
    x = _normalize(np.cross(up, z))
    y = np.cross(z, x)
    R = np.stack([x, y, z], axis=1)  # columns are body axes in world coords
    return quat_from_mat(R)


# ---------- new: position offset helper ----------


def offset_along_normal(position, normal, amount):
    """
    Offset a position by `amount` meters along `normal`.
    Positive amount moves in the normal direction; negative goes opposite.
    """
    n = _normalize(np.asarray(normal, dtype=float))
    p = np.asarray(position, dtype=float)
    return p + amount * n


# ---------- mujoco helpers ----------
def get_body_pose(model: mujoco.MjModel, data: mujoco.MjData, body_name: str):
    """
    Return the world pose of a MuJoCo body:
      - pos_w : (3,) world position
      - quat_wxyz : (4,) world orientation quaternion (w, x, y, z)
      - R_w : (3,3) world rotation matrix (columns = body axes in world)
      - T_w : (4,4) homogeneous transform (world ← body)
    Notes:
      - Call mj_forward/model step before this if you've just changed qpos.
    """
    try:
        b_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    except Exception as e:
        raise ValueError(f'Body "{body_name}" not found') from e

    # World position/orientation from MuJoCo (already computed after mj_forward/mj_step)
    pos_w = data.xpos[b_id].copy()          # (3,)
    quat_wxyz = data.xquat[b_id].copy()     # (4,) (w,x,y,z)
    xmat = data.xmat[b_id].reshape(3, 3)    # (3,3) row-major

    # MuJoCo's xmat rows are world axes of the body? Practically, use as a proper R.
    R_w = xmat.copy()

    # Build 4x4 transform (world ← body)
    T_w = np.eye(4)
    T_w[:3, :3] = R_w
    T_w[:3,  3] = pos_w
    return pos_w, quat_wxyz, R_w, T_w

def get_free_joint_for_body(model, body_name="box"):
    """
    Find the FREE joint controlling the named body.
    Returns (joint_id, qpos_addr) or raises with a clear message.
    """
    try:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
    except Exception:
        raise RuntimeError(f'No body named "{body_name}" in the model.')

    jnt_adr = model.body_jntadr[body_id]
    jnt_num = model.body_jntnum[body_id]
    if jnt_num < 1:
        raise RuntimeError(f'Body "{body_name}" has no joints. Add a FREE joint.')

    jid = jnt_adr  # first joint on the body
    if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE:
        raise RuntimeError(
            f'Joint on body "{body_name}" is not FREE. Please make it a free joint.'
        )

    qpos_adr = model.jnt_qposadr[jid]  # index in qpos (7 numbers for FREE)
    return jid, qpos_adr


def set_free_pose(data, qpos_adr, pos, quat_wxyz):
    """Write a free-joint pose into qpos and zero qvel."""
    data.qpos[qpos_adr : qpos_adr + 3] = pos
    data.qpos[qpos_adr + 3 : qpos_adr + 7] = quat_wxyz
    data.qvel[qpos_adr : qpos_adr + 6] = 0.0  # zero linear + angular vel


def _body_id(model, name):
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)


def _geom_id(model, name: str) -> int:
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)


def _geom_ids_of_body(model, body_name):
    """Return a Python set of geom ids belonging to a given body name."""
    bid = _body_id(model, body_name)
    # model.geom_bodyid is an array mapping geom -> body id
    return {i for i in range(model.ngeom) if model.geom_bodyid[i] == bid}


def _bodies_in_contact(model, data, body_a, body_b):
    """
    True if any contact exists between any geoms belonging to body_a and body_b.
    Call after mj_step/mj_forward.
    """
    # cache sets on first call
    if not hasattr(_bodies_in_contact, "_cache"):
        _bodies_in_contact._cache = {}
    key_a = ("geomset", body_a)
    key_b = ("geomset", body_b)
    if key_a not in _bodies_in_contact._cache:
        _bodies_in_contact._cache[key_a] = _geom_ids_of_body(model, body_a)
    if key_b not in _bodies_in_contact._cache:
        _bodies_in_contact._cache[key_b] = _geom_ids_of_body(model, body_b)
    set_a = _bodies_in_contact._cache[key_a]
    set_b = _bodies_in_contact._cache[key_b]

    for k in range(data.ncon):
        con = data.contact[k]
        g1, g2 = con.geom1, con.geom2
        if (g1 in set_a and g2 in set_b) or (g1 in set_b and g2 in set_a):
            return True
    return False


def _check_for_geom_contact(model, data, geom_name="digit_pad"):
    """True if any contact exists involving the named pad geom."""
    if not hasattr(_check_for_geom_contact, "_cache"):
        _check_for_geom_contact._cache = {}
    if geom_name not in _check_for_geom_contact._cache:
        try:
            _check_for_geom_contact._cache[geom_name] = mujoco.mj_name2id(
                model, mujoco.mjtObj.mjOBJ_GEOM, geom_name
            )
        except Exception:
            raise RuntimeError(f'No geom named "{geom_name}" in the model.')

    geom_id = _check_for_geom_contact._cache[geom_name]

    for k in range(data.ncon):
        con = data.contact[k]
        if con.geom1 == geom_id or con.geom2 == geom_id:
            return True
    return False

def penetration_stats_between_geoms(model, data, geom_a, geom_b):
    """
    Compute penetration statistics between any geoms of body_a and body_b.
    Returns:
        count          : number of active contact points between these bodies
        max_penetration: largest (-dist) among contacts, clipped at 0 (meters)
        min_dist       : smallest raw signed distance (can be >0 if margin is used)
    Notes:
        - Requires that you have called mj_forward or mj_step before (to populate contacts).
        - If geom margins are >0, you may get contacts with dist > 0 (no real penetration).
    """
    geom_a = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_a)
    geom_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom_b)

    count = 0
    min_dist = np.inf
    max_pen = 0.0

    for k in range(data.ncon):
        c = data.contact[k]
        g1, g2 = c.geom1, c.geom2
        if (g1 == geom_a and g2 == geom_b) or (g1 == geom_b and g2 == geom_a):
            count += 1
            d = float(c.dist)  # signed meters
            min_dist = min(min_dist, d)
            max_pen = max(max_pen, max(0.0, -d))  # penetration depth (meters)

    if count == 0:
        min_dist = np.inf
        max_pen = 0.0
    return count, max_pen, min_dist

def penetration_stats_between_bodies(model, data, body_a, body_b):
    """
    Compute penetration statistics between any geoms of body_a and body_b.
    Returns:
        count          : number of active contact points between these bodies
        max_penetration: largest (-dist) among contacts, clipped at 0 (meters)
        min_dist       : smallest raw signed distance (can be >0 if margin is used)
    Notes:
        - Requires that you have called mj_forward or mj_step before (to populate contacts).
        - If geom margins are >0, you may get contacts with dist > 0 (no real penetration).
    """
    geoms_a = _geom_ids_of_body(model, body_a)
    geoms_b = _geom_ids_of_body(model, body_b)

    count = 0
    min_dist = np.inf
    max_pen = 0.0

    for k in range(data.ncon):
        c = data.contact[k]
        g1, g2 = c.geom1, c.geom2
        if (g1 in geoms_a and g2 in geoms_b) or (g1 in geoms_b and g2 in geoms_a):
            count += 1
            d = float(c.dist)  # signed meters
            min_dist = min(min_dist, d)
            max_pen = max(max_pen, max(0.0, -d))  # penetration depth (meters)

    if count == 0:
        min_dist = np.inf
        max_pen = 0.0
    return count, max_pen, min_dist


def penetration_stats_between_body_and_geom(model, data, body, geom):
    """
    Compute penetration statistics between any geoms of `body` and the named `geom`.
    Returns:
        count          : number of active contact points between these bodies
        max_penetration: largest (-dist) among contacts, clipped at 0 (meters)
        min_dist       : smallest raw signed distance (can be >0 if margin is used)
    Notes:
        - Requires that you have called mj_forward or mj_step before (to populate contacts).
        - If geom margins are >0, you may get contacts with dist > 0 (no real penetration).
    """
    # Get the list of geoms for the given body
    geoms_a = _geom_ids_of_body(model, body)
    try:
        geom_b = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, geom)
    except Exception:
        raise RuntimeError(f'No geom named "{geom}" in the model.')
    geoms_b = {geom_b}

    count = 0
    min_dist = np.inf
    max_pen = 0.0

    for k in range(data.ncon):
        c = data.contact[k]
        g1, g2 = c.geom1, c.geom2
        if (g1 in geoms_a and g2 in geoms_b) or (g1 in geoms_b and g2 in geoms_a):
            count += 1
            d = float(c.dist)  # signed meters
            min_dist = min(min_dist, d)
            max_pen = max(max_pen, max(0.0, -d))  # penetration depth (meters)

    if count == 0:
        min_dist = np.inf
        max_pen = 0.0
    return count, max_pen, min_dist


def bodies_penetrating(model, data, body_a, body_b, penetration_tol=0.0):
    """
    True if bodies interpenetrate by more than penetration_tol (meters).
    Set penetration_tol > 0 to 'relax' sensitivity.
    """
    _, max_pen, _ = penetration_stats_between_bodies(model, data, body_a, body_b)
    return max_pen > penetration_tol


def body_and_geom_penetrating(model, data, body, geom, penetration_tol=0.0):
    """
    True if body and geom interpenetrate by more than penetration_tol (meters).
    Set penetration_tol > 0 to 'relax' sensitivity.
    """
    _, max_pen, _ = penetration_stats_between_body_and_geom(model, data, body, geom)
    return max_pen > penetration_tol

def find_best_contact_pad_vs_body(
    model, data, pad_geom_name: str, target_body_name: str
):
    """
    Return the deepest (most negative dist) contact between a specific PAD geom
    and ANY geom on the target body. If none, return None.
    Returns dict: { 'pos': (3,), 'normal': (3,), 't1': (3,), 't2': (3,), 'dist': float, 'geom1': int, 'geom2': int }
    """
    pad_id = _geom_id(model, pad_geom_name)
    tgt_geoms = _geom_ids_of_body(model, target_body_name)

    best = None
    best_dist = np.inf
    for k in range(data.ncon):
        con = data.contact[k]
        g1, g2 = con.geom1, con.geom2
        if not (
            (g1 == pad_id and g2 in tgt_geoms) or (g2 == pad_id and g1 in tgt_geoms)
        ):
            continue

        d = float(con.dist)  # signed (m)
        if d < best_dist:
            best_dist = d
            # frame is 3x3; take third column as normal in world frame
            F = np.array(con.frame, dtype=float).reshape(3, 3)
            t1 = F[:, 0]
            t2 = F[:, 1]
            n = F[:, 2]  # by convention, n points from geom2 -> geom1
            # If pad is geom2, flip normal so it points "out of" pad for consistency
            if g2 == pad_id:
                n = -n
                t1 = -t1  # keep RHS if you care; not strictly necessary
            best = {
                "pos": np.array(con.pos, dtype=float).copy(),
                "normal": n / (np.linalg.norm(n) + 1e-12),
                "t1": t1 / (np.linalg.norm(t1) + 1e-12),
                "t2": t2 / (np.linalg.norm(t2) + 1e-12),
                "dist": d,
                "geom1": g1,
                "geom2": g2,
            }
    return best  # or None


# --- small linear algebra helpers ---
def Rx(a):  # roll
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def Ry(a):  # pitch
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def Rz(a):  # yaw
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def quat_from_mat(R):
    # Same as before in your code; keep one version only
    m00, m01, m02 = R[0, 0], R[0, 1], R[0, 2]
    m10, m11, m12 = R[1, 0], R[1, 1], R[1, 2]
    m20, m21, m22 = R[2, 0], R[2, 1], R[2, 2]
    tr = m00 + m11 + m22
    if tr > 0:
        S = np.sqrt(tr + 1.0) * 2.0
        w = 0.25 * S
        x = (m21 - m12) / S
        y = (m02 - m20) / S
        z = (m10 - m01) / S
    elif (m00 > m11) and (m00 > m22):
        S = np.sqrt(1.0 + m00 - m11 - m22) * 2.0
        w = (m21 - m12) / S
        x = 0.25 * S
        y = (m01 + m10) / S
        z = (m02 + m20) / S
    elif m11 > m22:
        S = np.sqrt(1.0 + m11 - m00 - m22) * 2.0
        w = (m02 - m20) / S
        x = (m01 + m10) / S
        y = 0.25 * S
        z = (m12 + m21) / S
    else:
        S = np.sqrt(1.0 + m22 - m00 - m11) * 2.0
        w = (m10 - m01) / S
        x = (m02 + m20) / S
        y = (m12 + m21) / S
        z = 0.25 * S
    q = np.array([w, x, y, z], float)
    return q / np.linalg.norm(q)


def quat_mul(q1, q2):  # Hamilton product (wxyz)
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        float,
    )


def rot_world_about_pivot(pos_w, quat_wxyz, R_world, pivot_w):
    """
    Apply world rotation R_world about world pivot 'pivot_w'.
    Keeps pivot fixed. Returns new (pos, quat).
    """
    # orientation: world-left-multiply
    dq = quat_from_mat(R_world)
    q_new = quat_mul(dq, quat_wxyz)
    # position: rotate vector around pivot
    v = pos_w - pivot_w
    v_new = R_world @ v
    p_new = pivot_w + v_new
    return p_new, q_new / np.linalg.norm(q_new)


def body_axes_in_world(quat_wxyz):
    # columns are body X,Y,Z axes in world frame
    # turn quaternion into rotation matrix
    w, x, y, z = quat_wxyz
    R = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        float,
    )
    return R  # columns are body axes


def wiggle_rpy_about_contact(
    pos,
    quat,
    contact_frame,
    pivot,
    roll=0.0,
    pitch=0.0,
    yaw=0.0,
    degrees=False,
    frame="contact",
):
    """
    Apply RPY about a pivot (the contact point), in the chosen frame.
    frame:
      - 'contact': X=t1, Y=t2, Z=n (MuJoCo contact frame)
      - 'world'  : X=world X, Y=world Y, Z=world Z
      - 'body'   : X=body +X, Y=body +Y, Z=body +Z (current pose)
    contact_frame: dict with keys 't1','t2','normal' (unit 3-vectors in world)
    pivot: 3-vector world position (e.g., con.pos)
    roll/pitch/yaw: angles to apply (ZYX convention internally uses Rx, Ry, Rz on those local axes)
    """
    if degrees:
        roll, pitch, yaw = np.deg2rad([roll, pitch, yaw])

    # local delta rotation: R_local = Rz(yaw) @ Ry(pitch) @ Rx(roll)
    R_local = Rz(yaw) @ Ry(pitch) @ Rx(roll)

    # choose basis in world frame
    if frame == "contact":
        x = contact_frame["t1"]
        y = contact_frame["t2"]
        z = contact_frame["normal"]
        R_basis = np.column_stack([x, y, z])  # world←local
    elif frame == "world":
        R_basis = np.eye(3)
    elif frame == "body":
        R_basis = body_axes_in_world(quat)  # columns are body axes in world
    else:
        raise ValueError("frame must be 'contact', 'world', or 'body'")

    # world delta: R_world = R_basis @ R_local @ R_basis.T
    R_world = R_basis @ R_local @ R_basis.T

    # apply about pivot
    return rot_world_about_pivot(pos, quat, R_world, pivot)

# ----- Camera rendering ----
def get_camera_id(model, camera_name: str) -> int:
    """Resolve a MuJoCo camera name to its numeric id."""
    return mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, camera_name)

def render_cams(model, data, camera_names, renderer):
    rgbs = {}
    for cam_name in camera_names:
        cam_id = get_camera_id(model, cam_name)
        cam_rgb = renderer.render(data, cam_id)
        rgbs[cam_name] = cam_rgb
    return rgbs
class OffscreenRenderer:
    """Reuse this between frames for speed."""
    def __init__(self, model: mujoco.MjModel, height: int = 480, width: int = 640):
        self.renderer = mujoco.Renderer(model, height, width)

    def render(self, data: mujoco.MjData, camera) -> np.ndarray:
        """
        Render RGB from the given camera.
        `camera` can be a camera name (str) or id (int).
        Returns uint8 array of shape (H, W, 3).
        """
        # Most recent MuJoCo builds accept either name or id here
        self.renderer.update_scene(data, camera=camera)
        rgb = self.renderer.render()
        # Ensure uint8
        if rgb.dtype != np.uint8:
            rgb = (np.clip(rgb, 0, 1) * 255).astype(np.uint8)
        return rgb

    def close(self):
        self.renderer.close()

# ---------- main ----------

from norm2tex.normals import BUMP_DIRECTION
def sample(
    tar_writer: SampleWriter,
    xml: str,
    centers: np.ndarray,
    normals: np.ndarray,
    digit_body: str,
    digit_pad: str,
    digit_nc_geoms: list[str],
    target_body: str,
    target_geom: str,
    target_mesh_name = None,
    normal_map_path: str|None = None,
    tacto_site: str = "tacto_pad",
    offset: float = 0.05,
    offset_step: float = 0.0001,
    min_offset: float = -0.01,
    digit_nc_tolerance: float = 0.003,
    touch_pen_threshold: float = 0.003,
    translate: bool = False,
    x_range: tuple = (-0.006, 0.006),
    y_range: tuple = (-0.008, 0.008),
    translate_steps: int = 5,
    wiggle: bool = False,
    wiggle_range: tuple = (-30, 30.0),
    wiggle_steps: int = 5,
    rotate_range: tuple = (-180.0, 180.0),
    rotate_steps: int = 20,
    global_cams: int = 3,
    visualize: bool = True,
    period: float = 0.0,
    label: str|None = None,
    bg_file: str|None = None,
    gelmap_file: str|None = None,
    cycle_bg: bool = True,
    texture_bump_scale_mm: float = 0.5,
    texture_bump_direction = BUMP_DIRECTION.ZERO_CENTERED,
):
    """
    Params:
    - xml (str): path to MuJoCo XML/MJCF scene
    - centers (np.ndarray): (N,3) array of sample positions
    - normals (np.ndarray): (N,3) array of sample normals
    - digit_body (str): name of the body to pose (should have a FREE joint)
    - digit_nc_geoms (list[str]): list of geoms on the digit_body that should not collide with target
    - target_body (str): name of the target body to check for contact
    - target_geom (str): name of the target geom to add to the tacto sensor
    - tacto_site (str): name of the site where the tacto sensor is located
    - offset (float): meters to offset along the normal at the start of each sample
    - offset_step (float): meters to decrease the offset per sim step until contact
    - min_offset (float): minimum offset along the normal, allowed from the center (to prevent going too far)
    - digit_nc_tolerance (float): penetration tolerance for the non-colliding geoms on the digit body
    - touch_force_threshold (float): force threshold for touch detection
    - wiggle_range (float): the DEGREE range (+/-) of rpy wiggles to apply about contact
    - wiggle_steps (int): the number of steps to interpolate wiggle_range by in each axis
    - visualize (bool): whether to show the mujoco and tacto viewer
    - period (float): seconds to hold each pose. Only used if visualize is True.
    """
    # Load scene
    model = mujoco.MjModel.from_xml_path(xml)
    data = mujoco.MjData(model)
    _, qpos_adr = get_free_joint_for_body(model, digit_body)

    if centers.shape != normals.shape or centers.shape[1] != 3:
        raise ValueError("centers and normals must both be (N, 3).")
    N = centers.shape[0]
    if N == 0:
        raise ValueError("No samples in NPZ (N=0).")
    # Initialize pose to the first sample (with offset)
    i = 0
    cur_offset = max(offset, min_offset)
    nrm = _normalize(normals[i])
    pos = offset_along_normal(centers[i], nrm, offset)
    quat = quat_align_z_to(nrm)
    logger.info(f"Sampling {len(normals)} poses around the object.")
    set_free_pose(data, qpos_adr, pos, quat)
    mujoco.mj_step(model, data)

    # Set up the taxim
    # gelsight_r1.5
    
    taxim_sensor = TaximSensor(
        sensor_type='digit',
        resize=(240, 320),
        preprocess_bg=True,
        texture_bump_scale_mm=texture_bump_scale_mm,
        bg_file=bg_file,
        gelmap_file=gelmap_file,
        raster_backend="cuda",
    )
    print("Initializing taxim sensor with cuda")
    taxim_sensor.add_geom_mujoco(
        target_geom, 
        model, 
        data, 
        target_mesh_name, 
        normal_map_path, 
        texture_map_direction=texture_bump_direction, 
    )
    taxim_sensor.add_camera_mujoco(tacto_site, model, data)
    taxim_sensor.set_sensor_pad_geom("digit_pad")
    # taxim_sensor.change_bg(58)
    cycle_bg = True
    add_noise=True
    # Set up the camera renderer
    H = 256
    W = 256
    renderer = OffscreenRenderer(model, H, W)
    camera_names = [f"global_cam{i+1}" for i in range(global_cams)]
    # camera_names.append("tacto_cam")
    tacto_cam_name = "tacto_cam"

    # Set up the main loop
    viewer = None
    running = True
    contact_found = False
    move_to_next = False
    new_center = True
    # data_dict = {"frames":{}} # should be pre_pose, post_pose, (pre/post)_global_cam, (pre/post)_tacto_cam, and tacto
    # def clear_data_dict():
    #     data_dict.clear()
    #     data_dict["frames"] = {}
    sample_dict = {}
    def clear_sample_dict():
        sample_dict.clear()
    if visualize:
        viewer = mujoco.viewer.launch_passive(model, data)

    def viewer_is_running():
        if visualize:
            return viewer.is_running()
        else:
            return True

    def sync_viewer():
        if visualize:
            viewer.sync()
            sleep(0.01666)
    logger.info("Setup finished, starting main sampling loop.")
    while viewer_is_running() and running:
        # Hold current pose (prevent dynamics drift)
        set_free_pose(data, qpos_adr, pos, quat)
        # Step simulation one step
        mujoco.mj_forward(model, data)
        
        if(new_center):
            ##
            # If we have a new center, reset variables and render global cameras
            # Render global cameras and tacto camera, store in data_dict 
            ##
            # clear_sample_dict()
            # for cam_name in camera_names:
            #     cam_id = get_camera_id(model, cam_name)
            #     cam_rgb = renderer.render(data, cam_id)
            #     # iio.imwrite(f"{cam_name}.png", cam_rgb)
            #     data_dict["frames"]["pre_" + cam_name] = {"rgb": {"data": cam_rgb}}
            # also save the sensor pose
            # pre_pose_t, pre_pose_q, _, _ = get_body_pose(model, data, digit_body)
            # pre_pose = np.hstack([pre_pose_t, pre_pose_q])
            # data_dict["pre_pose"] = pre_pose
            # cam_id = get_camera_id(model, tacto_cam_name)
            # cam_rgb = renderer.render(data, cam_id)
            # sample_dict['ideal_wrist.npy'] = cam_rgb
            new_center = False
        if not contact_found:
            if _bodies_in_contact(model, data, digit_body, target_body):
                contact_found = True
                pad_contact = _check_for_geom_contact(model, data, digit_pad)
                # Allow a little penetration wiggle room for non-pad geoms in Digit
                nc_body_penetration = [
                    body_and_geom_penetrating(
                        model, data, target_body, g, penetration_tol=digit_nc_tolerance
                    )
                    for g in digit_nc_geoms
                ]
                nc_body_penetration = any(nc_body_penetration)

                if pad_contact and not nc_body_penetration:
                    # TODO: Need to tune how much contact is happening so that
                    # the generated images actually look good
                    mujoco.mj_step(model, data)

                    ##
                    # Adjust for contact forces once a valid contact has been found
                    ##
                    # Check degree of penetration
                    count, touch_pen, min_dist = penetration_stats_between_geoms(model, data, digit_pad, "target_collision")
                    
                    while (
                        touch_pen < touch_pen_threshold and cur_offset > min_offset
                    ):
                        cur_offset = max(min_offset, cur_offset - (offset_step * 0.1))
                        pos = offset_along_normal(centers[i], nrm, cur_offset)
                        set_free_pose(data, qpos_adr, pos, quat)
                        mujoco.mj_step(model, data)
                        sync_viewer()
                        count, touch_pen, min_dist = penetration_stats_between_geoms(model, data, digit_pad, "target_collision")
                    if touch_pen < touch_pen_threshold:
                        logger.debug(
                            f"{i}: Reached min offset {min_offset:g} m without sufficient touch force."
                        )
                        # clear_data_dict()
                        continue
                    ##
                    # Check: if there is nothing rendered in the depth image, discard the sample
                    ##
                    blank_render = taxim_sensor.render_blank_taxim()
                    tacto_rgb, tacto_depth, tacto_pcn = taxim_sensor.render_taxim(model, data, visualize=visualize, pcn_add_noise=add_noise, cycle_bg=cycle_bg)
                    rgbs = render_cams(model, data, camera_names, renderer)
                    if np.sum(np.abs(tacto_depth)) < 1e-1:
                        logger.debug(f"{i}: No depth data rendered.")
                        # clear_data_dict()
                        continue
                    else:
                        logger.debug(f"{i}: Valid depth data rendered at {np.sum(np.abs(tacto_depth))}")
                    # # At this point, we have a valid contact and a valid tacto image,
                    # # So we should save that data and pass it to data writing function
                    # data_dict["tacto"] = {"floating": {"rgb": {"data": tacto_rgbs[0]}, "depth": {"data": tacto_depths[0]}}}
                    # post_pose_t, post_pose_q, _, _ = get_body_pose(model, data, digit_body)
                    # post_pose = np.hstack([post_pose_t, post_pose_q])
                    # data_dict["post_pose"] = post_pose
                    # for cam_name in camera_names:
                    #     assert "pre_" + cam_name in data_dict["frames"], f"pre_{cam_name} data missing!"
                    #     cam_id = get_camera_id(model, cam_name)
                    #     cam_rgb = renderer.render(data, cam_id)
                    #     data_dict["frames"]["post_" + cam_name] = {"rgb": {"data": cam_rgb}}
                    # # Offload data_dict to the parquet writing class,
                    # # and then purge the data_dict content for the next sample
                    """ offload to writer here """
                    # data_recorder.push_to_queue(data_dict)
                    # clear_data_dict()

                    ##
                    # Move and wiggle logic
                    ##
                    rgbs = render_cams(model, data, camera_names, renderer)
                    for cam_name in camera_names:
                        sample_dict[cam_name + "_rgb.npy"] = rgbs[cam_name]
                    sample_dict['__key__'] = uuid.uuid4().hex
                    # sample_dict['blank_tactile.npy'] = taxim_sensor.get_current_bg()
                    sample_dict['blank_tactile.npy'] = blank_render
                    sample_dict['tactiles.npy'] = tacto_rgb
                    sample_dict['tactile_depth.npy'] = tacto_depth
                    sample_dict['partial_mesh_normalized.npy'] = tacto_pcn
                    sample_dict['straight.npy'] = True
                    if label is not None:
                        sample_dict['label'] = label
                    tar_writer.save_sample(sample_dict)
                    
                    if translate:
                        # Move the sensor body around in XY plane at the contact point
                        wps, wqs, _, wTs = get_body_pose(model, data, digit_body)
                        x_motion = np.linspace(x_range[0], x_range[1], translate_steps)
                        y_motion = np.linspace(y_range[0], y_range[1], translate_steps)
                        # make combination of xy motions
                        t_list = [item for item in product(x_motion, y_motion)]
                        for (dx, dy) in tqdm(t_list):
                            sTsp = np.eye(4)
                            sTsp[0, 3] = dx
                            sTsp[1, 3] = dy
                            new_wT = wTs @ sTsp
                            new_pos = new_wT[:3, 3]
                            new_R = new_wT[:3, :3]
                            new_quat = quat_from_mat(new_R)
                            set_free_pose(data, qpos_adr, new_pos, new_quat)
                            if not wiggle:
                                mujoco.mj_forward(model, data)
                                # then render tacto:
                                blank_render = taxim_sensor.render_blank_taxim()
                                tacto_rgb, tacto_depth, tacto_pcn = taxim_sensor.render_taxim(model, data, visualize=visualize, pcn_add_noise=add_noise, cycle_bg=cycle_bg)
                                rgbs = render_cams(model, data, camera_names, renderer)
                                for cam_name in camera_names:
                                    sample_dict[cam_name + "_rgb.npy"] = rgbs[cam_name]
                                sample_dict['__key__'] = uuid.uuid4().hex
                                # sample_dict['blank_tactile.npy'] = taxim_sensor.get_current_bg()
                                sample_dict['blank_tactile.npy'] = blank_render
                                sample_dict['tactiles.npy'] = tacto_rgb
                                sample_dict['tactile_depth.npy'] = tacto_depth
                                sample_dict['partial_mesh_normalized.npy'] = tacto_pcn
                                sample_dict['straight.npy'] = False
                                if label is not None:
                                    sample_dict['label'] = label
                                # for cam_name in camera_names:
                                #     cam_id = get_camera_id(model, cam_name)
                                #     cam_rgb = renderer.render(data, cam_id)
                                #     sample_dict[cam_name + "_rgb.npy"] = cam_rgb
                                tar_writer.save_sample(sample_dict)
                                sync_viewer()
                                continue

                            rp_wiggles = np.linspace(wiggle_range[0], wiggle_range[1], wiggle_steps)
                            y_wiggles = np.linspace(rotate_range[0], rotate_range[1], rotate_steps)
                            # add a bit of randomness to the rotation
                            rotate_step = abs(rotate_range[1] - rotate_range[0]) / (rotate_steps) / 2
                            y_wiggles = y_wiggles + np.random.uniform(-rotate_step, rotate_step, size=y_wiggles.shape)
                            rolls = np.deg2rad(rp_wiggles)
                            pitches = np.deg2rad(rp_wiggles)
                            yaws = np.deg2rad(y_wiggles)
                            base_pos, base_quat = new_pos.copy(), new_quat.copy()
                            w_list = [item for item in product(yaws, pitches, rolls)]
                            for (y, p, r) in tqdm(w_list):
                                pos, quat = wiggle_rpy_about_contact(
                                    base_pos,
                                    base_quat,
                                    contact_frame=None,
                                    pivot=centers[i],
                                    roll=r,
                                    pitch=p,
                                    yaw=y,
                                    degrees=False,
                                    frame="body",
                                )
                                set_free_pose(data, qpos_adr, pos, quat)
                                mujoco.mj_forward(
                                    model, data
                                )  # light: update contacts only
                                # (optional) check force/penetration thresholds here
                                # then render tacto:
                                blank_render = taxim_sensor.render_blank_taxim()
                                tacto_rgb, tacto_depth, tacto_pcn = taxim_sensor.render_taxim(model, data, visualize=visualize, pcn_add_noise=add_noise, cycle_bg=cycle_bg)
                                rgbs = render_cams(model, data, camera_names, renderer)
                                for cam_name in camera_names:
                                    sample_dict[cam_name + "_rgb.npy"] = rgbs[cam_name]
                                sample_dict['__key__'] = uuid.uuid4().hex
                                # sample_dict['blank_tactile.npy'] = taxim_sensor.get_current_bg()
                                sample_dict['blank_tactile.npy'] = blank_render
                                sample_dict['tactiles.npy'] = tacto_rgb
                                sample_dict['tactile_depth.npy'] = tacto_depth
                                sample_dict['partial_mesh_normalized.npy'] = tacto_pcn
                                sample_dict['straight.npy'] = False
                                if label is not None:
                                    sample_dict['label'] = label
                                # for cam_name in camera_names:
                                #     cam_id = get_camera_id(model, cam_name)
                                #     cam_rgb = renderer.render(data, cam_id)
                                #     sample_dict[cam_name + "_rgb.npy"] = cam_rgb
                                tar_writer.save_sample(sample_dict)
                                sync_viewer()
                        # Reset to original pose
                        set_free_pose(data, qpos_adr, wps, wqs)
                        mujoco.mj_forward(model, data)
                        tacto_rgb, tacto_depth, tacto_pcn = taxim_sensor.render_taxim(model, data, visualize=visualize, pcn_add_noise=add_noise, cycle_bg=cycle_bg)
                    elif wiggle and not translate: # only wiggle at contact point, no translation
                        wps, wqs, _, wTs = get_body_pose(model, data, digit_body)
                        # EXAMPLE B: tiny grid sweep you control precisely
                        rp_wiggles = np.linspace(wiggle_range[0], wiggle_range[1], wiggle_steps)
                        y_wiggles = np.linspace(rotate_range[0], rotate_range[1], rotate_steps)
                        # add a bit of randomness to the rotation
                        rotate_step = abs(rotate_range[1] - rotate_range[0]) / (rotate_steps) / 2
                        y_wiggles = y_wiggles + np.random.uniform(-rotate_step, rotate_step, size=y_wiggles.shape)
                        rolls = np.deg2rad(rp_wiggles)
                        pitches = np.deg2rad(rp_wiggles)
                        yaws = np.deg2rad(y_wiggles)

                        base_pos, base_quat = wps.copy(), wqs.copy()
                        w_list = [item for item in product(yaws, pitches, rolls)]
                        for (y, p, r) in tqdm(w_list):
                            pos, quat = wiggle_rpy_about_contact(
                                base_pos,
                                base_quat,
                                contact_frame=None,
                                pivot=centers[i],
                                roll=r,
                                pitch=p,
                                yaw=y,
                                degrees=False,
                                frame="body",
                            )
                            set_free_pose(data, qpos_adr, pos, quat)
                            mujoco.mj_forward(
                                model, data
                            )  
                            
                            blank_render = taxim_sensor.render_blank_taxim()
                            tacto_rgb, tacto_depth, tacto_pcn = taxim_sensor.render_taxim(model, data, visualize=visualize, pcn_add_noise=add_noise, cycle_bg=cycle_bg)
                            rgbs = render_cams(model, data, camera_names, renderer)
                            for cam_name in camera_names:
                                sample_dict[cam_name + "_rgb.npy"] = rgbs[cam_name]
                            sample_dict['__key__'] = uuid.uuid4().hex
                            # sample_dict['blank_tactile.npy'] = taxim_sensor.get_current_bg()
                            sample_dict['blank_tactile.npy'] = blank_render
                            sample_dict['tactiles.npy'] = tacto_rgb
                            sample_dict['tactile_depth.npy'] = tacto_depth
                            sample_dict['partial_mesh_normalized.npy'] = tacto_pcn
                            sample_dict['straight.npy'] = False
                            if label is not None:
                                sample_dict['label'] = label
                            # for cam_name in camera_names:
                            #     cam_id = get_camera_id(model, cam_name)
                            #     cam_rgb = renderer.render(data, cam_id)
                            #     sample_dict[cam_name + "_rgb.npy"] = cam_rgb
                            tar_writer.save_sample(sample_dict)
                            sync_viewer()

                else:
                    logger.debug(
                        "Contact detected, but pad not contacting or NC body penetration."
                    )
                    clear_sample_dict()
            # Move the sensor body closer to the object until contact
            else:
                if cur_offset > min_offset:
                    cur_offset = max(min_offset, cur_offset - offset_step)
                    pos = offset_along_normal(centers[i], nrm, cur_offset)
                else:
                    logger.debug(
                        f"Reached min offset {min_offset:g} m without contact."
                    )
                    clear_sample_dict()
                    move_to_next = True
        else:
            mujoco.mj_step(model, data)
            move_to_next = True

        # Switch to next pose if contact found or if we reached min_offset
        if move_to_next:
            sleep(period) if visualize else None
            i += 1
            if i >= N:
                running = False
                logger.info("Reached the end of the samples.")
                continue
            if (i+1) % 100 == 0:
                logger.info(f"Sampling at center {i+1}/{N}")
            cur_offset = max(offset, min_offset)
            nrm = _normalize(normals[i])
            pos = offset_along_normal(centers[i], nrm, offset)
            quat = quat_align_z_to(nrm)
            contact_found = False
            move_to_next = False
            set_free_pose(data, qpos_adr, pos, quat)
            mujoco.mj_forward(model, data)  # refresh derived quantities
            clear_sample_dict()
            new_center = True

        sync_viewer()

    # Clean up renderer
    renderer.close()
