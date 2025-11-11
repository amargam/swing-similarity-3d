# calculator.py
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from modeling_helpers.interfaces import KinematicsPack, Scene3D

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# MediaPipe Pose indices (33)
# ──────────────────────────────────────────────────────────────────────────────
L_SHO, R_SHO = 11, 12
L_ELB, R_ELB = 13, 14
L_WRI, R_WRI = 15, 16
L_HIP, R_HIP = 23, 24

# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def calculate_metrics(scene: Scene3D, args) -> KinematicsPack:
    """
    Compute analysis-ready kinematics from a normalized, aligned scene.
    Produces angles (deg), angular velocities (deg/s), simple sequencing peaks,
    and event heuristics. Works without hand/finger landmarks.
    """
    fps = float(getattr(scene, "fps", 60.0)) or 60.0
    subj = scene.tracks.get("subject")
    if subj is None or subj.body_xyz is None or len(subj.body_xyz) == 0:
        logger.warning("No subject track available; returning empty KinematicsPack.")
        return KinematicsPack(subject_kinematics={"meta": {"fps": fps, "notes": ["no subject track"]}})

    P = np.asarray(subj.body_xyz, dtype=np.float32)  # (T, 33, 3)
    C = np.asarray(subj.body_conf, dtype=np.float32) if subj.body_conf is not None else np.ones(P.shape[:2], np.float32)
    T = P.shape[0]

    # Angles (deg)
    hip_axial_deg       = angle_axial_deg(P, L_HIP, R_HIP)               # pelvis turn
    shoulder_axial_deg  = angle_axial_deg(P, L_SHO, R_SHO)               # torso turn
    x_factor_deg        = shoulder_axial_deg - hip_axial_deg

    elbow_flex_deg_L    = three_point_angle_series(P, L_SHO, L_ELB, L_WRI)
    elbow_flex_deg_R    = three_point_angle_series(P, R_SHO, R_ELB, R_WRI)

    # Approx wrist angle (optional; coarse since no fingers)
    wrist_deg_L         = wrist_angle_approx(P, L_ELB, L_WRI)
    wrist_deg_R         = wrist_angle_approx(P, R_ELB, R_WRI)

    trunk_side_bend_deg = trunk_side_bend_deg_series(P, L_SHO, R_SHO, L_HIP, R_HIP)

    # Angular velocities (deg/s) via central diff, NaN-aware
    hip_axial_dps       = finite_diff_deg(hip_axial_deg, fps)
    shoulder_axial_dps  = finite_diff_deg(shoulder_axial_deg, fps)
    elbow_flex_dps_L    = finite_diff_deg(elbow_flex_deg_L, fps)
    elbow_flex_dps_R    = finite_diff_deg(elbow_flex_deg_R, fps)
    trunk_side_bend_dps = finite_diff_deg(trunk_side_bend_deg, fps)

    # Linear speeds for wrists (units: torso-lengths / sec since scene is torso-scaled)
    hand_speed_L        = point_speed(P[:, L_WRI, :], fps)
    hand_speed_R        = point_speed(P[:, R_WRI, :], fps)

    # Segment angular speeds for sequencing (deg/s)
    upper_arm_speed_L   = segment_angular_speed(P[:, L_SHO, :], P[:, L_ELB, :], fps)  # around shoulder
    upper_arm_speed_R   = segment_angular_speed(P[:, R_SHO, :], P[:, R_ELB, :], fps)
    forearm_speed_L     = segment_angular_speed(P[:, L_ELB, :], P[:, L_WRI, :], fps)  # around elbow
    forearm_speed_R     = segment_angular_speed(P[:, R_ELB, :], P[:, R_WRI, :], fps)

    # Choose dominant side for sequencing by whichever wrist gets higher peak speed
    dom_side = "R" if np.nanmax(hand_speed_R) >= np.nanmax(hand_speed_L) else "L"

    # Peak times (global maxima; simple but effective for v0.1)
    peaks = []
    # pelvis & torso from axial angular velocities
    pk_pelvis  = pick_peak(hip_axial_dps)
    pk_torso   = pick_peak(shoulder_axial_dps)
    peaks += [{"segment": "pelvis", "frame": pk_pelvis, "time": frame_to_time(pk_pelvis, fps)}]
    peaks += [{"segment": "torso",  "frame": pk_torso,  "time": frame_to_time(pk_torso,  fps)}]

    # upper arm / forearm / hand from chosen dominant side
    if dom_side == "R":
        pk_uarm = pick_peak(upper_arm_speed_R)
        pk_farm = pick_peak(forearm_speed_R)
        pk_hand = pick_peak(hand_speed_R)
        dom_label = "right"
    else:
        pk_uarm = pick_peak(upper_arm_speed_L)
        pk_farm = pick_peak(forearm_speed_L)
        pk_hand = pick_peak(hand_speed_L)
        dom_label = "left"

    peaks += [{"segment": "upper_arm", "frame": pk_uarm, "time": frame_to_time(pk_uarm, fps)}]
    peaks += [{"segment": "forearm",   "frame": pk_farm, "time": frame_to_time(pk_farm, fps)}]
    peaks += [{"segment": "hand",      "frame": pk_hand, "time": frame_to_time(pk_hand, fps)}]

    # Sequence order: sort by time (ignore NaN times/frames)
    seq_valid = [p for p in peaks if np.isfinite(p["time"])]
    sequence_order = [p["segment"] for p in sorted(seq_valid, key=lambda d: d["time"])]

    # Simple event heuristics
    address_frame = first_motion_frame(hip_axial_dps, threshold=20.0, min_run=3)  # deg/s
    impact_proxy  = pk_hand  # v0.1: proxy impact at peak hand speed

    subject_kinematics: Dict[str, Any] = {
        "angles": {
            "hip_axial_deg":        hip_axial_deg,
            "shoulder_axial_deg":   shoulder_axial_deg,
            "x_factor_deg":         x_factor_deg,
            "elbow_flex_deg_L":     elbow_flex_deg_L,
            "elbow_flex_deg_R":     elbow_flex_deg_R,
            "wrist_deg_L":          wrist_deg_L,
            "wrist_deg_R":          wrist_deg_R,
            "trunk_side_bend_deg":  trunk_side_bend_deg,
        },
        "angular_vel": {
            "hip_axial_dps":        hip_axial_dps,
            "shoulder_axial_dps":   shoulder_axial_dps,
            "elbow_flex_dps_L":     elbow_flex_dps_L,
            "elbow_flex_dps_R":     elbow_flex_dps_R,
            "trunk_side_bend_dps":  trunk_side_bend_dps,
        },
        "linear": {
            "hand_speed_L_ups":     hand_speed_L,   # units per second (torso-length/sec)
            "hand_speed_R_ups":     hand_speed_R,
        },
        "sequence": {
            "peaks": peaks,
            "order": sequence_order,
            "dominant_side": dom_label,
        },
        "events": {
            "address_frame": address_frame,
            "impact_proxy_frame": impact_proxy,
            "address_time": frame_to_time(address_frame, fps),
            "impact_proxy_time": frame_to_time(impact_proxy, fps),
        },
        "meta": {
            "fps": fps,
            "coords": getattr(scene.transforms, "coords", "pelvis-origin, torso-scaled, facing-aligned"),
            "units": "torso-length units; speeds in units/sec; angles in degrees",
            "confidence_threshold": 0.5,
            "notes": _notes_for_hands(scene),
        },
    }

    # Convert numpy arrays to lists for JSON friendliness — output_producer will also safeguard,
    # but converting here makes debugging easier if you print this dict.
    subject_kinematics = _numpy_to_lists(subject_kinematics)

    return KinematicsPack(
        subject_kinematics=subject_kinematics,
        tool_metrics=None,
        ball_metrics=None,
    )

# ──────────────────────────────────────────────────────────────────────────────
# Metric primitives
# ──────────────────────────────────────────────────────────────────────────────

def angle_axial_deg(P: np.ndarray, idx_L: int, idx_R: int) -> np.ndarray:
    """
    Axial rotation angle (deg) of the segment connecting L->R joints projected to X–Z plane,
    measured vs +X. Positive sign when rotation is toward +Z by right-hand rule.
    P: (T, 33, 3) in pelvis-origin, torso-scaled, facing-aligned coords.
    """
    v = P[:, idx_R, :] - P[:, idx_L, :]  # (T,3)
    # Project to XZ plane
    vx, vz = v[:, 0], v[:, 2]
    ang = np.degrees(np.arctan2(vz, vx)).astype(np.float32)  # [-180, 180]
    ang[~np.isfinite(vx) | ~np.isfinite(vz)] = np.nan
    return ang


def three_point_angle_series(P: np.ndarray, a: int, b: int, c: int) -> np.ndarray:
    """
    Angle ABC (deg) with vertex at b, using points a-b-c.
    """
    A = P[:, a, :]
    B = P[:, b, :]
    C = P[:, c, :]
    u = A - B
    v = C - B
    return angle_between_vectors(u, v)


def wrist_angle_approx(P: np.ndarray, idx_elb: int, idx_wri: int) -> np.ndarray:
    """
    Approximate wrist flex/extension by angle between forearm vector and its continuation.
    Since we don't have hands/fingers, this is very approximate; keep for reference.
    """
    E = P[:, idx_elb, :]
    W = P[:, idx_wri, :]
    # Use a simple finite difference to approximate continuation direction at wrist
    forearm = W - E
    # "Next" point beyond wrist approximated by extrapolation: W + (W - E)
    cont = W + forearm
    return angle_between_vectors(forearm, cont - W)


def trunk_side_bend_deg_series(P: np.ndarray, l_sho: int, r_sho: int, l_hip: int, r_hip: int) -> np.ndarray:
    """
    Side bend as angle between vector (mid_hips -> mid_shoulders) and +Y.
    Signed by projection on X (left/right bend).
    """
    mid_sho = 0.5 * (P[:, l_sho, :] + P[:, r_sho, :])
    mid_hip = 0.5 * (P[:, l_hip, :] + P[:, r_hip, :])
    v = mid_sho - mid_hip
    # angle to +Y
    y_axis = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    ang = angle_between_vectors(v, np.broadcast_to(y_axis, v.shape))
    # sign from X component (leaning toward +X => positive)
    sign = np.sign(v[:, 0])
    ang = ang * sign
    return ang


def angle_between_vectors(U: np.ndarray, V: np.ndarray) -> np.ndarray:
    """
    Angle (deg) between vectors U and V per frame; NaN if either is invalid.
    """
    # norms
    Un = np.linalg.norm(U, axis=1)
    Vn = np.linalg.norm(V, axis=1)
    dot = np.einsum("ij,ij->i", U, V)
    denom = Un * Vn
    out = np.full(U.shape[0], np.nan, dtype=np.float32)

    valid = (denom > 1e-8) & np.isfinite(dot) & np.isfinite(denom)
    if np.any(valid):
        cosang = np.clip(dot[valid] / denom[valid], -1.0, 1.0)
        out[valid] = np.degrees(np.arccos(cosang)).astype(np.float32)
    return out


def finite_diff_deg(series_deg: np.ndarray, fps: float) -> np.ndarray:
    """
    NaN-aware central difference on an angle series (deg) → deg/s.
    """
    s = np.asarray(series_deg, dtype=np.float32)
    T = s.shape[0]
    out = np.full(T, np.nan, dtype=np.float32)
    if T < 2 or fps <= 0:
        return out
    # central diff where neighbors are valid; forward/backward at edges
    for t in range(T):
        if 0 < t < T - 1 and np.isfinite(s[t - 1]) and np.isfinite(s[t + 1]):
            out[t] = (s[t + 1] - s[t - 1]) * 0.5 * fps
        elif t < T - 1 and np.isfinite(s[t]) and np.isfinite(s[t + 1]):
            out[t] = (s[t + 1] - s[t]) * fps
        elif t > 0 and np.isfinite(s[t]) and np.isfinite(s[t - 1]):
            out[t] = (s[t] - s[t - 1]) * fps
    return out


def point_speed(Pt: np.ndarray, fps: float) -> np.ndarray:
    """
    Linear speed of a 3D point series Pt (T,3). Units are scene units/sec.
    """
    T = Pt.shape[0]
    out = np.full(T, np.nan, dtype=np.float32)
    if T < 2 or fps <= 0:
        return out
    diffs = Pt[1:] - Pt[:-1]
    d = np.linalg.norm(diffs, axis=1) * fps
    out[1:] = d.astype(np.float32)
    return out


def segment_angular_speed(root: np.ndarray, tip: np.ndarray, fps: float) -> np.ndarray:
    """
    Angular speed (deg/s) of a vector tip-root over time.
    """
    V = tip - root  # (T,3)
    # Angle between consecutive vectors
    T = V.shape[0]
    ang = np.full(T, np.nan, dtype=np.float32)
    if T < 2 or fps <= 0:
        return ang
    U = V[:-1]
    W = V[1:]
    ang_step = angle_between_vectors(U, W)  # deg per frame
    ang[1:] = ang_step * fps
    return ang


def pick_peak(series: np.ndarray) -> Optional[int]:
    """
    Return the frame index of the global maximum of a series, ignoring NaNs.
    If all NaN, return None.
    """
    s = np.asarray(series, dtype=np.float32)
    if not np.any(np.isfinite(s)):
        return None
    return int(np.nanargmax(s))


def first_motion_frame(series: np.ndarray, threshold: float = 20.0, min_run: int = 3) -> Optional[int]:
    """
    Earliest frame where |series| exceeds threshold for at least 'min_run' consecutive frames.
    """
    s = np.abs(np.asarray(series, dtype=np.float32))
    valid = np.isfinite(s)
    if not np.any(valid):
        return None
    run = 0
    for i, v in enumerate(s):
        if np.isfinite(v) and v >= threshold:
            run += 1
            if run >= min_run:
                return i - min_run + 1
        else:
            run = 0
    return None


def frame_to_time(frame: Optional[int], fps: float) -> Optional[float]:
    if frame is None or fps <= 0:
        return None
    return float(frame) / float(fps)

# ──────────────────────────────────────────────────────────────────────────────
# Utilities
# ──────────────────────────────────────────────────────────────────────────────

def _numpy_to_lists(obj: Any) -> Any:
    """
    Recursively convert numpy arrays to Python lists to be JSON-friendly.
    """
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _numpy_to_lists(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [ _numpy_to_lists(v) for v in obj ]
    return obj


def _notes_for_hands(scene: Scene3D) -> List[str]:
    subj = scene.tracks.get("subject")
    if subj is None:
        return ["no subject track"]
    notes = []
    if getattr(subj, "lhand_xyz", None) is None and getattr(subj, "rhand_xyz", None) is None:
        notes.append("hand/finger landmarks unavailable; wrist-based proxies used")
    return notes
