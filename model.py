# model.py
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from modeling_helpers.interfaces import (
    GroundPlane,
    SkeletonSpec,
    TransformsSpec,
    SubjectTracks,
    Scene3D,
    RawDataBundle,
    QualityReport,
)

logger = logging.getLogger(__name__)

# Optional Savitzky–Golay smoothing (fallback to EMA if SciPy is unavailable)
try:
    from scipy.signal import savgol_filter
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False
    savgol_filter = None  # type: ignore


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def build_scene(raw: RawDataBundle, args) -> Tuple[Scene3D, QualityReport]:
    """
    Convert raw detections into a normalized 3D scene:
      - Build initial 2.5D (x_n, y_n, z_rel) from pixels + rel z
      - Confidence-aware short-gap interpolation
      - Temporal smoothing
      - Pelvis-origin, torso-scaled normalization
      - Facing alignment (x ~ left->right hip, y up)
      - Assemble Scene3D and QualityReport
    """
    # 0) Basic guards
    T = int(raw.num_frames or 0)
    if T == 0:
        logger.warning("RawDataBundle contains zero frames.")
        scene, qual = _empty_scene(raw)
        return scene, qual

    width  = int(raw.meta.get("frame_width", 1))
    height = int(raw.meta.get("frame_height", 1))
    fps    = float(raw.fps or 30.0)

    # 1) Build initial camera-ish 3D for body
    body3d_cam, body_conf = _build_initial_body_3d(raw.pose2d, raw.pose_relz, raw.pose_conf, width, height)
    # For quality metrics, capture pre-smoothing jitter on raw camera-ish coords
    jitter_pre = _per_joint_jitter(body3d_cam, body_conf)

    # 2) Interpolate short gaps and smooth (confidence-aware)
    conf_thresh = 0.5
    gap_interp_max = 5
    body3d_filled = _interpolate_short_gaps(body3d_cam, body_conf, max_len=gap_interp_max, conf_thresh=conf_thresh)
    body3d_smooth = _smooth_timeseries(body3d_filled, body_conf, window=7, poly=2)

    # 3) Normalize to pelvis-origin, torso-scaled
    pelvis, torso = _pelvis_and_torso(body3d_smooth)
    body3d_norm = _normalize_pelvis_torso(body3d_smooth, pelvis, torso, recenter_scale_to_median=True)

    # 4) Facing alignment (x ~ left->right hip, y up)
    R = _compute_facing_rotation(body3d_norm, method="hips_x_camera_up")
    body3d_aligned = _apply_rotation(body3d_norm, R)

    # 5) Hands (optional): map 2D → 3D with wrist depth proxy, then apply same normalization+rotation
    lhand_aligned, rhand_aligned = None, None
    if raw.lhand2d is not None or raw.rhand2d is not None:
        lhand3d_cam, rhand3d_cam = _hands_2d_to_3d_with_wrist_depth(raw, width, height)
        if lhand3d_cam is not None:
            lhand3d_filled = _interpolate_short_gaps(lhand3d_cam, None, max_len=gap_interp_max, conf_thresh=conf_thresh)
            lhand3d_norm   = _normalize_pelvis_torso(lhand3d_filled, pelvis, torso, recenter_scale_to_median=True)
            lhand_aligned  = _apply_rotation(lhand3d_norm, R)
        if rhand3d_cam is not None:
            rhand3d_filled = _interpolate_short_gaps(rhand3d_cam, None, max_len=gap_interp_max, conf_thresh=conf_thresh)
            rhand3d_norm   = _normalize_pelvis_torso(rhand3d_filled, pelvis, torso, recenter_scale_to_median=True)
            rhand_aligned  = _apply_rotation(rhand3d_norm, R)

    # 6) Post-smoothing jitter metric
    jitter_post = _per_joint_jitter(body3d_aligned, body_conf)

    # 7) Assemble outputs
    skel = _build_skeleton_spec(include_hands=(raw.lhand2d is not None or raw.rhand2d is not None))
    ground = GroundPlane(
        type="plane",
        params={"n": [0.0, 1.0, 0.0], "d": 0.0},
        homography=None,
        scale_hint={"meters_per_unit": None},
    )
    transforms = TransformsSpec(
        coords="pelvis-origin, torso-scaled, facing-aligned",
        ground_plane=ground,
    )

    subject_tracks = SubjectTracks(
        body_xyz=body3d_aligned,       # (T,33,3)
        body_conf=body_conf,           # (T,33)
        lhand_xyz=lhand_aligned,       # (T,21,3) or None
        rhand_xyz=rhand_aligned,       # (T,21,3) or None
    )

    qual = QualityReport(
        per_joint_visibility_rate=_visibility_rates(body_conf, threshold=conf_thresh),
        jitter_before_after=_jitter_before_after_dict(jitter_pre, jitter_post),
        dropped_frames=_dropped_frames(body_conf, threshold=conf_thresh),
        notes=[],
    )

    scene = Scene3D(
        version="1.0",
        fps=fps,
        skeleton=skel,
        transforms=transforms,
        tracks={"subject": subject_tracks},   # tool/ball slots come later
        quality={
            "avg_vis_rate": float(np.nanmean(list(qual.per_joint_visibility_rate.values()) or [np.nan])),
            "median_jitter_pre": float(np.nanmedian(list(jitter_pre.values()) or [np.nan])),
            "median_jitter_post": float(np.nanmedian(list(jitter_post.values()) or [np.nan])),
        },
    )
    return scene, qual


# ──────────────────────────────────────────────────────────────────────────────
# Initial 3D building (camera-ish 2.5D)
# ──────────────────────────────────────────────────────────────────────────────

def _build_initial_body_3d(pose2d: np.ndarray, pose_relz: np.ndarray, pose_conf: np.ndarray,
                           width: int, height: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build initial 3D as (x_n, y_n, z_rel):
      - x_n, y_n: centered and scaled by max(width,height) so values ~[-1,1]
      - z_rel: MediaPipe relative z as-is (unitless; negative ~ toward camera)
    Returns:
      body3d_cam: (T, 33, 3)
      body_conf:  (T, 33)
    """
    T = pose2d.shape[0]
    body3d = np.full((T, 33, 3), np.nan, dtype=np.float32)
    cx, cy = width * 0.5, height * 0.5
    scale = float(max(width, height))

    # x,y normalize around image center; invert y so positive is UP
    xy = np.array(pose2d, dtype=np.float32)  # (T,33,2)
    rz = np.array(pose_relz, dtype=np.float32)  # (T,33)

    x_n = (xy[..., 0] - cx) / scale
    y_n = -(xy[..., 1] - cy) / scale  # image y-down → coord y-up
    body3d[..., 0] = x_n
    body3d[..., 1] = y_n
    body3d[..., 2] = rz

    conf = np.array(pose_conf, dtype=np.float32)
    return body3d, conf


def _hands_2d_to_3d_with_wrist_depth(raw: RawDataBundle, width: int, height: int
                                     ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Map 2D hand landmarks to 3D by borrowing the wrist's depth from body z:
      - Left wrist index = 15, Right wrist index = 16 in MediaPipe Pose
      - x,y normalized like body; z = body wrist z for that frame, broadcast to all hand joints
    Returns (lhand3d_cam, rhand3d_cam) each (T,21,3) or None.
    """
    L_WRIST, R_WRIST = 15, 16

    def _convert(hand2d: Optional[np.ndarray], wrist_z: np.ndarray) -> Optional[np.ndarray]:
        if hand2d is None:
            return None
        T = hand2d.shape[0]
        cx, cy = width * 0.5, height * 0.5
        scale = float(max(width, height))
        out = np.full((T, 21, 3), np.nan, dtype=np.float32)
        x_n = (hand2d[..., 0] - cx) / scale
        y_n = -(hand2d[..., 1] - cy) / scale
        out[..., 0] = x_n
        out[..., 1] = y_n
        out[..., 2] = wrist_z.reshape(T, 1)  # broadcast same z to all 21 joints
        return out

    wrist_z = np.array(raw.pose_relz, dtype=np.float32)
    l_z = wrist_z[:, L_WRIST] if wrist_z.size else None
    r_z = wrist_z[:, R_WRIST] if wrist_z.size else None

    lhand = _convert(raw.lhand2d if raw.lhand2d is not None else None, l_z) if l_z is not None else None
    rhand = _convert(raw.rhand2d if raw.rhand2d is not None else None, r_z) if r_z is not None else None
    return lhand, rhand


# ──────────────────────────────────────────────────────────────────────────────
# Gap interpolation & smoothing
# ──────────────────────────────────────────────────────────────────────────────

def _interpolate_short_gaps(arr: np.ndarray, conf: Optional[np.ndarray],
                            max_len: int = 5, conf_thresh: float = 0.5) -> np.ndarray:
    """
    Interpolate short NaN gaps (≤ max_len) along time for each joint & coord independently.
    Only interpolates when endpoints exist and (optionally) confidence is low within the gap.
    """
    out = arr.copy()
    T, J, C = out.shape
    valid_mask = ~np.isnan(out[..., 0])

    for j in range(J):
        for c in range(C):
            series = out[:, j, c]
            isnan = np.isnan(series)

            if not np.any(isnan):
                continue

            # Find contiguous NaN runs
            idx = np.arange(T)
            k = 0
            while k < T:
                if np.isnan(series[k]):
                    start = k
                    while k < T and np.isnan(series[k]):
                        k += 1
                    end = k  # [start, end)
                    gap_len = end - start

                    # Decide if we interpolate this gap
                    if gap_len <= max_len and start > 0 and end < T:
                        # Optional: consider confidence if provided
                        do_interp = True
                        if conf is not None:
                            # If within the gap confidence is surprisingly high, be conservative (rare)
                            if np.nanmean(conf[start:end, j]) > conf_thresh:
                                do_interp = False
                        if do_interp:
                            y0, y1 = series[start - 1], series[end]
                            series[start:end] = np.linspace(y0, y1, gap_len + 2)[1:-1]
                else:
                    k += 1
            out[:, j, c] = series
    return out


def _smooth_timeseries(arr: np.ndarray, conf: Optional[np.ndarray],
                       window: int = 7, poly: int = 2) -> np.ndarray:
    """
    Smooth per joint/coord over time.
    - If SciPy available → Savitzky–Golay on valid spans.
    - Else → EMA with alpha based on window.
    """
    if arr.size == 0:
        return arr

    T, J, C = arr.shape
    out = arr.copy()

    if _HAS_SCIPY and window >= 5 and window % 2 == 1 and window <= max(11, window):
        for j in range(J):
            for c in range(C):
                series = out[:, j, c]
                # operate only on valid segments
                valid = ~np.isnan(series)
                if valid.sum() < max(5, window):
                    continue
                # find contiguous valid runs
                starts_ends = _contiguous_runs(valid)
                for s, e in starts_ends:
                    seg = series[s:e]
                    if len(seg) >= window:
                        try:
                            series[s:e] = savgol_filter(seg, window_length=window, polyorder=poly, mode="interp")
                        except Exception:
                            # fallback per segment
                            series[s:e] = _ema(seg, alpha=_alpha_from_window(window))
                out[:, j, c] = series
        return out

    # Fallback: EMA
    alpha = _alpha_from_window(window)
    for j in range(J):
        for c in range(C):
            series = out[:, j, c]
            valid = ~np.isnan(series)
            if valid.sum() < 2:
                continue
            s, e = _contiguous_runs(valid)[0] if len(_contiguous_runs(valid)) > 0 else (0, 0)
            # smooth entire series with EMA, skipping NaNs
            series_sm = series.copy()
            last = None
            for t in range(T):
                if np.isnan(series_sm[t]):
                    continue
                last = series_sm[t] if last is None else alpha * series_sm[t] + (1 - alpha) * last
                series_sm[t] = last
            out[:, j, c] = series_sm
    return out


def _contiguous_runs(valid_mask: np.ndarray) -> List[Tuple[int, int]]:
    """Return list of (start, end) indices for contiguous True runs."""
    runs = []
    T = len(valid_mask)
    i = 0
    while i < T:
        if valid_mask[i]:
            s = i
            while i < T and valid_mask[i]:
                i += 1
            e = i
            runs.append((s, e))
        else:
            i += 1
    return runs


def _alpha_from_window(window: int) -> float:
    # Map an odd window length to a reasonable EMA alpha
    # Effective window ~ 2/alpha - 1 => alpha ~ 2/(window+1)
    window = max(3, int(window))
    return float(2.0 / (window + 1.0))


def _ema(x: np.ndarray, alpha: float) -> np.ndarray:
    y = np.empty_like(x)
    y[0] = x[0]
    for i in range(1, len(x)):
        y[i] = alpha * x[i] + (1 - alpha) * y[i - 1]
    return y


# ──────────────────────────────────────────────────────────────────────────────
# Normalization: pelvis origin, torso scale, facing alignment
# ──────────────────────────────────────────────────────────────────────────────

# MediaPipe Pose indices (33)
L_HIP, R_HIP = 23, 24
L_SHO, R_SHO = 11, 12

def _pelvis_and_torso(body3d: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pelvis: mid-hips. Torso: distance between mid-shoulders and mid-hips.
    Returns pelvis (T,3) and torso_len (T,)
    """
    T = body3d.shape[0]
    lhip = body3d[:, L_HIP, :]
    rhip = body3d[:, R_HIP, :]
    lsho = body3d[:, L_SHO, :]
    rsho = body3d[:, R_SHO, :]

    pelvis = 0.5 * (lhip + rhip)
    mid_hips = pelvis
    mid_sho = 0.5 * (lsho + rsho)

    torso = np.linalg.norm(mid_sho - mid_hips, axis=1)  # (T,)
    torso = np.where(torso <= 1e-6, np.nan, torso)
    return pelvis, torso


def _normalize_pelvis_torso(body3d: np.ndarray, pelvis: np.ndarray, torso: np.ndarray,
                            recenter_scale_to_median: bool = True) -> np.ndarray:
    """
    Subtract pelvis, divide by torso length (per-frame).
    Optionally re-scale using the median torso to reduce breathing artifacts.
    """
    out = body3d.copy()
    T = out.shape[0]

    # subtract pelvis
    out = out - pelvis[:, None, :]

    # divide by per-frame torso
    torso_safe = torso.copy()
    torso_safe = np.where(np.isnan(torso_safe) | (torso_safe < 1e-6), np.nan, torso_safe)
    out = out / torso_safe[:, None, None]

    if recenter_scale_to_median:
        med = np.nanmedian(torso_safe)
        if med and np.isfinite(med) and med > 0:
            out *= med  # so mean scale ~ median torso across session

    return out


def _compute_facing_rotation(body3d_norm: np.ndarray, method: str = "hips_x_camera_up") -> np.ndarray:
    """
    Compute a single rotation matrix R (3x3) to align:
      - +X with left->right hip vector (average over frames)
      - +Y with camera up (0,1,0) (already y-up after pixel normalization)
      - +Z completes right-handed frame
    Returns R that maps points: p' = (R @ p.T).T
    """
    # Average hip axis across frames with valid hips
    lhip = body3d_norm[:, L_HIP, :]
    rhip = body3d_norm[:, R_HIP, :]
    hip_vecs = rhip - lhip  # roughly "left to right"
    # Median to reduce outliers
    hv = np.nanmedian(hip_vecs, axis=0)
    if not np.all(np.isfinite(hv)) or np.linalg.norm(hv) < 1e-6:
        hv = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    x_axis = _unit(hv)

    # Camera up (after our y inversion earlier, +Y is up)
    cam_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    # Orthogonalize basis: z = x × up, then y = z × x
    z_axis = _unit(np.cross(x_axis, cam_up))
    if np.linalg.norm(z_axis) < 1e-6:
        # Fallback if x nearly aligned with up
        z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    y_axis = _unit(np.cross(z_axis, x_axis))

    R = np.stack([x_axis, y_axis, z_axis], axis=1)  # columns are basis vectors
    return R.astype(np.float32)


def _apply_rotation(points: np.ndarray, R: np.ndarray) -> np.ndarray:
    """
    Apply a single 3x3 rotation to all points over time.
    points: (T,J,3), R: (3,3)
    """
    T, J, _ = points.shape
    P = points.reshape(-1, 3) @ R  # (T*J,3)
    return P.reshape(T, J, 3)


def _unit(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


# ──────────────────────────────────────────────────────────────────────────────
# Quality metrics
# ──────────────────────────────────────────────────────────────────────────────

def _per_joint_jitter(points: np.ndarray, conf: np.ndarray) -> Dict[str, float]:
    """
    Median frame-to-frame displacement per joint (raw 3D units), masked by confidence.
    Returns dict by joint name.
    """
    names = _mp_pose_joint_names()
    T, J, _ = points.shape
    out: Dict[str, float] = {}
    for j in range(J):
        series = points[:, j, :]
        c = conf[:, j] if conf is not None else np.ones((T,), dtype=np.float32)
        valid = (c > 0.5) & np.all(np.isfinite(series), axis=1)
        if valid.sum() < 3:
            out[names[j]] = float("nan")
            continue
        diffs = np.linalg.norm(np.diff(series[valid], axis=0), axis=1)
        out[names[j]] = float(np.median(diffs)) if diffs.size else float("nan")
    return out


def _visibility_rates(conf: np.ndarray, threshold: float = 0.5) -> Dict[str, float]:
    names = _mp_pose_joint_names()
    T, J = conf.shape
    rates = {}
    for j in range(J):
        v = conf[:, j] > threshold
        rates[names[j]] = float(np.mean(v)) if T > 0 else 0.0
    return rates


def _jitter_before_after_dict(jpre: Dict[str, float], jpost: Dict[str, float]) -> Dict[str, Dict[str, float]]:
    out = {}
    for k in jpre.keys():
        out[k] = {"pre": float(jpre.get(k, np.nan)), "post": float(jpost.get(k, np.nan))}
    return out


def _dropped_frames(conf: np.ndarray, threshold: float = 0.5) -> List[int]:
    """Frames with essentially no confident pose landmarks."""
    v = np.nanmax(conf, axis=1) < threshold
    idx = np.where(v)[0].tolist()
    return idx


# ──────────────────────────────────────────────────────────────────────────────
# Skeleton spec (MediaPipe Pose + Hands)
# ──────────────────────────────────────────────────────────────────────────────

def _build_skeleton_spec(include_hands: bool = True) -> SkeletonSpec:
    body = _mp_pose_joint_names()
    hand = _mp_hand_joint_names()
    edges = _mp_pose_edges()
    return SkeletonSpec(
        format="mediapipe_pose+hands" if include_hands else "mediapipe_pose",
        body_joints=body,
        hand_joints=hand if include_hands else [],
        edges=edges,
    )


def _mp_pose_joint_names() -> List[str]:
    # MediaPipe Pose 33 (order per solution)
    return [
        "nose", "left_eye_inner", "left_eye", "left_eye_outer",
        "right_eye_inner", "right_eye", "right_eye_outer",
        "left_ear", "right_ear",
        "mouth_left", "mouth_right",
        "left_shoulder", "right_shoulder",
        "left_elbow", "right_elbow",
        "left_wrist", "right_wrist",
        "left_pinky", "right_pinky",
        "left_index", "right_index",
        "left_thumb", "right_thumb",
        "left_hip", "right_hip",
        "left_knee", "right_knee",
        "left_ankle", "right_ankle",
        "left_heel", "right_heel",
        "left_foot_index", "right_foot_index",
    ]


def _mp_hand_joint_names() -> List[str]:
    # 21 hand keypoints (MediaPipe Hands)
    return [
        "wrist",
        "thumb_cmc", "thumb_mcp", "thumb_ip", "thumb_tip",
        "index_mcp", "index_pip", "index_dip", "index_tip",
        "middle_mcp", "middle_pip", "middle_dip", "middle_tip",
        "ring_mcp", "ring_pip", "ring_dip", "ring_tip",
        "pinky_mcp", "pinky_pip", "pinky_dip", "pinky_tip",
    ]


def _mp_pose_edges() -> List[Tuple[int, int]]:
    # A simple set of edges good for rendering/angles (not exhaustive)
    L_SHO, R_SHO = 11, 12
    L_ELB, R_ELB = 13, 14
    L_WRI, R_WRI = 15, 16
    L_HIP, R_HIP = 23, 24
    L_KNE, R_KNE = 25, 26
    L_ANK, R_ANK = 27, 28
    L_HEEL, R_HEEL = 29, 30
    L_FI, R_FI = 31, 32

    edges = [
        (L_SHO, R_SHO),
        (L_SHO, L_ELB), (L_ELB, L_WRI),
        (R_SHO, R_ELB), (R_ELB, R_WRI),
        (L_HIP, R_HIP),
        (L_SHO, L_HIP), (R_SHO, R_HIP),
        (L_HIP, L_KNE), (L_KNE, L_ANK), (L_ANK, L_HEEL), (L_HEEL, L_FI),
        (R_HIP, R_KNE), (R_KNE, R_ANK), (R_ANK, R_HEEL), (R_HEEL, R_FI),
    ]
    return edges


# ──────────────────────────────────────────────────────────────────────────────
# Empty scene fallback
# ──────────────────────────────────────────────────────────────────────────────

def _empty_scene(raw: RawDataBundle) -> Tuple[Scene3D, QualityReport]:
    skel = _build_skeleton_spec(include_hands=False)
    ground = GroundPlane(type="plane", params={"n":[0,1,0], "d":0}, homography=None, scale_hint={"meters_per_unit": None})
    transforms = TransformsSpec(coords="pelvis-origin, torso-scaled, facing-aligned", ground_plane=ground)
    subject_tracks = SubjectTracks(body_xyz=np.zeros((0,33,3), dtype=np.float32), body_conf=np.zeros((0,33), dtype=np.float32))
    qual = QualityReport(per_joint_visibility_rate={}, jitter_before_after={}, dropped_frames=[], notes=["no frames"])
    scene = Scene3D(version="1.0", fps=float(raw.fps or 30.0), skeleton=skel, transforms=transforms, tracks={"subject": subject_tracks}, quality={})
    return scene, qual
