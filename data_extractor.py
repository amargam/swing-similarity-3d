"""
Turn a single MP4 into raw, per-frame detections (no smoothing, no normalization) that downstream code can trust:

Body pose keypoints (33 joints, MediaPipe Pose).

Optional hands (21 joints per hand, MediaPipe Hands).

Per-landmark confidence/visibility.

Timing info (fps, timestamps), frame size, and basic metadata
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, Iterator, Optional, Tuple, List

import numpy as np
import cv2
import mediapipe as mp

from modeling_helpers.interfaces import RawDataBundle

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def extract_raw_data(args) -> RawDataBundle:
    """
    Robust extractor:
      - Reads frames sequentially (no random seeking)
      - Samples by timestamps (CAP_PROP_POS_MSEC) to meet --fps-target
      - Appends to lists, then stacks to arrays
      - Computes actual_fps from timestamps
    """
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")

    cap, native_fps, width, height, _reported_frames = _open_video(video_path)
    logger.info(f"Video: {video_path.name} | {width}x{height} @ {native_fps:.3f} fps (reported frames={_reported_frames})")

    target_fps = max(int(getattr(args, "fps_target", 60)), 1)
    with_hands = bool(getattr(args, "hands", False))

    # MediaPipe contexts
    pose_ctx  = _create_pose_context(model_complexity=1)
    hands_ctx = _create_hands_context() if with_hands else None

    # Dynamic buffers (we don't know T yet)
    pose2d_list:   List[np.ndarray] = []
    pose_relz_list: List[np.ndarray] = []
    pose_conf_list: List[np.ndarray] = []
    lhand2d_list:   List[np.ndarray] = [] if with_hands else None
    rhand2d_list:   List[np.ndarray] = [] if with_hands else None
    timestamps:     List[float] = []

    # Time-based sampler
    next_keep_t = 0.0   # seconds
    dt_target   = 1.0 / float(target_fps)

    # For fallback timestamps when POS_MSEC is unreliable:
    # prefer POS_MSEC; if 0, approximate by frame count / native_fps (if plausible) else by keep schedule
    frame_idx = 0

    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        while True:
            ok, bgr = cap.read()
            if not ok:
                break

            # Timestamp (prefer POS_MSEC)
            pos_msec = cap.get(cv2.CAP_PROP_POS_MSEC)
            if pos_msec and pos_msec > 0:
                t_sec = float(pos_msec) / 1000.0
            else:
                if native_fps > 1e-3:
                    t_sec = frame_idx / native_fps
                else:
                    # last-resort monotonic time based on schedule
                    t_sec = next_keep_t

            # Decide whether to keep this frame (time-based)
            if t_sec + 1e-9 >= next_keep_t:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

                # Pose
                pose_out = _run_pose_detector(pose_ctx, rgb, width, height)
                if pose_out is not None:
                    p_xy, p_relz, p_conf = pose_out  # (33,2), (33,), (33,)
                else:
                    p_xy   = np.full((33, 2), np.nan, dtype=np.float32)
                    p_relz = np.full((33,),   np.nan, dtype=np.float32)
                    p_conf = np.zeros((33,),           dtype=np.float32)

                pose2d_list.append(p_xy)
                pose_relz_list.append(p_relz)
                pose_conf_list.append(p_conf)

                # Hands (optional)
                if hands_ctx is not None:
                    l_xy, r_xy = _run_hands_detector(hands_ctx, rgb, width, height)
                    if lhand2d_list is not None:
                        lhand2d_list.append(l_xy if l_xy is not None else np.full((21, 2), np.nan, dtype=np.float32))
                    if rhand2d_list is not None:
                        rhand2d_list.append(r_xy if r_xy is not None else np.full((21, 2), np.nan, dtype=np.float32))

                timestamps.append(t_sec)

                # advance next keep time; if we're way behind (large dt), jump ahead multiple steps
                while next_keep_t <= t_sec:
                    next_keep_t += dt_target

            frame_idx += 1

    finally:
        cap.release()
        try: pose_ctx.close()
        except Exception: pass
        if hands_ctx is not None:
            try: hands_ctx.close()
            except Exception: pass

    # Stack lists → arrays
    if len(pose2d_list) == 0:
        logger.warning("No frames were sampled; returning empty bundle.")
        T = 0
        pose2d = np.zeros((0, 33, 2), dtype=np.float32)
        pose_relz = np.zeros((0, 33), dtype=np.float32)
        pose_conf = np.zeros((0, 33), dtype=np.float32)
        lhand2d = np.zeros((0, 21, 2), dtype=np.float32) if with_hands else None
        rhand2d = np.zeros((0, 21, 2), dtype=np.float32) if with_hands else None
    else:
        pose2d   = np.stack(pose2d_list,   axis=0)
        pose_relz = np.stack(pose_relz_list, axis=0)
        pose_conf = np.stack(pose_conf_list, axis=0)
        lhand2d = np.stack(lhand2d_list, axis=0) if with_hands else None
        rhand2d = np.stack(rhand2d_list, axis=0) if with_hands else None

    # Compute actual fps from timestamps (robust to VFR/metadata lies)
    actual_fps = _fps_from_timestamps(timestamps) if len(timestamps) >= 2 else float(target_fps)

    meta: Dict[str, Any] = {
        "video_path": str(video_path),
        "frame_width": int(width),
        "frame_height": int(height),
        "native_fps": float(native_fps),
        "fps_source": "timestamp_sampler",
        "timestamps": timestamps,     # seconds (float)
        "sport": getattr(args, "sport", "tennis"),
        "hands_enabled": with_hands,
        "mediapipe_pose_model_complexity": 1,
    }

    bundle = RawDataBundle(
        fps=float(actual_fps),
        num_frames=int(pose2d.shape[0]),
        pose2d=pose2d,
        pose_relz=pose_relz,
        pose_conf=pose_conf,
        lhand2d=lhand2d,
        rhand2d=rhand2d,
        meta=meta,
    )
    logger.info(f"RawDataBundle: frames={bundle.num_frames} @ {bundle.fps:.2f} fps (time-based sampling)")
    return bundle

# ──────────────────────────────────────────────────────────────────────────────
# Video helpers
# ──────────────────────────────────────────────────────────────────────────────

def _open_video(path: Path) -> Tuple[cv2.VideoCapture, float, int, int, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    total_frames_reported = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)

    if width <= 0 or height <= 0 or fps <= 0.0:
        raise RuntimeError(f"Invalid video properties: {width}x{height}, fps={fps}")
    # NOTE: total_frames_reported is not trusted for logic; used for logs only
    return cap, fps, width, height, total_frames_reported

# ──────────────────────────────────────────────────────────────────────────────
# Timing helper
# ──────────────────────────────────────────────────────────────────────────────

def _fps_from_timestamps(ts: List[float]) -> float:
    arr = np.asarray(ts, dtype=np.float32)
    diffs = np.diff(arr)
    diffs = diffs[diffs > 0]
    if diffs.size == 0:
        return float('nan')
    median_dt = float(np.median(diffs))
    return 1.0 / max(median_dt, 1e-6)

# ──────────────────────────────────────────────────────────────────────────────
# MediaPipe contexts
# ──────────────────────────────────────────────────────────────────────────────

def _create_pose_context(model_complexity: int = 1):
    """Create a MediaPipe Pose context."""
    return mp.solutions.pose.Pose(
        model_complexity=model_complexity,
        enable_segmentation=False,
        smooth_landmarks=False
    )

def _create_hands_context():
    """Create a MediaPipe Hands context (max 2 hands)."""
    return mp.solutions.hands.Hands(
        max_num_hands=2,
        model_complexity=1
    )

# ──────────────────────────────────────────────────────────────────────────────
# Detector runners
# ──────────────────────────────────────────────────────────────────────────────

def _run_pose_detector(pose_ctx, rgb: np.ndarray, width: int, height: int
                       ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Return (xy_px, rel_z, conf) or None if not detected.
    Shapes: (33,2), (33,), (33,)
    """
    try:
        res = pose_ctx.process(rgb)
    except Exception:
        logger.exception("Pose detector failed on a frame.")
        return None

    if not res or not getattr(res, "pose_landmarks", None):
        return None

    lms = res.pose_landmarks.landmark
    if not lms or len(lms) < 33:
        return None

    xy = np.zeros((33, 2), dtype=np.float32)
    rz = np.zeros((33,), dtype=np.float32)
    cf = np.zeros((33,), dtype=np.float32)
    for i, lm in enumerate(lms[:33]):
        xy[i, 0] = float(lm.x) * width
        xy[i, 1] = float(lm.y) * height
        rz[i]    = float(getattr(lm, "z", 0.0))
        cf[i]    = float(getattr(lm, "visibility", 0.0))
    return xy, rz, cf


def _run_hands_detector(hands_ctx, rgb: np.ndarray, width: int, height: int
                        ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Return (left_xy, right_xy) each shaped (21,2) in pixels, or None if not present.
    Uses MediaPipe handedness when available; falls back to x-position heuristic.
    """
    try:
        res = hands_ctx.process(rgb)
    except Exception:
        logger.exception("Hands detector failed on a frame.")
        return None, None

    if not res or not getattr(res, "multi_hand_landmarks", None):
        return None, None

    l_xy = None
    r_xy = None
    handedness = getattr(res, "multi_handedness", None)

    for idx, hand_lms in enumerate(res.multi_hand_landmarks):
        pts = np.zeros((21, 2), dtype=np.float32)
        for j, lm in enumerate(hand_lms.landmark[:21]):
            pts[j, 0] = float(lm.x) * width
            pts[j, 1] = float(lm.y) * height

        label = None
        if handedness and idx < len(handedness):
            try:
                label = handedness[idx].classification[0].label.lower()  # 'left'/'right'
            except Exception:
                label = None

        if label == "left":
            l_xy = pts
        elif label == "right":
            r_xy = pts
        else:
            # Fallback: decide by average x (leftmost is left hand)
            if l_xy is None and r_xy is None:
                l_xy = pts if np.nanmean(pts[:, 0]) < width / 2 else None
                r_xy = pts if l_xy is None else None
            elif l_xy is None:
                l_xy = pts
            else:
                r_xy = pts

    return l_xy, r_xy
