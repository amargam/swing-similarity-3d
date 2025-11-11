# output_producer.py
from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, is_dataclass, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import math
import cv2
import numpy as np

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Local copy of OutputSummary (matches main.py shape)
# (Safe to keep here; runtime doesn't require it to be the same class object.)
# ──────────────────────────────────────────────────────────────────────────────
@dataclass
class OutputSummary:
    scene_json: Path
    kinematics_json: Path
    quality_json: Path
    preview_overlay_mp4: Optional[Path] = None
    twin_preview_mp4: Optional[Path] = None
    extras: Dict[str, Path] = field(default_factory=dict)


# ──────────────────────────────────────────────────────────────────────────────
# Twin preview renderer (front + side orthographic)
# ──────────────────────────────────────────────────────────────────────────────

def _normalize_to_canvas(P: np.ndarray, padding: float = 0.1) -> Tuple[np.ndarray, Dict[str, float]]:
    """
    Normalize (T,J,3) points into a unit cube per entire sequence, then keep aspect.
    Returns normalized points and a dict with scale/offset for debugging.
    """
    # Use only finite points to compute bounds
    finite = np.isfinite(P).all(axis=-1)
    if not np.any(finite):
        return P * 0.0, {"scale": 1.0, "min": [0,0,0], "max": [1,1,1]}
    mins = np.nanmin(np.where(finite[...,None], P, np.nan), axis=(0,1))
    maxs = np.nanmax(np.where(finite[...,None], P, np.nan), axis=(0,1))
    mins = np.nan_to_num(mins, nan=0.0)
    maxs = np.nan_to_num(maxs, nan=1.0)
    extent = np.maximum(maxs - mins, 1e-6)
    # Uniform scale; add padding around content
    scale = (1.0 - 2*padding) / float(np.max(extent))
    offset = -mins + 0.5*extent - padding*np.max(extent)
    Q = (P + offset) * scale
    return Q, {"scale": float(scale), "min": mins.tolist(), "max": maxs.tolist()}


def _project_views(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Front view: (x, y). Side view: (z, y). Return two arrays shaped (T,J,2).
    """
    front = np.stack([P[..., 0], P[..., 1]], axis=-1)   # (x, y)
    side  = np.stack([P[..., 2], P[..., 1]], axis=-1)   # (z, y)
    return front, side


def _to_image_coords(pts2d: np.ndarray, W: int, H: int) -> np.ndarray:
    """
    Map normalized coords (roughly 0..1) to image pixels with y up.
    """
    x = np.clip(pts2d[..., 0], -1e3, 1e3)
    y = np.clip(pts2d[..., 1], -1e3, 1e3)
    # keep aspect: center in the panel; assume pts2d roughly in [0,1]
    u = (x * W).astype(np.int32)
    v = (H - (y * H)).astype(np.int32)  # invert y for image coords
    return np.stack([u, v], axis=-1)


def _draw_skeleton(img: np.ndarray, pts: np.ndarray, edges: list[tuple[int,int]], color=(50,50,50), joint_color=(30,30,30)) -> None:
    """
    Draw lines for edges where both endpoints are finite; draw joints as small circles.
    """
    J = pts.shape[0]
    valid = np.isfinite(pts).all(axis=-1)
    # bones
    for (i, j) in edges:
        if i < J and j < J and valid[i] and valid[j]:
            cv2.line(img, tuple(pts[i]), tuple(pts[j]), color, 2, cv2.LINE_AA)
    # joints
    for j in range(J):
        if valid[j]:
            cv2.circle(img, tuple(pts[j]), 3, joint_color, -1, cv2.LINE_AA)


def _render_twin_preview(scene, out_path: Path, fps: float = 60.0, W: int = 1280, H: int = 720) -> Path:
    """
    Render a simple twin preview: left = front (X–Y), right = side (Z–Y).
    """
    subj = scene.tracks.get("subject")
    if subj is None or subj.body_xyz is None or len(subj.body_xyz) == 0:
        raise RuntimeError("No subject track to render.")

    P = np.asarray(subj.body_xyz, dtype=np.float32)  # (T,33,3)
    T, J, _ = P.shape

    # Normalize once for the whole clip so the figure doesn't pulse
    Pn, _dbg = _normalize_to_canvas(P, padding=0.1)
    front, side = _project_views(Pn)  # (T,J,2)

    # Prepare canvas
    panel_W = W // 2
    panel_H = H
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))
    if not out.isOpened():
        raise RuntimeError(f"Could not open VideoWriter: {out_path}")

    edges = scene.skeleton.edges or []

    # Colors (BGR)
    bg = (245, 245, 245)
    body_color = (40, 40, 220)       # red-ish lines (BGR)
    joint_color = (30, 30, 30)
    body_color_side = (220, 140, 40) # blue-ish for side

    for t in range(T):
        frame = np.full((H, W, 3), bg, dtype=np.uint8)

        # FRONT (left half)
        f2d = _to_image_coords(front[t], panel_W, panel_H)
        f2d[:, 0] += 0  # left panel offset
        _draw_skeleton(frame, f2d, edges, color=body_color, joint_color=joint_color)

        # SIDE (right half)
        s2d = _to_image_coords(side[t], panel_W, panel_H)
        s2d[:, 0] += panel_W  # right panel offset
        _draw_skeleton(frame, s2d, edges, color=body_color_side, joint_color=joint_color)

        # Titles
        cv2.putText(frame, "Front (X–Y)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80,80,80), 2, cv2.LINE_AA)
        cv2.putText(frame, "Side (Z–Y)",  (panel_W + 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (80,80,80), 2, cv2.LINE_AA)

        out.write(frame)

    out.release()
    return out_path

# ──────────────────────────────────────────────────────────────────────────────
# JSON serialization helpers
# ──────────────────────────────────────────────────────────────────────────────

def _to_jsonable(obj: Any) -> Any:
    """Convert dataclasses, numpy arrays, Paths, and nested dicts/lists to JSON-safe forms."""
    # dataclass → dict
    if is_dataclass(obj):
        return {k: _to_jsonable(v) for k, v in asdict(obj).items()}

    # numpy types → Python scalars/lists (optional dependency-safe)
    try:
        import numpy as np  # type: ignore
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.floating, np.integer)):
            return obj.item()
    except Exception:
        pass

    # pathlib.Path → str
    if isinstance(obj, Path):
        return str(obj)

    # dict / list → recurse
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_jsonable(v) for v in obj]

    return obj


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(_to_jsonable(payload), indent=2))
    logger.info(f"Wrote {path.name}")


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

def _resolve_out_dir(args: argparse.Namespace) -> Path:
    if getattr(args, "out_dir", None):
        out_dir = Path(args.out_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = Path("runs")
        out_dir = base / f"{stamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _log_run_summary(out_dir: Path, scene: Any, kin: Any, qual: Any) -> None:
    # Lightweight human-readable summary file
    summary = {
        "out_dir": str(out_dir),
        "fps": getattr(scene, "fps", None),
        "coords": getattr(getattr(scene, "transforms", None), "coords", None),
        "skeleton_format": getattr(getattr(scene, "skeleton", None), "format", None),
        "tracks": {
            "has_hands": bool(
                getattr(scene, "tracks", {}) and
                (
                    getattr(getattr(scene.tracks, "subject", scene.tracks.get("subject", None)), "lhand_xyz", None) is not None
                    or getattr(getattr(scene.tracks, "subject", scene.tracks.get("subject", None)), "rhand_xyz", None) is not None
                )
            ),
            "has_tool": getattr(scene, "tracks", {}).get("tool") is not None if isinstance(getattr(scene, "tracks", {}), dict) else False,
            "has_ball": getattr(scene, "tracks", {}).get("ball") is not None if isinstance(getattr(scene, "tracks", {}), dict) else False,
        },
        "quality_headlines": {
            "avg_vis_rate": round(
                (
                    sum(getattr(qual, "per_joint_visibility_rate", {}).values())
                    / max(1, len(getattr(qual, "per_joint_visibility_rate", {})))
                ),
                3,
            ) if getattr(qual, "per_joint_visibility_rate", None) else None,
            "dropped_frames": len(getattr(qual, "dropped_frames", []) or []),
        },
        "kinematics_keys": list(getattr(getattr(kin, "subject_kinematics", {}), "keys", lambda: [])()),
    }
    (out_dir / "run_summary.json").write_text(json.dumps(_to_jsonable(summary), indent=2))


# ──────────────────────────────────────────────────────────────────────────────
# Public API
# ──────────────────────────────────────────────────────────────────────────────

def produce_outputs(
    out_dir: Path,
    scene: Any,
    kin: Any,
    qual: Any,
    args: argparse.Namespace
) -> OutputSummary:
    """
    Write canonical JSON artifacts and (optionally) quick preview videos.
    Returns an OutputSummary with paths for downstream logging/tests.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    scene_json = out_dir / "scene_3d.json"
    kin_json   = out_dir / "subject_kinematics.json"
    qual_json  = out_dir / "quality_report.json"

    # JSON artifacts
    _write_json(scene_json, scene)
    _write_json(kin_json, getattr(kin, "subject_kinematics", {}))
    _write_json(qual_json, qual)

    # Twin preview video (simple stick-figure render)
    twin_preview_mp4: Optional[Path] = None
    try:
        twin_preview_mp4 = out_dir / "twin_preview.mp4"
        _render_twin_preview(scene, twin_preview_mp4, fps=getattr(scene, "fps", 60.0))
        logger.info(f"Wrote {twin_preview_mp4.name}")
    except Exception:
        logger.warning("Failed to render twin preview (non-fatal).", exc_info=True)
        twin_preview_mp4 = None

    # Optional previews (stubbed for v0.1; implement later in this module or another)
    preview_overlay_mp4: Optional[Path] = None
    twin_preview_mp4: Optional[Path] = None

    # Example stubs / future hooks:
    # preview_overlay_mp4 = out_dir / "preview_overlay.mp4"
    # _render_overlay_video(args.video, scene, preview_overlay_mp4)
    #
    # twin_preview_mp4 = out_dir / "twin_preview.mp4"
    # _render_twin_preview(scene, twin_preview_mp4, fps=scene.fps)

    # Run summary for quick human/CI review
    try:
        _log_run_summary(out_dir, scene, kin, qual)
    except Exception:
        logger.warning("Failed to write run_summary.json (non-fatal).", exc_info=True)

    return OutputSummary(
        scene_json=scene_json,
        kinematics_json=kin_json,
        quality_json=qual_json,
        preview_overlay_mp4=preview_overlay_mp4,
        twin_preview_mp4=twin_preview_mp4,
        extras={}
    )
