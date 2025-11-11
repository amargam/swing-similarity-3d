from __future__ import annotations
from pathlib import Path
from typing import Optional, Dict, Any, List, Tuple
from dataclasses import dataclass, field, asdict

@dataclass
class GroundPlane:
    """World-frame ground definition. v0.1 may be heuristic; later can include homography & scale."""
    type: str = "plane"
    params: Dict[str, Any] = field(default_factory=lambda: {"n": [0.0, 1.0, 0.0], "d": 0.0})
    homography: Optional[List[List[float]]] = None  # 3x3 or None
    scale_hint: Dict[str, Optional[float]] = field(default_factory=lambda: {"meters_per_unit": None})


@dataclass
class SkeletonSpec:
    """Joint naming and connectivity (MediaPipe Pose + Hands by default)."""
    format: str  # e.g., "mediapipe_pose+hands"
    body_joints: List[str]
    hand_joints: List[str] = field(default_factory=list)
    edges: List[Tuple[int, int]] = field(default_factory=list)  # for rendering/angles


@dataclass
class TransformsSpec:
    """Coordinate semantics and transforms used to normalize the scene."""
    coords: str  # e.g., "pelvis-origin, torso-scaled, facing-aligned"
    ground_plane: GroundPlane


@dataclass
class SubjectTracks:
    """Per-frame 3D positions and confidences for the person."""
    # Shapes are conceptual; store as nested lists or numpy arrays in your modules.
    body_xyz: Any              # (T, 33, 3) normalized 3D
    body_conf: Any             # (T, 33)
    lhand_xyz: Optional[Any] = None  # (T, 21, 3) or None
    rhand_xyz: Optional[Any] = None  # (T, 21, 3) or None


@dataclass
class ToolTracks:
    """Optional: tool endpoints (butt & tip) through time. v0.1 can be None."""
    butt_xyz: Optional[Any] = None   # (T, 3)
    butt_conf: Optional[Any] = None  # (T,)
    tip_xyz: Optional[Any] = None    # (T, 3)
    tip_conf: Optional[Any] = None   # (T,)


@dataclass
class BallTrack:
    """Optional: ball center track. v0.1 can be None."""
    center_xyz: Optional[Any] = None  # (T, 3)
    conf: Optional[Any] = None        # (T,)
    events: Dict[str, Optional[int]] = field(default_factory=lambda: {"launch_frame": None, "impact_frame": None})


@dataclass
class Scene3D:
    """Canonical scene returned by model.build_scene and written by output_producer."""
    version: str
    fps: float
    skeleton: SkeletonSpec
    transforms: TransformsSpec
    tracks: Dict[str, Any]  # {"subject": SubjectTracks, "tool": ToolTracks?, "ball": BallTrack?}
    quality: Dict[str, Any] = field(default_factory=dict)  # summary numbers (duplicate of QualityReport headline metrics)


@dataclass
class RawDataBundle:
    """Everything extracted directly from the video before normalization/smoothing."""
    fps: float
    num_frames: int
    # Keep raw 2D/rel-3D landmarks, visibilities, hands detections, etc.
    pose2d: Any                     # (T, 33, 2)
    pose_relz: Optional[Any] = None # (T, 33) relative depth if available
    pose_conf: Optional[Any] = None # (T, 33)
    lhand2d: Optional[Any] = None   # (T, 21, 2)
    rhand2d: Optional[Any] = None   # (T, 21, 2)
    meta: Dict[str, Any] = field(default_factory=dict)  # e.g., video path, sport, frame_size


@dataclass
class QualityReport:
    """Objective measures to understand detection/tracking quality."""
    per_joint_visibility_rate: Dict[str, float]
    jitter_before_after: Dict[str, Dict[str, float]]  # {joint: {"pre": x, "post": y}}
    dropped_frames: List[int] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


@dataclass
class KinematicsPack:
    """All computed analytics derived from the normalized scene."""
    subject_kinematics: Dict[str, Any]  # angles, angular velocities, sequencing timings
    tool_metrics: Optional[Dict[str, Any]] = None
    ball_metrics: Optional[Dict[str, Any]] = None


@dataclass
class OutputSummary:
    """Paths of files produced for this run, for easy logging/testing."""
    scene_json: Path
    kinematics_json: Path
    quality_json: Path
    preview_overlay_mp4: Optional[Path] = None
    twin_preview_mp4: Optional[Path] = None
    extras: Dict[str, Path] = field(default_factory=dict)