# main.py
# Orchestrator for single-video → 3D scene → kinematics → outputs
from __future__ import annotations

# ──────────────────────────────────────────────────────────────────────────────
# Imports
# ──────────────────────────────────────────────────────────────────────────────
import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path
from typing import Optional, List

# ──────────────────────────────────────────────────────────────────────────────
# Modules
# ──────────────────────────────────────────────────────────────────────────────
from command_line_parser import build_parser

# Shared interfaces (no runtime coupling beyond type shape)
from modeling_helpers.interfaces import (
    GroundPlane,
    SkeletonSpec,
    TransformsSpec,
    SubjectTracks,
    ToolTracks,
    BallTrack,
    Scene3D,
    RawDataBundle,
    QualityReport,
    KinematicsPack,
    OutputSummary,
)

import data_extractor          # extract_raw_data(args) -> RawDataBundle
import model                   # build_scene(raw, args) -> (Scene3D, QualityReport)
import calculator              # calculate_metrics(scene, args) -> KinematicsPack
import output_producer         # produce_outputs(out_dir, scene, kin, qual, args) -> OutputSummary

# ──────────────────────────────────────────────────────────────────────────────
# Logging
# ──────────────────────────────────────────────────────────────────────────────
def configure_logging(debug: bool) -> None:
    level = logging.DEBUG if debug else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
        force=True,
    )

logger = logging.getLogger(__name__)

# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────
def _resolve_out_dir(args: argparse.Namespace) -> Path:
    """
    Create a timestamped run directory unless --out-dir is provided.
    (We keep this local to avoid reaching into output_producer internals.)
    """
    if getattr(args, "out_dir", None):
        out_dir = Path(args.out_dir)
    else:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path("runs") / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def _validate_inputs(args: argparse.Namespace) -> None:
    video_path = Path(args.video)
    if not video_path.exists() or not video_path.is_file():
        raise FileNotFoundError(f"--video not found: {video_path}")
    if video_path.suffix.lower() != ".mp4":
        logger.warning(f"Input does not have .mp4 extension: {video_path.name}")

# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────
def main(argv: Optional[List[str]] = None) -> int:
    # 1) Parse Args
    parser = build_parser()
    args = parser.parse_args(argv)

    # 2) Configure Logging
    configure_logging(getattr(args, "debug", False))
    logger.info("Starting serve/swing 3D pipeline…")

    # 3) Validate inputs
    try:
        _validate_inputs(args)
    except Exception as e:
        logger.error(str(e))
        return 2

    # 4) Resolve output directory
    out_dir = _resolve_out_dir(args)
    logger.info(f"Outputs will be written to: {out_dir}")

    # 5) Extract raw detections from video
    try:
        raw: RawDataBundle = data_extractor.extract_raw_data(args)
        logger.info(f"Extracted raw data: {raw.num_frames} frames @ {raw.fps:.2f} fps")
    except Exception:
        logger.exception("Failed during data extraction.")
        return 1

    # 6) Build normalized 3D scene (pelvis-origin, torso-scaled, facing-aligned)
    try:
        scene: Scene3D
        qual: QualityReport
        scene, qual = model.build_scene(raw, args)
        logger.info(f"Built Scene3D (coords={scene.transforms.coords}, skeleton={scene.skeleton.format})")
    except Exception:
        logger.exception("Failed during 3D scene modeling.")
        return 1

    # 7) Calculate kinematics/metrics from the scene
    try:
        kin: KinematicsPack = calculator.calculate_metrics(scene, args)
        logger.info("Computed kinematics pack.")
    except Exception:
        logger.exception("Failed during kinematics calculation.")
        return 1

    # 8) Produce outputs (JSONs + optional QC videos)
    try:
        outputs: OutputSummary = output_producer.produce_outputs(out_dir, scene, kin, qual, args)
        logger.info(
            "Artifacts: "
            f"scene={outputs.scene_json.name}, "
            f"kinematics={outputs.kinematics_json.name}, "
            f"quality={outputs.quality_json.name}"
        )
        if outputs.preview_overlay_mp4:
            logger.info(f"Preview overlay: {outputs.preview_overlay_mp4.name}")
        if outputs.twin_preview_mp4:
            logger.info(f"3D twin preview: {outputs.twin_preview_mp4.name}")
    except Exception:
        logger.exception("Failed during output production.")
        return 1

    logger.info("Done.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
