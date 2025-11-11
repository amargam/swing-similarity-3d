import cv2
from pathlib import Path
import os

def dump_frame(video_path: str, frame_idx: int, out_path: str = f"frame_92.png"):
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    print(f"fps={fps}, reported frames={total}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ok, bgr = cap.read()
    if not ok:
        print(f"Failed to read frame {frame_idx}")
        return
    cv2.imwrite(out_path, bgr)
    pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
    ms  = cap.get(cv2.CAP_PROP_POS_MSEC)
    print(f"Wrote {out_path} | pos_frames={pos}, pos_msec={ms}")
    cap.release()
    
dump_frame("input-mp4s/me.mp4", 91, f"debug_frame_91.png")
dump_frame("input-mp4s/me.mp4", 92, f"debug_frame_92.png")
