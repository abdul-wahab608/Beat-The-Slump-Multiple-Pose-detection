import os, time, shutil, subprocess
import cv2
import numpy as np
import supervision as sv

import config
from detector import PersonDetector
from tracker import PeopleTracker
from actions import ActionDetector
from visualizer import draw_person

# ---------- helpers ----------
def has_ffmpeg():
    return shutil.which("ffmpeg") is not None

def is_video_file(path: str) -> bool:
    cap = cv2.VideoCapture(path)
    ok, _ = cap.read()
    cap.release()
    return ok

def enforce_60fps(path: str) -> str:
    if not is_video_file(path):
        print(f"[ERROR] '{path}' is not a video (no video stream).")
        return path

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    cap.release()

    if abs(fps - 60.0) < 0.1:
        print(f"[INFO] Video already ~60 FPS ({fps:.2f}). No re-encode needed.")
        return path

    out_path = os.path.splitext(path)[0] + "_60fps.mp4"
    print(f"[INFO] Re-encoding to 60 FPS (detected: {fps:.2f}) -> {out_path}")
    if has_ffmpeg():
        try:
            subprocess.run([
                "ffmpeg", "-y", "-i", path,
                "-r", "60",
                "-vcodec", "libx264", "-preset", "veryfast",
                "-acodec", "aac", "-movflags", "+faststart",
                out_path
            ], check=True)
            return out_path
        except subprocess.CalledProcessError as e:
            print(f"[WARN] ffmpeg failed: {e}. Using original video.")
            return path
    else:
        print("[WARN] ffmpeg not found; skipping re-encode.")
        return path

def resize_for_window(frame, width=config.SHOW_WIDTH):
    h, w = frame.shape[:2]
    new_w = min(width, w)
    new_h = int(h * (new_w / w))
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

# -------- Settings --------
video_path = ""   # your source file
video_path = enforce_60fps(video_path)

# -------- Setup --------
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print(f"[ERROR] Could not open video: {video_path}")
    raise SystemExit(1)

fps_src = cap.get(cv2.CAP_PROP_FPS) or 30
print(f"[INFO] Source FPS: {fps_src:.2f}")

detector = PersonDetector()
tracker = PeopleTracker()
action_detector = ActionDetector()

# Window
cv2.namedWindow("out", cv2.WINDOW_NORMAL)
is_fullscreen = config.DEFAULT_FULLSCREEN
if is_fullscreen:
    cv2.setWindowProperty("out", cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

# Output writer (lazy-init once we know preview size)
os.makedirs("runs", exist_ok=True)
writer = None
out_path = os.path.join("runs", "processed.mp4")
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

# Performance state
frame_i = 0
last_xyxy, last_conf, last_kps = [], [], []

# -------- Main Loop --------
while True:
    ret, frame = cap.read()
    if not ret:
        break
    ts = time.time()
    frame_i += 1

    # Detect every N frames, else reuse last (track keeps IDs)
    run_detect = (frame_i % config.DET_EVERY == 1)
    t0 = time.time()
    if run_detect:
        xyxy, conf, kps = detector.detect(frame)
        last_xyxy, last_conf, last_kps = xyxy, conf, kps
    else:
        xyxy, conf, kps = last_xyxy, last_conf, last_kps
    t_detect = (time.time() - t0)

    # Tracking + draw
    t_track = t_draw = 0.0
    if len(xyxy):
        dets = sv.Detections(xyxy=xyxy, confidence=conf)
        t1 = time.time()
        tracked = tracker.update(dets)
        t_track = (time.time() - t1)

        t2 = time.time()
        for i, tid in enumerate(tracked.tracker_id):
            track_id = int(tid)
            bbox = tracked.xyxy[i]
            keypoints = kps[i][:, :3]

            # shoulder width as scale
            scale = ((keypoints[5][0] - keypoints[6][0])**2 +
                     (keypoints[5][1] - keypoints[6][1])**2) ** 0.5

            actions = action_detector.detect_actions(track_id, keypoints, ts, scale)
            draw_person(frame, track_id, bbox, keypoints, actions)
        t_draw = (time.time() - t2)

    # Preview frame (windowed fast preview by default)
    # if is_fullscreen:
        preview = frame
    # else:
    #     preview = resize_for_window(frame)

    # Lazy-init writer once we know the preview size we’re saving
    if writer is None:
        h_out, w_out = preview.shape[:2]
        writer = cv2.VideoWriter(out_path, fourcc, fps_src, (w_out, h_out))
        if not writer.isOpened():
            print("[WARN] Could not open VideoWriter; continuing without saving.")
            writer = None
        else:
            print(f"[INFO] Saving output to: {out_path} ({w_out}x{h_out} @ {fps_src:.2f}fps)")

    # Show & Save
    cv2.imshow("out", preview)
    if writer is not None:
        writer.write(preview)

    # Hotkeys
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('f'):
        is_fullscreen = not is_fullscreen
        mode = cv2.WINDOW_FULLSCREEN if is_fullscreen else cv2.WINDOW_NORMAL
        cv2.setWindowProperty("out", cv2.WND_PROP_FULLSCREEN, mode)

    # Perf log
    if frame_i % 30 == 0:
        print(f"[PERF] detect:{t_detect*1000:.1f}ms  track:{t_track*1000:.1f}ms  draw:{t_draw*1000:.1f}ms")

# Cleanup
cap.release()
if writer is not None:
    writer.release()
cv2.destroyAllWindows()
print("[DONE]")
