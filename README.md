# Person Detection & Multi-Pose Tracking (YOLOv8 Pose)

A real-time, multi-person **pose detection & tracking** system powered by **YOLOv8 Pose**, **OpenCV**, and **Supervision**.  
Flexible as a prefab module for **games, VR/AR, animation**, and **interactive systems**.

---

## Quick Overview
- Detects **multiple people** and estimates **17 COCO keypoints** per person  
- Draws **color-coded wireframe skeletons** with stable ID tracking (ByteTrack)  
- Recognizes **basic actions**: arms-up, crouch, jump  
- Supports **video file or live webcam** input  
- Optional **FFmpeg re-encode** for smooth 60 FPS  
- Saves processed video to `runs/processed.mp4`  
- **Engine/Game-ready** via WebSocket, FastAPI, or gRPC  

---

## Features
- **Multi-person pose estimation** with persistent ID tracking
- **Confidence-aware skeleton rendering** (joints + bones)
- **Action recognition**: arms-up, crouch, jump (stateful & smoothed)
- **Performance controls**: adjust detection cadence (`DET_EVERY`), model size (`IMGSZ`)
- **Windowed or fullscreen live preview**; output matches preview size
- **Prefab-ready** for engine integration

---

## How It Works (End-to-End)

1. **Input** — `main.py` reads a video file or webcam stream.  
   If `enforce_60fps()` is enabled and the source is below ~60 FPS, **FFmpeg** re-encodes it once to `*_60fps.mp4`.
   
2. **Frame Loop** — Each frame is timestamped. Detection runs every `DET_EVERY` frames; previous detections & keypoints are reused in-between.

3. **Detection (`detector.py`)** — YOLOv8 Pose infers at `IMGSZ` and returns:
   - `xyxy` bounding boxes
   - Detection confidence scores
   - 17×(x, y, conf) keypoints per person  
   Low-confidence and non-person detections are filtered.

4. **Tracking (`tracker.py`)** — ByteTrack assigns persistent IDs, keeping them stable across frames.

5. **Action Logic (`actions.py`)** — For each tracked ID:
   - **Arms-up** → wrists above nose
   - **Crouch** → hip drop vs baseline (EMA)
   - **Jump** → upward spike in hip velocity

6. **Visualization (`visualizer.py`)** — Color-coded skeletons per ID, with action labels.

7. **Output** — Real-time preview (window/fullscreen) and `runs/processed.mp4` saved exactly as displayed.  
   **Hotkeys:** `q` quit, `f` toggle fullscreen.

---

## Prefab for Larger Projects & Games
This module can be embedded in larger interactive systems:
- Send **keypoints & actions** via WebSocket / FastAPI / gRPC
- Map real-time motion to **Unity/Unreal avatars**
- Enable **VR/AR gestures** without mocap gear
- Trigger animations/events in **live shows or installations**

---

## Installation & Setup

### 1️⃣ Create and Activate Virtual Environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
 Install Python Dependencies
bash
Copy
Edit
pip install -r requirements.txt
3️⃣ Install FFmpeg (if using 60 FPS re-encode)
Windows (PowerShell):

powershell
Copy
Edit
winget install --id=Gyan.FFmpeg -e
macOS:

bash
Copy
Edit
brew install ffmpeg
Linux (Debian/Ubuntu):

bash
Copy
Edit
sudo apt-get install ffmpeg
4️⃣ Download Model Weights
Place yolov8n-pose.pt in the project root (same folder as main.py)
or update MODEL_PATH in config.py.

5️⃣ Configure Parameters (config.py)
IMGSZ → Model input size (512, 448, 384 for speed)

DET_EVERY → Detection interval in frames (e.g., 3–5)

SHOW_WIDTH, DEFAULT_FULLSCREEN, MIN_KP_CONF

Skeleton colors, thickness, action thresholds

6️⃣ Choose Input Source & Run
Edit main.py:

python
Copy
Edit
video_path = "input.mp4"  # Video file
# OR
video_path = 0            # Webcam (use 1/2 for other cams)
Run:

bash
Copy
Edit
python main.py
Processed video will be saved to:

bash
Copy
Edit
runs/processed.mp4
Troubleshooting
Issue	Fix
Slow processing	Lower IMGSZ, increase DET_EVERY, ensure CUDA is enabled
Want original output size	Go fullscreen before the first frame writes
MP3/non-video input	Not supported
Skeleton flickers	Increase MIN_KP_CONF or reduce line thickness

Project Structure
bash
Copy
Edit
project/
├── main.py           # Orchestrates input, preview, save
├── detector.py       # YOLOv8 Pose inference
├── tracker.py        # ByteTrack ID tracking
├── actions.py        # Action recognition
├── visualizer.py     # Skeleton overlays & labels
├── config.py         # Configurable parameters
├── utils.py          # Geometry helpers
├── requirements.txt  # Dependencies
├── runs/             # Output videos
└── assets/           # Screenshots/diagrams
What You Get
Real-time, multi-person pose tracking

Stable IDs with basic action recognition

Engine-ready prefab for games & VR/AR

Smooth, configurable previews with matching saved outputs