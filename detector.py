from ultralytics import YOLO
import numpy as np
import torch
import config

class PersonDetector:
    def __init__(self, model_path=None, imgsz=None, conf=None, device=None, half=True):
        self.model = YOLO(model_path or config.MODEL_PATH)
        self.imgsz = imgsz or config.IMGSZ
        self.conf = conf or config.CONF_THRESHOLD
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.half = (half and self.device == "cuda")

        # move model
        self.model.to(self.device)
        if self.half:
            try:
                self.model.model.half()
            except Exception:
                self.half = False  # fallback if not supported

    @torch.inference_mode()
    def detect(self, frame):
        res = self.model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            verbose=False
        )[0]

        if res.boxes is None or len(res.boxes) == 0:
            return [], [], []

        xyxy = res.boxes.xyxy.detach().float().cpu().numpy()
        conf = res.boxes.conf.detach().float().cpu().numpy()
        cls  = res.boxes.cls.detach().float().cpu().numpy()

        keep = (cls == 0) & (conf >= self.conf)
        if not np.any(keep):
            return [], [], []

        xyxy = xyxy[keep]
        conf = conf[keep]
        kps  = res.keypoints.data.detach().float().cpu().numpy()[keep] if res.keypoints is not None else []

        return xyxy, conf, kps
