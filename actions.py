import config
from utils import ynorm

KP = {
    "nose": 0, "l_shoulder": 5, "r_shoulder": 6,
    "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12
}

class TrackState:
    def __init__(self):
        self.baseline_hip_y = None
        self.prev_hip_y = None
        self.prev_ts = None
        self.last_event_ts = {}
        self.active_flags = {"arms_up": False, "crouch": False}
        self.lean_val = 0.0

class ActionDetector:
    def __init__(self):
        self.tracks = {}

    def detect_actions(self, track_id: int, kpts, ts: float, scale: float):
        if track_id not in self.tracks:
            self.tracks[track_id] = TrackState()
        st = self.tracks[track_id]

        ls, rs = kpts[KP["l_shoulder"]], kpts[KP["r_shoulder"]]
        lh, rh = kpts[KP["l_hip"]], kpts[KP["r_hip"]]
        nose   = kpts[KP["nose"]]
        lw, rw = kpts[KP["l_wrist"]], kpts[KP["r_wrist"]]

        # lean
        st.lean_val = float((ls[1] - rs[1]) / ((ls[0] - rs[0]) + 1e-6))

        # hip baseline (EMA)
        hip_center_y = ynorm((lh + rh) / 2.0, scale)
        if st.baseline_hip_y is None:
            st.baseline_hip_y = hip_center_y
        else:
            st.baseline_hip_y = 0.98 * st.baseline_hip_y + 0.02 * hip_center_y

        # hip velocity
        if st.prev_hip_y is not None and st.prev_ts is not None:
            dt = max(1e-3, ts - st.prev_ts)
            hip_v = (hip_center_y - st.prev_hip_y) / dt
        else:
            hip_v = 0.0
        st.prev_hip_y, st.prev_ts = hip_center_y, ts

        # arms up: wrists above nose (smaller y)
        head_y = ynorm(nose, scale)
        lwy = ynorm(lw, scale); rwy = ynorm(rw, scale)
        arms_up = (lwy < head_y and rwy < head_y)

        # crouch: hip lower than baseline by threshold
        crouch = hip_center_y > st.baseline_hip_y + config.CROUCH_DROP

        # jump-ish: upward spike
        jump = hip_v < config.JUMP_VELOCITY

        return {"arms_up": arms_up, "crouch": crouch, "jump": jump, "lean": st.lean_val}
