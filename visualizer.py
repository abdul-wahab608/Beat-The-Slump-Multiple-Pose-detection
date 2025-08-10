import cv2
import numpy as np
import hashlib
import config

# --- small cache so we don't recompute colors every frame ---
_ID_COLOR_CACHE = {}

def _stable_color_for_id(track_id: int):
    """Generate a stable bright BGR color per ID (cached)."""
    if track_id in _ID_COLOR_CACHE:
        return _ID_COLOR_CACHE[track_id]
    h = hashlib.md5(str(track_id).encode()).hexdigest()
    r = int(h[0:2], 16); g = int(h[2:4], 16); b = int(h[4:6], 16)
    v = np.array([b, g, r], dtype=np.float32)
    v = np.clip(80 + (v * 0.7), 0, 255).astype(np.uint8)
    color = (int(v[0]), int(v[1]), int(v[2]))  # BGR
    _ID_COLOR_CACHE[track_id] = color
    return color

def _draw_skeleton(overlay, kpts, bone_color, joint_color):
    """
    Draw bones then joints on 'overlay'.
    kpts: np.array shape (17,3) -> (x,y,conf)
    """
    # bones
    for a, b in config.SKELETON_EDGES:
        xa, ya, ca = kpts[a]
        xb, yb, cb = kpts[b]
        if ca >= config.MIN_KP_CONF and cb >= config.MIN_KP_CONF:
            cv2.line(
                overlay,
                (int(xa), int(ya)),
                (int(xb), int(yb)),
                bone_color,
                config.BONE_THICKNESS,
                lineType=cv2.LINE_AA
            )
    # joints
    for (x, y, c) in kpts:
        if c >= config.MIN_KP_CONF:
            cv2.circle(
                overlay,
                (int(x), int(y)),
                config.JOINT_RADIUS,
                joint_color,
                -1,
                lineType=cv2.LINE_AA
            )

def draw_person(frame, track_id, bbox, keypoints, actions, alpha: float = 0.85, show_box: bool = True):
    """
    Draws a wireframe skeleton + optional thin bbox and a status label.
    Uses an overlay blended back to 'frame' for smoother visuals.

    alpha: 0..1 (blend strength of the overlay; lower = more transparent)
    show_box: draw thin reference bbox if True
    """
    accent = _stable_color_for_id(track_id)

    # create overlay for antialiased lines without overpainting
    overlay = frame.copy()

    # optional: thin bbox for reference
    if show_box:
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(overlay, (x1, y1), (x2, y2), accent, 1)

    # wireframe
    _draw_skeleton(overlay, keypoints, config.BONE_COLOR, config.JOINT_COLOR)

    # blend overlay back
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, dst=frame)

    # status label (draw after blend so text stays sharp)
    x1, y1, _, _ = map(int, bbox)
    status_tokens = []
    if actions.get("arms_up"): status_tokens.append("ARMS")
    if actions.get("crouch"):  status_tokens.append("CROUCH")
    if actions.get("jump"):    status_tokens.append("JUMP")
    lbl = f"ID {track_id}" + (f" | {' '.join(status_tokens)}" if status_tokens else "")
    cv2.putText(
        frame,
        lbl,
        (x1, max(15, y1 - 6)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        accent,
        2,
        lineType=cv2.LINE_AA
    )
