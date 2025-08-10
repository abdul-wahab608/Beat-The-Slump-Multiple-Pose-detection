# Model and paths
MODEL_PATH = "yolov8n-pose.pt"

# Detection thresholds
PERSON_CLASS_ID = 0
CONF_THRESHOLD = 0.5

# Action thresholds
CROUCH_DROP = 0.20
JUMP_VELOCITY = -0.7
DEBOUNCE_TIME = 0.15  # seconds

# Drawing settings
BOX_COLOR = (0, 194, 255)       # BGR for bounding boxes
JOINT_COLOR = (0, 255, 0)       # BGR for keypoints
BONE_COLOR = (255, 255, 255)    # BGR for bones
JOINT_RADIUS = 3
BONE_THICKNESS = 2
MIN_KP_CONF = 0.15              # min keypoint conf to draw

# COCO-17 connectivity for YOLOv8 pose
SKELETON_EDGES = [
    (5, 6),                      # shoulders
    (5, 7), (7, 9),              # left arm
    (6, 8), (8, 10),             # right arm
    (5, 11), (6, 12),            # torso sides
    (11, 12),                    # hips
    (11, 13), (13, 15),          # left leg
    (12, 14), (14, 16),          # right leg
    (0, 5), (0, 6),              # nose to shoulders
    (1, 3), (2, 4),              # eye->ear (optional hints)
    (1, 0), (0, 2)               # eyes to nose
]

# Performance knobs
IMGSZ = 512            # input size for YOLO (reduce to 448/384 for more speed)
DET_EVERY = 3          # run detector every N frames; track in-between
SHOW_WIDTH = 1280      # preview width (windowed mode)
DEFAULT_FULLSCREEN = False  # start in fullscreen or not
