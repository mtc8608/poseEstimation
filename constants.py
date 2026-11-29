"""
constants.py

Every fixed value the pose sandbox uses: model file paths, the two skeleton
topologies, thresholds, model options, colours, camera defaults and the CSV
column layout. The lib/ modules and interface/user_interface.py import
from it. The values written here are the defaults; the last region overlays the ones
edited in the Settings window (see settings.py).

Coordinate conventions used across the project
----------------------------------------------
* "normalised" coordinates are in [0, 1] relative to the ORIGINAL camera frame,
  x to the right and y DOWNWARDS (image convention, origin top-left).
* "pixel" coordinates are the normalised ones multiplied by frame width/height.
* MediaPipe also gives "world" coordinates in metres, origin roughly at the
  midpoint of the hips. Those are the ones to use for real joint angles because
  perspective distorts them less than the image coordinates.
* Left/right joint names are the PERSON'S left and right (anatomical), not the
  left/right side of the image.
"""

from pathlib import Path


# region Paths
# Folder holding this file; everything else is located relative to it, so the
# scripts work whatever the current working directory is.
PROJECT_DIR = Path(__file__).resolve().parent

# MediaPipe PoseLandmarker "full" model (Google's .task bundle: a detector plus
# a landmark model packed together).
MEDIAPIPE_MODEL = PROJECT_DIR / "models" / "pose_landmarker_full.task"

# MoveNet SinglePose Lightning, int8-quantised TFLite build from Kaggle Models.
MOVENET_MODEL = PROJECT_DIR / "models" / "movenet_lightning.tflite"

# YOLO26 nano pose, exported from Ultralytics' yolo26n-pose.pt (next to it).
YOLO_MODEL = PROJECT_DIR / "models" / "yolo26n_pose.onnx"

# Default folder for the per-run landmark CSV files.
RECORDINGS_DIR = PROJECT_DIR / "recordings"
# endregion


# region Camera defaults
CAMERA_INDEX = 0      # 0 means /dev/video0
CAPTURE_WIDTH = 640   # requested; the driver may pick the nearest mode it has
CAPTURE_HEIGHT = 480
# endregion


# region MediaPipe PoseLandmarker options
MP_NUM_POSES = 1                    # one person, like MoveNet SinglePose
MP_MIN_DETECTION_CONFIDENCE = 0.5   # detector threshold (first frame / re-acquire)
MP_MIN_PRESENCE_CONFIDENCE = 0.5    # below this the pose is considered lost
MP_MIN_TRACKING_CONFIDENCE = 0.5    # below this the detector is re-run
# endregion


# region MoveNet options
MN_NUM_THREADS = 4   # CPU threads the LiteRT interpreter may use
# endregion


# region YOLO pose options
YOLO_MIN_CONFIDENCE = 0.5    # person detections below this are ignored
# endregion


# region Model choice
# Key (also the CSV's model column) -> name on screen. One model runs at a
# time; the first one is selected at start-up.
POSE_MODELS = {"mediapipe": "MediaPipe", "movenet": "MoveNet", "yolo": "YOLO"}
# endregion


# region Skeleton definitions
# MediaPipe BlazePose topology: 33 landmarks. The index in this list
# IS the landmark index the model returns, so the order must not be changed.
MP_JOINT_NAMES = [
    "nose",                                           # 0
    "left_eye_inner", "left_eye", "left_eye_outer",    # 1, 2, 3
    "right_eye_inner", "right_eye", "right_eye_outer", # 4, 5, 6
    "left_ear", "right_ear",                           # 7, 8
    "mouth_left", "mouth_right",                       # 9, 10
    "left_shoulder", "right_shoulder",                 # 11, 12
    "left_elbow", "right_elbow",                       # 13, 14
    "left_wrist", "right_wrist",                       # 15, 16
    "left_pinky", "right_pinky",                       # 17, 18
    "left_index", "right_index",                       # 19, 20
    "left_thumb", "right_thumb",                       # 21, 22
    "left_hip", "right_hip",                           # 23, 24
    "left_knee", "right_knee",                         # 25, 26
    "left_ankle", "right_ankle",                       # 27, 28
    "left_heel", "right_heel",                         # 29, 30
    "left_foot_index", "right_foot_index",             # 31, 32
]

# MoveNet and YOLO use the 17-keypoint COCO topology. Again, list index = model index.
MN_JOINT_NAMES = [
    "nose",                              # 0
    "left_eye", "right_eye",             # 1, 2
    "left_ear", "right_ear",             # 3, 4
    "left_shoulder", "right_shoulder",   # 5, 6
    "left_elbow", "right_elbow",         # 7, 8
    "left_wrist", "right_wrist",         # 9, 10
    "left_hip", "right_hip",             # 11, 12
    "left_knee", "right_knee",           # 13, 14
    "left_ankle", "right_ankle",         # 15, 16
]

# The ONE skeleton every model's output is converted to (lib.models.to_common),
# used for drawing, table, plots and CSV: 18 points.
POINT_NAMES = ["head", "neck"] + [
    f"{side}_{part}" for side in ("left", "right")
    for part in ("shoulder", "elbow", "wrist", "hand", "hip", "knee", "ankle", "foot")
]
POINT_EDGES = [(POINT_NAMES.index(a), POINT_NAMES.index(b)) for a, b in [
    ("head", "neck"), ("left_hip", "right_hip"),
    *((f"{side}_{a}" if a != "neck" else a, f"{side}_{b}")
      for side in ("left", "right")
      for a, b in (("neck", "shoulder"), ("shoulder", "elbow"), ("elbow", "wrist"),
                   ("wrist", "hand"), ("shoulder", "hip"), ("hip", "knee"),
                   ("knee", "ankle"), ("ankle", "foot"))),
]]
# The joints whose mean is a point; a point not listed is the joint of the same
# name. The knuckles of index finger and little finger give the middle of the
# hand, the toe tip the end of the foot. A point with a joint the model does
# not have is blank: MoveNet and YOLO have no hands or feet.
POINT_SOURCES = {
    "head": ("left_ear", "right_ear"),
    "neck": ("left_shoulder", "right_shoulder"),
    "left_hand": ("left_pinky", "left_index"),
    "right_hand": ("right_pinky", "right_index"),
    "left_foot": ("left_foot_index",),
    "right_foot": ("right_foot_index",),
}
# endregion


# region Thresholds
# Joints with a confidence below this are not drawn (they are still written
# to the CSV with their score, so nothing is thrown away). MoveNet also uses
# it to decide "no person in view": if no joint reaches it, the frame counts
# as empty.
DRAW_SCORE_THRESHOLD = 0.3

# Weight of the newest sample in the exponential moving average that smooths
# the fps and inference-time readouts on screen.
EMA_ALPHA = 0.1
# endregion


# region Drawing
# OpenCV colours are BGR tuples (blue, green, red), not RGB.
COLOUR_LEFT = (255, 128, 0)    # blue-ish: person's left side
COLOUR_RIGHT = (0, 128, 255)   # orange: person's right side
COLOUR_CENTRE = (0, 255, 0)    # green: nose, face midline, cross-body lines
COLOUR_TEXT = (255, 255, 255)  # white overlay text
COLOUR_TEXT_BG = (0, 0, 0)     # black box behind the text

JOINT_RADIUS_PX = 4   # radius of the dot drawn on each joint
BONE_THICKNESS_PX = 2 # thickness of the line drawn for each bone
FONT_SCALE = 0.6      # OpenCV Hershey font scale for the overlay text
# endregion


# region User interface (interface/user_interface.py)
UI_TITLE = "Pose sandbox"
# How often the UI asks for a new frame, in milliseconds. The camera delivers
# about 30 fps (one frame every 33 ms) and cap.read() waits for the next frame,
# so a short interval here simply means "as fast as the camera allows".
UI_TICK_MS = 5
UI_MIRROR = True   # show the live view as a mirror
UI_PADDING = 6     # spacing in pixels between widgets

# Pressing Capture starts a countdown; recording begins when it reaches zero.
COUNTDOWN_S = 3
COUNTDOWN_FONT_SCALE = 6.0    # big digit drawn over the live video
COUNTDOWN_THICKNESS = 12

# A take stops by itself this many seconds after the countdown ends.
CAPTURE_DURATION_S = 10.0

# The last seconds of a take are counted down on screen with a big digit in
# this colour (BGR; display only, the saved video stays clean).
CAPTURE_HIGHLIGHT_S = 3
COLOUR_HIGHLIGHT = (0, 0, 255)   # red

# Video saved next to each CSV take: the raw (unmirrored, no overlays) camera
# frame, i.e. exactly what the models saw. VIDEO_FPS is the nominal rate
# written into the file; the CSV's t_s column holds the true frame times.
VIDEO_FOURCC = "mp4v"
VIDEO_EXT = ".mp4"
VIDEO_FPS = 30.0
# endregion


# region Arm tracking (table and plots in interface/user_interface.py)
# Arm metrics use MediaPipe WORLD coordinates (metres, hips at origin, y
# downwards), or image pixels for the 2D models. The "hand" is the wrist landmark.
ARM_SIDES = ("left", "right")
# (shoulder, elbow, wrist) POINT_NAMES indices per side.
ARM_JOINT_IDX = {
    side: tuple(POINT_NAMES.index(f"{side}_{j}") for j in ("shoulder", "elbow", "wrist"))
    for side in ARM_SIDES
}
# A joint below this visibility is treated as missing: "-" in the table and a
# gap in the plots. Defaults to the drawing threshold; edited separately in
# the Settings window.
ARM_SCORE_THRESHOLD = DRAW_SCORE_THRESHOLD
# EMA weight of the newest sample for the wrist speed (frame-to-frame speed
# is noisy; positions and angles are not smoothed).
SPEED_EMA_ALPHA = 0.3

# Live plots: how many seconds are shown, how often they are redrawn (every N
# frames; a full matplotlib redraw costs tens of ms), and the figure size.
PLOT_WINDOW_S = 10.0
PLOT_REDRAW_EVERY = 15
PLOT_FIGSIZE_IN = (12.0, 2.6)
PLOT_DPI = 90
# Matplotlib colours (RGB hex), matching the skeleton's BGR side colours.
PLOT_COLOUR_LEFT = "#0080ff"
PLOT_COLOUR_RIGHT = "#ff8000"
# endregion


# region Individuals (lib/subjects.py)
# Each individual has a folder in RECORDINGS_DIR named by an ID (P001, P002,
# ...) with this file in it.
SUBJECT_FILE = "subject.json"
SUBJECT_ID_PREFIX = "P"
SUBJECT_ID_DIGITS = 3   # minimum; P1000 follows P999
SUBJECT_SEX_CHOICES = ("female", "male", "other")
SUBJECT_HAND_CHOICES = ("left", "right", "both")
# Accepted values; they only catch typing and unit mistakes.
SUBJECT_HEIGHT_RANGE_CM = (30, 250)
SUBJECT_MASS_RANGE_KG = (1, 400)
SUBJECT_LENGTH_RANGE_CM = (2, 100)   # body segments and widths
# endregion


# region CSV layout
# Each take has two files. The one with this ending holds the model's own full
# output in "long" format: one row per joint, per frame.
RAW_CSV_SUFFIX = "_raw.csv"
RAW_CSV_HEADER = [
    "frame",       # running frame counter, starts at 0
    "t_s",         # seconds since the start of the run (camera read time)
    "model",       # "mediapipe", "movenet" or "yolo"
    "joint_idx",   # index in the model's own joint list
    "joint",       # joint name, person's anatomical left/right
    "x_norm",      # normalised x in the original (unmirrored) frame
    "y_norm",      # normalised y, downwards
    "x_px",        # pixel x in the original frame
    "y_px",        # pixel y in the original frame
    "z_rel",       # MediaPipe relative depth; empty for 2D models
    "score",       # MediaPipe visibility or 2D model confidence, 0..1
    "world_x_m",   # MediaPipe world coordinates in metres, hips at origin;
    "world_y_m",   #   y is DOWNWARDS (MediaPipe convention), empty for 2D models
    "world_z_m",
]

# The other file holds the 18 points (POINT_NAMES) in "wide" format: one row per
# frame. Its point columns are "<point>_<field>"; fields as in RAW_CSV_HEADER.
POINT_FIELDS = ("x_norm", "y_norm", "x_px", "y_px", "z_rel", "score",
                "world_x_m", "world_y_m", "world_z_m")
# State of the future kinematic model, blank until it exists: metres, unit
# quaternion (w, x, y, z) and degrees. Axes, signs and the neutral pose belong to
# that model's design. 38 degrees of freedom: the quaternion has a spare value.
STATE_COLUMNS = [
    "q_root_x_m", "q_root_y_m", "q_root_z_m",
    "q_root_qw", "q_root_qx", "q_root_qy", "q_root_qz",
    *(f"q_{joint}_{dof}_deg" for joint in ("trunk", "neck")
      for dof in ("swing_x", "swing_y", "twist")),
    *(f"q_{side}_{dof}_deg" for side in ("left", "right")
      for dof in ("shoulder_swing_x", "shoulder_swing_y", "shoulder_twist",
                  "elbow_flexion", "forearm_twist", "wrist_flexion", "wrist_deviation",
                  "hip_swing_x", "hip_swing_y", "hip_twist",
                  "knee_flexion", "ankle_flexion", "ankle_inversion")),
]
POSE_CSV_HEADER = (["frame", "t_s", "model"]
                   + [f"{point}_{field}" for point in POINT_NAMES for field in POINT_FIELDS]
                   + STATE_COLUMNS)
# endregion


# region User settings (settings.json, edited with the Settings button)
# Must stay last: the values above are the defaults, and this overlays the
# edited ones on them. See settings.py.
import settings
settings.load(globals())
# endregion
