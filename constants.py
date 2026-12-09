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

# Folder the exported videos go to.
EXPORTS_DIR = PROJECT_DIR / "exports"

# Folder the datasets of generated subjects go to (Dataset tab, lib/recordings/dataset.py).
DATASETS_DIR = PROJECT_DIR / "datasets"
# endregion


# region Camera defaults
CAMERA_INDEX = 0      # 0 means /dev/video0
CAPTURE_WIDTH = 640   # requested; the driver may pick the nearest mode it has
CAPTURE_HEIGHT = 480
# Keep the frame rate when the camera would lower it to expose longer (darker images).
# Linux only. The camera's own setting is put back when it is closed; after a crash it
# stays until the camera is unplugged.
CAMERA_HOLD_FPS = False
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

# The ONE skeleton every model's output is converted to (lib.modeling.models.to_common),
# used for drawing, plots and CSV: 18 points.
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
COLOUR_CORRECTED = (255, 0, 255)    # magenta: skeleton corrected by the body model
COLOUR_TEXT = (255, 255, 255)  # white overlay text
COLOUR_TEXT_BG = (0, 0, 0)     # black box behind the text

JOINT_RADIUS_PX = 4   # radius of the dot drawn on each joint
OUTLINE_MIN_RADIUS_PX = 3   # smaller dots have no black outline: it would cover them
BONE_THICKNESS_PX = 3 # thickness of the line drawn for each bone
# Size of the corrected skeleton's lines and dots, and of the corrected curves' lines,
# relative to the original's, which they are drawn on top of.
CORRECTED_SCALE = 0.5
FONT_HEIGHT_PX = 16   # height of the overlay text on the videos, px (OpenCV Hershey font)
# endregion


# region User interface (interface/user_interface.py)
UI_TITLE = "Pose sandbox"
# How often the UI looks for new results of the threads, in milliseconds.
UI_TICK_MS = 5
UI_MIRROR = True   # show the live view as a mirror
UI_PADDING = 6     # spacing in pixels between widgets

# Pressing Capture starts a countdown; recording begins when it reaches zero.
COUNTDOWN_S = 3
COUNTDOWN_FONT_SCALE = 6.0    # big digit drawn over the live video
COUNTDOWN_THICKNESS = 12

# A take stops by itself this many seconds after the countdown ends.
CAPTURE_DURATION_S = 10.0

# What a take is for, chosen in the Capture prompt: filename prefix -> name on
# screen. The first one is preselected. Calibration takes set the person's fixed
# body lengths; pose takes use them.
TAKE_KINDS = {"pose": "Pose", "calib": "Calibration"}
# POSE_MODELS key a calibration take is recorded with: the only 3D model.
CALIB_MODEL = "mediapipe"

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


# region Live threads (interface/processes/pipeline.py)
# Frames of a take that wait for the model may take this much memory, MB; more are lost.
TAKE_QUEUE_MB = 512
# Frames of a take that may wait between two later threads.
STAGE_QUEUE_FRAMES = 8
# Poses kept for the window while it is busy with something else.
RESULTS_MAX = 4096
# How long the camera may take to end its last read, seconds.
CAMERA_STOP_S = 2.0
# endregion


# region Background process (lib/common/worker.py)
# The window waits this long for news of a job, per step, seconds.
WORKER_POLL_S = 0.005
# And this long for a cancelled job to tidy up, or for the process to end.
WORKER_STOP_S = 5.0
# endregion


# region Replay (lib/recordings/replay.py and interface/tabs/replay_tab.py)
# The room the video of a tab that plays one asks for at the start, pixels. It then takes the
# height its row gets and the width that height needs, as far as the row has room; the video
# is scaled to fit it, up or down. Never narrower than VIDEO_MIN_WIDTH_PX.
REPLAY_VIDEO_SIZE = (640, 480)
VIDEO_MIN_WIDTH_PX = 160
RESIZE_DELAY_MS = 100      # after the last change of size, the video and 3D view are drawn again
PLOT_CURSOR_COLOUR = "#000000"
REPLAY_SPEED = (0.1, 2.0, 0.1)     # of playing: least, most, step
# The play button of the tabs that play a video shows these: to play, and to pause while it plays.
PLAY_ICON = "\u25b6"                 # black right-pointing triangle
PAUSE_ICON = "\u275a\u275a"          # two heavy vertical bars
REPLAY_SPEED_SLIDER_PX = 250
REPLAY_TREE_WIDTH_PX = 260         # of the tree of videos at the start
REPLAY_TREE_MIN_COLUMN_PX = 220    # its rows are scrolled sideways below this width
REPLAY_FACTS_ROWS = 11     # of the description below the tree; more are scrolled
TREE_ANNOTATED_MARK = "✓ "    # before the name of a video in the tree that has annotations (check mark)
# The table of the ticked signals: rows at the start, width, and that of a signal's name.
SIGNALS_TABLE_ROWS = 10
SIGNALS_TABLE_COLUMNS = 104
SIGNALS_LABEL_WIDTH = 26
# The 3D body (interface/components/body_view.py): image size at the start, pixels (it then
# fills the room it gets, at least BODY_VIEW_MIN_WIDTH_PX wide); lengths in body lengths.
BODY_VIEW_SIZE = (400, 380)
BODY_VIEW_MIN_WIDTH_PX = 300
BODY_VIEW_COLOUR = "#f0f0f0"                 # background
BODY_VIEW_LOOKAT = (0.0, 0.0, -0.4)          # x left, y backwards, z up from the neck
BODY_VIEW_ANGLES = (90.0, -10.0)             # start azimuth and elevation, degrees
BODY_VIEW_DISTANCE = (2.5, 0.5, 10.0)        # of the camera: at the start, least, most
BODY_VIEW_BONE_RADIUS = 0.012
BODY_VIEW_JOINT_RADIUS = 0.02
BODY_VIEW_DEG_PER_PX = 0.5                   # turn per pixel dragged
BODY_VIEW_ZOOM = 0.9                         # distance factor per step of the wheel
BODY_VIEW_PRESETS = {"Front": (90.0, -10.0), "Side": (180.0, -10.0),     # azimuth and
                     "Back": (270.0, -10.0), "Top": (90.0, -89.0)}       # elevation
BODY_VIEW_ORIGINAL = "#8c8c8c"               # start colours of the two bodies
BODY_VIEW_CORRECTED = "#d000d0"              # used when not coloured by side
BODY_VIEW_THICKNESS = (1.0, 0.3, 3.0)        # of bones and joints: at the start, least, most
BODY_VIEW_TRAIL_S = (2.0, 0.2, 10.0)         # length of the trails: at the start, least, most
BODY_VIEW_TRAIL_PX = 2.0
BODY_VIEW_MAX_SHAPES = 6000                  # drawn at most; longer trails are cut
PLOT_CURSOR_FPS = 15      # the plots' cursor is moved at most this often while playing
# The timeline (interface/tabs/video_tab.py), pixels: height, that of the strip with the chunks
# below it, thickness of the bar, width of the handles and of the margins.
TIMELINE_HEIGHT_PX = 24
TIMELINE_CHUNKS_PX = 14
TIMELINE_BAR_PX = 6
TIMELINE_HANDLE_PX = 8
TIMELINE_BAR_COLOUR = "#b0b0b0"
TIMELINE_RANGE_COLOUR = "#1f77b4"
TIMELINE_WHEEL_FRAMES = 5     # per step of the wheel
# Timelines with groups of lanes (Replay: predicted, then annotated), pixels: height of a lane,
# gap between groups, left margin that holds a group's tag, height of a row of the legend
# under the lanes and side of its colour squares.
TIMELINE_GROUP_LANE_PX = 8
TIMELINE_GROUP_GAP_PX = 4
TIMELINE_TAG_PX = 14
TIMELINE_LEGEND_ROW_PX = 16
TIMELINE_LEGEND_SWATCH_PX = 10
CUT_LIST_WIDTH_PX = 620       # of the list of chunks (interface/tabs/cut_tab.py)
# Colours of the chunks on the timeline.
CUT_COLOURS = {"new": "#ff7f0e", "edited": "#1f77b4", "saved": "#2ca02c"}
# The Annotate tab (interface/tabs/annotate_tab.py): levels of a segment's label (e.g.
# Squat, pistolSquat, complete), lanes of the timeline for segments that overlap (more
# are drawn in the last one), rows and width of the list of segments.
ANNOTATE_LEVELS = 3
ANNOTATE_LANES = 3
ANNOTATE_LIST_ROWS = 8
ANNOTATE_LIST_WIDTH_PX = 520
ANNOTATE_LABEL_CHARS = 18     # width of each label box
# The tree of labels that segments are given (lib/recordings/annotations.py), made in the
# Labels window (interface/components/labels_window.py); rows that window shows.
LABELS_FILE = PROJECT_DIR / "labels.json"
LABELS_WINDOW_ROWS = 16
# The label of frames in no segment, when labels are given per frame (datasets, models).
NOTHING_LABEL = "Nothing"
# The classes a dataset is balanced over (lib/recordings/dataset.py): the labels of this
# many first levels (1: the movement type). Their stretches (annotations.runs) are also
# the pieces that are spliced.
DATASET_CLASS_LEVEL = 1
# Colours of the segments, by their first label (in the order those first appear in the
# video); the one being changed has TIMELINE_RANGE_COLOUR.
ANNOTATE_COLOURS = ("#2ca02c", "#ff7f0e", "#9467bd", "#8c564b", "#e377c2", "#17becf",
                    "#bcbd22", "#d62728")
# Text on one of those colours is white when the colour's brightness (0.299 R + 0.587 G +
# 0.114 B, 0..1) is below this, else black.
ANNOTATE_DARK_BELOW = 0.5
# describe() reads this much of the end of a CSV, bytes; a row is about 2 kB.
CSV_TAIL_BYTES = 16384
# A frame up to this many ahead is reached by reading on, others by seeking.
REPLAY_READ_ON_FRAMES = 12
# A seek aims this many frames before the wanted one; the next if that failed.
REPLAY_SEEK_BACK_FRAMES = (2, 15, 60)
# A frame found by a seek is recognised by its time, to within this.
REPLAY_TIME_TOLERANCE_MS = 1.0
# endregion


# region Importing and exporting videos (lib/recordings/video.py)
# Export formats: key (also in the file name) -> name on screen, PyAV encoder, its
# options (crf and q: quality, lower is better). Both are .mp4 files.
VIDEO_FORMATS = {
    "h264": ("H.264 (WhatsApp)", "libx264", {"crf": "18"}),
    "mp4v": ("MPEG-4 (as recorded)", "mpeg4", {"qmin": "2", "qmax": "4"}),
}
# FFmpeg's codec name -> the format above that a file with it already has.
VIDEO_CODECS = {"h264": "h264", "mpeg4": "mp4v"}
# Files Import accepts; those that are not VIDEO_EXT are converted to this format.
IMPORT_TYPES = (".mp4", ".mov", ".avi", ".mkv")
IMPORT_FORMAT = "h264"
# Saved videos of a take (interface/processes/plot_video.py): size in pixels, the share of
# the width that the camera's video and the 3D body have, the camera's video's share of
# their height, the colour (BGR) beside a video of another shape, seconds in which it turns once, how much larger
# the plots are drawn before they are scaled down (their texts have sizes in pixels), and
# the format.
PLOT_VIDEO_SIZE = (1280, 720)
PLOT_VIDEO_LEFT_SHARE = 1 / 3
PLOT_VIDEO_CAMERA_SHARE = 1 / 2
PLOT_VIDEO_BAR_COLOUR = (0, 0, 0)
PLOT_VIDEO_TURN_S = 10.0
PLOT_VIDEO_OVERSAMPLE = 1.5
PLOT_VIDEO_FORMAT = "h264"
PART_SUFFIX = ".part"    # of a file that is still being written
# A take may have this file next to it: the camera's angle and the original file.
INFO_SUFFIX = "_info.json"
# A video may have this file next to it, of the same stem: its labelled segments
# (Annotate tab, lib/recordings/annotations.py).
ANNOTATION_SUFFIX = ".json"
# Horizontal fields of view offered by Import, degrees. Assumptions: a 26 mm
# equivalent phone lens filming 16:9 without crop, and a typical webcam.
FOV_PRESETS = {"Phone, portrait": 41.0, "Phone, landscape": 67.0, "Webcam": 60.0}
FOV_PORTRAIT, FOV_LANDSCAPE = "Phone, portrait", "Phone, landscape"    # preselected
FOV_RANGE_DEG = (10, 170)
# endregion


# region Signals and plots (lib/ui/signals.py and interface/user_interface.py)
# Signals that can be plotted (lib/ui/signals.py). Regions and categories in the order
# of the picker: key -> name on screen.
SIGNAL_REGIONS = {"centre": "Head and trunk", "left_arm": "Left arm",
                  "right_arm": "Right arm", "left_leg": "Left leg",
                  "right_leg": "Right leg"}
SIGNAL_CATEGORIES = {"position": "Position", "speed": "Speed", "angle": "Angle",
                     "state": "Model joint angle", "dynamics": "Forces and torques"}
# The columns of DYNAMICS_COLUMNS that are signals besides the torques: (label, quantity, a
# key of lib.ui.signals._AXIS_LABELS).
SIGNAL_DYNAMICS = {
    "com_height_m": ("centre of mass height", "height"),
    "margin_m": ("balance margin", "height"),
    "grf_vertical_bw": ("ground force up", "force"),
    "grf_horizontal_bw": ("ground force along the floor", "force"),
    "residual_force_bw": ("force from nowhere", "force"),
    "residual_moment_nm_kg": ("moment from nowhere", "torque"),
    "pelvis_height": ("pelvis height", "body_length"),
    "pelvis_vertical_speed": ("pelvis vertical speed", "body_speed"),
}
# The parts of a side that belong to its arm; the others belong to its leg.
SIGNAL_ARM_PARTS = ("shoulder", "elbow", "forearm", "wrist", "hand")
# A point between others, for the angles.
SIGNAL_MID_POINTS = {"mid_hip": ("left_hip", "right_hip")}
# Angle at the middle one of three points, unsigned, 180 degrees = straight.
SIGNAL_ANGLES = {"neck": ("head", "neck", "mid_hip")}
for _side in ("left", "right"):
    for _joint, _ends in (("shoulder", ("hip", "elbow")), ("elbow", ("shoulder", "wrist")),
                          ("wrist", ("elbow", "hand")), ("hip", ("shoulder", "knee")),
                          ("knee", ("hip", "ankle")), ("ankle", ("knee", "foot"))):
        SIGNAL_ANGLES[f"{_side}_{_joint}"] = (f"{_side}_{_ends[0]}", f"{_side}_{_joint}",
                                              f"{_side}_{_ends[1]}")
# A point below this score is missing: a gap in the original's curve.
SIGNAL_SCORE_THRESHOLD = DRAW_SCORE_THRESHOLD
# Frames are kept at least this many seconds beyond the plot window, so that the
# smoothing of the speed does not restart at its left edge; longer if the smoothing is
# so slow that its start still has more than this share at the edge.
PLOT_SMOOTHING_MARGIN_S = 1.0
PLOT_SMOOTHING_ERROR = 0.01
# EMA weight of the newest sample for the speeds (frame-to-frame speed
# is noisy; positions and angles are not smoothed).
SPEED_EMA_ALPHA = 0.3

# Numbers of a curve (lib.ui.signals.summary): jitter is what an average over this long
# removes, seconds; at rest is this percentile, for positions and angles of the movement
# within this long.
SUMMARY_JITTER_S = 0.15
SUMMARY_REST_PERCENT = 20
SUMMARY_REST_S = 1.0

# The layouts of the plots (lib/ui/layouts.py), and the longest name one can have.
PLOTS_FILE = PROJECT_DIR / "plots.json"
LAYOUT_NAME_MAX = 60
# More rows or columns than this are taken for a mistake in the file.
LAYOUT_CELLS_MAX = 1000
# Plots: how many seconds Live shows, how often they are redrawn (every N
# frames; a full matplotlib redraw costs tens of ms). The plots window's size at the
# start (1200 x 800 pixels at this resolution).
PLOT_WINDOW_S = 10.0
PLOT_REDRAW_EVERY = 15
PLOT_FIGSIZE_IN = (13.33, 8.89)
PLOT_DPI = 90
# Margins of a plot: the row of buttons above it and the space around texts, pixels; width of
# a letter and height of a line, shares of the text's size; letters of a number on the y axis.
PLOT_BUTTONS_PX = 28
PLOT_PAD_PX = 6
PLOT_LETTER_WIDTH = 0.62
PLOT_LINE_HEIGHT = 1.35
PLOT_NUMBER_LETTERS = 5
PLOT_TEXT_MIN_PX = 6      # a title or label too long for its place gets smaller down to this
# How the plots look at first (lib/ui/plot_style.py). Text sizes in pixels, the line width
# (the same for every curve) in points; the original's line has a lighter shade.
PLOT_STYLE = {
    "title_px": 22, "label_px": 20, "tick_px": 18, "legend_px": 18,
    "family": "DejaVu Sans", "bold_titles": False, "text_colour": "#000000",
    "line_width": 1.2,
    "cursor_colour": "#000000", "dot_px": 5,
    "background": "#ffffff", "frame": True, "grid": True, "grid_strength": 0.3,
    "legend_place": "upper left", "legend_opacity": 0.5, "legend_per_curve": False}
# A new layout's rows and columns; height of the list of curves in the pop-up of a plot,
# pixels.
LAYOUT_NEW_SIZE = (2, 2)
PLOT_EDITOR_HEIGHT_PX = 220
STYLE_WRAP_PX = 360      # width of the error text of the pop-up for the style
# The plots are drawn in a process of their own; it gets this long to end, seconds.
PLOT_STOP_S = 1.0
# Height of the signal picker's scrolled part, pixels: about that of the video.
PICKER_HEIGHT_PX = 430
# Share of white (in the plots, of their background) mixed into the colour of an original
# curve.
PLOT_ORIGINAL_TINT = 0.5
# Colours (RGB hex) that newly ticked signals get, in this order.
PLOT_PALETTE = ("#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
                "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf")
# endregion


# region Individuals (lib/recordings/subjects.py)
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
NOTE_SHOWN_CHARS = 40    # of a take's note, in the lists of takes and chunks
NO_SUBJECT_TEXT = "(none)"   # the Live tab's Individual box, for nobody
# A take is named by its kind, its note and a number: pose_BarSquat_001.
NOTE_NAME_CHARS = 40     # longest note in a name
NO_NOTE_NAME = "NoNote"  # in the name of a take without a note
TAKE_NUMBER_DIGITS = 3   # minimum
# endregion


# region Kinematic model and length fit (lib/modeling/kinematics.py)
# Horizontal field of view of the camera, degrees. An assumption: the camera has
# not been measured. It trades off against the person's distance.
CAMERA_HFOV_DEG = 60.0

# Joint limits, degrees, zero in the anatomical position (standing, arms at the
# sides, palms forward). (low, high), or None where the reference pack
# (artifacts/posesandbox_anthropometry_rom_references.csv) has no usable norm.
# They are loose on purpose: the observed or textbook maximum, or mean + 3 SD. The
# numbers in brackets are the pack's row_ids.
KIN_LIMITS_DEG = {
    # Extension: mean with the hips, n = 87 women [563]; flexion: lumbar 60 [550] + thoracic
    # 50 [554]. Lateral flexion: largest group mean, with the sacrum, n = 40 aged 51 to 82 (Rezaei
    # 2025, doi:10.3390/jcm14051610). Means, so a person can exceed them.
    "trunk_swing_x": (-47, 110),
    "trunk_swing_y": (-47, 47),
    "trunk_twist": (-37, 37),           # lumbar 7 [548] + thoracic 30 [555]
    # Observed maxima, active, CROM: extension 83.3, flexion 69.3, n = 122 (Zárate-Tejero 2023,
    # doi:10.3390/life13020461); lateral flexion 130 for both sides together, read as 65 each,
    # n = 100 (Reynolds 2009, doi:10.1007/s00586-009-0894-z). Not in the reference pack.
    "neck_swing_x": (-83, 69),
    "neck_swing_y": (-65, 65),
    "neck_twist": (0, 0),               # held: the centre of the head does not show it
    "shoulder_swing_x": (-60, 180),     # extension [114], flexion [113]
    "shoulder_swing_y": (None, 180),    # abduction [115]
    "shoulder_twist": (-107, 90),       # external [63], internal rotation [126]
    "elbow_flexion": (-22, 166),        # [292], [280]
    "forearm_twist": (0, 0),            # held: the centre of the hand hardly shows it
    "wrist_flexion": (-81, 93),         # mean + 3 SD [455-456], [453-454]
    "wrist_deviation": (-45, 53),       # ulnar [467], radial mean + 3 SD [461-462]
    "hip_swing_x": (-42, 159),          # extension [744], flexion [734]
    "hip_swing_y": (-45, 84),           # adduction [700], abduction mean + 3 SD [717-718]
    "hip_twist": (-56, 62),             # mean + 3 SD: external [723-724], internal [721-722]
    "knee_flexion": (-10, 164),         # hyperextension [868], flexion [837]
    "ankle_flexion": (-62, 58),         # plantar [939], dorsiflexion [1006]
    "ankle_inversion": (-50, 50),       # eversion [976], inversion [982]
}

# Literature lengths as ratios to body, the shoulder-to-ankle length (torso + thigh +
# shank), made by artifacts/build_ratio_references.py. A typed height makes them
# centimetres.
RATIO_REFERENCES = PROJECT_DIR / "lib" / "modeling" / "posesandbox_ratio_references.csv"
# The literature measures from the acromion, the model from the shoulder joint
# centre. This much of body (about 4 cm) is taken off the torso, upper arm and
# shoulder width, and added to the neck. No source: an assumption.
ACROMION_OFFSET_RATIO = 0.03
# Extra spread of the priors for other differences between landmarks and joint
# centres (an assumption).
SD_ENDPOINT_RATIO = 0.02
# (mean, SD) of the ratios that have no reference: rough guesses, loose.
GUESSED_RATIOS = {"hip_width": (0.13, 0.03), "hand": (0.06, 0.015),
                  "heel": (0.04, 0.02), "foot": (0.11, 0.03)}
SD_LEFT_RIGHT_RATIO = 0.0075
SD_HEIGHT_RATIO = 1e-4     # of the height, where one is typed: as good as fixed
Z_WARN = 2.0     # a length further than this from the literature, in SDs, is marked

# Generated subjects (Population tab, kinematics.draw_subject): every length is drawn on its
# own, uniformly between the 5th and 95th percentile of the literature's ratio for the sex,
# times the body length of a drawn stature; left and right the same.
# Stature (mean, SD) in cm, ANSUR II (Gordon et al. 2014, p.194): ids 635-636 (men) and
# 631-632 (women) of artifacts/posesandbox_anthropometry_rom_references.csv.
GENERATED_STATURE_CM = {"male": (175.62, 6.86), "female": (162.85, 6.42)}
GENERATED_PERCENTILE_Z = 1.645     # p5, p95 = mean -+ this many SDs, where none are given
GENERATED_GUESSED_RANGE = (0.8, 1.2)    # lengths without a reference: times the base's
GENERATED_SEX_CHOICES = ("male", "female", "pooled")
# Noise of a generated subject's movement (kinematics.Variation, vary_movement), the boxes
# of the Population tab: key -> (label, start value, least, most, unit, what it does); 0 is off.
# The unit says whether it is relative (a fraction: 1 = 100%) or absolute (seconds).
#   amplitude        each joint angle's distance from its mean times 1 -+ this
#   offset           each joint angle shifted by up to -+ this times its range in the take
#   tempo            the take retimed inside, its ends kept: local speed 1 -+ this
#   delay_s          each joint shifted in time by up to -+ this many seconds
#   wobble           the amplitude's factor drifts within 1 -+ this ...
#   wobble_period_s  ... this slowly (seconds)
#   y0_deg           each joint angle shifted by up to -+ this many degrees, the whole take:
#                    a different starting pose that the take's changes then move
GENERATED_VARIATIONS = {
    "amplitude": ("Amplitude \u00b1", 0.05, 0.0, 1.0, "fraction, 1 = 100%",
                  "each joint moves more or less than in the take"),
    "offset": ("Offset \u00b1", 0.0, 0.0, 1.0, "fraction of range",
               "each joint held a bit more bent or straight throughout"),
    "tempo": ("Tempo \u00b1", 0.0, 0.0, 0.5, "fraction, 1 = 100%",
              "faster in some parts, slower in others; start and end kept"),
    "delay_s": ("Delay \u00b1", 0.0, 0.0, 1.0, "s, absolute",
                "each joint moves a little earlier or later"),
    "wobble": ("Wobble \u00b1", 0.0, 0.0, 1.0, "fraction, 1 = 100%",
               "the amplitude drifts slowly during the take"),
    "wobble_period_s": ("Wobble period", 2.0, 0.2, 10.0, "s, absolute",
                        "how long one drift of the wobble takes"),
    "y0_deg": ("Y0 noise \u00b1", 0.0, 0.0, 45.0, "deg, absolute",
               "each joint starts from a different angle, kept the whole take"),
}
GENERATED_CURVE_TERMS = 3      # sines in a random smooth curve (tempo warp, wobble)
GENERATED_PERIOD_SPREAD = (0.5, 1.5)    # wobble sines' periods: these times the period
# Names of the two versions where the generated subject is shown: "original" is the take's
# person's model, "corrected" the generated one (plots, 3D view, Signals window).
GENERATED_VERSION_NAMES = {"original": "original model", "corrected": "generated model"}
# Datasets of generated subjects (Dataset tab, lib/recordings/dataset.py).
# Sex choices: those above, and "mixed": each sample male or female with equal odds.
DATASET_SEX_CHOICES = (*GENERATED_SEX_CHOICES, "mixed")
DATASET_SEX_START = "mixed"         # the choice the Dataset tab starts with
DATASET_SAMPLES = 1000              # windows of a dataset, all splits together, to start with
DATASET_SAMPLES_MAX = 1_000_000     # most windows the box takes
# A sample is a window of a generated movement: this long, s; the next one starts a random
# time between these two later, s (so they overlap by at most window - step min).
DATASET_WINDOW_S = 1.0
DATASET_STEP_MIN_S = 0.5
DATASET_STEP_MAX_S = 1.0
DATASET_WINDOW_MAX_S = 10.0         # most the window and step boxes take, s
# Splicing: percent of the generated movements made of pieces of several takes of the split
# (0: none), pieces in each, and how long each join is blended, s.
DATASET_SPLICE_PERCENT = 50
DATASET_SPLICE_PIECES = 4
DATASET_SPLICE_PIECES_MAX = 50
DATASET_BLEND_S = 0.2
# Splits: key (folder name) -> (name shown, percent of the samples to start with).
DATASET_SPLITS = {"train": ("Train", 70), "validation": ("Validation", 15),
                  "test": ("Test", 15)}
# Background of a video in the trees of the Dataset and Train tabs, by the split it is in
# (keys of DATASET_SPLITS); light, so the text and the selection stay readable.
DATASET_SPLIT_TINTS = {"train": "#c8efc8", "validation": "#f6c8c8", "test": "#c8d8f6"}
DATASET_NAME = "dataset"            # a new dataset's name: this, "_" and the next number
DATASET_NUMBER_DIGITS = 3           # of that number
DATASET_SAMPLE_DIGITS = 5           # of a sample's number in its file name
DATASET_PARTIAL = ".partial"        # a dataset being written is in ".<name>" + this
DATASET_LIST_ROWS = 4               # rows of the take list of each split; more scroll
DATASET_LABEL_ROWS = 4              # lines of the labels of each split; more scroll
DATASET_STORE_ROWS = 6              # rows of the list of datasets written, under the tree

FIT_FRAMES = 30            # spread frames used per take
FIT_EFFECTIVE_FRAMES = 5   # independent frames that they are worth, per take
FIT_ITERATIONS = 150       # at most, per stage
FIT_PROCESSES = 12         # that share the work, at most as many as there are CPUs
# A model is used when its points are at most this far off in the image, % of the torso's
# length there: all together, and those of the worst frame. From three people.
FIT_MAX_RMS_PERCENT = 3.0
FIT_MAX_WORST_PERCENT = 6.0
# A fit stalls if all of its steps are refused although this share of the cost was
# expected to be gained. An assumption.
FIT_STALL_GAIN = 1e-3
# In a step of the lengths a frame whose cost would rise more than this many times takes
# the share of its own step that costs least, or none. Assumptions.
FIT_STEP_SHARES = (1.0, 0.25, 0.0)
FIT_STEP_RISE = 1.5
# The lengths are the literature's if none is further from it, in SDs. An assumption.
FIT_LITERATURE_SD = 0.1
FIT_ARM_DEG = (45, 120)    # an upper arm in the image is down below, overhead from this
FIT_LOG_ROWS = 10          # of the fit's log on screen; more are scrolled
# A frame whose points are further off than this gets other poses to start from: those of
# the good frames nearest to it, and raised arms, spread over these ranges of elevation,
# direction (0 forwards, 90 sideways) and twist, degrees.
FIT_RETRY_PERCENT = 6.0
FIT_RETRY_ROUNDS = 2       # at most
FIT_START_FRAMES = 1       # nearest good frames tried, on each side
FIT_START_RAISED = 27      # raised poses tried, per arm
FIT_RAISED_DEG = (60, 165)
FIT_RAISED_DIRECTIONS_DEG = (0, 90)
FIT_RAISED_TWISTS_DEG = (-60, 60)
FIT_SD_PX = 4.0            # of an image point
FIT_SD_DEPTH_M = 0.10      # of a world z relative to the hips: weak on purpose
FIT_HUBER = 2.0            # residual, in SDs, beyond which a point counts less
FIT_MIN_SCORE = 0.3        # points below this visibility are left out
# Spread, degrees, of the joint angles about zero: settles what the points do not
# show (twists) and the depth ambiguity of a single view. Others: the default.
FIT_SD_POSE_DEG = {"trunk": 10.0, "knee_flexion": 20.0, "ankle_flexion": 15.0,
                   "ankle_inversion": 15.0, "neck": 20.0, "wrist": 25.0}
FIT_SD_POSE_DEFAULT_DEG = 60.0

# Inverse kinematics on the Live tab: steps per frame from the previous frame's pose,
# and from the torso's place when there is none (first frame, person lost).
IK_ITERATIONS = 5
IK_START_ITERATIONS = 40
# The pose is solved with the body scaled to this shoulder-to-ankle length, metres, so that
# only the ratios of the lengths count: what is in metres below (depth, inertia, rest, arms)
# is for a body of this size. P001's, for whom the values were tuned; an assumption.
IK_BODY_M = 1.35
# An arm is tried again in other poses when elbow, wrist and hand are off by more than this,
# in the image (percent of the torso's length) or in depth against MediaPipe's (metres).
# The poses are in front of the body: shoulder flexion and elbow flexion, degrees. The
# best is taken if its cost is below this share of the present one, at a start if it is
# any lower. At most this often per arm, seconds. All are assumptions, from P001's takes.
IK_ARM_OFF_PERCENT = 6.0
IK_ARM_OFF_M = 0.3
IK_FORWARD_ARMS_DEG = ((30, 60), (60, 90), (90, 0), (90, 90), (150, 60))
IK_RETRY_SHARE = 0.5
IK_RETRY_ITERATIONS = 10
IK_RETRY_S = 0.2

# The parameters of the correction, of kinematics.Correction: on the Replay tab they can
# be tried on a take; the saved ones also count on the Live tab, but for the two that
# need the frames that follow (whole take and smoothing).
CORRECT_WHOLE_TAKE = True      # the frames of a take together, else one after the other
# Inertia: the spread, per axis, of the acceleration that a body part is expected to
# have: m/s² for the root's position, degrees/s² for its rotation and the joints.
# Smaller is steadier but slower to follow. Assumptions, tuned on P003's and P004's takes.
INERTIA_ON = True
INERTIA_SD_LIMBS = 30000.0
INERTIA_SD_NECK = 10000.0
INERTIA_SD_TRUNK = 1500.0
INERTIA_SD_ROOT_ROT = 4500.0
INERTIA_SD_ROOT_POS = 20.0
INERTIA_VELOCITY_KEEP = 0.8    # share of the velocity expected to continue
# Trust: spread of an image point (pixels) and of MediaPipe's depth (metres), as the
# fit's FIT_SD_PX and FIT_SD_DEPTH_M. Larger is less trust.
IK_SD_PX = 4.0
IK_SD_DEPTH_M = 0.10
# Rest rule: a part of the body (torso, an arm, a leg) is held while its image points
# move less than this within half the time below, percent of the torso's length.
REST_ON = False
REST_MOVE_PERCENT = 2.0
# Smoothing of the poses: SD of the weights, seconds.
SMOOTH_ON = False
SMOOTH_SD_S = 0.05
# A part counts as at rest after this long, seconds; its velocity may then spread this
# much (m/s for the root's position, degrees/s).
REST_WINDOW_S = 0.3
REST_SD_M_S = 0.01
REST_SD_DEG_S = 1.0
# Suggested smoother values (the Smoother button): what differs from the above.
CORRECTION_SMOOTHER = {"REST_ON": True, "REST_MOVE_PERCENT": 3.0, "SMOOTH_ON": True}
INERTIA_MAX_GAP_S = 0.25       # no expectation across a longer time between frames

# Correcting a whole take at once: steps at most, and the relative gain to stop at.
SMOOTH_ITERATIONS = 10
SMOOTH_TOLERANCE = 1e-4
SMOOTH_TRIES = 10             # dampings tried per step, until one lowers the cost
SMOOTH_SD_LIMIT_DEG = 1.0     # joint limits are this soft meanwhile (the fit's too), then exact
SMOOTH_LIMIT_MARGIN_DEG = 0.5    # a pose this close to a limit is held by it
# endregion


# region Body segment parameters, floor and dynamics (lib/modeling/dynamics.py)
# The Physical correction model: segment masses and inertia, gravity from a floor fitted
# per take, foot contact, and the forces and torques of a movement (inverse dynamics).
# The Kinematic model (kinematics.PoseSolver) does not use any of this.
PHYSICAL_MODEL = True     # correct poses with the Physical model, else the Kinematic one
# The radios that set PHYSICAL_MODEL (Live's View card, Replay beside its Correction
# button; not in Settings): its value -> name shown.
CORRECTION_MODELS = {False: "Kinematic", True: "Physical"}

# Segment inertial parameters of Dumas, Cheze and Verriest (2007), J Biomech 40(3):543-553,
# Table 2, with Head & Neck from their corrigendum, J Biomech 40 (2007) 1651-1652
# (artifacts/papers/body-segment-parameters/). Per sex and segment: length L (mm), mass
# (% of body mass), centre of mass (X, Y, Z, % of L) and the inertia tensor's factors
# (rxx, ryy, rzz, rxy, rxz, ryz, % of L), each element being sign * (r * L)² * mass; a
# negative factor is the paper's "(i)", a negative product. Axes of their segment frames
# (ISB): X forward, Y up (from the distal joint to the proximal one), Z to the right; the
# values are of the right side. Origins: Head & Neck and Torso the cervical joint centre
# (CJC), Pelvis the lumbar one (LJC), the limbs their proximal joint centre.
BSIP_DUMAS = {
    "female": {
        "head":      (253, 6.7, (-1.6, 57.5, 0.1), (29, 23, 30, -4, 1, 0)),
        "torso":     (429, 30.4, (-1.6, -43.6, -0.6), (29, 27, 29, 22, 5, -5)),
        "upper_arm": (243, 2.2, (-7.3, -45.4, -2.8), (33, 17, 33, 3, -5, 14)),
        "forearm":   (247, 1.3, (2.1, -41.1, 1.9), (26, 14, 25, 10, 4, -13)),
        "hand":      (71, 0.5, (7.7, -76.8, 4.8), (63, 43, 58, 29, 23, -28)),
        "pelvis":    (107, 14.6, (-0.9, -23.2, 0.2), (91, 100, 79, -34, -1, -1)),
        "thigh":     (379, 14.6, (-7.7, -37.7, 0.9), (31, 19, 32, 7, -2, -7)),
        "shank":     (388, 4.5, (-4.9, -40.4, 3.1), (28, 10, 28, 2, 1, 6)),
        "foot":      (165, 1.0, (27.0, -21.8, 3.9), (17, 36, 35, -10, 6, -4)),
    },
    "male": {
        "head":      (277, 6.7, (-2.0, 53.6, 0.1), (28, 21, 30, -7, -2, 3)),
        "torso":     (477, 33.3, (-3.6, -42.0, -0.2), (27, 25, 28, 18, 2, -4)),
        "upper_arm": (271, 2.4, (1.7, -45.2, -2.6), (31, 14, 32, 6, 5, 2)),
        "forearm":   (283, 1.7, (1.0, -41.7, 1.4), (28, 11, 27, 3, 2, -8)),
        "hand":      (80, 0.6, (8.2, -83.9, 7.4), (61, 38, 56, 22, 15, -20)),
        "pelvis":    (94, 14.2, (2.8, -28.0, -0.6), (101, 106, 95, -25, -12, -8)),
        "thigh":     (432, 12.3, (-4.1, -42.9, 3.3), (29, 15, 30, 7, -2, -7)),
        "shank":     (433, 4.8, (-4.8, -41.0, 0.7), (28, 10, 28, -4, -2, 5)),
        "foot":      (183, 1.2, (38.2, -15.1, 2.6), (17, 37, 36, 13, -8, 0)),
    },
}
# Distances of their Table 1 (and the corrigendum) that place their segments on ours, mm:
# the shoulder joint centres below the CJC (SJC in the Torso frame), and the 2nd toe tip
# from the ankle joint centre (TTII in the Foot frame, its X and Y). Our head point is the
# centre of the ears: assumed to be as high above the CJC as the head's centre of mass.
BSIP_SHOULDER_BELOW_CJC_MM = {"female": 73, "male": 73}
BSIP_TOE_FROM_AJC_MM = {"female": (174, 54), "male": (219, 9)}
GRAVITY_M_S2 = 9.81

# Foot contact: a heel or toe tip is on the floor while it is slower than this along the
# floor (m/s) and lower than this above it (m), or this close to the lowest of the frame's
# feet points while that one is lower than CONTACT_LOWEST_M (the poses' depth is unsure, so
# a standing foot may seem to rise and sink by more); it takes this many frames in a row
# to change. Assumptions, checked on P001's and P003's takes: still feet jitter up to
# about 0.35 m/s, a swinging foot moves at over 1 m/s.
CONTACT_HEIGHT_M = 0.04
CONTACT_LOWEST_M = 0.20
CONTACT_SPEED_M_S = 0.5
CONTACT_HYSTERESIS_FRAMES = 2
# Half the width of a foot, m: the support area is the contact points widened by it.
FOOT_HALF_WIDTH_M = 0.045
# Floor fit (dynamics.static_floor): the person is taken to stand still in these seconds
# from the start of a take (Live: from the click on Fit floor or Capture), the first that
# holds at least FLOOR_MIN_FRAMES poses; the floor's up is the mean of their ankles-to-
# shoulders, its height the median of all four heel and toe points. In none: no floor.
FLOOR_STATIC_WINDOWS_S = ((1.0, 3.0), (0.0, 2.0))
FLOOR_MIN_FRAMES = 10
# The floor's file beside a take (lib/recordings/subjects.py).
FLOOR_SUFFIX = "_floor.json"

# Velocities and accelerations for the dynamics. Replay: central differences of the
# corrected poses, smoothed first with a Gaussian of this SD, seconds. Live: a quadratic
# fitted to the last this many frames (a causal Savitzky-Golay estimate).
DYN_SMOOTH_SD_S = 0.03
DYN_LIVE_FRAMES = 7

# Physical correction (kinematics.Correction's fields of the same meaning): the inertia
# weighted by the mass matrix; feet in contact held on the floor, within this (m); the
# force from nowhere that the pelvis would need, within this (body weights; whole take);
# the margin of stability kept above this while both feet are down (m), within its SD.
# Which feet touch the floor is judged from the Kinematic pose of the same frame (solved
# beside it, untouched by the floor), or with PHYS_CONTACTS_MEDIAPIPE from MediaPipe's own
# heel and toe points: their speed from their move in the image at the body's depth, their
# height only against the frame's lowest (its world points are centred on the hips), so
# the top of a jump may read as a contact.
# Assumptions; the contact SD measured on P001 and P003 (0.01 m: 2.5x the pixel error).
PHYS_MASS_INERTIA = True
PHYS_CONTACTS_MEDIAPIPE = False
PHYS_CONTACT_SD_M = 0.03
PHYS_FORCE_SD_BW = 0.5
PHYS_BALANCE_MARGIN_M = 0.0
PHYS_BALANCE_SD_M = 0.05

# The values of a frame's dynamics (PoseResult.dynamics), in this order. Positions are the
# camera's metres; forces in body weights; torques N·m per kg of body mass, about the
# joint angles of STATE_COLUMNS with their signs; pelvis height in body lengths relative
# to its median (Live: so far), its speed in body lengths per second.
DYNAMICS_TORQUES = ["tau_" + name.removeprefix("q_").removesuffix("_deg")
                    for name in [
    "q_trunk_swing_x_deg", "q_trunk_swing_y_deg", "q_trunk_twist_deg",
    "q_neck_swing_x_deg", "q_neck_swing_y_deg", "q_neck_twist_deg",
    *[f"q_{s}_{j}_deg" for s in ("left", "right") for j in (
        "shoulder_swing_x", "shoulder_swing_y", "shoulder_twist", "elbow_flexion",
        "forearm_twist", "wrist_flexion", "wrist_deviation", "hip_swing_x", "hip_swing_y",
        "hip_twist", "knee_flexion", "ankle_flexion", "ankle_inversion")]]]
DYNAMICS_COLUMNS = (["com_x_m", "com_y_m", "com_z_m", "com_height_m", "margin_m",
                     "grf_x_bw", "grf_y_bw", "grf_z_bw", "grf_vertical_bw", "grf_horizontal_bw",
                     "cop_x_m", "cop_y_m", "cop_z_m",
                     "contact_left_heel", "contact_left_toe", "contact_right_heel",
                     "contact_right_toe"]
                    + DYNAMICS_TORQUES
                    + ["residual_force_bw", "residual_moment_nm_kg",
                       "pelvis_height", "pelvis_vertical_speed"])

# Overlay "Floor and forces": the floor drawn from this far in front of the camera to this
# far behind the person, this far to each side, metres, with this opacity; the ground
# force arrow this long per body weight, metres; colours (BGR).
FLOOR_NEAR_M = 0.5
FLOOR_BEHIND_M = 2.0
FLOOR_HALF_WIDTH_M = 2.0
FLOOR_ALPHA = 0.25
GRF_ARROW_M_PER_BW = 0.5
COLOUR_FLOOR = (200, 220, 160)
COLOUR_COM = (0, 255, 255)
COLOUR_GRF = (0, 200, 255)
COLOUR_CONTACT = (60, 60, 230)
# endregion


# region Regression script (tools/regression.py)
# Whose takes are measured. Those held out are measured only on request, so that changes
# are not tuned on them.
REGRESSION_SUBJECT = "P001"
REGRESSION_HELD_OUT = ("pose_Squat_010", "pose_Squat_015", "pose_Lunges_005", "pose_Curl_002",
                       "pose_PullDown_001", "pose_Swing_002")
REGRESSION_BASELINE = PROJECT_DIR / "tools" / "regression_baseline.json"
# All of these are assumptions. A wrist is behind the body this far behind the torso's
# plane, body lengths; a joint is at a limit this close to it, degrees, or from this
# share of the swing cone; an upper arm jumps when it turns this much faster than the
# original one, degrees/s.
REGRESSION_BEHIND = 0.05
REGRESSION_LIMIT_DEG = 0.5
REGRESSION_LIMIT_RATIO = 0.99
REGRESSION_JUMP_DEG_S = 600.0
# A measure is worse when it rose by more than this: pixels, percent of the frames,
# degrees; those of the fit are percent of the torso.
# The body lengths are also multiplied by these, which must change no measure by more.
REGRESSION_SCALES = (0.8, 1.25)
REGRESSION_SCALE_TOLERANCE = 0.01
REGRESSION_TOLERANCE = {"px": 0.3, "behind_left": 1.0, "behind_right": 1.0, "yaw_mean": 1.0,
                        "yaw_p95": 1.0, "jumps_left": 0.2, "jumps_right": 0.2,
                        "rms_percent": 0.05, "worst_percent": 0.5}
# endregion


# region Squat annotation script (tools/annotate_squats.py)
# Which takes are squats: their note contains this, case ignored.
SQUAT_NOTE_MATCH = "squat"
# The hip height is smoothed over this window before reps are looked for, s.
SQUAT_SMOOTH_S = 0.2
# A rep is a dip of the hips deeper than this share of the torso length below the standing
# height on either side of it; two reps' lowest points are at least SQUAT_MIN_GAP_S apart, s.
SQUAT_MIN_DEPTH = 0.25
SQUAT_MIN_GAP_S = 0.8
# A rep starts (Setup -> Eccentric) and ends (Concentric -> Setup) where the hips are within
# this share of the rep's depth of the standing height.
SQUAT_EDGE_FRACTION = 0.05
# The bottom is held (Isometric) when the hips stay within this share of the rep's depth of
# its lowest point for at least SQUAT_HOLD_MIN_S, s.
SQUAT_HOLD_BAND = 0.05
SQUAT_HOLD_MIN_S = 0.3
# Standing between reps is Setup up to this long, s; a longer gap is Nothing but for its last
# SQUAT_SETUP_S, which is the next rep's Setup.
SQUAT_SETUP_MAX_S = 1.5
SQUAT_SETUP_S = 0.5
# Arm type of a rep, from medians over the rep. Heights are below the mid-shoulder, in torso
# lengths; widths are the wrists' horizontal distance in shoulder widths; depth is the wrists'
# world z before the shoulders, m (negative: towards the camera). Checked in this order:
# wrists far forward -> ArmsStraight; wrists wide and above the shoulders -> ArmsBar; elbows
# low -> ArmsCross; else ArmsStraight. Tuned on the hand labels of P001 pose_Squat_017/018.
SQUAT_STRAIGHT_WRIST_Z_M = -0.37
SQUAT_BAR_WRIST_WIDTH = 0.95
SQUAT_BAR_WRIST_HEIGHT = -0.1
SQUAT_CROSS_ELBOW_HEIGHT = 0.135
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
# State of the kinematic model (lib/modeling/kinematics.py), not written to the CSV yet:
# metres, unit quaternion (w, x, y, z) and degrees. 38 degrees of freedom: the quaternion
# has a spare value. Forearm and neck twist are held at 0.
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


# region Movement learning (lib/learning/, Train tab, predictions on Replay)
# Trained models: TRAINED_DIR/<name>/ (model.pt, config.json, metrics.json); a new one's
# name is TRAINED_NAME, "_" and the next number of TRAINED_NUMBER_DIGITS; written in
# ".<name>" + DATASET_PARTIAL first.
TRAINED_DIR = PROJECT_DIR / "trained"
TRAINED_NAME = "model"
TRAINED_NUMBER_DIGITS = 3
# Kinds of network: key -> name shown. tcn: causal dilated convolutions; tcn_gru: the same
# then a GRU; gcn: causal graph convolutions over the 18 points (POINT_EDGES); bone_gcn: the
# same over the bones (the edges, joined where they share a point); gcn_2s: both, their
# features joined before the heads.
MODEL_KINDS = {"tcn": "TCN", "tcn_gru": "TCN + GRU", "gcn": "ST-GCN", "bone_gcn": "Bone GCN",
               "gcn_2s": "Two-stream GCN"}
# The graphs each graph kind runs over: "points" and/or "bones".
MODEL_GRAPH_STREAMS = {"gcn": ("points",), "bone_gcn": ("bones",), "gcn_2s": ("points", "bones")}
# Joint angles on the graphs, by the body model's joint (the start of its STATE_COLUMNS name
# after the side): on a point, by the point's name without its side; on a bone, by its far
# point, the one farther from the hips (a bone between two equally far points has none).
MODEL_POINT_JOINTS = {"neck": ("neck",), "hip": ("trunk", "hip"), "shoulder": ("shoulder",),
                      "elbow": ("elbow", "forearm"), "wrist": ("wrist",), "knee": ("knee",),
                      "ankle": ("ankle",)}
MODEL_BONE_JOINTS = {"head": ("neck",), "shoulder": ("trunk",), "elbow": ("shoulder",),
                     "wrist": ("elbow", "forearm"), "hand": ("wrist",), "knee": ("hip",),
                     "ankle": ("knee",), "foot": ("ankle",)}
MODEL_KIND = "tcn"
MODEL_CHANNELS = 64          # features of each layer
MODEL_LAYERS = 4             # layers; layer l looks back (kernel - 1) * dilation^l frames more
MODEL_KERNEL = 3             # frames each layer's convolution spans
MODEL_DROPOUT = 0.2          # fraction of features dropped while training
MODEL_CHANNELS_MAX = 1024
MODEL_LAYERS_MAX = 12
MODEL_KERNEL_MAX = 9
MODEL_CONVS_MAX = 4          # convolutions per layer
MODEL_DILATION_MAX = 4       # dilation base: layer l's dilation is base^l (base^(l mod reset))
MODEL_GROWTH_MAX = 4.0       # channels times this per layer
MODEL_GRU_LAYERS_MAX = 4
MODEL_HEAD_LAYERS_MAX = 4    # dense (1x1) layers before the label and progress heads
# Choices of the network tabs: key -> name shown.
MODEL_ACTIVATIONS = {"relu": "ReLU", "leaky_relu": "Leaky ReLU", "elu": "ELU", "gelu": "GELU"}
# layer: over the channels of each frame (causal); batch: over the batch, running mean at use;
# weight: weight normalisation of the convolutions.
MODEL_NORMS = {"none": "None", "batch": "Batch", "layer": "Layer", "weight": "Weight"}
# Graph adjacency, after ST-GCN: spatial: itself, neighbours nearer the hips, the others;
# distance: itself, its neighbours; uniform: itself and its neighbours in one.
MODEL_PARTITIONS = {"spatial": "Spatial", "distance": "Distance", "uniform": "Uniform"}
MODEL_POOLINGS = {"mean": "Mean", "max": "Max", "attention": "Attention"}   # over the nodes
MODEL_FUSIONS = {"concat": "Concatenate", "sum": "Sum"}     # of the two streams' features
# Settings of each kind (lib/learning/net_config.py), the start values of its tab on the
# Train tab; they give the networks as first built. conv: the causal convolutions (of a graph
# kind: its temporal ones), layer l with channels * growth^l channels (at most channels_max)
# and convs convolutions of dilation base^l (base^(l mod reset) if reset); head: dense sizes
# before the heads; gru: after the convolutions (layers 0: the GRU alone), skip adds the
# convolutions' features to its output; graph: adjacency, learnable edge weights, an extra
# learned adjacency (2s-AGCN's B); pooling over the nodes; fusion of the two streams.
_MODEL_CONV = {"layers": MODEL_LAYERS, "convs": 1, "kernel": MODEL_KERNEL, "dilation": 2,
               "reset": 0, "channels": MODEL_CHANNELS, "growth": 1.0,
               "channels_max": MODEL_CHANNELS_MAX, "activation": "relu", "slope": 0.01,
               "norm": "none", "residual": True, "dropout": MODEL_DROPOUT}
_MODEL_HEAD = {"dense": [], "dropout": 0.0}
_MODEL_GRAPH = {"partition": "spatial", "edges": True, "adaptive": False}
MODEL_NET_DEFAULTS = {
    "tcn": {"conv": _MODEL_CONV, "head": _MODEL_HEAD},
    "tcn_gru": {"conv": _MODEL_CONV, "head": _MODEL_HEAD,
                "gru": {"hidden": MODEL_CHANNELS, "layers": 1, "dropout": 0.0, "skip": False}},
    "gcn": {"conv": _MODEL_CONV, "graph": _MODEL_GRAPH, "pooling": "mean", "head": _MODEL_HEAD},
    "bone_gcn": {"conv": _MODEL_CONV, "graph": _MODEL_GRAPH, "pooling": "mean",
                 "head": _MODEL_HEAD},
    # each stream its own copy: shared dicts stay shared through deepcopy, and then
    # net_config.net_of would give both streams the settings of the last one merged
    "gcn_2s": {"streams": {s: {"conv": dict(_MODEL_CONV), "graph": dict(_MODEL_GRAPH)}
                           for s in ("points", "bones")},
               "fusion": "concat", "pooling": "mean", "head": _MODEL_HEAD},
}
# Inputs per frame: key -> name shown. angles: sine and cosine of the 32 joint angles;
# positions: the 18 points in metres from the mid-hip; velocities: theirs, m/s; dt: the
# frame's time step, s. The graph kinds take them per node: a point's position and velocity
# or a bone's vector (far point minus near one) and its velocity, the sine and cosine of the
# angles of MODEL_POINT_JOINTS / MODEL_BONE_JOINTS (zeros where a node has fewer), the time
# step on every node.
MODEL_INPUTS = {"angles": "Angles", "positions": "Positions", "velocities": "Velocities",
                "dt": "Frame step", "pelvis": "Pelvis height"}
# "pelvis": the pelvis's height (up the camera's -y, in body lengths) minus its median over
# the frames the network sees, and its vertical speed; datasets from before it lack root_bl.
MODEL_INPUTS_START = ("angles", "positions", "velocities", "dt")
# Training (lib/learning/train.py): epochs, windows per batch, Adam's learning rate.
TRAIN_EPOCHS = 50
TRAIN_EPOCHS_MAX = 10000
TRAIN_BATCH = 64
TRAIN_BATCH_MAX = 4096
TRAIN_LEARNING_RATE = 1e-3
# How the learning rate changes as training runs (lib/learning/train.py, lr_at), key -> name
# shown: constant, the rate throughout; cosine, a linear rise from 0 over TRAIN_LR_WARMUP epochs,
# then a cosine fall to TRAIN_LR_FINAL times the rate at the end; onecycle, from the rate /
# TRAIN_LR_ONECYCLE_DIV a cosine rise over TRAIN_LR_RISE of the steps to the rate, then a cosine
# fall to TRAIN_LR_FINAL times it (Smith's one-cycle, as torch's OneCycleLR); plateau, the rate
# times TRAIN_LR_FACTOR each time the validation loss (without validation windows, the training
# loss) has not improved for TRAIN_LR_PATIENCE epochs, never below TRAIN_LR_FINAL times the rate.
# The rate is set before every batch.
TRAIN_LR_SCHEDULES = {"constant": "Constant", "cosine": "Cosine", "onecycle": "One-cycle",
                      "plateau": "Plateau"}
TRAIN_LR_SCHEDULE = "constant"
TRAIN_LR_WARMUP = 2          # epochs (cosine)
TRAIN_LR_FINAL = 0.01        # share of the learning rate (cosine and one-cycle end; plateau floor)
TRAIN_LR_RISE = 0.3          # share of all steps (one-cycle)
TRAIN_LR_ONECYCLE_DIV = 25.0 # one-cycle starts at the learning rate / this
TRAIN_LR_FACTOR = 0.5        # the rate is multiplied by this on a plateau
TRAIN_LR_PATIENCE = 3        # epochs without improvement before a plateau cut
# Which schedule uses which box of the Training card (the others are greyed out).
TRAIN_LR_FIELDS = {"constant": (), "cosine": ("lr_warmup", "lr_final"),
                   "onecycle": ("lr_rise", "lr_final"),
                   "plateau": ("lr_factor", "lr_patience", "lr_final")}
# Weight of the smoothing term (squared change of each label's log-probability from frame to
# frame, cut at TRAIN_SMOOTH_TAU) and of the progress error, beside the label error.
TRAIN_SMOOTH = 0.15
TRAIN_SMOOTH_TAU = 4.0
TRAIN_PROGRESS = 0.5
TRAIN_DEVICES = ("auto", "cuda", "cpu")   # auto: cuda when there is one
TRAIN_YIELD_BATCHES = 5      # batches between progress reports (and chances to cancel or stop)
TRAIN_CHUNK_WINDOWS = 512    # windows at a time when the features are built and scaled (memory)
# Early stopping: training ends when the validation loss has not beaten its best for this many
# epochs (0 = off; without validation windows it never stops early). The best epoch is kept.
TRAIN_EARLY_STOP = 10
# A label holds where its probability is at least its threshold. The thresholds are chosen per
# label on the Validation windows by a rule, key -> name shown (lib/learning/metrics.py,
# tune_thresholds): f1, the highest F1; balanced, precision closest to recall; youden, the
# highest true minus false positive rate; recall, the highest recall with a precision of at
# least TRAIN_MIN_PRECISION; fixed, TRAIN_THRESHOLD for all. They hold on Test and on Replay.
TRAIN_THRESHOLD_RULES = {"f1": "Max F1", "balanced": "P = R", "youden": "Youden",
                         "recall": "Recall at min. P", "fixed": "Fixed"}
TRAIN_THRESHOLD_RULE = "f1"
TRAIN_MIN_PRECISION = 0.6
TRAIN_THRESHOLD = 0.5        # the fixed rule's threshold, also for a label that cannot be tuned
# Hyperparameter search (lib/learning/search.py, Search on the Train tab): Optuna TPE samples
# each trial's settings around the boxes of the Train tab to maximise its Validation macro F1
# (not the loss, whose weights are searched), a median pruner cuts weak trials on their epochs'
# F1, and the trials with the least validation loss and the highest F1 are kept. A search's record is
# SEARCHES_DIR/<name>/study.json, its name SEARCH_NAME, "_" and the next number of
# SEARCH_NUMBER_DIGITS; its trials are ordinary trained models <name>_t<number of
# SEARCH_TRIAL_DIGITS> in TRAINED_DIR. Models: trials per search; GPU and CPU: trials at once,
# each in a process of its own. A GPU trial uses the Train tab's Device (a CUDA context each,
# about 0.4 GB); a CPU trial runs on the CPU with (logical cores - GPU trials) // CPU trials
# torch threads, at least 1. At least one of the two is above 0.
SEARCHES_DIR = PROJECT_DIR / "searches"
SEARCH_NAME = "search"
SEARCH_NUMBER_DIGITS = 3
SEARCH_TRIAL_DIGITS = 3
SEARCH_MODELS = 50
SEARCH_MODELS_MAX = 500
SEARCH_PREPARED = ".prepared"  # in a search's folder while it runs: the scaled arrays, built
                               # once and memory-mapped by every trial (train.prepare), deleted
                               # when the search ends
SEARCH_GPU = 2               # trials at once on the Train tab's Device
SEARCH_GPU_MAX = 4
SEARCH_CPU = 0               # trials at once on the CPU
SEARCH_CPU_MAX = 8
SEARCH_PRUNE_STARTUP = 5     # completed trials before any is pruned
SEARCH_PRUNE_WARMUP = 5      # epochs of a trial before it can be pruned
# What is searched, each range around the box's value v and clipped to the field's limits:
# (where, key, how, spread, lo, hi). where: "train", a field of the TrainSpec, within lo..hi;
# "conv" and "graph", a key of every conv or graph section of the network (both streams
# alike), "net", a path in the network's settings, all three skipped where the kind has none
# and within their net_config field's limits, and lo..hi where given. how: "log", v / spread
# to v * spread on a log scale; "add", v - spread to v + spread; "pow2", one of v / spread, v,
# v * spread; "up", 0 to spread times v (times the default where v is 0); "range", lo to hi
# whatever v is; "choice", any of the field's choices (yes and no for a tick; for "train", the
# keys of C.TRAIN_LR_SCHEDULES). Whole numbers stay whole. Boxes that matter for one choice
# only (leaky slope, the schedule's own boxes) are not searched.
SEARCH_SPACE = (
    ("train", "learning_rate", "log", 4.0, 1e-7, 1.0),
    ("train", "batch", "pow2", 2, 1, TRAIN_BATCH_MAX),
    ("train", "smooth", "up", 2.0, 0.0, 100.0),
    ("train", "progress", "up", 2.0, 0.0, 100.0),
    ("conv", "dropout", "add", 0.2, None, None),
    ("conv", "channels", "log", 2.0, None, None),
    ("conv", "layers", "add", 2, None, None),
    ("net", ("head", "dropout"), "add", 0.2, None, None),
    ("net", ("gru", "hidden"), "log", 2.0, None, None),
    ("train", "lr_schedule", "choice", None, None, None),
    ("conv", "kernel", "add", 1, None, None),
    ("conv", "dilation", "range", None, 1, 3),
    ("conv", "activation", "choice", None, None, None),
    ("conv", "norm", "choice", None, None, None),
    ("conv", "residual", "choice", None, None, None),
    ("graph", "partition", "choice", None, None, None),
    ("graph", "edges", "choice", None, None, None),
    ("graph", "adaptive", "choice", None, None, None),
    ("net", ("pooling",), "choice", None, None, None),
)
# Results of a trained model (lib/learning/results.py, its Results window): the folder in the
# model's folder for what is computed after training; bootstrap resamples, the share of them
# the interval covers, its random seed, and the quantile bins of the scores in which it counts
# frames as tied (its AUROC and AUPRC move by about 1 / bins at most); bins of the calibration
# curves.
RESULTS_DIR_NAME = "results"
RESULTS_BOOTSTRAP = 1000
RESULTS_CI = 0.95
RESULTS_SEED = 0
RESULTS_BOOTSTRAP_BINS = 1000
RESULTS_CALIBRATION_BINS = 10
# The Results window: its pages, key -> name of its button; the names of the levels of the
# tree of labels; the size it opens with, px, and the resolution of its figures, dots per inch;
# points per label in the progress scatter (drawn at random); how long a resize must rest
# before the page is drawn again, ms.
RESULTS_PAGES = {"summary": "Summary", "history": "History", "rocpr": "ROC / PR",
                 "calibration": "Calibration", "confusion": "Confusion",
                 "prevalence": "Prevalence", "timeline": "Timeline", "progress": "Progress"}
RESULTS_LEVEL_NAMES = ("Exercise", "Variant", "Phase")
RESULTS_SIZE_PX = (1200, 800)
RESULTS_DPI = 100
RESULTS_SCATTER_POINTS = 2000
RESULTS_RESIZE_MS = 300
# Base text size of the Results pages, points as Tk's (the screen's scaling is followed); titles
# are a little larger, panels of many labels a little smaller. Its box on the Results window
# stores it as the Settings field.
RESULTS_FONT_PT = 25
TRAIN_LIST_ROWS = 8          # rows of the lists of datasets and trained models
# The training window's plot, width and height it opens with (it follows the window's size):
# three panels over the epochs (losses; the validation macro scores; the AUPRC of each level-1
# label with each level's macro AUPRC bold); its text size, points as Tk's.
TRAIN_PLOT_PX = (1100, 850)
TRAIN_PLOT_FONT_PT = 11
TRAIN_PLOT_COLOURS = {"train": "#1f77b4", "validation": "#ff7f0e"}     # of the losses
# Dash of each loss line, by its part (key suffix of the history row): the total solid.
TRAIN_PLOT_DASHES = {"": None, "_label": (6, 3), "_smooth": (2, 2), "_progress": (6, 2, 2, 2)}
TRAIN_PLOT_SCORES = {"macro_f1": ("F1", "#2ca02c"), "macro_auroc": ("AUROC", "#d62728"),
                     "macro_auprc": ("AUPRC", "#9467bd")}       # validation, name and colour
TRAIN_PLOT_LEVEL_COLOURS = ("#000000", "#555555", "#999999")    # macro AUPRC of levels 1, 2, 3
# The search window (interface/components/search_window.py): its plot of each trial's
# Validation macro F1 (the objective), width and height it opens with, px; the colour of a trial
# by its state, of the line of the best so far and of the ring round the least validation loss.
SEARCH_PLOT_PX = (1000, 420)
SEARCH_PLOT_COLOURS = {"complete": "#1f77b4", "running": "#2ca02c", "pruned": "#999999",
                       "failed": "#d62728", "best": "#ff7f0e", "best_loss": "#ffbf00"}
SEARCH_REDRAW_MS = 500       # the plot and grid are drawn again at most this often, ms
# Its grid of trial boxes, one per trial: height of the grid's room, px (more rows scroll); a
# box is as large as its three lines of text (number, loss, F1) and the margin round them, px,
# the columns stretched to fill the window's width; the gap between boxes, px; the fill by
# state, with the text on it; the outline of the best trial by loss and by Validation F1, and
# its width, px.
SEARCH_GRID_HEIGHT_PX = 400
SEARCH_GRID_MARGIN_PX = 6
SEARCH_GRID_GAP_PX = 3
SEARCH_GRID_COLOURS = {"queued": ("#dddddd", "#000000"), "running": ("#2ca02c", "#ffffff"),
                       "complete": ("#1f77b4", "#ffffff"), "pruned": ("#777777", "#ffffff"),
                       "failed": ("#d62728", "#ffffff"), "cancelled": ("#ff7f0e", "#000000")}
SEARCH_GRID_BEST = {"best": "#ffbf00", "best_f1": "#9467bd"}
SEARCH_GRID_BEST_WIDTH = 4
# The trial window of a search (a box clicked): width and height it opens with, px.
SEARCH_TRIAL_PX = (900, 750)
# Diagram of the network set on the Train tab (interface/components/net_diagram_window.py):
# window size, px; a box's width, the gap between boxes and between rows, px; the fill of
# each kind of box (lib/learning/net_diagram.py, Box.kind), RGB hex.
NET_DIAGRAM_WINDOW_PX = (1100, 380)
NET_DIAGRAM_BOX_W = 170
NET_DIAGRAM_GAP = 36
NET_DIAGRAM_ROW_GAP = 48
NET_DIAGRAM_COLOURS = {"input": "#e8e8e8", "conv": "#dbe9f6", "block": "#c6dbef",
                       "graph": "#c7e9c0", "gru": "#fdd0a2", "pool": "#e5f5e0",
                       "fusion": "#dadaeb", "head": "#fde0dd", "out": "#fcc5c0"}
# Predictions on Replay: lanes (exercise, variant, phase), the least frames a predicted
# label is kept before another may follow (against flicker).
PREDICT_LANES = 3
PREDICT_HOLD_FRAMES = 5
PREDICT_HOLD_MAX = 300
# What Replay can write on its video, key -> text of its tick, all ticked at first start
# (the ticks are kept in settings.json): the model's label per level at the frame shown,
# the annotated segments over it, the body angle.
REPLAY_OVERLAYS = {"model": "Predicted poses", "annotations": "Annotations",
                   "orientation": "Orientation", "floor": "Floor and forces"}
# The keys of REPLAY_OVERLAYS that Live shows; their ticks are the same as Replay's.
LIVE_OVERLAYS = ("model", "orientation", "floor")
# Predictions on Live: a trained model runs on every Nth corrected pose (frames), the label
# held on the frames between; during a take those frames are all predicted, never dropped.
PREDICT_EVERY_FRAMES = 1
PREDICT_EVERY_MAX = 30
# The fewest frames Live gives the model at once, even when its convolutions see fewer
# (frames): a GRU starts anew on each window, so a longer one comes nearer to running on.
LIVE_PREDICT_MIN_FRAMES = 30
# A take's predictions made live while it was recorded, beside it: <stem> + this.
PREDICTED_SUFFIX = "_predicted.json"
# endregion


# region Reps (counted on Live and Replay, lib/learning/reps.py)
# The methods of the Reps card, key -> name shown; the one at first start.
REPS_METHODS = {"phases": "Phases", "peaks": "Angle peaks", "autocorr": "Autocorrelation",
                "signal": "Signal peaks"}
REPS_METHOD = "phases"
# The phase labels a counted movement has below it (a top-level label without both has no row).
REPS_DOWN_PHASE = "Eccentric"
REPS_UP_PHASE = "Concentric"
# Phases: the least frames (after the hold) the Eccentric and the Concentric each last before
# the end of the Concentric counts a rep.
REPS_MIN_PHASE_FRAMES = 3
# Angle peaks, learned from the train split of the model's dataset: the top of a rep is where
# the Eccentric's progress is at most this, the bottom where it is at least 1 - this.
REPS_EDGE_PROGRESS = 0.1
# Angle peaks: a rep goes down past this fraction of the top-to-bottom swing, and counts once
# it is back up past the second (fractions from the top).
REPS_PEAK_DOWN = 0.7
REPS_PEAK_UP = 0.3
# Autocorrelation and Signal peaks, which need no labels (of the joint angles' first principal
# component): the shortest and longest period (seconds), how often the period is found again
# (frames), the rate the angles are resampled to (Hz) and the least SD an angle needs to be
# used (degrees). The period is the first autocorrelation peak at least REPS_PERIOD_FIRST times
# the highest one (a signal that repeats every P also repeats every 2P).
REPS_PERIOD_MIN_S = 0.5
REPS_PERIOD_MAX_S = 4.0
REPS_AUTOCORR_EVERY = 5
REPS_AUTOCORR_HZ = 30
REPS_ANGLE_MIN_SD_DEG = 2.0
REPS_PERIOD_FIRST = 0.8
# Their start and end of a set, the defaults of the Reps card's boxes (kept in settings.json
# under live_predict, "reps_periodic"): the windows compared (seconds; the one with the highest
# autocorrelation peak gives the period); the least peak to start a candidate set; the peak
# below which a set is ending (lower: hysteresis); seconds a candidate must hold before it
# counts; seconds below the stop value before the set ends. The one row they count in.
# One window of 8 s: on 12 annotated takes (2026-12-09) it erred by 12 reps of 171 with Signal
# peaks and 14 with Autocorrelation, against 31 and 50 with 4, 8 and 12 s; a 4 s window sees
# periods up to 2 s only, and these exercises take 2 to 4 s a rep.
REPS_WINDOWS_S = (8.0,)
REPS_START_R = 0.5
REPS_STOP_R = 0.3
REPS_CONFIRM_S = 3.0
REPS_RESET_S = 4.0
REPS_ROW = "Repetitions"
# Bounds of those boxes: the most windows, the longest window (seconds), the longest confirm and
# reset time (seconds).
REPS_WINDOWS_MAX = 5
REPS_WINDOW_MAX_S = 60.0
REPS_SET_TIME_MAX_S = 60.0
# Replay counts them over the take in a job of the worker; frames between its progress steps.
REPS_JOB_STEP_FRAMES = 300
# Replay's table of every method (interface/components/reps_card.py): the width of its Detail
# column, in characters (the other columns fit their text).
REPS_TABLE_DETAIL_CHARS = 16
# Its first row: the reps annotated on the Annotate tab (reps.annotated), the ground truth.
REPS_ANNOTATED_ROW = "Annotated"
# Signal peaks (the peaks of that same principal component, after RecoFit; periods, rate and how
# often as Autocorrelation): the least gap between two counted peaks
# (periods); the least height of a peak, a fraction of the typical one, which is this
# percentile of the peaks' heights; the least height of any peak (z-score); how old a peak
# must be before it counts (seconds).
REPS_SIGNAL_MIN_GAP = 0.75
REPS_SIGNAL_MIN_HEIGHT = 0.5
REPS_SIGNAL_TYPICAL = 40
REPS_SIGNAL_MIN_Z = 0.5
REPS_SIGNAL_FINAL_S = 0.5
# Angle peaks: seconds another counted movement must last
# before the counts go to it (the model flickers to another movement for moments in a set).
REPS_SWITCH_S = 2.0
# endregion


# region User settings (settings.json, edited with the Settings button)
# Must stay last: the values above are the defaults, and this overlays the
# edited ones on them. See settings.py.
import settings
settings.load(globals())
# endregion
