"""
lib/modeling/models.py

The pose models and the interface to them:

    PoseResult     model-agnostic container for one model's output on one frame
    MediaPipePose  wrapper around MediaPipe's PoseLandmarker task
    MoveNetPose    wrapper around MoveNet Lightning on the LiteRT interpreter
    YoloPose       wrapper around YOLO26 nano pose on OpenCV's DNN module
    to_common      converts any model's output to the one common layout
    load_model     makes the wrapper for a key of constants.POSE_MODELS

Every wrapper has process(frame_bgr, timestamp_ms) -> PoseResult in the common
layout, and close().

All fixed values come from constants.py.
"""

import time  # perf_counter for inference timing

import cv2          # OpenCV: colour conversion, resizing
import numpy as np  # array maths for pre- and post-processing

import mediapipe as mp   # Google MediaPipe; we use its "Tasks" API
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python import vision as mp_vision

# LiteRT is the new name of the TensorFlow Lite runtime. It is a small package
# that only runs .tflite models, so we do not need the whole of TensorFlow.
from ai_edge_litert.interpreter import Interpreter

import constants as C


# ----------------------------------------------------------------------------
# A small container for one model's output on one frame
# ----------------------------------------------------------------------------
class PoseResult:
    """
    Model-agnostic result so the drawing, CSV and signals can treat all models
    the same way. N is 18: the points of constants.POINT_NAMES, in order. A
    point the model cannot give is NaN with score 0.

    Attributes
    ----------
    xy_norm : (N, 2) float array of normalised (x, y) in the original frame,
              or None when no person was found.
    score   : (N,) float array, per-joint confidence in [0, 1].
    z       : (N,) float array or None. MediaPipe's relative depth (smaller is
              closer to the camera, same scale as x). MoveNet has no depth.
    world   : (N, 3) float array or None. MediaPipe world coordinates in metres.
    pos     : (N, 3) float array or None, what the signals use: world metres
              if the model has them, else image pixels with z = NaN.
    unit    : "m" or "px", the unit of pos.
    state   : (32,) float array or None. Joint angles of the body model, degrees, in
              the order of constants.STATE_COLUMNS without the root; only of a
              corrected pose.
    q       : the body model's configuration (MuJoCo qpos) or None; only of a corrected
              pose. Other lengths in the same q give the same pose on another body.
    raw     : PoseResult with the model's own joints (its joint_names), or None.
    infer_ms: time spent in this model for this frame, milliseconds.
    dynamics: (len(C.DYNAMICS_COLUMNS),) float array or None; only of a corrected pose
              of a take with a floor (lib/modeling/dynamics.py).
    overlay : dict or None, what the "Floor and forces" overlay draws, as normalised
              points (dynamics.overlay_points); with dynamics.
    """

    def __init__(self, xy_norm=None, score=None, z=None, world=None, infer_ms=0.0,
                 pos=None, unit="m", raw=None, state=None, q=None, dynamics=None, overlay=None):
        self.xy_norm = xy_norm
        self.score = score
        self.z = z
        self.world = world
        self.infer_ms = infer_ms
        self.pos = pos
        self.unit = unit
        self.raw = raw
        self.state = state
        self.q = q
        self.dynamics = dynamics
        self.overlay = overlay

    @property
    def found(self):
        # True when the model returned a person on this frame.
        return self.xy_norm is not None


def to_common(raw: PoseResult, names, w: int, h: int) -> PoseResult:
    """
    The layer that makes the models interchangeable: raw, whose joints are
    names, as the 18 points of constants.POINT_NAMES, with pos, unit and raw
    filled in. w, h is the frame size in pixels. A point made of several joints
    is their mean and has their lowest score, unless names has the point itself.
    """
    if not raw.found:
        return PoseResult(infer_ms=raw.infer_ms)

    n = len(C.POINT_NAMES)
    sources = []    # (point index, joint indices) of the points this model has
    for i, point in enumerate(C.POINT_NAMES):
        joints = (point,) if point in names else C.POINT_SOURCES.get(point, (point,))
        if all(j in names for j in joints):
            sources.append((i, [names.index(j) for j in joints]))

    def points(values, fill, combine):
        if values is None:
            return None
        out = np.full((n, *values.shape[1:]), fill, dtype=np.float32)
        for i, idx in sources:
            out[i] = combine(values[idx], axis=0)
        return out

    xy, score = points(raw.xy_norm, np.nan, np.mean), points(raw.score, 0.0, np.min)
    z, world = points(raw.z, np.nan, np.mean), points(raw.world, np.nan, np.mean)
    if world is not None:
        pos, unit = world, "m"
    else:
        pos, unit = np.column_stack([xy * np.array([w, h]), np.full(n, np.nan)]), "px"
    return PoseResult(xy, score, z, world, raw.infer_ms, pos, unit, raw)


def letterbox(frame_rgb: np.ndarray, size: int):
    """
    Resize the frame to a square input WITHOUT distorting it.

    A webcam frame is 4:3 or 16:9 but the model wants a square. Squashing
    it would change the body proportions and the angles between limbs, so
    we scale the long side to the input size and pad the short side with
    black ("letterboxing"). We return the scale and padding so the
    keypoints can be mapped back to the original frame afterwards.
    """
    h, w = frame_rgb.shape[:2]
    scale = size / max(h, w)                        # same scale on both axes
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    resized = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.zeros((size, size, 3), dtype=np.uint8)   # black square
    pad_x = (size - new_w) // 2                           # centre horizontally
    pad_y = (size - new_h) // 2                           # centre vertically
    canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return canvas, scale, pad_x, pad_y


# ----------------------------------------------------------------------------
# MediaPipe wrapper
# ----------------------------------------------------------------------------
class MediaPipePose:
    """
    Thin wrapper around MediaPipe's PoseLandmarker task.

    Running mode: VIDEO. In VIDEO mode MediaPipe processes each frame
    synchronously (the call blocks and returns the result) but it still uses
    the previous frames to TRACK the person between frames: it runs the
    expensive person detector only when tracking is lost and otherwise crops
    around the last known pose. That is what makes it fast and temporally
    stable. The only requirement is that the timestamps we pass are strictly
    increasing.

    (LIVE_STREAM mode does the same tracking but returns results through an
    asynchronous callback and may drop frames; VIDEO mode is simpler to read.)
    """

    unit = "m"    # unit of PoseResult.pos
    joint_names = C.MP_JOINT_NAMES

    def __init__(self, model_path=C.MEDIAPIPE_MODEL):
        options = mp_vision.PoseLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path)),
            running_mode=mp_vision.RunningMode.VIDEO,
            num_poses=C.MP_NUM_POSES,
            min_pose_detection_confidence=C.MP_MIN_DETECTION_CONFIDENCE,
            min_pose_presence_confidence=C.MP_MIN_PRESENCE_CONFIDENCE,
            min_tracking_confidence=C.MP_MIN_TRACKING_CONFIDENCE,
            output_segmentation_masks=False,   # we only want joints, not the body mask
        )
        self.landmarker = mp_vision.PoseLandmarker.create_from_options(options)
        # Last timestamp handed to MediaPipe, used to guarantee monotonicity.
        self._last_ts_ms = -1

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> PoseResult:
        # MediaPipe expects RGB; OpenCV gives BGR. cvtColor makes a new array.
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        # Timestamps must be strictly increasing or MediaPipe raises an error.
        # Two frames can land on the same millisecond, so nudge forward if so.
        if timestamp_ms <= self._last_ts_ms:
            timestamp_ms = self._last_ts_ms + 1
        self._last_ts_ms = timestamp_ms

        t0 = time.perf_counter()
        result = self.landmarker.detect_for_video(mp_image, timestamp_ms)
        infer_ms = (time.perf_counter() - t0) * 1000.0

        # pose_landmarks is a list with one entry per detected person.
        if not result.pose_landmarks:
            return PoseResult(infer_ms=infer_ms)

        lms = result.pose_landmarks[0]          # image-space landmarks of person 0
        wlms = result.pose_world_landmarks[0]   # metric world landmarks of person 0

        # Each landmark has x, y (normalised to the image), z (relative depth),
        # visibility (probability the joint is visible, i.e. not occluded) and
        # presence (probability the joint is inside the frame at all).
        xy = np.array([[lm.x, lm.y] for lm in lms], dtype=np.float32)
        z = np.array([lm.z for lm in lms], dtype=np.float32)
        # We use visibility as the per-joint score: it is the number that drops
        # when a limb is hidden behind the body, which is the occlusion case.
        score = np.array([lm.visibility for lm in lms], dtype=np.float32)
        world = np.array([[w.x, w.y, w.z] for w in wlms], dtype=np.float32)

        h, w = frame_bgr.shape[:2]
        return to_common(PoseResult(xy, score, z, world, infer_ms), self.joint_names, w, h)

    def close(self):
        self.landmarker.close()


# ----------------------------------------------------------------------------
# MoveNet wrapper
# ----------------------------------------------------------------------------
class MoveNetPose:
    """
    Runs MoveNet SinglePose Lightning through the LiteRT (TFLite) interpreter.

    Model contract (checked at load time below):
        input : [1, 192, 192, 3] uint8, RGB, pixel values 0..255
        output: [1, 1, 17, 3] float32, each keypoint is (y, x, score) with
                y and x normalised to the 192x192 INPUT image.

    Note the (y, x) order in the output; it is the opposite of MediaPipe.

    Unlike MediaPipe, MoveNet is stateless here: every frame is processed from
    scratch, with no tracking between frames. Google's demo adds a "smart crop"
    around the previous pose; we leave that out so the raw model behaviour is
    what you see.
    """

    unit = "px"
    joint_names = C.MN_JOINT_NAMES

    def __init__(self, model_path=C.MOVENET_MODEL, num_threads=C.MN_NUM_THREADS):
        self.interpreter = Interpreter(model_path=str(model_path), num_threads=num_threads)
        self.interpreter.allocate_tensors()  # reserve memory for all tensors

        inp = self.interpreter.get_input_details()[0]
        out = self.interpreter.get_output_details()[0]
        self.input_index = inp["index"]
        self.output_index = out["index"]
        self.input_dtype = inp["dtype"]
        # Input shape is [1, H, W, 3]; for Lightning H = W = 192.
        self.input_size = int(inp["shape"][1])
        assert inp["shape"][1] == inp["shape"][2], "MoveNet input should be square"
        assert tuple(out["shape"][-2:]) == (17, 3), "unexpected MoveNet output shape"

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> PoseResult:
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        square, scale, pad_x, pad_y = letterbox(frame_rgb, self.input_size)

        # Add the batch dimension: [192, 192, 3] -> [1, 192, 192, 3].
        input_tensor = np.expand_dims(square, axis=0).astype(self.input_dtype)

        t0 = time.perf_counter()
        self.interpreter.set_tensor(self.input_index, input_tensor)
        self.interpreter.invoke()
        raw = self.interpreter.get_tensor(self.output_index)   # [1, 1, 17, 3]
        infer_ms = (time.perf_counter() - t0) * 1000.0

        kps = raw[0, 0]                      # [17, 3] rows of (y, x, score)
        y_in = kps[:, 0] * self.input_size   # pixel y in the 192x192 input
        x_in = kps[:, 1] * self.input_size   # pixel x in the 192x192 input
        score = kps[:, 2].astype(np.float32)

        # Undo the letterbox: remove the padding, then undo the scaling, which
        # gives pixels in the original frame; divide by w/h to normalise.
        x_frame = (x_in - pad_x) / scale / w
        y_frame = (y_in - pad_y) / scale / h
        xy = np.stack([x_frame, y_frame], axis=1).astype(np.float32)

        # MoveNet always returns 17 points, even with nobody in view; in that
        # case the scores are all low. Treat "no joint above threshold" as no
        # person so the panel and CSV say so honestly.
        if float(score.max()) < C.DRAW_SCORE_THRESHOLD:
            return PoseResult(infer_ms=infer_ms, score=score)

        return to_common(PoseResult(xy, score, infer_ms=infer_ms), self.joint_names, w, h)

    def close(self):
        pass    # nothing to release


# ----------------------------------------------------------------------------
# YOLO wrapper
# ----------------------------------------------------------------------------
class YoloPose:
    """
    Runs YOLO26 nano pose (exported to ONNX) through OpenCV's DNN module.

    Model contract (checked at load time below):
        input : [1, 3, 640, 640] float32, RGB, 0..1
        output: [1, 56, 8400] float32, one column per candidate person:
                box (4), person confidence, then 17 x (x, y, score) with x and
                y in pixels of the 640x640 INPUT image.

    Stateless like MoveNet. YOLO finds every person; we keep the one with the
    highest confidence.
    """

    unit = "px"
    joint_names = C.MN_JOINT_NAMES
    SIZE = 640    # fixed when the model was exported

    def __init__(self, model_path=C.YOLO_MODEL):
        self.net = cv2.dnn.readNetFromONNX(str(model_path))
        # The first run is slow, so do it here rather than on a live frame.
        self.net.setInput(np.zeros((1, 3, self.SIZE, self.SIZE), dtype=np.float32))
        out = self.net.forward()
        assert out.shape[:2] == (1, 56), "unexpected YOLO output shape"

    def process(self, frame_bgr: np.ndarray, timestamp_ms: int) -> PoseResult:
        h, w = frame_bgr.shape[:2]
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        square, scale, pad_x, pad_y = letterbox(frame_rgb, self.SIZE)
        blob = cv2.dnn.blobFromImage(square, 1 / 255.0)   # HWC 0..255 -> NCHW 0..1

        t0 = time.perf_counter()
        self.net.setInput(blob)
        out = self.net.forward()[0]                       # [56, 8400]
        infer_ms = (time.perf_counter() - t0) * 1000.0

        best = int(out[4].argmax())
        if out[4, best] < C.YOLO_MIN_CONFIDENCE:
            return PoseResult(infer_ms=infer_ms)
        kps = out[5:, best].reshape(17, 3)

        # Undo the letterbox, then normalise.
        xy = (kps[:, :2] - [pad_x, pad_y]) / scale / [w, h]
        return to_common(PoseResult(xy.astype(np.float32), kps[:, 2], infer_ms=infer_ms),
                         self.joint_names, w, h)

    def close(self):
        pass    # nothing to release


# ----------------------------------------------------------------------------
# Choosing a model
# ----------------------------------------------------------------------------
def load_model(key: str):
    """The wrapper for a key of constants.POSE_MODELS."""
    return {"mediapipe": MediaPipePose, "movenet": MoveNetPose, "yolo": YoloPose}[key]()
