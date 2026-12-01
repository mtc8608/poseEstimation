"""
lib/common/camera.py

The webcam:

    open_camera    opens a V4L2 webcam with sensible settings
    HeldCamera     a webcam that keeps its frame rate

All fixed values come from constants.py.
"""

import struct

import cv2          # OpenCV: camera


class HeldCamera:
    """
    A camera (read() and release()) that may not lower its frame rate to expose longer:
    its images are darker instead. release() gives that back. note says why, if the camera
    cannot do so.
    """

    GET, SET = 0xC008561B, 0xC008561C      # VIDIOC_G_CTRL, VIDIOC_S_CTRL
    CONTROL = 0x009A0903                   # V4L2_CID_EXPOSURE_AUTO_PRIORITY

    def __init__(self, cap, index: int):
        self._cap, self._device = cap, f"/dev/video{index}"
        self._old, self.note = None, ""
        try:
            self._old = self._control(self.GET, 0)
            self._control(self.SET, 0)
        except (OSError, ImportError) as err:
            self._old, self.note = None, f"The camera's frame rate cannot be held: {err}"

    def _control(self, request: int, value: int) -> int:
        import fcntl     # not on every system
        with open(self._device, "rb", buffering=0) as device:
            reply = fcntl.ioctl(device, request, struct.pack("Ii", self.CONTROL, value))
        return struct.unpack("Ii", reply)[1]

    def read(self):
        return self._cap.read()

    def release(self):
        if self._old is not None:
            try:
                self._control(self.SET, self._old)
            except OSError:      # it was unplugged
                pass
            self._old = None
        self._cap.release()


def open_camera(index: int, width: int, height: int, hold_fps: bool = False):
    """
    Open /dev/video<index> and request a capture size; hold_fps: as a HeldCamera. Exits
    if it fails.
    """
    # CAP_V4L2 forces the Linux Video4Linux2 backend, which avoids OpenCV
    # trying GStreamer first and printing warnings.
    cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    # MJPG lets most USB/laptop webcams deliver 30 fps at 640x480 and above;
    # with raw YUYV they are often limited by USB bandwidth.
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise SystemExit(f"Could not open camera {index} (/dev/video{index})")
    return HeldCamera(cap, index) if hold_fps else cap
