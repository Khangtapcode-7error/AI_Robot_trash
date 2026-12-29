import subprocess
import platform
import shutil
import numpy as np
import cv2


class CSICamera:
    def __init__(self, camera=0, width=640, height=480, fps=30):
        if width <= 0 or height <= 0 or width % 2 or height % 2:
            raise ValueError("CSI YUV420 requires positive, even dimensions")
        if not shutil.which("rpicam-vid"):
            raise RuntimeError("Missing rpicam-vid; check the installed Pi camera driver")
        self.width = width
        self.height = height
        self.fps = fps
        self.frame_size = width * height * 3 // 2

        self.proc = subprocess.Popen([
            "rpicam-vid",
            "--camera", str(camera),
            "-n",
            "-t", "0",
            "--width", str(width),
            "--height", str(height),
            "--framerate", str(fps),
            "--codec", "yuv420",
            "-o", "-"
        ], stdout=subprocess.PIPE)

    def isOpened(self):
        return self.proc.poll() is None

    def read(self):
        raw = self.proc.stdout.read(self.frame_size)

        if len(raw) != self.frame_size:
            return False, None

        yuv = np.frombuffer(raw, dtype=np.uint8)
        yuv = yuv.reshape((self.height * 3 // 2, self.width))
        frame = cv2.cvtColor(yuv, cv2.COLOR_YUV2BGR_I420)

        return True, frame

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self.fps
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self.width
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self.height
        return 0

    def set(self, prop, value):
        return False

    def release(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()

        self.proc.stdout.close()

def open_video_source(source, width=640, height=480, fps=30):
    """Use the tested CSI path on Pi, OpenCV for USB cameras/video files."""
    source = str(source)
    low = source.lower()
    is_arm = platform.machine().lower() in ("aarch64", "arm64")
    if low == "picam" or low.startswith("csi:") or (source.isdigit() and is_arm):
        camera = 0 if low == "picam" else int(source.split(":")[-1])
        cap = CSICamera(camera=camera, width=width, height=height, fps=fps)
    else:
        val = int(source[4:]) if low.startswith("usb:") else (int(source) if source.isdigit() else source)
        cap = cv2.VideoCapture(val)
        if isinstance(val, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Cannot open camera/video source: {source}")
    return cap
