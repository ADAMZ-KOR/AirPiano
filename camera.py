"""Air Piano - webcam access.

Role in the processing pipeline: acquisition, resizing and mirroring.
The rest of the program works on the "working image" returned by
Camera.read().

Reading in a separate thread
----------------------------
Measured on the project's Mac: the webcam delivers 30 frames/s (one
every 33 ms), but processing one frame (detection, drawing, display)
takes about 36 ms. When read directly, the camera makes each read wait
for the NEXT frame: after 36 ms of work, another 30 ms of waiting were
needed. Result: one frame in two was lost and the program ran at
15 frames/s.

Solution: a thread reads the camera continuously and keeps only the
latest frame. The main loop takes that frame as soon as it is ready,
without waiting, and can ask how long until the next one arrives
(time_to_next_frame) to decide whether it has time to redraw the screen.
"""

import sys
import threading
import time
from typing import Optional

import cv2


class Camera:
    """Webcam that delivers downscaled, mirrored frames.

    - Resizing: the webcam delivers 1280 x 720. We reduce it to 960
      pixels wide: the window fits on the laptop screen and there are
      almost half as many pixels to convert and draw.
      Limitation: detail is lost, which can be a problem if the hand is
      very far from the camera.
    - Mirroring: horizontal flip, so that moving the hand to the right
      moves it to the right on screen. It is done BEFORE detection, so
      every coordinate computed afterwards is directly a screen coordinate.
    """

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720,
                 work_width: int = 960, fps: Optional[int] = None,
                 threaded: bool = True):
        # index: index of the camera device to open (0 = default camera).
        # fps: requested frame rate in frames per second (optional).
        self.index = index
        self.work_width = work_width
        self.threaded = threaded
        # Arrival time of the last frame returned by read() (perf_counter clock).
        self.frame_time = 0.0
        # Estimated time between two camera frames, in seconds (updated continuously).
        self.period = 1.0 / 30.0

        # On macOS, AVFoundation is the native camera access framework.
        # The camera is opened in the main thread (required by macOS).
        if sys.platform == "darwin":
            self._capture = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        else:
            self._capture = cv2.VideoCapture(index)

        # These are requests: the camera picks the closest resolution
        # it can deliver.
        self._capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self._capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps is not None:
            self._capture.set(cv2.CAP_PROP_FPS, fps)  # optional request, may be ignored

        # State shared between the reader thread and the main loop.
        self._condition = threading.Condition()
        self._latest = None          # latest raw frame received
        self._latest_time = 0.0
        self._latest_count = 0       # increases with every new frame
        self._returned_count = 0     # count of the last frame handed out by read()
        self._running = False
        self._thread: Optional[threading.Thread] = None

        if self.threaded and self._capture.isOpened():
            self._running = True
            self._thread = threading.Thread(target=self._read_continuously, daemon=True)
            self._thread.start()

    def is_open(self) -> bool:
        return self._capture.isOpened()

    def _read_continuously(self) -> None:
        """Reader thread: waits for each camera frame and keeps the most recent one."""
        while self._running:
            ok, image = self._capture.read()
            now = time.perf_counter()
            if not ok or image is None:
                time.sleep(0.01)
                continue
            with self._condition:
                if self._latest_count > 0:
                    gap = now - self._latest_time
                    if 0.005 < gap < 0.5:   # moving average, ignoring outliers
                        self.period = 0.9 * self.period + 0.1 * gap
                self._latest = image
                self._latest_time = now
                self._latest_count += 1
                self._condition.notify_all()

    def read(self, max_wait: float = 0.2):
        """Returns the working image (BGR, downscaled, mirrored), or None if no frame arrives.

        Never returns the same frame twice: if there is no new one, waits
        for the next (at most max_wait seconds).
        """
        if self.threaded:
            with self._condition:
                new = self._condition.wait_for(
                    lambda: self._latest_count != self._returned_count, timeout=max_wait)
                if not new:
                    return None
                image = self._latest
                self.frame_time = self._latest_time
                self._returned_count = self._latest_count
        else:
            ok, image = self._capture.read()
            self.frame_time = time.perf_counter()
            if not ok or image is None:
                return None

        height, width = image.shape[:2]
        if width > self.work_width:
            scale = self.work_width / width
            size = (self.work_width, round(height * scale))
            # INTER_AREA averages pixels: it is the interpolation suited
            # to downscaling (less aliasing and noise).
            image = cv2.resize(image, size, interpolation=cv2.INTER_AREA)

        return cv2.flip(image, 1)

    def time_to_next_frame(self) -> float:
        """Estimated time, in seconds, before the next camera frame arrives.

        Lets the main loop know whether it has time to redraw the screen
        without delaying the next frame. Negative if that frame has
        probably already arrived. Infinite when reading directly.
        """
        if not self.threaded:
            return float("inf")
        with self._condition:
            if self._latest_count != self._returned_count:
                return 0.0
            return self._latest_time + self.period - time.perf_counter()

    def close(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None
        self._capture.release()


def show_camera_help(camera_index: int, script: str) -> None:
    """Common help message when the camera does not open."""
    print(f"Cannot open camera {camera_index}.")
    print("- Allow the Terminal: System Settings > Privacy & Security > Camera,")
    print("  then quit the Terminal completely (Cmd+Q) and restart it.")
    print("- Close applications that use the webcam (FaceTime, Zoom, Teams...).")
    print(f"- Try another number: python {script} --camera 1")
