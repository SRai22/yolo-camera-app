"""Camera / video-file capture in a background thread that keeps ONLY the newest frame (no backlog, no latency build-up)."""
import threading, time
from collections import namedtuple

import cv2

Frame = namedtuple("Frame", "seq image ts")


class Status:
    def __init__(self):
        self.opened, self.error, self.reopen_count, self.frames, self.ended = False, None, 0, 0, False


def make_opener(source, width=1280, height=720, fps=30, fourcc="MJPG", cv=cv2):
    """Returns opener() -> cv2.VideoCapture-like. int = V4L2 camera index (MJPG at the requested size); str = video file."""
    def opener():
        if isinstance(source, int):
            cam = cv.VideoCapture(source, cv.CAP_V4L2)
            cam.set(cv.CAP_PROP_FOURCC, cv.VideoWriter_fourcc(*fourcc))     # format first, then size (V4L2 order matters)
            cam.set(cv.CAP_PROP_FRAME_WIDTH, width)
            cam.set(cv.CAP_PROP_FRAME_HEIGHT, height)
            cam.set(cv.CAP_PROP_FPS, fps)
            cam.set(cv.CAP_PROP_BUFFERSIZE, 1)
            return cam
        return cv.VideoCapture(source)
    return opener


class Capture:
    def __init__(self, opener, live=True, realtime=True, loop=False, reconnect_delay=0.2, max_reconnect_delay=2.0):
        self._opener, self.live, self.realtime, self.loop = opener, live, realtime, loop
        self._delay0, self._delay_max = reconnect_delay, max_reconnect_delay
        self.status = Status()
        self._cond = threading.Condition()
        self._frame = None
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="capture", daemon=True)

    def start(self):
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(2.0)

    def latest(self):
        with self._cond:
            return self._frame

    def wait_next(self, last_seq, timeout=1.0):
        """Newest frame with seq > last_seq, waiting up to `timeout`; None on timeout / end of source."""
        with self._cond:
            self._cond.wait_for(lambda: (self._frame is not None and self._frame.seq > last_seq) or self._stop.is_set()
                                or self.status.ended, timeout)
            f = self._frame
            return f if f is not None and f.seq > last_seq else None

    def _set(self, **kw):
        with self._cond:
            for k, v in kw.items():
                setattr(self.status, k, v)
            self._cond.notify_all()

    def _run(self):
        cam, delay, ever_opened, got_frame = None, self._delay0, False, False
        try:
            while not self._stop.is_set():
                if cam is None:
                    err = None
                    try:
                        cam = self._opener()
                        if cam is None or not cam.isOpened():
                            if cam is not None:
                                cam.release()
                            cam, err = None, "cannot open source"
                    except Exception as e:                                    # a flaky driver must never kill the thread
                        cam, err = None, f"open failed: {e}"
                    if cam is None:
                        self._set(opened=False, error=err)
                        self._stop.wait(delay); delay = min(delay * 2, self._delay_max)
                        continue
                    self._set(opened=True, error=None, reopen_count=self.status.reopen_count + (1 if ever_opened else 0))
                    ever_opened, delay, got_frame, t_next = True, self._delay0, False, time.time()
                    fps = (cam.get(cv2.CAP_PROP_FPS) or 30.0) if not self.live and self.realtime else 0
                try:
                    ok, img = cam.read()
                except Exception:
                    ok, img = False, None
                if ok and img is not None:
                    got_frame = True
                    with self._cond:
                        self._seq += 1
                        self._frame = Frame(self._seq, img, time.time())
                        self.status.frames = self._seq
                        self._cond.notify_all()
                    if not self.live and self.realtime and fps:                # pace video files at their own frame rate
                        t_next += 1.0 / fps
                        self._stop.wait(max(0.0, t_next - time.time()))
                    continue
                cam.release(); cam = None
                if self.live:
                    self._set(opened=False, error="read failed")
                    self._stop.wait(self._delay0)
                elif self.loop and got_frame:
                    continue                                                   # rewind by reopening
                else:
                    self._set(ended=True, opened=False)
                    return
        finally:
            if cam is not None:
                cam.release()
