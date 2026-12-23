"""进程内 V4L2 采集或本机共享 BGR 读帧。"""

from http.client import HTTPException
from pathlib import Path
import threading
import time
from urllib.request import urlopen

import numpy as np

from .config import configure, select_cameras, shared_path


def discover_devices() -> list[dict[str, str]]:
    """列出可采集的 V4L2 视频节点及其 USB 序列号。"""
    from . import _core
    return _core.discover_devices()


def _direct_frames(cfg: dict):
    from ._core import Capture
    cap = Capture(str(cfg.get('device') or ''), str(cfg.get('serial') or ''),
                  cfg['width'], cfg['height'], float(cfg.get('fps') or 0), cfg.get('input_format') or '')
    try:
        while True:
            yield cap.read()
    finally:
        cap.close()


def _shared_frames(cfg: dict):
    url = f"http://127.0.0.1:{int(cfg.get('share_port', 8010))}{shared_path(cfg)}"
    size = cfg['width'] * cfg['height'] * 3
    with urlopen(url, timeout=5.0) as response:
        while True:
            raw = response.read(size)
            if len(raw) != size:
                raise ConnectionError(f'USB 共享流已断开：{url}')
            yield None, np.frombuffer(raw, np.uint8).reshape(cfg['height'], cfg['width'], 3)


class UsbCamera:
    """按设备配置选用直读或共享，后台持续排空采集队列，只缓存最新帧。"""

    def __init__(
        self, camera: str | dict, *, config_file: str | Path | None = None,
        width: int = 0, height: int = 0, fps: int = 0, stale_timeout_s: float = 5.0,
    ) -> None:
        self.config = configure(camera) if isinstance(camera, dict) else select_cameras(camera, config_file)[0]
        w, h = self.config['width'], self.config['height']
        self.width = width or (max(2, round(w * height / h / 2) * 2) if height else w)
        self.height = height or (max(2, round(h * width / w / 2) * 2) if width else h)
        self._period = 1.0 / fps if fps > 0 else 0.0
        self._stale_timeout = stale_timeout_s
        self._stop = threading.Event()
        self._cond = threading.Condition()
        self._image: bytes | np.ndarray | None = None
        self.timestamp_usec: int | None = None
        self._stamp = 0.0
        self._error: str | None = None
        self._thread = threading.Thread(target=self._run, daemon=True, name='usb-camera')
        self._thread.start()

    def _run(self) -> None:
        source = _shared_frames if self.config.get('mode') == 'shared' else _direct_frames
        while not self._stop.is_set():
            frames = source(self.config)
            next_frame = 0.0
            try:
                for frame in frames:
                    if self._stop.is_set():
                        return
                    if frame is None:
                        continue
                    now = time.monotonic()
                    if now < next_frame:
                        continue
                    next_frame = max((next_frame or now) + self._period, now)
                    with self._cond:
                        self.timestamp_usec, self._image = frame
                        self._stamp, self._error = now, None
                        self._cond.notify_all()
            except (OSError, HTTPException, RuntimeError, ValueError, ImportError) as exc:
                with self._cond:
                    self._error = str(exc)
                    self._image = None
                    self.timestamp_usec = None
                    self._cond.notify_all()
            finally:
                frames.close()
            self._stop.wait(1.0)

    def _bgr(self, frame: bytes | np.ndarray) -> np.ndarray:
        import cv2

        image = cv2.imdecode(np.frombuffer(frame, np.uint8), cv2.IMREAD_COLOR) if isinstance(frame, bytes) else frame
        if image is None or image.shape != (self.config['height'], self.config['width'], 3):
            raise RuntimeError('USB 相机帧解码失败或尺寸与采集配置不符')
        if image.shape[:2] != (self.height, self.width):
            return cv2.resize(image, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return image.copy() if image is frame else image

    def latest(self) -> np.ndarray | None:
        with self._cond:
            if self._stop.is_set() or self._image is None or time.monotonic() - self._stamp > self._stale_timeout:
                return None
            frame = self._image
        return self._bgr(frame)

    def _wait(self, timeout: float, fresh: bool) -> bytes | np.ndarray:
        with self._cond:
            after = time.monotonic() - (0.0 if fresh else self._stale_timeout)
            ready = self._cond.wait_for(
                lambda: self._stop.is_set() or self._error is not None
                or (self._image is not None and self._stamp > after),
                timeout=timeout,
            )
            if self._stop.is_set():
                raise RuntimeError('UsbCamera 已关闭')
            if self._error is not None:
                raise RuntimeError(self._error)
            if not ready or self._image is None:
                raise TimeoutError(f'等待 USB 新帧超时（{timeout:.1f}s）')
            return self._image

    def grab(self, timeout: float = 5.0, *, fresh: bool = True) -> np.ndarray:
        return self._bgr(self._wait(timeout, fresh))

    def grab_jpeg(self, timeout: float = 5.0, *, fresh: bool = True) -> bytes:
        frame = self._wait(timeout, fresh)
        if isinstance(frame, bytes) and (self.width, self.height) == (self.config['width'], self.config['height']):
            return frame
        import cv2
        ok, jpeg = cv2.imencode('.jpg', self._bgr(frame), [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not ok:
            raise RuntimeError('JPEG 编码失败')
        return jpeg.tobytes()

    def close(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        self._thread.join()

    def __enter__(self) -> 'UsbCamera':
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def grab_frame(camera: str, *, timeout: float = 5.0, config_file: str | Path | None = None,
               width: int = 0, height: int = 0) -> np.ndarray:
    with UsbCamera(camera, config_file=config_file, width=width, height=height) as cam:
        return cam.grab(timeout, fresh=False)
