"""按需连接每台 USB 相机对应的共享内存采集服务。"""

from pathlib import Path
import threading
import time

import numpy as np

from .config import configure, select_cameras
from .ipc import SharedCameraClient


def discover_devices() -> list[dict[str, str]]:
    """列出可采集的 V4L2 视频节点及其 USB 序列号。"""
    from . import _core
    return _core.discover_devices()


class UsbCamera:
    """读取共享采集服务的最新帧；首次连接时自动启动该服务。"""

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
        self._image: np.ndarray | None = None
        self.timestamp_usec: int | None = None
        self._stamp = 0.0
        self._error: str | None = None
        self._thread = threading.Thread(target=self._run, daemon=True, name='usb-camera')
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                with SharedCameraClient(self.config) as stream:
                    if (stream.width, stream.height) != (self.config['width'], self.config['height']):
                        raise RuntimeError(
                            f'USB 共享服务尺寸不匹配：服务 {stream.width}x{stream.height}，'
                            f'配置 {self.config["width"]}x{self.config["height"]}'
                        )
                    next_frame = 0.0
                    while not self._stop.is_set():
                        frame = stream.read(timeout=0.25, not_before=next_frame)
                        if frame is None:
                            continue
                        now = time.monotonic()
                        next_frame = max((next_frame or now) + self._period, now)
                        with self._cond:
                            self.timestamp_usec, self._image = frame
                            self._stamp, self._error = now, None
                            self._cond.notify_all()
            except (OSError, RuntimeError, TimeoutError, ValueError, ImportError) as exc:
                with self._cond:
                    self._error = str(exc)
                    self._image = None
                    self.timestamp_usec = None
                    self._cond.notify_all()
                self._stop.wait(1.0)

    def _bgr(self, frame: np.ndarray) -> np.ndarray:
        if frame.shape[:2] == (self.height, self.width):
            return frame.copy()
        import cv2
        return cv2.resize(frame, (self.width, self.height), interpolation=cv2.INTER_AREA)

    def latest(self) -> np.ndarray | None:
        with self._cond:
            if self._stop.is_set() or self._image is None or time.monotonic() - self._stamp > self._stale_timeout:
                return None
            frame = self._image
        return self._bgr(frame)

    def _wait(self, timeout: float, fresh: bool) -> np.ndarray:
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
        import cv2
        ok, jpeg = cv2.imencode(
            '.jpg', self.grab(timeout=timeout, fresh=fresh), [cv2.IMWRITE_JPEG_QUALITY, 75],
        )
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
