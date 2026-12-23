"""通过 FFmpeg 按需抓拍或持续读取 RTSP 码流。"""

from __future__ import annotations

import logging
from pathlib import Path
import subprocess
import threading
import time
from typing import Callable

import numpy as np

from .config import STREAM_SIZES, input_args, probe_size, resolve_stream, select_cameras, stream_key

_RTSP_PREFIXES = ('rtsp://', 'rtsps://')


def resolve_stream_url(
    camera: str | dict,
    stream: str = '',
    config_file: str | Path | None = None,
) -> tuple[str, tuple[int, int] | None]:
    if isinstance(camera, dict):
        return resolve_stream(camera, stream)
    if camera.startswith(_RTSP_PREFIXES):
        key = stream_key(camera.rstrip('/').rsplit('/', 1)[-1])
        return camera, STREAM_SIZES.get(key)
    return resolve_stream(select_cameras(camera, config_file)[0], stream)


def ffmpeg_command(
    url: str,
    fps: int = 0,
    scale: tuple[int, int] | None = None,
    *,
    snapshot: bool = False,
) -> list[str]:
    """FFmpeg 完成限帧和缩放；抓拍输出自带尺寸的 PPM，连续取图输出裸 BGR。"""
    filters = []
    if fps > 0:
        filters.append(f'fps={fps}')
    if scale is not None:
        filters.append(f'scale={scale[0]}:{scale[1]}:flags=area')
    command = ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-nostdin', *input_args(url)]
    if filters:
        command += ['-vf', ','.join(filters)]
    if snapshot:
        return command + ['-frames:v', '1', '-f', 'image2pipe', '-vcodec', 'ppm', '-']
    return command + ['-f', 'rawvideo', '-pix_fmt', 'bgr24', '-']


def grab_frame(
    camera: str,
    *,
    stream: str = '',
    width: int = 0,
    height: int = 0,
    timeout: float = 10.0,
    config_file: str | Path | None = None,
) -> np.ndarray:
    """临时连接相机抓拍单帧并立即断开，返回 BGR uint8 (H, W, 3)。"""
    import cv2

    url, size = resolve_stream_url(camera, stream, config_file)
    scale = None if camera.startswith(_RTSP_PREFIXES) else size
    if width or height:
        scale = (width or -2, height or -2)
    command = ffmpeg_command(url, scale=scale, snapshot=True)
    try:
        proc = subprocess.run(command, capture_output=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        # 原始异常包含带认证信息的完整命令行。
        raise subprocess.TimeoutExpired('ffmpeg', timeout) from None
    if proc.returncode != 0:
        err = proc.stderr.decode('utf-8', errors='replace').strip()
        raise RuntimeError(f'RTSP 单帧抓拍失败：{err.replace(url, "[RTSP]") or proc.returncode}')
    data = np.frombuffer(proc.stdout, np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None
    if image is None:
        raise RuntimeError('FFmpeg 未返回有效的单帧图像')
    return image


class FrameReader:
    """从单个 FFmpeg 进程读取完整帧，EOF 时丢弃尾部残帧。"""

    def __init__(self, command: list[str], width: int, height: int,
                 on_frame: Callable[[bytes, int, int], None]) -> None:
        self._process = subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._thread = threading.Thread(
            target=self._pump, args=(width, height, on_frame), daemon=True, name='rtsp-reader')
        self._thread.start()

    def alive(self) -> bool:
        return self._thread.is_alive() and self._process.poll() is None

    def _pump(self, width: int, height: int, on_frame: Callable[[bytes, int, int], None]) -> None:
        stdout = self._process.stdout
        assert stdout is not None
        size = width * height * 3
        with stdout:
            while len(raw := stdout.read(size)) == size:
                on_frame(raw, width, height)

    def stop(self) -> None:
        self._process.kill()
        self._process.wait()
        self._thread.join()


class RtspCamera:
    """常驻 RTSP 读帧器，缓存最新帧并自动重连。"""

    def __init__(
        self,
        camera: str | dict,
        *,
        stream: str = '',
        fps: int = 0,
        width: int = 0,
        height: int = 0,
        stale_timeout_s: float = 5.0,
        config_file: str | Path | None = None,
        probe_fn=probe_size,
        reader_cls: type[FrameReader] = FrameReader,
    ) -> None:
        self.url, output = resolve_stream_url(camera, stream, config_file)
        self._reader_cls = reader_cls
        self._stale_timeout = stale_timeout_s
        if width <= 0 or height <= 0:
            output = output or probe_fn(self.url)
            if output is None:
                raise RuntimeError('无法探测 RTSP 分辨率')
            w, h = output
            if width > 0:
                height = max(2, round(h * width / w / 2) * 2)
            elif height > 0:
                width = max(2, round(w * height / h / 2) * 2)
            else:
                width, height = output
        self.width, self.height = width, height
        self._command = ffmpeg_command(self.url, fps=fps, scale=(width, height))
        self._cond = threading.Condition()
        self._open_lock = threading.Lock()
        self._frame: np.ndarray | None = None
        self._stamp = 0.0
        self._closed = threading.Event()
        self._reader: FrameReader | None = None
        self.open()
        self._watchdog = threading.Thread(
            target=self._supervise, daemon=True, name='rtsp-camera-watchdog')
        self._watchdog.start()

    def open(self) -> None:
        with self._open_lock:
            old = self._reader
            if self._closed.is_set() or (old is not None and old.alive()
                                         and time.monotonic() - self._stamp <= self._stale_timeout):
                return
            if old is not None:
                old.stop()
                self._reader = None
            with self._cond:
                if self._closed.is_set():
                    return
                self._stamp = time.monotonic()
                self._frame = None
            self._reader = self._reader_cls(self._command, self.width, self.height, self._on_frame)

    def _supervise(self) -> None:
        while not self._closed.wait(1.0):
            try:
                self.open()
            except OSError as exc:
                logging.getLogger(__name__).warning('RTSP 重连失败：%s', exc)

    def _on_frame(self, raw: bytes, width: int, height: int) -> None:
        with self._cond:
            self._frame = np.frombuffer(raw, np.uint8).reshape(height, width, 3)
            self._stamp = time.monotonic()
            self._cond.notify_all()

    def frame_age(self) -> float | None:
        with self._cond:
            return None if self._frame is None else time.monotonic() - self._stamp

    def wait_frame(self, after: float, timeout: float) -> tuple[float, np.ndarray] | None:
        """按单调时钟等待 after 之后的有效帧；返回只读视图，不复制像素。"""
        with self._cond:
            ready = self._cond.wait_for(
                lambda: self._closed.is_set() or (
                    self._frame is not None and self._stamp > after
                    and time.monotonic() - self._stamp <= self._stale_timeout),
                timeout=timeout,
            )
            if not ready or self._closed.is_set() or self._frame is None:
                return None
            return self._stamp, self._frame

    def grab(self, timeout: float = 5.0, *, fresh: bool = True) -> np.ndarray:
        frame = self.wait_frame(time.monotonic() if fresh else 0.0, timeout)
        if frame is not None:
            return frame[1].copy()
        if self._closed.is_set():
            raise RuntimeError('RtspCamera 已关闭')
        raise TimeoutError(f'等待 RTSP 新帧超时（{timeout:.1f}s）')

    def latest(self) -> np.ndarray | None:
        frame = self.wait_frame(0.0, 0.0)
        return frame[1].copy() if frame is not None else None

    def close(self) -> None:
        with self._cond:
            self._closed.set()
            self._cond.notify_all()
        with self._open_lock:
            if self._reader is not None:
                self._reader.stop()
                self._reader = None
        self._watchdog.join()

    def __enter__(self) -> 'RtspCamera':
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
