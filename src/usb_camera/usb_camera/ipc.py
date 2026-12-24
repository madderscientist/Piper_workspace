"""Per-camera shared-memory transport with Unix-socket client lifetime tracking."""

from __future__ import annotations

import fcntl
import hashlib
import json
import mmap
import os
from pathlib import Path
import select
import socket
import struct
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np


_HEADER = struct.Struct('<QQIQ')
_READY = struct.Struct('<4sII')
_BUFFERS = 3
_STARTUP_TIMEOUT = 8.0


def _open_capture(cfg: dict[str, Any]):
    from ._core import Capture

    return Capture(
        str(cfg.get('device') or ''), str(cfg.get('serial') or ''),
        int(cfg['width']), int(cfg['height']), float(cfg.get('fps') or 0),
        cfg.get('input_format') or '',
    )


def _identity(cfg: dict[str, Any]) -> str:
    device = cfg.get('device')
    physical = f'device:{os.path.realpath(device)}' if device else f'serial:{cfg["serial"]}'
    return hashlib.sha256(physical.encode()).hexdigest()[:20]


def _paths(cfg: dict[str, Any], key: str | None = None) -> tuple[Path, Path, Path, Path]:
    uid = os.getuid()
    key = key or _identity(cfg)
    base = Path(os.environ.get('XDG_RUNTIME_DIR') or f'/run/user/{uid}')
    runtime = base / 'piper-usb-camera'
    if not base.is_dir() or len(os.fsencode(runtime / f'{key}.sock')) > 107:
        runtime = Path(f'/dev/shm/piper-usb-camera-{uid}')
    runtime.mkdir(mode=0o700, exist_ok=True)
    stat = runtime.lstat()
    if not runtime.is_dir() or runtime.is_symlink() or stat.st_uid != uid or stat.st_mode & 0o077:
        raise PermissionError(f'USB 共享相机目录必须归当前用户独占：{runtime}')
    return runtime, runtime / f'{key}.sock', runtime / f'{key}.bgr', runtime / f'{key}.lock'


def _connect(sock_path: Path) -> tuple[socket.socket, int, int] | None:
    client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    client.settimeout(0.5)
    try:
        client.connect(str(sock_path))
        raw = _recv_exact(client, _READY.size)
        magic, width, height = _READY.unpack(raw)
        if magic != b'CAM1' or width <= 0 or height <= 0:
            raise RuntimeError('USB 共享相机服务握手无效')
        client.setblocking(False)
        return client, width, height
    except (ConnectionError, FileNotFoundError):
        client.close()
        return None
    except BaseException:
        client.close()
        raise


def _recv_exact(sock: socket.socket, length: int) -> bytes:
    chunks = bytearray()
    while len(chunks) < length:
        part = sock.recv(length - len(chunks))
        if not part:
            raise ConnectionError('USB 共享相机服务在握手期间断开')
        chunks.extend(part)
    return bytes(chunks)


def _connect_or_start(cfg: dict[str, Any]) -> tuple[socket.socket, int, int, Path]:
    runtime, sock_path, data_path, lock_path = _paths(cfg)
    log_path = runtime / f'{lock_path.stem}.log'
    deadline = time.monotonic() + _STARTUP_TIMEOUT
    process = None
    with lock_path.open('ab') as owner:
        while time.monotonic() < deadline:
            active = _connect(sock_path)
            if active is not None:
                if process is not None:
                    threading.Thread(target=process.wait, daemon=True).start()
                return *active, data_path
            if process is not None:
                if process.poll() is not None:
                    break
            else:
                try:
                    fcntl.flock(owner, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass
                else:
                    # The child inherits this lock until it has released the device and IPC paths.
                    sock_path.unlink(missing_ok=True)
                    data_path.unlink(missing_ok=True)
                    with log_path.open('wb') as log:
                        process = subprocess.Popen(
                            [sys.executable, '-m', 'usb_camera.ipc_service', '--key', lock_path.stem, '--config',
                             json.dumps(cfg, default=str, separators=(',', ':'))],
                            stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True, pass_fds=(owner.fileno(),),
                        )
            time.sleep(0.05)
    detail = log_path.read_text(encoding='utf-8', errors='replace')[-2000:].strip() if log_path.exists() else ''
    raise RuntimeError(
        f'USB 共享相机服务未启动（{cfg.get("name") or cfg.get("device") or cfg.get("serial")}）'
        + (f': {detail}' if detail else '')
    )


class SharedCameraClient:
    """Keep the per-camera acquisition service alive while this client is connected."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self._socket, self.width, self.height, data_path = _connect_or_start(cfg)
        self._size = _HEADER.size + self.width * self.height * 3 * _BUFFERS
        self._fd = -1
        try:
            self._fd = os.open(data_path, os.O_RDONLY)
            self._map = mmap.mmap(self._fd, self._size, access=mmap.ACCESS_READ)
        except BaseException:
            if self._fd >= 0:
                os.close(self._fd)
            self._socket.close()
            raise
        self._last_sequence = 0

    def read(self, timeout: float, *, not_before: float = 0.0) -> tuple[int, np.ndarray] | None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            readable, _, _ = select.select([self._socket], [], [], max(0, deadline - time.monotonic()))
            if not readable:
                return None
            try:
                if not self._socket.recv(4096):
                    raise ConnectionError('USB 共享相机服务已退出')
            except BlockingIOError:
                continue
            if time.monotonic() < not_before:
                continue
            header = _HEADER.unpack_from(self._map)
            sequence, timestamp_usec, active, end_sequence = header
            if sequence > self._last_sequence and sequence == end_sequence and sequence % 2 == 0 and active < _BUFFERS:
                offset = _HEADER.size + active * self.width * self.height * 3
                image = np.ndarray(
                    (self.height, self.width, 3), dtype=np.uint8, buffer=self._map, offset=offset,
                ).copy()
                if _HEADER.unpack_from(self._map) == header:
                    self._last_sequence = sequence
                    return timestamp_usec, image
        return None

    def close(self) -> None:
        self._map.close()
        os.close(self._fd)
        self._socket.close()

    def __enter__(self) -> 'SharedCameraClient':
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


class SharedCameraService:
    """Publish the latest camera frame and stop after the final reader leaves."""

    def __init__(self, cfg: dict[str, Any], *, key: str, idle_timeout: float = 1.0) -> None:
        self.idle_timeout = idle_timeout
        self.width, self.height = int(cfg['width']), int(cfg['height'])
        _, self.socket_path, self.data_path, _ = _paths(cfg, key)
        self.capture = _open_capture(cfg)
        self._fd = os.open(self.data_path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        self._size = _HEADER.size + self.width * self.height * 3 * _BUFFERS
        os.ftruncate(self._fd, self._size)
        self._map = mmap.mmap(self._fd, self._size)
        self._server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._server.bind(str(self.socket_path))
        os.chmod(self.socket_path, 0o600)
        self._server.listen()
        self._server.setblocking(False)
        self._clients: set[socket.socket] = set()
        self._sequence = 0

    def _accept(self) -> None:
        while True:
            try:
                client, _ = self._server.accept()
            except BlockingIOError:
                return
            client.setblocking(False)
            try:
                client.sendall(_READY.pack(b'CAM1', self.width, self.height))
            except OSError:
                client.close()
            else:
                self._clients.add(client)

    def _drop_closed_clients(self) -> None:
        for client in tuple(self._clients):
            try:
                if client.recv(4096):
                    continue
            except BlockingIOError:
                continue
            except OSError:
                pass
            client.close()
            self._clients.remove(client)

    def _notify(self) -> None:
        for client in tuple(self._clients):
            try:
                client.send(b'\x01')
            except BlockingIOError:
                pass
            except OSError:
                client.close()
                self._clients.remove(client)

    def _publish(self, timestamp_usec: int, image: np.ndarray) -> None:
        if image.shape != (self.height, self.width, 3) or image.dtype != np.uint8:
            raise RuntimeError(f'USB 相机帧尺寸异常：{image.shape} {image.dtype}')
        active = (self._sequence // 2 + 1) % _BUFFERS
        offset = _HEADER.size + active * image.nbytes
        next_sequence = self._sequence + 2
        struct.pack_into('<Q', self._map, 0, next_sequence - 1)
        self._map[offset:offset + image.nbytes] = memoryview(image).cast('B')
        struct.pack_into('<QI', self._map, 8, int(timestamp_usec), active)
        struct.pack_into('<Q', self._map, 20, next_sequence)
        struct.pack_into('<Q', self._map, 0, next_sequence)
        self._sequence = next_sequence

    def run(self) -> None:
        import cv2

        empty_since = None
        connected_once = False
        startup_deadline = time.monotonic() + _STARTUP_TIMEOUT
        try:
            while True:
                self._accept()
                self._drop_closed_clients()
                if self._clients:
                    connected_once = True
                    empty_since = None
                    frame = self.capture.read()
                    if frame is None:
                        continue
                    timestamp, pixels = frame
                    if isinstance(pixels, bytes):
                        pixels = cv2.imdecode(np.frombuffer(pixels, np.uint8), cv2.IMREAD_COLOR)
                        if pixels is None:
                            raise RuntimeError('USB 相机 MJPEG 解码失败')
                    self._publish(timestamp, pixels)
                    self._notify()
                else:
                    if connected_once:
                        empty_since = empty_since or time.monotonic()
                        if time.monotonic() - empty_since >= self.idle_timeout:
                            return
                    elif time.monotonic() >= startup_deadline:
                        return
                    self.capture.read()
        finally:
            self.close()

    def close(self) -> None:
        for client in self._clients:
            client.close()
        self._clients.clear()
        self._server.close()
        self.capture.close()
        self._map.close()
        os.close(self._fd)
        self.socket_path.unlink(missing_ok=True)
        self.data_path.unlink(missing_ok=True)
