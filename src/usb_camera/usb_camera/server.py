"""按需采集：每台 USB 设备只开一路，供网页预览及本机原始 BGR 客户端复用。"""

import argparse
from contextlib import contextmanager
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from urllib.parse import quote, urlsplit

import cv2

from .camera import UsbCamera
from .config import select_cameras, shared_path


class _Slot:
    def __init__(self, cfg: dict):
        self.config = cfg
        self.lock = threading.Lock()
        self.camera: UsbCamera | None = None
        self.clients = 0

    @contextmanager
    def acquire(self):
        with self.lock:
            if self.camera is None:
                self.camera = UsbCamera(self.config)
            camera = self.camera
            self.clients += 1
        try:
            yield camera
        finally:
            with self.lock:
                self.clients -= 1
                if not self.clients:
                    camera.close()
                    self.camera = None


class _Handler(BaseHTTPRequestHandler):
    server: 'UsbServer'

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(self.server.page)
            return
        stream = self.server.routes.get(path)
        if stream is None:
            self.send_error(404)
            return
        slot, raw = stream
        with slot.acquire() as camera:
            grab = camera.grab if raw else camera.grab_jpeg
            try:
                frame = grab(fresh=False)
            except (RuntimeError, TimeoutError, cv2.error) as exc:
                self.log_error('%s', exc)
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'application/octet-stream' if raw
                             else 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            while not self.server.stopped.is_set():
                try:
                    if raw:
                        self.wfile.write(memoryview(frame).cast('B'))
                    else:
                        self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n'
                                         + f'Content-Length: {len(frame)}\r\n\r\n'.encode('ascii')
                                         + frame + b'\r\n')
                    frame = grab()
                except (BrokenPipeError, ConnectionResetError):
                    return
                except (RuntimeError, TimeoutError, cv2.error) as exc:
                    self.log_error('%s', exc)
                    return


class UsbServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, *, camera: str = '', config_file: str | Path | None = None,
                 share: bool = True, host: str = '127.0.0.1'):
        self.stopped = threading.Event()
        self.routes: dict[str, tuple[_Slot, bool]] = {}
        page = ['<!doctype html><meta charset="utf-8"><title>USB 相机</title>']
        for cfg in select_cameras(camera, config_file):
            slot = _Slot({**cfg, 'mode': 'direct'} if share else cfg)
            path = f"/preview/{quote(cfg['name'], safe='')}.mjpg"
            self.routes[path] = slot, False
            if share:
                self.routes[shared_path(cfg)] = slot, True
            label = escape(cfg.get('label', cfg['name']))
            page.append(f'<h2>{label}</h2><img style="max-width:100%" src="{path}" alt="{label}">')
        self.page = ''.join(page).encode('utf-8')
        super().__init__((host, port), _Handler)

    def server_close(self) -> None:
        self.stopped.set()
        super().server_close()
        for slot, raw in self.routes.values():
            if not raw:
                with slot.lock:
                    if slot.camera is not None:
                        slot.camera.close()


def _run(share: bool) -> None:
    parser = argparse.ArgumentParser(description='USB 相机本机共享与预览' if share else 'USB 相机预览')
    parser.add_argument('--camera', default='', help='相机名，默认所有已配置的 USB 相机')
    parser.add_argument('--config-file', type=Path)
    parser.add_argument('--port', type=int, default=8010 if share else 8011)
    parser.add_argument('--host', default='127.0.0.1')
    args = parser.parse_args()
    with UsbServer(args.port, camera=args.camera, config_file=args.config_file,
                   host=args.host, share=share) as server:
        print(f'USB 相机服务：http://{args.host}:{server.server_port}（按需采集）', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def serve() -> None:
    _run(True)


def preview() -> None:
    _run(False)
