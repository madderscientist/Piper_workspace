"""HTTP MJPEG preview frontend for the per-camera shared-memory service."""

import argparse
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import threading
from urllib.parse import quote, urlsplit

import cv2

from .camera import UsbCamera
from .config import select_cameras


class _Handler(BaseHTTPRequestHandler):
    server: 'UsbServer'

    def do_GET(self) -> None:
        if self.path == '/':
            self.send_response(200)
            self.send_header('Content-Type', 'text/html; charset=utf-8')
            self.end_headers()
            self.wfile.write(self.server.page)
            return
        cfg = self.server.routes.get(urlsplit(self.path).path)
        if cfg is None:
            self.send_error(404)
            return
        with UsbCamera(cfg) as camera:
            try:
                frame = camera.grab_jpeg(fresh=False)
            except (RuntimeError, TimeoutError, cv2.error) as exc:
                self.log_error('%s', exc)
                self.send_error(503)
                return
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            while not self.server.stopped.is_set():
                try:
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n'
                                     + f'Content-Length: {len(frame)}\r\n\r\n'.encode('ascii')
                                     + frame + b'\r\n')
                    frame = camera.grab_jpeg()
                except (BrokenPipeError, ConnectionResetError):
                    return
                except (RuntimeError, TimeoutError, cv2.error) as exc:
                    self.log_error('%s', exc)
                    return


class UsbServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, *, camera: str = '', config_file: str | Path | None = None,
                 host: str = '127.0.0.1'):
        self.stopped = threading.Event()
        self.routes = {}
        page = ['<!doctype html><meta charset="utf-8"><title>USB 相机</title>']
        for cfg in select_cameras(camera, config_file):
            path = f"/preview/{quote(cfg['name'], safe='')}.mjpg"
            self.routes[path] = cfg
            label = escape(cfg.get('label', cfg['name']))
            page.append(f'<h2>{label}</h2><img style="max-width:100%" src="{path}" alt="{label}">')
        self.page = ''.join(page).encode('utf-8')
        super().__init__((host, port), _Handler)

    def server_close(self) -> None:
        self.stopped.set()
        super().server_close()


def _run(default_port: int) -> None:
    parser = argparse.ArgumentParser(description='USB 相机 HTTP MJPEG 预览')
    parser.add_argument('--camera', default='', help='相机名，默认所有已配置的 USB 相机')
    parser.add_argument('--config-file', type=Path)
    parser.add_argument('--port', type=int, default=default_port)
    parser.add_argument('--host', default='127.0.0.1')
    args = parser.parse_args()
    with UsbServer(args.port, camera=args.camera, config_file=args.config_file, host=args.host) as server:
        print(f'USB 相机服务：http://{args.host}:{server.server_port}（按需采集）', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def serve() -> None:
    _run(8010)


def preview() -> None:
    _run(8011)


if __name__ == '__main__':
    _run(8010)
