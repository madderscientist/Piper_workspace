"""RTSP 相机按需拉流 MJPEG 网页预览。"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

import cv2

from .camera import FrameReader, RtspCamera
from .config import probe_size, select_cameras

_PAGE = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RTSP 相机预览</title>
<style>
  body { margin: 0; padding: 18px; background: #101216; color: #e5e7eb; font-family: system-ui, sans-serif; }
  header { display: flex; align-items: baseline; gap: 14px; margin-bottom: 16px; }
  h1 { margin: 0; font-size: 18px; }
  .hint { color: #9ca3af; font-size: 13px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }
  .card { background: #181b22; border: 1px solid #282d37; border-radius: 10px; overflow: hidden; }
  .head { display: flex; align-items: center; gap: 10px; padding: 10px 14px; border-bottom: 1px solid #242933; }
  .title { font-weight: 600; font-size: 14px; }
  .grow { flex: 1; }
  select { background: #101216; color: #e5e7eb; border: 1px solid #374151; border-radius: 6px; padding: 4px 8px; }
  .status { font-size: 12px; color: #9ca3af; padding: 8px 14px; }
  img { display: block; width: 100%; background: #090a0d; min-height: 240px; object-fit: contain; }
</style>
</head>
<body>
<header>
  <h1>RTSP 相机实时预览</h1>
  <span class="hint">按需采集：最后一个客户端断开后自动释放相机</span>
</header>
<div id="grid" class="grid"></div>
<script>
const DEFAULT_STREAM = __DEFAULT_STREAM__;
const CAMERAS = __CAMERAS__;
const grid = document.getElementById('grid');

CAMERAS.forEach((cam) => {
  const card = document.createElement('div');
  card.className = 'card';
  card.innerHTML = `
    <div class="head">
      <span class="title">${cam.label} (${cam.name} · ${cam.ip || 'RTSP'})</span>
      <span class="grow"></span>
      <select data-cam="${cam.name}"></select>
    </div>
    <img id="img-${cam.name}" alt="${cam.label}">
    <div class="status" id="st-${cam.name}">连接中…</div>`;
  grid.appendChild(card);
  const sel = card.querySelector('select');
  for (const p of cam.profiles) {
    sel.add(new Option(`${p.width}×${p.height} (${p.name})`, p.name));
  }
  if (cam.profiles.length === 1) sel.disabled = true;
  else sel.value = DEFAULT_STREAM || cam.default_stream;
  const img = card.querySelector('img');
  const bind = () => {
    img.src = `/video_feed?camera=${encodeURIComponent(cam.name)}&stream=${encodeURIComponent(sel.value)}&t=${Date.now()}`;
  };
  sel.onchange = bind;
  bind();
});

async function poll() {
  try {
    const res = await fetch('/status');
    const data = await res.json();
    (data.cameras || []).forEach((item) => {
      const el = document.getElementById('st-' + item.name);
      if (el) el.textContent = item.message;
    });
  } catch (_) {}
}
setInterval(poll, 2000);
poll();
</script>
</body>
</html>
"""


def connected(sock: socket.socket) -> bool:
    """检测浏览器对端连接是否仍在（无新帧期间靠它及时感知页面关闭）。"""
    try:
        return sock.recv(1, socket.MSG_DONTWAIT | socket.MSG_PEEK) != b''
    except BlockingIOError:
        return True
    except OSError:
        return False


class _PreviewSlot:
    """有客户端连接时才拉流，连接归零自动停流。"""

    def __init__(
        self,
        entry: dict[str, Any],
        *,
        default_stream: str = '',
        jpeg_quality: int = 75,
        reader_cls: type[FrameReader] = FrameReader,
        probe_fn=probe_size,
    ) -> None:
        self.entry = entry
        self.name = str(entry['name'])
        self.ip = str(entry.get('ip', ''))
        self._jpeg_params = [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality]
        self._reader_cls = reader_cls
        self._probe_fn = probe_fn

        self._lock = threading.Lock()
        self._stopping = threading.Event()
        self._viewers = 0
        self._stream = (entry['profiles'][0]['name'] if len(entry['profiles']) == 1
                        else default_stream or entry['default_stream'])
        self._camera: RtspCamera | None = None
        self._jpeg: tuple[float, bytes] | None = None
        self._error: str | None = None

    @property
    def stopping(self) -> bool:
        return self._stopping.is_set()

    def add_viewer(self, stream: str = '') -> None:
        with self._lock:
            self._viewers += 1
            if stream != self._stream and any(p['name'] == stream for p in self.entry['profiles']):
                self._disconnect()
                self._stream = stream

    def remove_viewer(self) -> None:
        with self._lock:
            self._viewers -= 1
            if not self._viewers:
                self._disconnect()

    def wait_jpeg(self, after: float, timeout: float = 1.0) -> tuple[float, bytes] | None:
        with self._lock:
            if self.stopping:
                return None
            if self._camera is None:
                try:
                    self._camera = RtspCamera(self.entry, stream=self._stream,
                                              reader_cls=self._reader_cls, probe_fn=self._probe_fn)
                    self._error = None
                except (OSError, ValueError, RuntimeError) as exc:
                    self._error = str(exc)
            camera = self._camera
        if camera is None:
            self._stopping.wait(timeout)
            return None
        frame = camera.wait_frame(after, timeout)
        if frame is None:
            return None
        stamp, image = frame
        with self._lock:
            if camera is not self._camera:
                return None
            # 多个浏览器共享一次编码；慢连接直接跳到最新帧。
            if self._jpeg is None or self._jpeg[0] < stamp:
                ok, jpeg = cv2.imencode('.jpg', image, self._jpeg_params)
                if not ok:
                    raise RuntimeError(f'{self.name} JPEG 编码失败')
                self._jpeg = stamp, jpeg.tobytes()
            return self._jpeg

    def status(self) -> dict[str, Any]:
        with self._lock:
            camera, stream = self._camera, self._stream
            base = {'name': self.name, 'ip': self.ip, 'viewers': self._viewers}
            if self._error is not None:
                return {**base, 'state': 'error', 'message': f'异常：{self._error}'}
            if camera is None:
                return {**base, 'state': 'idle', 'message': '空闲：未拉流'}
            age = camera.frame_age()
            timing = '等待首帧' if age is None else f'最近一帧 {age:.1f}s 前'
            return {
                **base, 'state': 'streaming', 'stream': stream,
                'width': camera.width, 'height': camera.height,
                'message': f'{stream} · {camera.width}×{camera.height} · {timing}（观众 {self._viewers}）',
            }

    def _disconnect(self) -> None:
        if self._camera is not None:
            self._camera.close()
            self._camera = None
        self._jpeg = None
        self._error = None

    def close(self) -> None:
        self._stopping.set()
        with self._lock:
            self._disconnect()


class _Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        pass

    def do_GET(self) -> None:  # noqa: N802
        srv: PreviewServer = self.server  # type: ignore[assignment]
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == '/video_feed':
            cam = (query.get('camera') or [''])[0]
            stream = (query.get('stream') or [''])[0]
            slot = srv.resolve_slot(cam)
            if slot is None:
                self.send_error(404)
                return
            self._stream(slot, stream)
        elif parsed.path == '/status':
            cameras = [slot.status() for slot in srv.slots.values()]
            payload = {
                'cameras': cameras,
                'message': ' | '.join(f"{c['name']}: {c['message']}" for c in cameras),
            }
            self._send('application/json; charset=utf-8',
                       json.dumps(payload, ensure_ascii=False).encode('utf-8'))
        elif parsed.path in ('/', '/index.html'):
            self._send('text/html; charset=utf-8', srv.page_html)
        else:
            self.send_error(404)

    def _send(self, content_type: str, body: bytes) -> None:
        self.send_response(200)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        try:
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _stream(self, slot: _PreviewSlot, stream: str) -> None:
        self.send_response(200)
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
        self.end_headers()
        slot.add_viewer(stream)
        stamp = 0.0
        try:
            while not slot.stopping:
                frame = slot.wait_jpeg(stamp)
                if frame is None:
                    if not connected(self.connection):
                        break
                    continue
                stamp, data = frame
                self.wfile.write(
                    b'--frame\r\nContent-Type: image/jpeg\r\n'
                    + f'Content-Length: {len(data)}\r\n\r\n'.encode('ascii')
                    + data + b'\r\n'
                )
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            slot.remove_viewer()


class PreviewServer(ThreadingHTTPServer):
    """按需拉流的 RTSP 相机 MJPEG 预览服务器。"""

    daemon_threads = True

    def __init__(
        self,
        port: int = 8010,
        *,
        host: str = '0.0.0.0',
        camera: str = '',
        stream: str = '',
        jpeg_quality: int = 75,
        config_file: str | Path | None = None,
        reader_cls: type[FrameReader] = FrameReader,
        probe_fn=probe_size,
    ) -> None:
        selected = select_cameras(camera, config_file)
        self.slots: dict[str, _PreviewSlot] = {
            entry['name']: _PreviewSlot(
                entry,
                default_stream=stream,
                jpeg_quality=jpeg_quality,
                reader_cls=reader_cls,
                probe_fn=probe_fn,
            )
            for entry in selected
        }
        cam_meta = [
            {'name': e['name'], 'label': e.get('label', e['name']), 'ip': e.get('ip', ''),
             'default_stream': e['default_stream'],
             'profiles': [{'name': p['name'], 'width': p['width'], 'height': p['height']}
                          for p in e['profiles']]}
            for e in selected
        ]
        html = (
            _PAGE.replace('__DEFAULT_STREAM__', json.dumps(stream))
            .replace('__CAMERAS__', json.dumps(cam_meta, ensure_ascii=False))
        )
        self.page_html = html.encode('utf-8')
        super().__init__((host, port), _Handler)
        self._thread = threading.Thread(
            target=self.serve_forever, daemon=True, name='rtsp-camera-preview')
        self._thread.start()

    def resolve_slot(self, selector: str) -> _PreviewSlot | None:
        if not selector:
            return next(iter(self.slots.values()), None)
        if selector in self.slots:
            return self.slots[selector]
        low = selector.strip().lower().strip('/')
        for slot in self.slots.values():
            aliases = {a.lower().strip('/') for a in slot.entry.get('aliases', ())}
            if low in aliases or low in {slot.name.lower(), slot.ip.lower(), slot.entry.get('arm')}:
                return slot
        return None

    def stop(self) -> None:
        for slot in self.slots.values():
            slot.close()
        self.shutdown()
        self.server_close()


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description='RTSP 相机按需拉流网页预览（默认全部）')
    parser.add_argument('--camera', default='', help='可选：臂名、设备名、别名或 IP')
    parser.add_argument('--stream', default='',
                        help='默认码流档位；单档相机始终使用其唯一档位')
    parser.add_argument('--port', type=int, default=8010)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--jpeg-quality', type=int, default=75)
    parser.add_argument('--config-file', default='')
    args = parser.parse_args(argv)

    server = PreviewServer(
        args.port,
        host=args.host,
        camera=args.camera,
        stream=args.stream,
        jpeg_quality=args.jpeg_quality,
        config_file=args.config_file or None,
    )
    names = ', '.join(server.slots)
    print(f'RTSP 相机预览已就绪: http://127.0.0.1:{server.server_port}  [{names}]（按需采集）', flush=True)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()


if __name__ == '__main__':
    main()
