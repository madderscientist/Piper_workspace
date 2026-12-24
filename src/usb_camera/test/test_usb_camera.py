import subprocess
import time

import cv2
import numpy as np

from usb_camera import UsbCamera
from usb_camera.ipc import SharedCameraClient, _paths


def test_usb_camera_autostarts_shared_service_and_releases_after_last_client(monkeypatch, tmp_path):
    runtime = tmp_path.parent / 'ipc'
    runtime.mkdir(exist_ok=True)
    monkeypatch.setenv('XDG_RUNTIME_DIR', str(runtime))
    pixels = np.full((12, 16, 3), (20, 50, 110), np.uint8)
    device = tmp_path / 'video'
    alias = tmp_path / 'by-id'
    alias.symlink_to(device)
    cfg = {
        'name': 'ipc-test-camera',
        'device': str(device),
        'width': 16,
        'height': 12,
        'input_format': 'mjpeg',
        'mode': 'direct',
        'share_port': 18010,
    }
    processes = []
    popen = subprocess.Popen
    fake_capture = """
import runpy
import sys
import time
import cv2
import numpy as np
from usb_camera import ipc

class Capture:
    timestamp = 1233

    def read(self):
        time.sleep(0.01)
        self.timestamp += 1
        return self.timestamp, jpeg

    def close(self):
        pass

jpeg = cv2.imencode('.jpg', np.full((12, 16, 3), (20, 50, 110), np.uint8))[1].tobytes()
ipc._open_capture = lambda cfg: Capture()
runpy.run_module('usb_camera.ipc_service', run_name='__main__')
"""

    def spawn(args, **kwargs):
        process = popen([args[0], '-c', fake_capture, *args[3:]], **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr('usb_camera.ipc.subprocess.Popen', spawn)

    first = UsbCamera(cfg, width=8)
    try:
        assert 'mode' not in first.config and 'share_port' not in first.config
        image = first.grab(timeout=3)
        assert image.shape == (6, 8, 3)
        assert np.allclose(image, cv2.resize(pixels, (8, 6)), atol=3)
        assert first.timestamp_usec >= 1234
        assert cv2.imdecode(np.frombuffer(first.grab_jpeg(), np.uint8), cv2.IMREAD_COLOR).shape == (6, 8, 3)

        with SharedCameraClient({**cfg, 'device': str(alias)}) as second:
            stamp, image = second.read(timeout=3)
            assert image.shape == (12, 16, 3)
            assert len(processes) == 1
            first.close()
            # Leave notifications queued and exercise the other direction independently.
            second._socket.sendall(b'\x01')
            time.sleep(0.1)
            resume = time.monotonic() + 0.05
            later, _ = second.read(timeout=3, not_before=resume)
            assert time.monotonic() >= resume and later > stamp + 1
            assert processes[0].poll() is None
    finally:
        first.close()

    assert processes[0].wait(timeout=3) == 0
    _, sock_path, data_path, _ = _paths(cfg)
    assert not sock_path.exists() and not data_path.exists()
