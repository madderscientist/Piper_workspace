import threading
import time
from unittest.mock import patch

import cv2
import numpy as np

from usb_camera import UsbCamera
from usb_camera.server import UsbServer


def test_shared_clients_reuse_one_in_process_capture_and_release(tmp_path):
    config = tmp_path / 'usb.yaml'
    cfg = 'mode: shared\ndevice: /dev/video2\nwidth: 4\nheight: 2\n'
    config.write_text(cfg)
    frame = np.full((2, 4, 3), (7, 8, 9), np.uint8)

    def read():
        time.sleep(0.01)
        return 1234, frame

    with patch('usb_camera._core.Capture') as capture, UsbServer(0, config_file=config) as server:
        capture.return_value.read.side_effect = read
        config.write_text(cfg + f'share_port: {server.server_port}\n')
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            with UsbCamera('usb', config_file=config) as first:
                assert np.array_equal(first.grab(), frame)
                with UsbCamera('usb', config_file=config) as second:
                    assert np.array_equal(second.grab(), frame)
                    capture.assert_called_once_with('/dev/video2', '', 4, 2, 0, '')
                assert np.array_equal(first.grab(), frame)
            deadline = time.monotonic() + 2
            while not capture.return_value.close.called and time.monotonic() < deadline:
                time.sleep(0.01)
            capture.return_value.close.assert_called_once()
        finally:
            server.shutdown()
            thread.join()


def test_serial_mjpeg_passthrough_and_bgr_decode():
    pixels = np.full((12, 16, 3), (20, 50, 110), np.uint8)
    jpeg = cv2.imencode('.jpg', pixels)[1].tobytes()

    def read():
        time.sleep(0.01)
        return 1234, jpeg

    with patch('usb_camera._core.Capture') as capture:
        capture.return_value.read.side_effect = read
        with UsbCamera(dict(serial='0012', width=16, height=12, input_format='mjpeg')) as cam:
            with patch.object(cv2, 'imdecode', side_effect=AssertionError('unexpected decode')):
                assert cam.grab_jpeg() == jpeg
            assert np.allclose(cam.grab(fresh=False), pixels, atol=2)
            assert cam.timestamp_usec == 1234
        capture.assert_called_once_with('', '0012', 16, 12, 0, 'mjpeg')
        capture.return_value.close.assert_called_once()
