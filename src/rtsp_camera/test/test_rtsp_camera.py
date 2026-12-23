import json
import subprocess
import time
from unittest.mock import Mock, patch
from urllib.request import urlopen

import cv2
import numpy as np

from rtsp_camera.preview import PreviewServer
from rtsp_camera import RtspCamera, grab_frame, resolve_stream_url, routes, select_cameras


def test_routes_add_only_missing_camera_and_skip_reapply_when_ready(monkeypatch):
    monkeypatch.setenv('WRIST_CAMERA_INTERFACE', 'eno1')
    monkeypatch.setenv('WRIST_CAMERA_SOURCE_IP', '192.168.123.96')
    saved = '192.168.123.96/32'
    active = json.dumps([{'dst': '192.168.123.97', 'scope': 'link', 'prefsrc': '192.168.123.96'}])
    with patch.object(routes, '_output', side_effect=[
        'uuid1', saved, active, 'uuid1', saved + ', 192.168.123.97/32 src=192.168.123.96', active,
    ]), patch.object(subprocess, 'run') as run:
        routes.main()
        modify, reapply = [call.args[0] for call in run.call_args_list]
        assert modify[modify.index('uuid1') + 1:] == ['+ipv4.routes', '192.168.123.97/32 src=192.168.123.96']
        assert reapply[-3:] == ['device', 'reapply', 'eno1']
        run.reset_mock()
        routes.main()
        run.assert_not_called()


def test_single_downscaled_profile_for_both_stream_selectors(tmp_path):
    config = tmp_path / 'cam.yaml'
    config.write_text('ip: 192.168.1.122\nprofiles: [{name: stream0, width: 1280, height: 720}]\n')
    url, size = resolve_stream_url('cam', config_file=config)
    assert url == 'rtsp://192.168.1.122/stream0' and size == (1280, 720)
    assert resolve_stream_url('cam', 'stream0', config) == (url, size)
    with patch('rtsp_camera.camera.subprocess.run') as run:
        run.return_value = subprocess.CompletedProcess([], 0, stdout=b'P6\n1 1\n255\nabc')
        grab_frame('cam', config_file=config)
        assert 'scale=1280:720:flags=area' in run.call_args.args[0]


def test_select_camera_and_decode_ppm():
    assert [c['name'] for c in select_cameras()] == ['camera_arm_3']
    assert select_cameras('192.168.123.97')[0]['name'] == 'camera_arm_3'
    url, size = resolve_stream_url('cam3', 'stream0')
    assert url.endswith('192.168.123.97/stream0') and size == (1920, 1080)

    ppm = b'P6\n# comment\n2 1\n255\n' + bytes([10, 20, 30, 40, 50, 60])
    completed = subprocess.CompletedProcess(args=['ffmpeg'], returncode=0, stdout=ppm, stderr=b'')
    with patch('rtsp_camera.camera.subprocess.run', return_value=completed) as run_mock:
        bgr = grab_frame('camera_arm_3', stream='stream0', width=640)
    assert bgr.shape == (1, 2, 3) and bgr.dtype == np.uint8
    assert bgr[0, 0].tolist() == [30, 20, 10]
    assert bgr[0, 1].tolist() == [60, 50, 40]
    assert 'scale=640:-2:flags=area' in run_mock.call_args.args[0]


def test_reconnect_waits_for_probe_and_discards_old_frames():
    reader = Mock()
    with RtspCamera('arm_3', reader_cls=reader) as camera:
        camera.open()
        reader.assert_called_once()
        on_frame = reader.call_args.args[-1]
        on_frame(bytes([1, 2, 3]) * (camera.width * camera.height), camera.width, camera.height)
        stamp, view = camera.wait_frame(0, timeout=0)
        assert not view.flags.writeable and camera.wait_frame(stamp, timeout=0) is None
        camera.grab(fresh=False).fill(0)
        assert camera.latest()[0, 0].tolist() == [1, 2, 3]
        reader.return_value.alive.return_value = False
        camera.open()
        assert reader.call_count == 2
        assert camera.latest() is None


def test_preview_server_streams_on_demand_and_stops_when_idle():
    events = {'opened': 0, 'stopped': 0}

    class FakePreviewReader:
        def __init__(self, command, width, height, on_frame):
            events['opened'] += 1
            self._alive = True
            on_frame(bytes([20, 40, 60]) * (width * height), width, height)

        def alive(self):
            return self._alive

        def stop(self):
            self._alive = False
            events['stopped'] += 1

    srv = PreviewServer(0, host='127.0.0.1', camera='camera_arm_3', reader_cls=FakePreviewReader)
    port = srv.server_port
    try:
        with urlopen(f'http://127.0.0.1:{port}/status', timeout=2.0) as resp:
            st = json.loads(resp.read().decode('utf-8'))
        assert st['cameras'][0]['state'] == 'idle'
        assert events['opened'] == 0

        url = f'http://127.0.0.1:{port}/video_feed?camera=arm_3&stream=stream1'
        with patch.object(cv2, 'imencode', wraps=cv2.imencode) as encode:
            with urlopen(url, timeout=3.0) as first, urlopen(url, timeout=3.0) as second:
                chunk = first.read(512)
                assert b'--frame' in chunk and b'image/jpeg' in chunk
                assert second.read(512) == chunk
                assert events['opened'] == 1
                encode.assert_called_once()

        deadline = time.monotonic() + 2.0
        while events['stopped'] < events['opened'] and time.monotonic() < deadline:
            time.sleep(0.05)
        assert events['stopped'] == events['opened']
    finally:
        srv.stop()
