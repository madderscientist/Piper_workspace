import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
from unittest.mock import patch
from urllib.request import urlopen

import numpy as np
import pytest
import yaml

from wrist_camera import (
    WristCamera,
    camera_pose_in_base,
    extrinsic_matrix,
    get_extrinsic,
    get_intrinsics,
    grab_frame,
    piper_fk,
    resolve_arm_camera,
    resolve_camera_selection,
    resolve_stream_url,
)
from wrist_camera.preview import PreviewServer
from wrist_camera import routes


def test_routes_add_only_missing_camera_and_skip_reapply_when_ready(monkeypatch):
    monkeypatch.setenv('WRIST_CAMERA_INTERFACE', 'eno1')
    monkeypatch.setenv('WRIST_CAMERA_SOURCE_IP', '192.168.123.96')
    saved = '192.168.123.96/32\n192.168.123.97/32 src=192.168.123.96'
    active = json.dumps([
        {'dst': ip, 'scope': 'link', 'prefsrc': '192.168.123.96'}
        for ip in ('192.168.123.97', '192.168.123.98')
    ])
    with patch.object(routes, '_output', side_effect=[
        'uuid1', saved, active, 'uuid1', saved + ', 192.168.123.98/32 src=192.168.123.96', active,
    ]), patch.object(subprocess, 'run') as run:
        routes.main()
        modify, reapply = [call.args[0] for call in run.call_args_list]
        assert modify[modify.index('uuid1') + 1:] == ['+ipv4.routes', '192.168.123.98/32 src=192.168.123.96']
        assert reapply[-3:] == ['device', 'reapply', 'eno1']
        run.reset_mock()
        routes.main()
        run.assert_not_called()


def test_single_downscaled_profile_for_both_stream_selectors(tmp_path):
    config = tmp_path / 'cam.yaml'
    config.write_text('ip: 192.168.1.122\nprofiles: [{name: stream0, width: 1280, height: 720}]\n')
    url, size = resolve_stream_url('cam', config_file=config)
    assert url.endswith('/stream0') and size == (1280, 720)
    assert resolve_stream_url('cam', 'stream0', config) == (url, size)
    with patch('wrist_camera.rtsp.subprocess.run') as run:
        run.return_value = subprocess.CompletedProcess([], 0, stdout=b'P6\n1 1\n255\nabc')
        grab_frame('cam', config_file=config)
        assert 'scale=1280:720:flags=area' in run.call_args.args[0]


def test_pure_python_import_without_rclpy_or_cv2_and_ppm_decode():
    pkg_root = str(Path(__file__).resolve().parent.parent)
    env = {'PATH': os.environ.get('PATH', ''), 'PYTHONPATH': pkg_root}
    check = subprocess.run(
        [
            sys.executable, '-S', '-c',
            f'import site, sys; site.addsitedir({pkg_root!r}); '
            + ''.join(f'site.addsitedir({p!r}); ' for p in sys.path if 'site-packages' in p and '/opt/ros' not in p)
            + "import wrist_camera; assert 'rclpy' not in sys.modules and 'cv2' not in sys.modules",
        ],
        env=env, capture_output=True, text=True, timeout=5.0,
    )
    assert check.returncode == 0, check.stderr

    both = resolve_camera_selection()
    assert [c['name'] for c in both] == ['camera_arm_3', 'camera_arm_4']
    assert resolve_arm_camera('192.168.123.97')['name'] == 'camera_arm_3'
    assert resolve_stream_url('cam4', 'stream0') == (
        'rtsp://admin:123456@192.168.123.98/stream0', (1920, 1080),
    )

    ppm = b'P6\n# comment\n2 1\n255\n' + bytes([10, 20, 30, 40, 50, 60])
    completed = subprocess.CompletedProcess(args=['ffmpeg'], returncode=0, stdout=ppm, stderr=b'')
    with patch('wrist_camera.rtsp.subprocess.run', return_value=completed) as run_mock:
        bgr = grab_frame('arm_3', stream='stream0', width=640)
    assert bgr.shape == (1, 2, 3) and bgr.dtype == np.uint8
    assert bgr[0, 0].tolist() == [30, 20, 10]
    assert bgr[0, 1].tolist() == [60, 50, 40]
    assert 'scale=640:-2:flags=area' in run_mock.call_args.args[0]


def test_intrinsics_extrinsics_pose_and_wrist_camera_reader(tmp_path, monkeypatch):
    calib_file = tmp_path / 'camera_arm_4.yaml'
    calib_file.write_text(yaml.safe_dump({
        'version': 1,
        'intrinsics': [
            {
                'width': 1920, 'height': 1080,
                'camera_matrix': [2000.0, 0.0, 960.0, 0.0, 2000.0, 540.0, 0.0, 0.0, 1.0],
                'distortion_model': 'plumb_bob',
                'distortion_coefficients': [0.0] * 5,
            },
            {
                'width': 720, 'height': 480,
                'camera_matrix': [750.0, 0.0, 360.0, 0.0, 888.0, 240.0, 0.0, 0.0, 1.0],
                'distortion_model': 'plumb_bob',
                'distortion_coefficients': [0.0] * 5,
            },
        ],
        'extrinsics': {
            'arm': 'arm_4',
            'parent': 'gripper_base_top',
            'child': 'camera_arm_4',
            'link6_to_top_z_m': 0.0928,
            'translation': [0.02, -0.01, 0.05],
            'rotation': [0.0, 0.0, 0.0, 1.0],
        },
        'profile_relations': [],
    }), encoding='utf-8')
    cam_dir = tmp_path / 'wrist_camera'
    cam_dir.mkdir()
    (cam_dir / 'camera_arm_4.yaml').write_text(yaml.safe_dump({
        'arm': 'arm_4',
        'ip': '192.168.123.98',
        'calibration': '../camera_arm_4.yaml',
        'aliases': ['cam4'],
    }), encoding='utf-8')

    intr_1080 = get_intrinsics('arm_4', stream='stream0', config_file=cam_dir)
    intr_480 = get_intrinsics('cam4', width=720, height=480, calib_file=calib_file)
    assert intr_1080 is not None and (intr_1080['width'], intr_1080['height']) == (1920, 1080)
    assert intr_480 is not None and (intr_480['width'], intr_480['height']) == (720, 480)

    ext = get_extrinsic('arm_4', config_file=cam_dir)
    assert ext is not None and ext['parent'] == 'gripper_base_top'
    t_top_cam = extrinsic_matrix('arm_4', config_file=cam_dir)
    assert t_top_cam.shape == (4, 4)

    q = (0.1, 0.6, -1.1, 0.2, -0.4, 0.3)
    zero_offsets = (0.0,) * 6
    t_base_cam = camera_pose_in_base('arm_4', q, angle_offsets=zero_offsets, config_file=cam_dir)
    expected = piper_fk(q, zero_offsets, tool_offset_z_m=ext['link6_to_top_z_m']) @ t_top_cam
    assert np.allclose(t_base_cam, expected, atol=1e-12)

    holders = {}

    class FakeReader:
        def __init__(self, command, width, height, on_frame):
            holders['on_frame'] = on_frame
            self.stopped = False

        def alive(self):
            return not self.stopped

        def stop(self):
            self.stopped = True

    with WristCamera('arm_4', stream='stream1', config_file=cam_dir, reader_cls=FakeReader) as cam:
        intr = cam.intrinsics()
        extr = cam.extrinsic()
        assert intr is not None and intr['width'] == 720
        assert extr is not None and extr['child'] == 'camera_arm_4'
        assert np.allclose(cam.pose_in_base(q, angle_offsets=zero_offsets), expected, atol=1e-12)

        holders['on_frame'](bytes([1, 2, 3]) * (720 * 480), 720, 480)
        assert cam.grab(fresh=False)[0, 0].tolist() == [1, 2, 3]
        threading.Timer(
            0.03, lambda: holders['on_frame'](bytes([9, 8, 7]) * (720 * 480), 720, 480),
        ).start()
        assert cam.grab(timeout=1.0)[0, 0].tolist() == [9, 8, 7]

    # Outside workspace without PIPER_CONFIG_DIR: must require explicit config_file
    monkeypatch.delenv('PIPER_CONFIG_DIR', raising=False)
    with pytest.raises(RuntimeError):
        resolve_arm_camera('arm_4')


def test_preview_server_streams_on_demand_and_stops_when_idle():
    events = {'opened': 0, 'stopped': 0}

    class FakePreviewReader:
        def __init__(self, command, width, height, on_frame):
            events['opened'] += 1
            self.width = width
            self.height = height
            self._alive = True
            on_frame(bytes([20, 40, 60]) * (width * height), width, height)

        def alive(self):
            return self._alive

        def frame_age(self):
            return 0.0

        def stop(self):
            self._alive = False
            events['stopped'] += 1

    srv = PreviewServer(0, host='127.0.0.1', arm='arm_4', reader_cls=FakePreviewReader)
    port = srv.server_port
    try:
        with urlopen(f'http://127.0.0.1:{port}/status', timeout=2.0) as resp:
            st = json.loads(resp.read().decode('utf-8'))
        assert st['cameras'][0]['state'] == 'idle'
        assert events['opened'] == 0

        with urlopen(f'http://127.0.0.1:{port}/video_feed?camera=arm_4&stream=stream1', timeout=3.0) as feed:
            chunk = feed.read(512)
        assert b'--frame' in chunk and b'image/jpeg' in chunk
        assert events['opened'] >= 1

        deadline = time.monotonic() + 2.0
        while events['stopped'] < events['opened'] and time.monotonic() < deadline:
            time.sleep(0.05)
        assert events['stopped'] == events['opened']
    finally:
        srv.stop()
