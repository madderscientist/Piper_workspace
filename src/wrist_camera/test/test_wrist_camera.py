import os
from pathlib import Path
import subprocess
import sys
import threading
from functools import partial

import numpy as np
import pytest
import yaml

from rtsp_camera import RtspCamera
from wrist_camera import (
    WristCamera,
    camera_pose_in_base,
    extrinsic_matrix,
    get_extrinsic,
    get_intrinsics,
    piper_fk,
    resolve_arm_camera,
)


def test_pure_python_import_without_rclpy_or_cv2():
    pkg_root = str(Path(__file__).resolve().parent.parent)
    roots = [str(Path(pkg_root).parent / name) for name in ('rtsp_camera', 'usb_camera', 'wrist_camera')]
    env = {'PATH': os.environ.get('PATH', ''), 'PYTHONPATH': os.pathsep.join(roots)}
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
    binding = cam_dir / 'arm_4.yaml'
    binding.write_text(yaml.safe_dump({
        'driver': 'rtsp_camera', 'name': 'camera_arm_4',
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

    monkeypatch.setattr('rtsp_camera.RtspCamera', partial(RtspCamera, reader_cls=FakeReader))
    with WristCamera('arm_4', stream='stream1', config_file=cam_dir) as cam:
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

    binding.rename(cam_dir / 'arm_4.yaml.disabled')
    binding.write_text('driver: usb_camera\nname: usb_1\ndevice: /dev/video2\nwidth: 1280\nheight: 720\n')
    assert resolve_arm_camera('/arm_4', cam_dir)['name'] == 'usb_1'
    assert get_extrinsic('arm_4', config_file=cam_dir) is None

    # Outside workspace without PIPER_CONFIG_DIR: must require explicit config_file
    monkeypatch.delenv('PIPER_CONFIG_DIR', raising=False)
    with pytest.raises(RuntimeError):
        resolve_arm_camera('arm_4')
