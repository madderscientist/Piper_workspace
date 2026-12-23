"""腕部相机统一取图和标定查询；只读取内外参与位姿时无需 ROS 或 OpenCV。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import yaml

from wrist_camera.factory import open_camera, profile_for, resolve_arm_camera
from wrist_camera.transforms import (
    GRIPPER_WITH_WRENCH_TOP_Z_M,
    load_arm_angle_offsets,
    matrix_from_dict,
    piper_fk,
)


def load_camera_calibration(calib_file: str | Path | None) -> dict[str, Any]:
    """读取单台相机的标定文件；未配置、缺失或无效均视为未标定。"""
    empty: dict[str, Any] = {'intrinsics': [], 'extrinsics': None, 'profile_relations': []}
    if not calib_file:
        return empty
    try:
        data = yaml.safe_load(Path(calib_file).expanduser().read_text(encoding='utf-8'))
    except (OSError, yaml.YAMLError):
        return empty
    if not isinstance(data, dict):
        return empty
    intr = data.get('intrinsics')
    ext = data.get('extrinsics')
    rels = data.get('profile_relations')
    return {
        'intrinsics': list(intr) if isinstance(intr, list) else [],
        'extrinsics': dict(ext) if isinstance(ext, dict) else None,
        'profile_relations': list(rels) if isinstance(rels, list) else [],
    }


def scale_intrinsic(entry: dict[str, Any], width: int, height: int) -> dict[str, Any]:
    src_w, src_h = int(entry['width']), int(entry['height'])
    ratio_x, ratio_y = width / float(src_w), height / float(src_h)
    matrix = [float(v) for v in entry['camera_matrix']]
    for index in range(3):
        matrix[index] *= ratio_x
        matrix[3 + index] *= ratio_y
    scaled = dict(entry)
    scaled.update({
        'width': int(width),
        'height': int(height),
        'camera_matrix': matrix,
        'scaled_from': [src_w, src_h],
    })
    return scaled


def _calibration_for(
    camera: str,
    calib_file: str | Path | None,
    config_file: str | Path | None,
) -> dict[str, Any]:
    if calib_file:
        return load_camera_calibration(calib_file)
    cfg = resolve_arm_camera(camera, config_file=config_file)
    return load_camera_calibration(cfg.get('calibration_file'))


def get_intrinsics(
    camera: str,
    *,
    width: int = 0,
    height: int = 0,
    stream: str = '',
    calib_file: str | Path | None = None,
    config_file: str | Path | None = None,
    allow_scale: bool = True,
) -> dict[str, Any] | None:
    """按显式尺寸或设备配置的输出档位匹配内参。"""
    data = _calibration_for(camera, calib_file, config_file)
    entries = data['intrinsics']
    if not entries:
        return None
    relations = data['profile_relations']

    if width <= 0 or height <= 0:
        if calib_file and not config_file and not stream:
            profile = entries[0]
        else:
            profile = profile_for(resolve_arm_camera(camera, config_file), stream)
        width, height = profile['width'], profile['height']

    for entry in entries:
        if (int(entry.get('width', 0)), int(entry.get('height', 0))) == (width, height):
            return dict(entry)

    if not allow_scale:
        return None

    for relation in relations:
        if relation.get('kind') != 'scale' or tuple(relation.get('to', ())) != (width, height):
            continue
        source = tuple(relation.get('from', ()))
        for entry in entries:
            if (entry.get('width'), entry.get('height')) == source:
                return scale_intrinsic(entry, width, height)

    best = max(entries, key=lambda e: int(e.get('width', 0)) * int(e.get('height', 0)))
    return scale_intrinsic(best, width, height)


def get_extrinsic(
    camera: str,
    *,
    calib_file: str | Path | None = None,
    config_file: str | Path | None = None,
) -> dict[str, Any] | None:
    """读取指定腕部相机的手眼外参字典（gripper_base_top -> camera_optical），不存在返回 None。"""
    entry = _calibration_for(camera, calib_file, config_file)['extrinsics']
    return dict(entry) if isinstance(entry, dict) else None


def extrinsic_matrix(
    camera: str,
    *,
    calib_file: str | Path | None = None,
    config_file: str | Path | None = None,
) -> np.ndarray:
    """返回 4x4 齐次矩阵 T_top_cam（夹爪最高点 gripper_base_top -> 相机光学系）。"""
    entry = get_extrinsic(camera, calib_file=calib_file, config_file=config_file)
    if entry is None:
        raise KeyError(f'未找到相机 {camera!r} 的手眼外参')
    return matrix_from_dict(entry)


def camera_pose_in_base(
    camera: str,
    joint_positions: Sequence[float],
    *,
    angle_offsets: Sequence[float] | None = None,
    calib_file: str | Path | None = None,
    config_file: str | Path | None = None,
) -> np.ndarray:
    """由机械臂六轴关节角 (rad) 直接解算腕部相机在基座系 base_link 下的 4x4 位姿 T_base_cam。"""
    entry = get_extrinsic(camera, calib_file=calib_file, config_file=config_file)
    if entry is None:
        raise KeyError(f'未找到相机 {camera!r} 的手眼外参')
    arm_id = str(entry.get('arm') or '')
    if not arm_id:
        arm_id = str(resolve_arm_camera(camera, config_file=config_file).get('arm', ''))
    offsets = tuple(angle_offsets) if angle_offsets is not None else load_arm_angle_offsets(arm_id)
    dz = float(entry.get('link6_to_top_z_m', GRIPPER_WITH_WRENCH_TOP_Z_M))
    t_base_top = piper_fk(joint_positions, offsets, tool_offset_z_m=dz)
    return t_base_top @ matrix_from_dict(entry)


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
    with WristCamera(camera, stream=stream, width=width, height=height, config_file=config_file) as cam:
        return cam.grab(timeout, fresh=False)


class WristCamera:
    """将当前绑定的驱动实例和它的标定结果配对。"""

    def __init__(self, camera: str, *, stream: str = '', fps: int = 0, width: int = 0, height: int = 0,
                 stale_timeout_s: float = 5.0, config_file: str | Path | None = None) -> None:
        cfg = resolve_arm_camera(camera, config_file)
        self.camera = cfg['name']
        self._config_file = config_file
        self._calibration_file = cfg['calibration_file']
        self._driver = open_camera(cfg, stream=stream, fps=fps, width=width, height=height,
                                   stale_timeout_s=stale_timeout_s)
        self.width, self.height = self._driver.width, self._driver.height

    def grab(self, timeout: float = 5.0, *, fresh: bool = True) -> np.ndarray:
        return self._driver.grab(timeout, fresh=fresh)

    def latest(self) -> np.ndarray | None:
        return self._driver.latest()

    def close(self) -> None:
        self._driver.close()

    def __enter__(self) -> 'WristCamera':
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def intrinsics(
        self,
        *,
        calib_file: str | Path | None = None,
        allow_scale: bool = True,
    ) -> dict[str, Any] | None:
        """返回当前流分辨率 (self.width, self.height) 对应的内参字典。"""
        return get_intrinsics(
            self.camera,
            width=self.width,
            height=self.height,
            calib_file=calib_file or self._calibration_file,
            config_file=self._config_file,
            allow_scale=allow_scale,
        )

    def extrinsic(self, *, calib_file: str | Path | None = None) -> dict[str, Any] | None:
        """返回该相机的手眼外参字典（gripper_base_top -> camera_optical）。"""
        return get_extrinsic(self.camera, calib_file=calib_file or self._calibration_file, config_file=self._config_file)

    def extrinsic_matrix(self, *, calib_file: str | Path | None = None) -> np.ndarray:
        """返回 4x4 齐次变换矩阵 T_top_cam。"""
        return extrinsic_matrix(self.camera, calib_file=calib_file or self._calibration_file, config_file=self._config_file)

    def pose_in_base(
        self,
        joint_positions: Sequence[float],
        *,
        angle_offsets: Sequence[float] | None = None,
        calib_file: str | Path | None = None,
    ) -> np.ndarray:
        """由机械臂六轴关节角 (rad) 返回基座系下的相机实时 4x4 位姿 T_base_cam。"""
        return camera_pose_in_base(
            self.camera,
            joint_positions,
            angle_offsets=angle_offsets,
            calib_file=calib_file or self._calibration_file,
            config_file=self._config_file,
        )
