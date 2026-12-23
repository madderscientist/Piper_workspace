"""从每只臂的相机配置选择驱动，统一取图和标定使用的参数。"""

import os
from pathlib import Path

import rtsp_camera
import usb_camera
import yaml

from .interface import Camera
from .transforms import GRIPPER_WITH_WRENCH_TOP_Z_M


def default_cameras_config_path() -> Path:
    root = os.environ.get('PIPER_CONFIG_DIR')
    if not root:
        raise RuntimeError('PIPER_CONFIG_DIR 未设置，请先 source setup_env.bash 或显式传入 config_file')
    return Path(root) / 'wrist_camera'


def _load_camera(file: Path) -> dict:
    cfg = yaml.safe_load(file.read_text(encoding='utf-8'))
    if not isinstance(cfg, dict):
        raise ValueError(f'无效的腕部相机配置：{file}')
    driver = cfg.get('driver')
    configure = {'usb_camera': usb_camera.configure, 'rtsp_camera': rtsp_camera.configure}.get(driver)
    if configure is None:
        raise ValueError(f'未知相机驱动 {driver!r}：{file}')
    arm = str(cfg.get('arm') or file.stem).strip().strip('/')
    name = cfg.setdefault('name', file.stem)
    cfg['config_file'] = file
    device = configure(cfg)
    calibration = cfg.get('calibration')
    aliases = [arm, name, cfg.get('frame', name), *cfg.get('aliases', [])]
    if cfg.get('ip'):
        aliases.append(cfg['ip'])
    profiles = [
        {'name': p['name'], 'width': int(p['width']), 'height': int(p['height'])}
        for p in device['profiles']
    ]
    return {
        **{k: cfg[k] for k in ('base_frame', 'gripper_variant', 'joint_states_topic', 'motion_gate', 'role') if k in cfg},
        'arm': arm, 'name': name, 'driver': driver, 'device_config': device,
        'arm_namespace': cfg.get('arm_namespace', f'/{arm}'),
        'frame': cfg.get('frame', name),
        'parent_frame': cfg.get('parent_frame', 'gripper_base_top'),
        'link6_to_top_z_m': cfg.get('link6_to_top_z_m', GRIPPER_WITH_WRENCH_TOP_Z_M),
        'label': device.get('label', name), 'ip': device.get('ip', ''),
        'aliases': tuple(aliases), 'profiles': profiles,
        'default_stream': device.get('default_stream', profiles[0]['name']),
        'calibration_file': str((file.parent / calibration).resolve()) if calibration else '',
    }


def load_cameras_config(config_file: str | Path | None = None) -> dict[str, dict]:
    path = Path(config_file).expanduser() if config_file else default_cameras_config_path()
    files = sorted(path.glob('*.yaml')) if path.is_dir() else [path]
    if not files:
        raise ValueError(f'未找到腕部相机配置：{path}')
    cameras = {}
    for file in files:
        cfg = _load_camera(file)
        cameras[cfg['arm']] = cfg
    return cameras


def select_arm_camera(cameras: dict, arm: str = '', camera: str = '') -> tuple[str, str, dict]:
    arm = arm.strip().strip('/')
    key = (camera or arm).strip().strip('/').lower()
    if not key:
        raise ValueError('请指定机械臂或相机名')
    candidates = [cameras[key]] if key in cameras else cameras.values()
    for cfg in candidates:
        if key in {str(a).lower().strip('/') for a in cfg['aliases']}:
            name = cfg['name']
            if arm and camera and cfg['arm'].lower() != arm.lower():
                raise ValueError(f'机械臂 {arm} 与相机 {name}（归属 {cfg["arm"]}）不匹配')
            return cfg['arm'], name, cfg
    raise ValueError(f'未找到匹配的腕部相机：{key!r}（已绑定的机械臂：{list(cameras)}）')


def resolve_arm_camera(selector: str, config_file: str | Path | None = None) -> dict:
    return select_arm_camera(load_cameras_config(config_file), camera=selector)[2]


def profile_for(cfg: dict, stream: str = '') -> dict:
    profiles = cfg['profiles']
    key = stream or cfg['default_stream']
    if key in ('0', '1'):
        key = f'stream{key}'
    for profile in profiles:
        if len(profiles) == 1 or profile['name'] == key:
            return profile
    raise ValueError(f'{cfg["name"]} 未配置档位 {key!r}')


def open_camera(cfg: dict, *, stream: str = '', width: int = 0, height: int = 0,
                fps: int = 0, stale_timeout_s: float = 5.0) -> Camera:
    device = cfg['device_config']
    if cfg['driver'] == 'usb_camera':
        return usb_camera.UsbCamera(device, width=width, height=height, fps=fps,
                                    stale_timeout_s=stale_timeout_s)
    return rtsp_camera.RtspCamera(device, stream=profile_for(cfg, stream)['name'],
                                 width=width, height=height, fps=fps, stale_timeout_s=stale_timeout_s)
