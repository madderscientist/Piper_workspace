"""USB 相机设备配置及共享流地址。"""

import os
from pathlib import Path
from urllib.parse import quote

import yaml


def shared_path(cfg: dict) -> str:
    # 把尺寸放入路径，避免配置不一致时把裸 BGR 流切成错位的帧。
    return f"/usb/{quote(cfg['name'], safe='')}/{cfg['width']}x{cfg['height']}.bgr"


def configure(cfg: dict) -> dict:
    source = cfg.get('config_file', cfg.get('name', 'USB'))
    if not (cfg.get('device') or cfg.get('serial')) or not cfg.get('width') or not cfg.get('height'):
        raise ValueError(f'USB 相机需要 device 或 serial，以及 width 和 height：{source}')
    mode = cfg.get('mode', 'direct')
    if mode not in ('direct', 'shared'):
        raise ValueError(f'USB 相机 mode 应为 direct 或 shared：{source}')
    if mode == 'shared' and not cfg.get('name'):
        raise ValueError('共享 USB 相机需要设备名 name')
    width, height = int(cfg['width']), int(cfg['height'])
    return {
        **cfg, 'mode': mode, 'width': width, 'height': height,
        'profiles': [{'name': 'usb', 'width': width, 'height': height}],
    }


def select_cameras(camera: str = '', config_file: str | Path | None = None) -> list[dict]:
    default_driver = None if config_file is None else 'usb_camera'
    if config_file is None:
        root = os.environ.get('PIPER_CONFIG_DIR')
        if not root:
            raise RuntimeError('请先 source setup_env.bash 或指定 config_file')
        config_file = Path(root) / 'wrist_camera'
    path = Path(config_file).expanduser()
    devices = []
    for file in sorted(path.glob('*.yaml')) if path.is_dir() else [path]:
        cfg = yaml.safe_load(file.read_text(encoding='utf-8'))
        if not isinstance(cfg, dict):
            raise ValueError(f'无效的 USB 相机配置：{file}')
        if cfg.get('driver', default_driver) != 'usb_camera':
            continue
        cfg.setdefault('name', file.stem)
        if camera and camera not in (cfg['name'], cfg.get('arm'), cfg.get('serial'), *cfg.get('aliases', [])):
            continue
        cfg['config_file'] = file
        devices.append(configure(cfg))
    if not devices:
        raise ValueError(f'未找到 USB 相机 {camera!r}：{path}')
    return devices
