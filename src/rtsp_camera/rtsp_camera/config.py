"""RTSP 码流配置与 FFmpeg 输入。"""

import json
import os
from pathlib import Path
import subprocess
from urllib.parse import quote

import yaml

STREAM_SIZES = {
    'stream1': (720, 480),
    'stream0': (1920, 1080),
}


def stream_key(name: str) -> str:
    key = name.strip().lower()
    return f'stream{key}' if key in ('0', '1') else key


def configure(cfg: dict) -> dict:
    ip = str(cfg.get('ip', '')).strip()
    user = quote(str(cfg.get('rtsp_user', '')), safe='')
    password = quote(str(cfg.get('rtsp_password', '')), safe='')
    auth = f'{user}:{password}@' if user else ''
    for key in STREAM_SIZES:
        cfg.setdefault(f'{key}_url', f'rtsp://{auth}{ip}/{key}' if ip else '')
    if not cfg.get('profiles'):
        cfg['profiles'] = [
            {'name': key, 'width': w, 'height': h}
            for key, (w, h) in STREAM_SIZES.items() if cfg[f'{key}_url']
        ]
    if not cfg['profiles']:
        raise ValueError(f"未配置 RTSP 码流：{cfg.get('config_file', cfg.get('name', 'RTSP'))}")
    for profile in cfg['profiles']:
        if not profile.get('name'):
            profile['name'] = profile['url'].rstrip('/').rsplit('/', 1)[-1]
        if not profile.get('url'):
            profile['url'] = cfg[f"{profile['name']}_url"]
    cfg['default_stream'] = cfg.get('default_stream') or cfg['profiles'][0]['name']
    return cfg


def load_configs(config_file: str | Path | None = None) -> list[dict]:
    default_driver = None if config_file is None else 'rtsp_camera'
    if config_file is None:
        root = os.environ.get('PIPER_CONFIG_DIR')
        if not root:
            raise RuntimeError('请先 source setup_env.bash 或指定 config_file')
        config_file = Path(root) / 'wrist_camera'
    path = Path(config_file).expanduser()
    cameras = []
    for file in sorted(path.glob('*.yaml')) if path.is_dir() else [path]:
        cfg = yaml.safe_load(file.read_text(encoding='utf-8'))
        if not isinstance(cfg, dict):
            raise ValueError(f'无效的 RTSP 相机配置：{file}')
        if cfg.get('driver', default_driver) != 'rtsp_camera':
            continue
        cfg.setdefault('name', file.stem)
        cfg['config_file'] = file
        cameras.append(configure(cfg))
    return cameras


def select_cameras(camera: str = '', config_file: str | Path | None = None) -> list[dict]:
    cameras = load_configs(config_file)
    if camera in ('', '*', 'all') and cameras:
        return cameras
    selected = []
    for token in camera.split(','):
        for cfg in cameras:
            if token.strip() in (cfg['name'], cfg.get('arm'), cfg.get('ip'), *cfg.get('aliases', [])):
                if cfg not in selected:
                    selected.append(cfg)
                break
        else:
            raise ValueError(f'未找到 RTSP 相机 {token!r}，已配置：{[c["name"] for c in cameras]}')
    return selected


def resolve_stream(cfg: dict, stream: str) -> tuple[str, tuple[int, int] | None]:
    profiles = cfg['profiles']
    key = stream_key(str(stream or cfg.get('default_stream') or profiles[0]['name']))
    for profile in profiles:
        if len(profiles) == 1 or profile['name'] == key:
            return profile['url'], (int(profile['width']), int(profile['height']))
    if f'{key}_url' in cfg:
        return cfg[f'{key}_url'], STREAM_SIZES.get(key)
    raise ValueError(f"不支持的码流 {key!r}，可选：{[p['name'] for p in profiles]}")


def input_args(url: str) -> list[str]:
    return [
        '-rtsp_transport', 'tcp', '-flags', 'low_delay',
        '-probesize', '32768', '-analyzeduration', '0', '-an', '-i', url,
    ]


def probe_size(url: str) -> tuple[int, int] | None:
    """用 ffprobe 读原生分辨率，读不到返回 None。"""
    command = [
        'ffprobe', '-v', 'error', '-rtsp_transport', 'tcp',
        '-select_streams', 'v:0', '-show_entries', 'stream=width,height',
        '-of', 'json', url,
    ]
    try:
        probe = subprocess.run(command, capture_output=True, text=True, timeout=8.0)
    except (OSError, subprocess.SubprocessError):
        return None
    if probe.returncode != 0:
        return None
    try:
        stream = json.loads(probe.stdout)['streams'][0]
        return int(stream['width']), int(stream['height'])
    except (LookupError, TypeError, ValueError):
        return None
