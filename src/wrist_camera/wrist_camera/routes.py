"""按本机腕部相机配置补齐 NetworkManager 单主机直连路由。"""

from ipaddress import IPv4Address
import json
import os
import re
import subprocess
import sys

from wrist_camera.rtsp import default_cameras_config_path, load_cameras_config


def _output(*args: str) -> str:
    return subprocess.check_output(args, text=True).strip()


def _routes_ready(interface: str, source: str, cameras: set[str]) -> bool:
    routes = json.loads(_output('ip', '-j', '-4', 'route', 'show', 'dev', interface))
    direct = {r['dst'] for r in routes if r.get('scope') == 'link' and r.get('prefsrc') == source}
    return cameras <= direct


def ensure_routes(interface: str, source: str, cameras: set[str]) -> None:
    uuid = _output('nmcli', '-g', 'GENERAL.CON-UUID', 'device', 'show', interface)
    if not uuid or uuid == '--':
        raise RuntimeError(f'{interface} 没有激活的 NetworkManager 连接')
    saved = _output('nmcli', '-g', 'ipv4.addresses,ipv4.routes', 'connection', 'show', 'uuid', uuid)
    entries = set(re.split(r'\s*[,|\n]\s*', saved))
    changes = []
    if f'{source}/32' not in entries:
        changes.extend(['+ipv4.addresses', f'{source}/32'])
    for ip in sorted(cameras):
        route = f'{ip}/32 src={source}'
        if route not in entries:
            changes.extend(['+ipv4.routes', route])

    # 仅让系统网络工具提权，不以 root 执行工作区代码或加载 YAML。
    prefix = ['sudo', '-A'] if os.environ.get('SUDO_ASKPASS') else []
    if changes:
        subprocess.run([*prefix, 'nmcli', 'connection', 'modify', 'uuid', uuid, *changes], check=True)
    if changes or not _routes_ready(interface, source, cameras):
        subprocess.run([*prefix, 'nmcli', 'device', 'reapply', interface], check=True)
        if not _routes_ready(interface, source, cameras):
            raise RuntimeError(f'{interface} 未应用相机路由：{sorted(cameras)}')


def main() -> None:
    if not any(default_cameras_config_path().glob('*.yaml')):
        return
    interface = os.environ.get('WRIST_CAMERA_INTERFACE', '')
    if not interface or not os.environ.get('WRIST_CAMERA_SOURCE_IP'):
        raise ValueError('请同时设置 WRIST_CAMERA_INTERFACE 和 WRIST_CAMERA_SOURCE_IP')
    source = str(IPv4Address(os.environ['WRIST_CAMERA_SOURCE_IP']))
    cameras = {str(IPv4Address(cfg['ip'])) for cfg in load_cameras_config().values() if cfg.get('ip')}
    if cameras:
        ensure_routes(interface, source, cameras)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f'wrist_camera: {exc}')
