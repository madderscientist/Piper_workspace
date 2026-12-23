"""腕部相机 ChArUco 内参与手眼标定。"""

from pathlib import Path


def default_board_config_path() -> Path:
    local = Path(__file__).resolve().parents[2] / 'config' / 'board.yaml'
    if local.is_file():
        return local
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory('wrist_camera')) / 'config' / 'board.yaml'
