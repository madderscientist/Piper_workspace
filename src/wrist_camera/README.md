# wrist_camera

按臂名选择相机、统一取图、读取内外参、计算基座系位姿，并提供 ChArUco 内参和 Eye-in-Hand 手眼标定。驱动的设备配置、独立 Python 用法和网页预览分别见 [usb_camera](../usb_camera/README.md) 和 [rtsp_camera](../rtsp_camera/README.md)。

```bash
# 在工作区根目录构建
source ./setup_env.bash
.venv/bin/python /usr/bin/colcon build --symlink-install --packages-select usb_camera rtsp_camera wrist_camera
source ./setup_env.bash
```

## 1. 配置与切换

每只臂只需一份 `$PIPER_CONFIG_DIR/wrist_camera/arm_N.yaml`。复制 [USB 示例](../../config/examples/wrist_camera/arm_4.yaml) 或 [RTSP 示例](../../config/examples/wrist_camera/arm_3.yaml)，按实际安装修改：

- `arm` 指定机械臂，`name` 标识相机，`driver` 选择 `usb_camera` 或 `rtsp_camera`。驱动参数直接写在同一文件中。
- `parent_frame`、`base_frame`、`link6_to_top_z_m` 和 `gripper_variant` 描述安装位置与夹爪。
- `calibration` 相对当前 YAML 解析。不同设备使用各自的标定文件，改变安装位置后重新标定手眼外参。

取图、标定、预览和 Dashboard 默认只扫描 `*.yaml`。例如 `arm_4.yaml` 使用 USB，`arm_4.yaml.disabled` 保留备用 RTSP 配置。切换时关闭采集，将当前文件改名为 `arm_4.usb.disabled`，再把备用文件改为 `arm_4.yaml`，重新打开相机。不会因设备离线自动切换。

**从旧版 RTSP 配置迁移**：将 `camera_arm_N.yaml` 改名为 `arm_N.yaml`，添加 `driver: rtsp_camera` 和 `name: camera_arm_N`，保留原标定路径和安装参数。需要认证时在本机配置中明确填写用户名和密码。

## 2. Python

取图和读取标定无需启动 ROS 节点。业务代码只关心臂名，无需判断驱动类型。

USB 腕相机始终通过[本机共享内存服务](../usb_camera/README.md#3-预览与共享)读取。服务按需启动，只有采集进程打开 USB；多个 `WristCamera` 客户端复用同一采集帧，最后一个客户端退出后释放。图像不经过 ROS；RTSP 腕相机行为不变。

```python
from wrist_camera import WristCamera, get_intrinsics, get_extrinsic, grab_frame

# 单次取图，返回 uint8 BGR 数组 (H, W, 3)
image = grab_frame('arm_4')

# 连续取图复用一个实例，退出 with 时关闭
with WristCamera('arm_4') as cam:
    latest = cam.grab(fresh=False)     # 有缓存就返回，否则等待首帧
    image = cam.grab(fresh=True)       # 等待调用后到达的新帧
    intr = cam.intrinsics()            # 当前输出分辨率的内参
    ext = cam.extrinsic()              # 手眼外参
    if ext is not None:
        t_top_cam = cam.extrinsic_matrix()
        # 已知六轴实测关节角 q_rad 时：t_base_cam = cam.pose_in_base(q_rad)

# 无需打开相机即可查询，未标定返回 None
intr = get_intrinsics('arm_4')
ext = get_extrinsic('arm_4')
```

`cam.latest()` 不等待，无有效缓存时返回 `None`。可传 `stream=` 选择设备档位，默认使用设备配置。也可传 `config_file=` 指向腕部相机目录或单个 YAML。

驱动遵循 [Camera 协议](wrist_camera/interface.py)，无需继承或导入本包。[工厂](wrist_camera/factory.py) 根据 `driver` 创建实例，标定和业务使用相同的取图接口。

## 3. 内参与手眼标定

```bash
ros2 run wrist_camera make_board --out charuco_board.png
ros2 run wrist_camera calibrate --arm arm_4
```

打开 <http://127.0.0.1:8300>。默认[标定板](config/board.yaml)为 `12×9` 格、方格 `15 mm`、Marker `11.25 mm`、`DICT_5X5_100`。打印时关闭缩放，量取实际格长。用实际取图档位采集不同角度的标定板图像，先求解内参，再进行手眼标定。

外参阶段读取 `/arm_X/joint_states_feedback`，不会自动启动机械臂驱动。结果保存到绑定设备的 `calibration` 文件。
