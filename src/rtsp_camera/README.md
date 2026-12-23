# rtsp_camera

偶尔抓拍用 `grab_frame()`，连续取图用 `RtspCamera`。两种方式都直接连接网络相机，无需启动 ROS 节点或预览服务。图像是形状为 `(高, 宽, 3)` 的 `uint8` BGR 数组。

## 1. 快速开始

需要 FFmpeg（含 `ffprobe`）、NumPy、PyYAML 和 OpenCV。首次使用时，在工作区根目录构建：

```bash
source ./setup_env.bash
.venv/bin/python /usr/bin/colcon build --symlink-install --packages-select rtsp_camera
source ./setup_env.bash
```

已有完整的 `rtsp://` 或 `rtsps://` 地址时，可以跳过设备配置：

```python
from rtsp_camera import RtspCamera, grab_frame

url = 'rtsp://192.168.1.122/stream0'  # 换成实际地址
image = grab_frame(url, timeout=5.0)

with RtspCamera(url) as cam:
    image = cam.grab()               # 等待调用后到达的新帧
    latest = cam.grab(fresh=False)   # 有有效缓存就返回，否则等新帧
    cached = cam.latest()            # 不等待，没有有效帧时返回 None
```

连续取图时，把循环放在 `with` 内，避免逐帧重新连接。`grab(timeout=5.0)` 超时会抛出 `TimeoutError`，不会中断后台拉流。驱动在断线或长时间没有新帧时自动重连，退出 `with` 后停止拉流。

直接传 URL 时，抓拍默认保留原始尺寸。连续取图按路径末尾推断输出尺寸：`stream0` 或 `0` 为 1920×1080，`stream1` 或 `1` 为 720×480。其他路径由 `ffprobe` 探测；已知尺寸时直接传 `width` 和 `height` 可跳过探测。

## 2. 按设备名取图

将[腕部相机模板](../../config/examples/wrist_camera/arm_3.yaml)复制到 `$PIPER_CONFIG_DIR/wrist_camera/arm_3.yaml`。驱动只自动加载 `driver: rtsp_camera` 的 `*.yaml`，按实际设备填写 IP、认证信息和码流档位：

```yaml
arm: arm_3
driver: rtsp_camera
name: camera_arm_3
aliases: [cam3]
ip: 192.168.1.122
rtsp_user: ""  # 无认证时留空；有认证时在本机设置 rtsp_user、rtsp_password
default_stream: stream1
profiles:
  - {name: stream1, width: 720, height: 480}
  - {name: stream0, width: 1920, height: 1080}
calibration: ../calibration/camera_arm_3.yaml
```

```python
from rtsp_camera import RtspCamera, grab_frame

image = grab_frame('camera_arm_3', stream='stream0')
with RtspCamera('cam3', width=360, fps=10) as cam:
    image = cam.grab()  # 使用默认档位 stream1，按比例输出 360×240
```

- 臂名、设备名、别名和配置中的 IP 均可作为选择器。独立使用时可用 `config_file=` 指定其他目录或单个 YAML。
- 不配置 `rtsp_user` 时不带认证信息。需要认证时，把 `rtsp_user`、`rtsp_password` 写在本机配置里，使用原始字符串，驱动会转义 URL 特殊字符。
- 默认路径为 `/stream1` 和 `/stream0`。其他路径可在档位内写完整 `url`。未指定 `default_stream` 时使用第一个档位；只配置一路时所有请求都使用该档。
- 默认使用档位配置的输出尺寸。用 `width`、`height` 可覆盖尺寸，只传一边时按比例缩放。`fps` 控制连续取图的输出帧率。缩放和抽帧在主机上完成，不降低相机发送的码率。
- `calibration` 是[腕部绑定与标定](../wrist_camera/README.md)使用的可选路径。

## 3. 网页预览

```bash
ros2 run rtsp_camera preview --camera camera_arm_3 --stream stream0
```

打开 <http://127.0.0.1:8010>。不传 `--camera` 时显示全部已配置的相机，指定多台时用逗号分隔。若端口被占用，可加 `--port 8012`。

同一相机的所有预览页共享一路拉流和 JPEG 编码，切换档位会影响其他观看者。最后一个客户端断开后自动停流。

## 4. 低层接口

`cam.wait_frame(after, timeout)` 返回 `(单调时钟时间戳, 只读 BGR 视图)`，超时或关闭时返回 `None`。首次传 `after=0`，之后传回上次的时间戳即可跳过重复帧。需要修改图像时使用 `grab()` 或 `latest()`，两者返回独立副本。

自行组装 FFmpeg 管道时，可用 `resolve_stream_url()` 解析档位，`probe_size()` 探测实际分辨率，`input_args()` 生成输入参数。URL 可能含认证信息，不要写入日志。

## 5. 可选：同交换机跨网段直连

如果相机与主机接在同一交换机上，但 IP 不在同一网段，可在 `config/env.bash` 指定网卡和相机网段内**空闲的本机地址**（不是相机 IP）：

```bash
export WRIST_CAMERA_INTERFACE=eno1
export WRIST_CAMERA_SOURCE_IP=192.168.1.121
```

加载工作区环境或执行 `python -m rtsp_camera.routes` 时，驱动只读取 `config/wrist_camera/*.yaml` 中启用的 RTSP 相机 IP，通过 NetworkManager 补齐本机 `/32` 地址和各相机 `/32` 直连路由，保留 DHCP 和默认网关。

未设置变量时不自动配置。首次更改可能需要网络管理权限，重新应用连接时 DHCP 可能短暂刷新。改名为 `.yaml.disabled` 后不再补齐该相机的路由，也不会删除已有的持久化路由。
