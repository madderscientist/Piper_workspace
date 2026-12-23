# head_camera

管理一台或多台头部相机，提供 HTTP 抓拍、MJPEG 预览和 ChArUco 内参标定。默认的纯 RGB 模式复用 [usb_camera](../usb_camera/README.md) 的 C++ V4L2 采集核心，直接转发相机输出的 JPEG。Azure Kinect DK 的深度采集和 MKV 录制仍使用可选的 Kinect SDK。

## 1. 配置头部相机

每台相机一份 `$PIPER_CONFIG_DIR/head_camera/<相机名>.yaml`。复制[模板](../../config/examples/head_camera/head_2.yaml)，填写 `serial`（保留引号和前导零）或 `device`（建议 `/dev/v4l/by-path/…`），按设备能力修改 `width`、`height`、`fps` 和 `input_format`。旧的仅含序列号和标定路径的配置仍默认使用 MJPEG 1080p、30 FPS。

**不传设备参数时只启动已配置的头部相机**。没有配置时提示并退出，不会把腕部设备当作头部设备。把暂时不用的文件改为 `.yaml.disabled` 即可停用。配置的相机离线时按原配置重试，不会换用其他相机。

## 2. 查询设备、启动全部或只启动指定/新接入相机

```bash
source ./setup_env.bash

# 列出 USB 设备，未配置的设备显示 [new]
ros2 run head_camera head_camera list

# 仅启动已配置的头部相机，共用 8310 端口
ros2 run head_camera head_camera serve

# 显式选择名称、USB 序列号或路径，也可用逗号分隔
ros2 run head_camera head_camera serve --camera head_1
ros2 run head_camera head_camera serve --camera 000456614112

ros2 run head_camera head_camera serve --video-device /dev/video2 --color 720p --fps 15
```

`--color`、`--fps` 覆盖设备配置。显式传 `--camera all` 会枚举并尝试打开所有视频采集设备，可能包括腕部相机。已有服务占用 8310 时可用 `--port 8311`。

远程浏览器通过单端口转发 `ssh -N -L 8310:127.0.0.1:8310 <用户名>@<机器地址>` 打开 `http://127.0.0.1:8310/` 即可同屏查看所有已启动相机的实时画面并分别标定内参。（注意：请避免将两台相机接在同一个外置 USB 2.0 集线器下，以免触发单集线器 USB 2.0 等时带宽上限 `ENOSPC`；分别接入主板不同 USB 口即可双路 `1080p @ 30fps` 同时运行。）

## 3. 如何通过 HTTP 拉取指定相机的图片、视频流与内参

所有接口均支持通过 `?camera=<别名|序列号|序号>` 或路径前缀 `/camera/<别名|序列号>/...` 指定相机（单相机或不传 `camera` 时默认取第一台）：

| 路径示例 | 用途与延迟特性 |
|---|---|
| `GET /frame/color.jpg?camera=head_1` | **即刻拿最新帧**：零拷贝返回内存最新 JPEG（本机 1080p Keep-Alive 实测约 **1 ms**），响应头含 `X-Camera-Serial` 与 `X-Frame-Sequence` |
| `GET /frame/color.jpg?camera=head_2&fresh=1` | **停稳后新帧同步**：等待请求到达**之后**该相机产出的下一帧再返回（30 fps 下约 **16~33 ms**） |
| `GET /stream/color.mjpg?camera=head_1` | **低延迟实时视频流**：事件驱动推送 `multipart/x-mixed-replace`，慢网自动跳帧不积压 |
| `GET /api/intrinsic?camera=head_1` | **读取该相机内参**：按该相机 12 位序列号返回对应分辨率的 `camera_matrix` 与畸变系数 |
| `GET /api/status` | 返回 `cameras` 数组（每台相机的 `name`、`serial`、分辨率、在线状态与内参状态） |

### Python 取图和内参

```python
from head_camera import HeadCamera

with HeadCamera('head_2') as cam:
    image = cam.grab()                 # 等待请求后到达的新帧，uint8 BGR
    jpeg = cam.grab_jpeg(fresh=False)  # 服务端最新 JPEG
    cached = cam.latest()              # 本地最近一次取到的画面，无有效缓存时返回 None
    intr = cam.intrinsics()            # 当前尺寸的内参，未标定时返回 None
```

客户端复用 HTTP 连接，不会另开设备。可传 `base_url='http://127.0.0.1:8311'` 选择服务地址。只需在当前进程直接采集时，使用 [UsbCamera](../usb_camera/README.md) 并传入对应的 `config_file`，不要同时运行占用该设备的头部服务。

命令行抓图与低延迟视频流播放：

```bash
curl -fsS 'http://127.0.0.1:8310/frame/color.jpg?camera=head_1' -o head1.jpg
curl -fsS 'http://127.0.0.1:8310/frame/color.jpg?camera=head_2&fresh=1' -o head2.jpg
ffplay -fflags nobuffer -flags low_delay 'http://127.0.0.1:8310/stream/color.mjpg?camera=head_1'
```

## 4. ChArUco 内参标定（按相机独立保存）

默认标定板规格来自包内 [config/head_camera.yaml](config/head_camera.yaml)（`12 × 9` 格、方格 `15 mm`、Marker `11.25 mm`、`DICT_5X5_100`）。每台相机的标定结果写入其 `calibration` 指向的文件（默认 `$PIPER_CONFIG_DIR/calibration/<相机名>.yaml`，不进 git），缺失或无效视为未标定：

1. **网页交互标定**：浏览器打开 `http://127.0.0.1:8310/` 切到 **「内参标定」**，在下拉框选择 `head_1` 或 `head_2`，手持标定板采集多角度视图后点击 **「求解并保存内参」**。
2. **离线目录标定**：
   ```bash
   ros2 run head_camera head_camera calibrate --camera head_1 --input ~/head_camera_data/capture_...
   ```

## 5. 构建与测试

```bash
cd <工作空间根目录>
source ./setup_env.bash
.venv/bin/python /usr/bin/colcon build --symlink-install --packages-up-to head_camera
source ./setup_env.bash
.venv/bin/python /usr/bin/colcon test --packages-select head_camera --event-handlers console_direct+
.venv/bin/python /usr/bin/colcon test-result --test-result-base build/head_camera --verbose
```

### 可选：Azure Kinect 深度采集与 MKV 录制

纯 RGB 采集、预览和内参标定不需要 Kinect SDK。深度和 MKV 功能使用 [Azure Kinect Sensor SDK](https://learn.microsoft.com/en-us/previous-versions/azure/kinect-dk/sensor-sdk-download) 的原生库 `k4a` 和 `k4arecord`，不需要 Python 封装。

工作区内安装（Linux x86_64）：阅读并接受 Microsoft 许可后，将 `libk4a1.4` 和 `libk4a1.4-dev`（均为 1.4.2）两个包中 `usr/` **下的内容**合并到 `.venv/`，保留符号链接。头文件位于 `.venv/include/`，库和 CMake 配置位于 `.venv/lib/x86_64-linux-gnu/`。深度引擎保留在该库目录的 `libk4a1.4/` 子目录，由 `libk4a` 按相对路径加载。

安装、移除 SDK 或重建 `.venv` 后，清除旧的 CMake 检测结果并重新构建。以下检查不需要连接相机：

```bash
source ./setup_env.bash
.venv/bin/python /usr/bin/colcon build --symlink-install --packages-select head_camera --cmake-clean-cache
source ./setup_env.bash
ldd install/head_camera/lib/head_camera/head_camera | grep k4a
ros2 run head_camera head_camera list
```

启用 SDK 后，`ldd` 应显示 `libk4a.so.1.4` 和 `libk4arecord.so.1.4` 的实际路径。没有匹配行表示构建的是纯 RGB 版本；出现 `not found` 表示程序依赖的库已缺失，需恢复 SDK 或重新构建纯 RGB 版本。
