# usb_camera

标准 UVC 相机的 Linux V4L2 驱动。[C++ 采集核心](include/usb_camera/capture.hpp)负责设备枚举、序列号匹配、mmap 采集和帧时间戳。[头部服务](../head_camera/README.md)直接链接该库，Python 通过 pybind11 在当前进程调用同一实现。直读不需要 FFmpeg、HTTP 服务或 ROS 节点。

## 1. 设备配置

```bash
source ./setup_env.bash
.venv/bin/python /usr/bin/colcon build --symlink-install --packages-select usb_camera
source ./setup_env.bash
python -c 'from usb_camera import discover_devices; print(discover_devices())'
ls -l /dev/v4l/by-id/ /dev/v4l/by-path/
ffmpeg -hide_banner -f v4l2 -list_formats all -i /dev/video0  # 可选：查询格式
```

编译需要 `pybind11-dev` 和 `libopencv-dev`。一台相机可能有多个节点，`discover_devices()` 只列出支持流式采集的节点。可用带引号的 `serial` 或稳定的 `device` 路径定位；序列号重复时用 `by-path` 按 USB 端口区分。

将[腕部相机模板](../../config/examples/wrist_camera/arm_4.yaml)复制到 `$PIPER_CONFIG_DIR/wrist_camera/arm_4.yaml`。驱动只自动加载 `driver: usb_camera` 的 `*.yaml`，按实际设备修改以下字段：

```yaml
arm: arm_4
driver: usb_camera
name: usb_arm_4
device: /dev/video0
mode: direct
input_format: mjpeg
width: 1280
height: 720
fps: 15
calibration: ../calibration/usb_arm_4.yaml
```

`width`、`height` 是采集尺寸。`input_format` 常用 `mjpeg`、`yuyv422`，也可写驱动支持的 FOURCC，例如 `MJPG`、`YUYV`、`NV12`、`RGB3`。省略格式时沿用设备当前格式，省略 `fps` 时不设置帧率。`calibration` 由上层标定工具使用。

## 2. Python 独立取图

```python
from usb_camera import UsbCamera, grab_frame

image = grab_frame('usb_arm_4', timeout=5.0)
print(image.shape, image.dtype)  # (720, 1280, 3) uint8，BGR 顺序

with UsbCamera('usb_arm_4') as cam:
    jpeg = cam.grab_jpeg()            # 原尺寸 MJPEG 直读不解码、不重新编码
    latest = cam.grab(fresh=False)    # 有缓存时立即返回，否则等首帧
    image = cam.grab(fresh=True)      # 等调用后到达的下一帧
    cached = cam.latest()             # 不阻塞，暂无有效帧返回 None
```

可以用臂名、设备名、序列号或别名选择相机。默认查找腕部配置；传 `config_file=` 可指定其他 YAML 或目录。也可直接传硬件参数：

```python
from usb_camera import UsbCamera

with UsbCamera(dict(device='/dev/video0', width=1280, height=720,
                    input_format='mjpeg', fps=15), width=640) as cam:
    image = cam.grab()  # 采集 1280×720，输出 640×360
```

构造参数 `width`、`height` 和 `fps` 控制客户端输出，不改变配置中的采集档位。`cam.timestamp_usec` 是最近一次直读的 V4L2 帧时间戳（微秒），共享 BGR 流不传递该字段。直读时请复用同一实例，不要在 `with` 内再对同一设备调用 `grab_frame()`。

C++ 调用方通过 `find_package(usb_camera REQUIRED)` 链接 `usb_camera::usb_camera_core`。`Capture::poll()` 返回带时间戳的原始 JPEG 或 BGR 帧，`poll_jpeg()` 用于只需 JPEG 的场景。示例见[头部采集](../head_camera/src/acquisition.cpp)。

## 3. 预览与共享

**只需预览**：按设备配置取图，打开 <http://127.0.0.1:8011>。不传 `--camera` 时预览全部已配置的 USB 相机。

```bash
ros2 run usb_camera preview --camera usb_arm_4
```

**需要多个客户端**：关闭原直读程序，在设备 YAML 中设置 `mode: shared`，再启动：

```bash
ros2 run usb_camera serve --camera usb_arm_4
```

服务直接打开设备，向本机客户端分发原始 BGR，同时在 <http://127.0.0.1:8010> 提供 MJPEG 预览。无需打开网页，其他进程仍使用上面的 Python 示例。最后一个客户端断开后释放设备。更换端口时，同步修改服务 `--port` 和设备 `share_port`。

`Device or resource busy` 通常表示同一视频节点已有采集流，用 `fuser -v /dev/video0` 查看占用。共享模式连接失败时请检查服务、相机名、端口及尺寸；客户端不会自动切回直读。
