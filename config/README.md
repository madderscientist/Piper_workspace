# config — 本机硬件配置与标定数据

本目录存放**本机私有**的硬件配置与标定结果，由 `source ./setup_env.bash` 导出的 `PIPER_CONFIG_DIR` 指向。

除 `examples/` 和本说明文件外，本目录下其余所有文件均被 `.gitignore` 忽略，多台主机可共享同一份代码仓库而各自维护不同的硬件和标定数据。

## 目录布局

```text
config/
├── README.md                  # 本说明（进 git）
├── examples/                  # 配置模板（进 git）
│   ├── env.bash
│   ├── arms/                  # 机械臂配置模板
│   ├── paxini_driver/         # 力传感器模板
│   ├── head_camera/           # 头部相机模板
│   └── wrist_camera/          # 腕部相机模板（USB、RTSP）
├── env.bash                   # 本机环境变量，如 ROS_DOMAIN_ID（不进 git）
├── arms/                      # 本机机械臂，一个文件一只臂（不进 git）
│   └── arm_N.yaml
├── paxini_driver/             # 一台传感器一份配置
├── head_camera/               # 一台头部相机一份配置
├── wrist_camera/              # 一只臂一份生效的相机配置
│   ├── arm_4.yaml             # 当前相机
│   └── arm_4.yaml.disabled    # 备用相机，不自动加载
└── calibration/               # 所有硬件标定结果平铺存放（不进 git）
    ├── arm_N_gravity.yaml
    ├── arm_N_friction.yaml
    └── <device>.yaml
```

## 约定

- **单向关联**：机械臂文件（`arms/*.yaml`）不引用外设。随臂外设在自己的配置里用 `arm: arm_X` 关联。
- **相机按用途分目录**：[头部](examples/head_camera/head_2.yaml)和[腕部](examples/wrist_camera/arm_4.yaml)均可用 `driver: usb_camera`，用 `serial` 或 `device` 指定硬件。头部服务默认只启动 `head_camera/*.yaml` 中的相机，未配置时不自动占用其他设备。腕部还支持 `driver: rtsp_camera`。
- **标定路径**：设备文件中用相对路径指向标定结果（如 `../calibration/<name>.yaml`）。未填写、文件不存在或内容无效时，均视为**未标定**（驱动正常启动并提示告警）。
- **与包内配置的边界**：协议默认值、标定板几何尺寸、公共标定姿态等不随机器变化的静态配置留在各功能包的 `config/` 中并进 git；本机硬件列表和标定结果放在本目录。

## 新机器初始化

1. 执行 `source ./setup_env.bash`，会自动创建目录骨架并从 `examples/env.bash` 复制 `env.bash`（不会覆盖已有文件）。
2. 从 `examples/arms/` 复制本机实际接入的机械臂文件到 `arms/`，按本机接线修改 `can_port`。
3. 如有外设，从 `examples/` 复制对应模板到同名目录。腕部相机只需选 [USB](examples/wrist_camera/arm_4.yaml) 或 [RTSP](examples/wrist_camera/arm_3.yaml) 其中一份，保存为 `wrist_camera/arm_N.yaml`，修改臂名、设备参数和标定路径。详见[配置与切换](../src/wrist_camera/README.md)。
   RTSP 相机与主机在同一交换机、不同网段时，可在 `env.bash` 指定 `WRIST_CAMERA_INTERFACE` 和 `WRIST_CAMERA_SOURCE_IP`，详见[网络相机说明](../src/rtsp_camera/README.md)。
4. 按[完整流程](../README.md#新机器或重新标定的完整流程)依次进行 PaXini 工具标定（如有）、关节重力与静摩擦联合标定、动摩擦与谐波标定。重力拟合按 `paxini_driver/*.yaml` 的 `arm` 匹配传感器，并读取其 `calibration` 指向的结果；无需在臂文件里反向引用传感器。
