# paxini_driver — 帕西尼 PX6D 六维力传感器 ROS 2 驱动

依据《PX6D 6 Axis Force/Torque Sensor Instruction Manual》第 4、5 章实现，支持 RS485、USB、CANFD、CAN 2.0 通信接口，具体指令见下表。

当传感器尚未接入主机时，节点默认保持待机并按 reconnect_sec 周期自动重连，在 sensor_status 话题上报离线状态；接入硬件后自动读取版本号并进入采集状态。

## 1. 协议支持对照（官方手册第 5 章）

| 接口 | 物理层默认参数 | 命令与应答格式 | 传感器六轴数据报文 (Fx, Fy, Fz, Mx, My, Mz，float32 小端) |
| --- | --- | --- | --- |
| RS485 (5.1) | 921600 8N1，无流控 | 0xAA 0x55 + ID + CMD + DATA + CRC8 | 单帧读取 0x05 返回 29 字节帧（CMD=0x03，24 字节负载 + CRC8） |
| USB (5.2) | 921600 8N1，无流控 | 0xAA 0x55 + ID + CMD + DATA + CRC8 | 连续 1 kHz 传输 0x03 或单帧 0x05，29 字节帧 |
| CANFD (5.3) | 仲裁域/数据域默认 1 Mbps | 发送 0x200+ID，应答 0x180+ID | 0x280+ID 单帧 DLC=24（24 字节） |
| CAN 2.0 (5.4) | 默认 1 Mbps | 发送 0x200+ID，应答 0x180+ID | 连续三帧 DLC=8：0x280+ID (Fx,Fy)、0x380+ID (Fz,Mx)、0x480+ID (My,Mz) |

- CRC-8 校验：poly=0x07, init=0x00, refin=False, refout=False, xorout=0x00，覆盖从帧头 0xAA 0x55 到数据域末尾的全部字节，与手册第 5.1.3、5.2.2 节全部示例字节逐位一致。
- 支持指令：
  - 0x01 设置设备 ID（CAN/CANFD 下断电重启生效）
  - 0x02 设置回传频率（数据位 = Freq / 4）
  - 0x03 启动 1 kHz 自动连续回传
  - 0x04 停止自动连续回传
  - 0x05 单次请求一帧六维力数据
  - 0x07 读取固件版本号（如 v0.1.1）
  - 0x10 传感器硬件校零（Calibration）
  - 0x11 CAN / CANFD 协议模式切换（手册 5.5 节）

## 2. 启动与使用

配置分三处：
- 包内 `config/px6d.yaml`：协议默认值（`interface: rs485`、`poll_rate_hz: 1000` 等）、公共校准姿态和稳定性实测记录，进 git。
- `$PIPER_CONFIG_DIR/paxini_driver/<传感器名>.yaml`：本机接入的传感器，一个文件一个传感器，不进 git。
  必填 `arm`（命名空间为 `/<arm>`），常用 `serial_port`、`expected_version`（串口顺序互换时按固件版本匹配）、
  `calibration`（标定结果文件，相对本文件），也可覆盖 `defaults` 中任一项。
- `calibration` 指向的文件：零偏、工具质量/重心及拟合记录；未配置、不存在或无效均视为未标定。

示例 `config/paxini_driver/px6d_right.yaml`：

```yaml
arm: arm_4
serial_port: /dev/ttyUSB0
expected_version: v1.0.1
calibration: ../calibration/px6d_right.yaml
```

节点收到 `Ctrl+C`（`SIGINT` / `SIGTERM`）退出时会自动下发 `0x04` 指令并停止采集，恢复传感器被动模式。

```bash
source ./setup_env.bash
colcon build --packages-select paxini_driver --symlink-install
source install/local_setup.bash

# 启动本机全部传感器
ros2 launch paxini_driver px6d.launch.py

# 只启动一个（传感器名或机械臂 id）
ros2 launch paxini_driver px6d.launch.py arm:=px6d_right
```

**Ubuntu 串口排查（CH340 无 `/dev/ttyUSB*` 或权限不足）**：若 `lsusb` 可见 `1a86:7523`（QinHeng CH340）但缺少 `/dev/ttyUSB0`，通常是系统 `brltty` 劫持了该设备；需卸载 `brltty` 并配置串口权限后重新插拔 USB：

```bash
sudo apt remove -y brltty
sudo usermod -aG dialout $USER
echo 'SUBSYSTEM=="tty", ATTRS{idVendor}=="1a86", ATTRS{idProduct}=="7523", MODE="0666"' | sudo tee /etc/udev/rules.d/99-ch340-px6d.rules
sudo udevadm control --reload-rules && sudo udevadm trigger
```

## 3. 驱动职责与接口

常驻驱动节点 `driver` 采用 C++（`rclcpp` + Linux 原生 `termios` / `SocketCAN`）实现，负责高频硬件通信，以及使用已有标定结果进行零偏和工具重力补偿；低频离线标定工具 `calibrate` 保持为独立 Python 客户端。
驱动不控制机械臂，不采集多姿态标定点，不拟合参数，也不写标定配置。
正常采集及重连成功不打印 INFO；通信异常及数据断流才报警，同一异常持续期间只报一次，
恢复收到有效六维力后重置告警。`stream_timeout_sec` 默认 1 秒，仅用于断流告警。

- 任一轴超过满量程 200% 的帧（饱和或错位坏帧）直接丢弃，两个力话题均不发布，并在 `sensor_status` 置 `overload_warning`。
- 发布 `wrench_raw_stamped`：未经零偏、重力补偿或滤波的传感器六维读数（`frame_id = wrench_sensor`）；仅在有订阅者时发布。
- 发布 `wrench_stamped`：按已加载参数（离线工具标定 + 运行时负载清零）补偿后的六维力，单位 N / Nm；默认不滤波（`filter_mode: none`），滤波由下游自行决定。默认由 `config/px6d.yaml` 中的 `output_frame: link6`、`sensor_offset_m: [0, 0, 0.0315]`（PX6D-75A 工具侧载荷参考面）、`reference_offset_m: [0, 0, 0]` 自动搬移至 `link6` 法兰中心（也可设为 `base_link` 或 `sensor`）。
- 发布 `sensor_status`：连接、固件版本、实际 `rx_hz`、参考系配置、已加载工具参数、运行时负载清零参数（`payload_mass_kg`、`payload_com_m`、`runtime_tare_offset`）与拟合质量。
- 订阅 `joint_states_feedback`：取得实际姿态，用于计算工具重力与负载重力。
- `reload_config`（`std_srvs/srv/Trigger`）：重新读取 `calibration_file` 中的零偏、质量和重心，
  原子更新补偿参数、清空运行时负载清零并重置滤波器，无需重启驱动。标定程序保存结果后自动调用。
- `tare` / `clear_tare`（`std_srvs/srv/Trigger`）：运行时单姿态负载清零与清除。夹取新物体后调用 `tare`，驱动按当前平放姿态下的重力方向估计夹取物质量（并按力矩反推或使用 `payload_default_com_m` 设定质心）同时将当前读数归零，**不修改磁盘标定文件**；后续旋转姿态时动态扣除该物体重力。释放物体后调用 `clear_tare` 恢复纯工具标定状态。
- 硬件服务 `calibrate`（0x10 硬件指令）、`start_stream`、`stop_stream`、`read_once`、`get_version`。
- `command` 支持 `reload_config`、`tare`、`clear_tare`、`calibrate`、`start`、`stop`、`read_once`、`version`、
  `set_freq:<hz>`、`set_id:<id>`、`set_mode:can`、`set_mode:canfd`。

手动重新加载参数 / 运行时负载清零：

```bash
ros2 service call /arm_4/reload_config std_srvs/srv/Trigger '{}'
ros2 service call /arm_4/tare std_srvs/srv/Trigger '{}'
ros2 service call /arm_4/clear_tare std_srvs/srv/Trigger '{}'
```

## 4. 独立标定程序

先启动机械臂驱动及 paxini_driver，再运行 `ros2 run paxini_driver calibrate`。
这是独立的 ROS 客户端程序，只通过话题和服务获取数据、控制机械臂；不打开传感器串口。
标定完成后写入该传感器的 `calibration` 文件，再请求其驱动的 `reload_config`，**只有传感器驱动**立即应用新结果。

首次安装或更换工具侧附件时，装好常驻附件、夹爪空载运行 `run`，完成后再运行[关节重力与静摩擦标定](../piper_gravity/README.md)。后者在拟合时读取保存的 `tool_mass_kg` 和 `tool_com_m`，不需要传感器节点持续在线。运行时 `tare` 不更新这些参数，也不能代替工具标定。

所有传感器共用包内 `px6d.yaml` 的 `calibration_poses`，只需任选一只臂记录一套。
当前公共列表是 arm4 记录的五个姿态。`record` 追加公共姿态，`clear` 清空公共姿态；
`run` 每次读取最新公共列表，控制所选臂运动并保存该传感器独立的零偏和工具重力参数。

标定程序以约 200 Hz 从当前反馈位置同步插值到下一个姿态，按
`defaults.calib_joint_speed_rad_s` 中 joint1～joint6 的速度上限计算共同运动时长。
默认六关节均为 `0.4 rad/s`（约 `22.9°/s`），可在传感器文件中覆盖这组六个值。
这是标定客户端对目标位置变化率的软件限制，不是 MIT 协议或硬件的实际速度保护；
MIT 的目标速度为零不代表限速，KP/KD 保持不变。
插值结束后重置力稳定窗口，持续保持最终目标，根据原始六维力读数动态等待稳定：
连续 `calib_settle_sec`（默认 0.8 秒）窗口内，各通道峰峰值均不超过
`calib_stability_range` 才开始采样。前 3 个阈值单位为 N，后 3 个为 Nm。
阈值来自 arm4 静止约 10 秒、6125 条原始读数的实测，各通道峰峰值放大 2 倍；
实测记录保存在 `calibration_stability_measurement`，不使用滤波结果判定稳定。
随后连续采集默认 `calib_sample_sec: 0.5` 秒的原始六维力和对应实际关节位置，
分别取均值代表该姿态。采样中若力读数再次波动，丢弃整段并重新等待稳定。
关节位置用于重力拟合，不作为稳定门槛。采集完所有姿态后再统一求解并保存校准参数。
采样结束后，以相同速度限制插值返回校准开始前的位置，保持至力读数稳定，再退出校准控制。
重力方向使用 `piper_x_driver` 中与 SDK 一致的运动学函数，传感器通道方向已用
实测重力数据核对；不将显示 URDF 的关节变换直接用于 SDK 关节反馈。
配置选择与读写集中在 `configuration.py`；保存时加文件锁并原子替换文件，
避免并发写入互相覆盖，或驱动重载时读到未写完的 YAML。
标定文件保存 `calibration_samples`（各姿态的位置、原始力和重力方向均值）及
`calibration_quality`（力/力矩逐分量 RMS 残差），方便复算和检查实际校准误差。

```bash
# 1. 手动或零力拖动将机械臂摆到不同姿态（建议 >= 3 个不同腕部朝向），每摆好一个姿态执行一次 record：
ros2 run paxini_driver calibrate --arm px6d_right record

# 查看已记录的校准姿态与当前校准参数
ros2 run paxini_driver calibrate --arm px6d_right list

# 2. 启动自动校准：机械臂依次运动到已记录的各个姿态采样，解算后写入该传感器的 calibration 文件
ros2 run paxini_driver calibrate --arm px6d_right run

# 如需重新录制姿态，可先清空
ros2 run paxini_driver calibrate --arm px6d_right clear
```

## 5. 求解模型与可辨识性

在传感器坐标系中，设 d 是单位向下重力方向，W=m·9.81，c 是相对于
传感器原始力矩参考点的重心，p=W·c：

```text
F_obs = b_F + W d
M_obs = b_M + c × (W d) = b_M - [d]× p
```

每个采样窗口保存位置均值和力均值；求解时使用逐样本计算后平均的 d，
因为 R(mean(q)) 一般不等于 mean(R(q))。求解是带 W>=0 的力最小二乘及
无额外正则化的力矩最小二乘。补偿保持同一坐标和同一力矩参考点，不重复平移力矩。
`calibration_quality` 报告残差、力/力矩矩阵秩，以及质量和重心是否可辨识。
参数不可辨识时报告这一事实，不将某个最小范数解描述为唯一标定值。
数学模型验证不能替代真实的无接触读数验证，传感器漂移或外部负载仍会形成残差。
