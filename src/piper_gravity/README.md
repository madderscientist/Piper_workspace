# PiPER-X 关节重力补偿与静摩擦标定 (`piper_gravity`)

针对 URDF CAD 理论重力模型与真实机械臂（含线束、减速器、电机转子及力矩常数偏差）之间存在不一致的问题，本包通过**开启基础重力支撑、关闭摩擦补偿、双向准静态 S 曲线阶梯逼近与正反半和/半差解耦**，同时标定各关节的**重力与惯量比例系数 `scale`** 及**准静态静摩擦 $F_s$**。

---

## 1. 物理原理与标定顺序

### 1.1 标定顺序

1. **PaXini 工具标定（如有）**：装好相机、支架等常驻附件，夹爪空载，按 [PX6D 标定说明](../paxini_driver/README.md#4-独立标定程序)运行 `run`。装配没变且已有有效结果时可复用。
2. **关节重力与静摩擦**：`piper_gravity` 在拟合前读取工具标定结果，用同一批双向采样估计重力参数和静摩擦 $F_s$，写入 `gravity_config`。无需另跑一次静摩擦采集。
3. **动摩擦与周期谐波**：确认机械臂驱动已加载新重力模型后，再用 [piper_friction](../piper_friction/README.md) 扫描。该步骤从实测力矩扣除重力矩，重力误差会混入摩擦结果。

### 1.2 重力比例与 $3\times 3$ 惯性张量的等比例缩放
- **等比例缩放不改变惯性张量几何形状**：各连杆惯性张量保存在 [gravity.py](../piper_x_driver/piper_x_driver/gravity.py)，三种末端的质量属性统一保存在 [effectors.yaml](../piper_x_driver/config/effectors.yaml)，通过同一加载逻辑得到完整 $3\times 3$ 惯性张量 $\mathbf{I}_k$。标定出重力比例因子 $s_j$ 后，`ArmGravityModel.inertias(q)` 与 `scaled_inertia_tensors()` 按比例缩放转动惯量而不改变张量主轴方向与形状，供 `piper_friction` 扣除低加速度过渡段的惯性力矩 $J_j^{\text{cal}}\ddot{q}_j$。
- **为什么仍需限制大加速度段**：电机转子反射惯量 $N_i^2 I_{\text{rotor}, i}$ 关于转轴对称，对静态重力无贡献，但占高速角加速惯量的显著比例；因此摩擦标定仅对小加速度过渡段做惯量修正与余弦降权，大加速度段直接硬截断剔除。

### 1.3 带力传感器、法兰和相机的复合末端

arm3、arm4 的 `gripper_with_wrench` 使用六个部件的 mesh 体积积分计算质心和完整惯性张量。每个部件内部按均匀密度处理，质量采用 URDF 中的已知值；通过安装变换和平行轴定理合成到驱动原 `link6` 坐标系。传感器、两片法兰、夹爪底座和两片手指的名义总质量为 **0.685505 kg**。

末端质量和质心属于已知物理参数，辨识时保持不变。`scale` 修正的是该关节承担的总力矩，不是单个连杆的质量比例。

Web 和 CLI 在每次拟合前按以下顺序确定末端参数：

- **有效的 PaXini 标定**：按 `paxini_driver/*.yaml` 中的 `arm` 匹配机械臂，读取 `calibration` 指向的文件。`tool_mass_kg` 已包含工具侧法兰、夹爪和工具侧附件；`tool_com_m` 加上 `sensor_offset_m` 得到工具在 `link6` 系下的质心。只再合入 URDF 中的臂侧法兰与传感器本体，按质量加权求整个末端的质心。**不再叠加夹爪、手动附件或两次标定的质量差。**
- **无有效结果**：回到 URDF 名义值。若重力 YAML 中手填了 `added_mass_kg`，则额外合入该附件；可选 `added_com_m` 为附件自身在 `link6` 系下的质心（m），省略时使用夹爪底座质心。

有有效结果时，`calibrated_mass_kg` 和 `calibrated_com_m` 在重力 YAML 中保存**整个末端**的质量与质心。静态标定无法测得惯量，按名义末端的单位质量惯量近似。驱动只读取重力 YAML，无需 PaXini 节点。更新传感器标定不会自动修改正在使用的关节模型；重新拟合时会刷新这两个字段，若已无有效结果则清除旧值。更换附件后应重新采集，不能只替换质量而沿用旧关节比例。

更新统一配置中的 `gripper_with_wrench` mesh 质量属性，保留其余末端参数：

```bash
python3 -m piper_x_driver.mesh_inertia \
  src/piper_description/urdf/piper_description_with_wrench.urdf \
  --reference-urdf src/piper_description/urdf/piper_description.urdf \
  --effector gripper_with_wrench \
  --output src/piper_x_driver/config/effectors.yaml
```

---

## 2. 双向准静态逼近数学模型

标定期间保持驱动基础重力支撑开启（`gravity_scale = 1.0`）、关闭摩擦补偿（`friction_scale = 0.0`），先把非测试关节平滑移至安全抬起锚点 `SAFE_ANCHOR_POSE = (0.0, 0.90, -1.50, 0.0, 0.0, 0.0)`（测试 J2～J6 时保持 J1 当前偏航角不变，防止打到桌面），再在 MIT 刚度 $k_{p,\text{realized}}$ 下以余弦 S 曲线（`0.05 rad/s`）让待测关节分别从正方向（$+$）和反方向（$-$）缓慢逼近目标点 $q^*$ 并停稳（$|\dot{q}| \le 0.03\text{ rad/s}$）。

直接从驱动发布的 `/arm_X/control_state` 读取实发重力支撑力矩 $\tau_{g,\text{applied}}$，重构正反向准静态平衡力矩：
- **正向逼近停稳力矩**：$\tau^+(q) = \tau_{g,\text{applied}}(q^+) + k_{p,\text{realized}}(q^* - q^+) - k_{d,\text{realized}}\dot{q}^+ = \tau_g(q) + F_s(q)$
- **反向逼近停稳力矩**：$\tau^-(q) = \tau_{g,\text{applied}}(q^-) + k_{p,\text{realized}}(q^* - q^-) - k_{d,\text{realized}}\dot{q}^- = \tau_g(q) - F_s(q)$

对同一角度网格上的 $\tau^+(\theta)$ 与 $\tau^-(\theta)$ 求**半和**与**半差**：
- **半和（提取真实重力矩，静摩擦正负抵消）**：
  $$\tau_{g,\text{meas}}(\theta) = \frac{\tau^+(\theta) + \tau^-(\theta)}{2}$$
- **半差（提取静摩擦，重力完全抵消）**：
  $$F_s(\theta) = \frac{|\tau^+(\theta) - \tau^-(\theta)|}{2}$$

### 2.1 基于当前模型的多关节残差辨识

$$\tau_{g,j}(q)=s_j\,\tau_{g,j}^{\mathrm{CAD}}(q+\delta q;m,c)+b_j$$

从当前 `scale` 和六轴 `angle_offset` 出发，用每条记录的完整实际姿态重算重力，再按与实测相同的方法进行双向插值和半和。一次求解本批次所有可辨识轴的比例和角度偏置，共享同一组六轴偏置，因而腕部角度变化会反映在上游关节的残差中。

- 在双向实际角度重叠区间内插值。每轴用初始残差去掉线性趋势后的标准差估计散布（最小尺度 0.05 N·m），归一化后计算 `soft_l1` 损失，再按角度做梯形积分平均。总权重按正反方向中较少的不同目标点数计算（沿用最多 25 点的权重），不把重复反馈或加密插值当成独立实测。
- 对相对当前参数的改变量单独做二次正则化，按原搜索区间半宽（比例 0.25、偏置 0.025 rad）归一化。求解和验收使用同一目标函数，计入正则项后没有改善则不应用增量。未测轴不变，`bias` 不参与优化；重力矩变化不足 0.15 N·m 时保留原参数。

换向预行程过短时，关节可能仍被静摩擦卡在原位。检查 CSV 中连续目标点的实际角度，以及正反向位置误差是否换向。若需要增加预行程，可将两端采样目标同步内移同样的角度，保持原运动端点不变。复测时保留旧模型，用另一批完整采样检查误差，不要把同一次停靠的反馈随机拆成训练和验证集。

工作台对比的是同一批样本上标定前后的 RMSE，并非独立验证误差。完整探针 CSV 的 `tau_gravity` 是名义参考曲线，实际辨识使用 `q1`～`q6`。没有完整姿态的旧摩擦扫描 CSV 只能以当时记录的实发 `tau_gravity` 为参考，按自身角度做一阶近似，不能推断其他轴的耦合或新的附件参数。更换附件后应重新采集。

- **直立轴 `J1`**：不受重力影响，锁定 `scale = 1.0, angle_offset = 0.0, bias = 0.0`；
- **末端轴 `J6`**：质心偏离法兰旋转轴时，J6 也有重力矩。与 J2～J5 一样，采样区间内名义重力矩的峰峰值达到 0.15 N·m 时参与联合拟合；变化不足时仍按末端质心计算重力并测量静摩擦。若旧模型曾将 J6 的 `scale` 置零，采集 J6 时有标定末端质心或手动偏心附件则从物理比例 `1` 开始。

---

## 3. 使用流程（支持四臂并行标定）

### 方式一：可视化 Web 标定工作台 (`web`)

```bash
# 终端 1：启动本机已配置的机械臂驱动（已启动则复用）
ros2 launch piper_x_driver all_arms.launch.py

# 终端 2：启动重力与静摩擦标定 Web 工作台（默认监听 http://127.0.0.1:8091/）
ros2 run piper_gravity web --port 8091
```

- 可多臂并行。网页默认全选，按照 `J6 → J5 → J4 → J3 → J2 → J1` 逐轴采集。每个勾选的关节都测静摩擦，包括竖直轴 J1 和重力变化较小的轴。使用“仅选 J2～J5”或单轴采集时，未测轴不会更新静摩擦。
- 各轴采样后回到锚点，整批采集完成后进入 `fitting`，后台联合求解。自动保存路径默认为 `gravity_config`，写入活动文件后请求驱动重载。单轴拟合只更新该轴的关节参数，但也会刷新整臂共用的末端参数。
- 力矩信号源默认 `auto`，优先用 MIT 位置误差重构。要改用电机反馈，在工作台选择“电机实测力矩反馈”，或给 CLI `fit` 加 `--torque-source motor_torque`。该选择与末端质量来源无关。
- 队列自动保存的 `static_friction` 位于重力 YAML。若还要同步至已有的 `friction_config`，使用页面的“保存重力 YAML 并同步静摩擦 Fs”或 CLI 的 `--update-friction-yaml`；这不等于完成动摩擦标定。

### 方式二：命令行采集、拟合与评估 (`probe` / `fit` / `evaluate`)

```bash
# 1. 在线执行单关节双向准静态阶梯逼近采样并直接拟合保存
ros2 run piper_gravity probe \
  --namespace /arm_1 \
  --arm-id arm_1 \
  --joint 2 \
  --q-min 0.55 \
  --q-max 1.20 \
  --num-points 9 \
  --output-csv /tmp/arm1_j2_gravity_probe.csv \
  --fit-output config/calibration/arm_1_gravity.yaml \
  --update-friction-yaml config/calibration/arm_1_friction.yaml

# 2. 从已有探针或扫描 CSV 批量拟合整臂重力模型
ros2 run piper_gravity fit \
  /tmp/arm1_j*_gravity_probe.csv \
  --arm-id arm_1 \
  --output config/calibration/arm_1_gravity.yaml

# 3. 评估给定六轴角度下的标定重力矩
ros2 run piper_gravity evaluate \
  --model config/calibration/arm_1_gravity.yaml \
  --position 0.0 0.9 -1.5 0.0 0.0 0.0

# arm3 的复合末端：自动解析工具标定结果，联合拟合关节参数
ros2 run piper_gravity fit /tmp/arm3_j*_gravity_probe.csv \
  --arm-id arm_3 --output config/calibration/arm_3_gravity.yaml
```
