#pragma once

#include <array>
#include <optional>

#include "paxini_driver/protocol.hpp"

namespace paxini_driver {

inline constexpr double GRAVITY_ACCEL = 9.81;

// 使用与 PiPER-X SDK 一致的 link6 正运动学计算基座系下传感器测量轴的旋转矩阵 R_BS(q)
std::array<std::array<double, 3>, 3> sensor_rotation_in_base(
  const std::array<double, 6> & q) noexcept;

// 计算传感器坐标系下的单位向下重力方向向量 g_hat_S = R_BS(q)^T * [0, 0, -1]^T
std::array<double, 3> gravity_unit_in_sensor(
  const std::array<double, 6> & q) noexcept;

// 计算传感器下游负载（夹爪/工装）在当前关节角 q 下对传感器产生的六维重力与重力矩
std::array<double, 6> tool_gravity_wrench(
  const std::array<double, 6> & q,
  double tool_mass_kg,
  const std::array<double, 3> & tool_com_m) noexcept;

// 扣除传感器常数零偏 tare_offset；当关节角 q 与工具质量有效时，同时扣除姿态相关的工具重力项
WrenchSample compensate_wrench(
  const WrenchSample & raw,
  const std::array<double, 6> & tare_offset,
  const std::optional<std::array<double, 6>> & q = std::nullopt,
  double tool_mass_kg = 0.0,
  const std::array<double, 3> & tool_com_m = {0.0, 0.0, 0.0}) noexcept;

// 使用预先由 FK 算好的单位重力方向执行零偏与工具重力补偿（供 1 kHz 采集热路径直接复用）
WrenchSample compensate_wrench_with_gravity_dir(
  const WrenchSample & raw,
  const std::array<double, 6> & tare_offset,
  const std::optional<std::array<double, 3>> & gravity_dir,
  double tool_mass_kg,
  const std::array<double, 3> & tool_com_m) noexcept;

// 将六维力从参考点 from_offset_m 搬移到 to_offset_m（同一刚体坐标系，如 link6）：
// F_to = F_from, M_to = M_from - (to_offset_m - from_offset_m) × F_from
WrenchSample transform_wrench_reference(
  const WrenchSample & sample,
  const std::array<double, 3> & from_offset_m,
  const std::array<double, 3> & to_offset_m) noexcept;

// 将六维力按旋转矩阵 rot 旋至目标坐标系（F' = R * F, M' = R * M）
WrenchSample rotate_wrench(
  const WrenchSample & sample,
  const std::array<std::array<double, 3>, 3> & rot) noexcept;

// 单姿态软件清零与夹取负载重力估计结果（位于传感器载荷参考面坐标系）
struct PayloadTareResult {
  double payload_mass_kg{0.0};
  std::array<double, 3> payload_com_m{0.0, 0.0, 0.0};
  std::array<double, 6> residual_bias{0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
};

// 基于当前平放机械臂的单位向下重力方向 gravity_dir 与已扣空夹爪重力的读数，
// 估计夹取物质量与质心，并将剩余无法由重力解释的微小漂移计入 residual_bias，使当前读数精确归零。
// default_payload_com_sensor_m 为可选的夹取中心先验（相对传感器参考面），用于填充沿重力方向的不可观测质心分量。
PayloadTareResult estimate_single_pose_payload(
  const WrenchSample & bare_compensated,
  const std::optional<std::array<double, 3>> & gravity_dir,
  const std::array<double, 3> & default_payload_com_sensor_m = {0.0, 0.0, 0.0}) noexcept;

}  // namespace paxini_driver
