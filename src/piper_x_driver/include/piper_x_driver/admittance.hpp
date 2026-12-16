#pragma once

#include <Eigen/Dense>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string_view>

#include "piper_x_driver/can_protocol.hpp"
#include "piper_x_driver/terminal.hpp"

namespace piper_x_driver {

namespace detail {
inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kTwoPi = 2.0 * kPi;
}  // namespace detail

enum class WrenchFrame : std::uint8_t {
  Link6 = 0,
  BaseLink = 1,
  WrenchSensor = 2,
};

inline WrenchFrame parse_wrench_frame(std::string_view frame_id) noexcept {
  if (frame_id == "base_link") return WrenchFrame::BaseLink;
  if (frame_id == "wrench_sensor") return WrenchFrame::WrenchSensor;
  return WrenchFrame::Link6;
}

inline const char * wrench_frame_name(WrenchFrame frame) noexcept {
  switch (frame) {
    case WrenchFrame::BaseLink: return "base_link";
    case WrenchFrame::WrenchSensor: return "wrench_sensor";
    default: return "link6";
  }
}

inline Eigen::Vector3d rotation_error_vec(
  const Eigen::Matrix3d & r_des, const Eigen::Matrix3d & r_cur) noexcept
{
  Eigen::AngleAxisd aa(r_des * r_cur.transpose());
  double angle = aa.angle();
  if (!std::isfinite(angle) || std::abs(angle) < 1e-12) {
    return Eigen::Vector3d::Zero();
  }
  if (angle > detail::kPi) {
    angle -= detail::kTwoPi;
  }
  return aa.axis() * angle;
}

// 根据闭环延迟与内环高频交越代理计算速度前馈二阶低通的经验初值极点频率 (Hz)
// 注：二阶重复极点 f_c 对应的实际 -3 dB 带宽约为 0.6436 * f_c；该值用于稳健默认初值，而非严格稳定裕度证明
inline double auto_vel_ff_cutoff_hz(
  double wrench_lpf_hz,
  double inner_kp,
  double eff_inertia,
  double hf_crossover_radps = 22.0,
  double base_loop_delay_s = 0.021) noexcept
{
  const double tau_w = (wrench_lpf_hz > 0.0) ? (1.0 / (detail::kTwoPi * wrench_lpf_hz)) : 0.0;
  const double f_delay = 1.0 / (2.0 * detail::kTwoPi * std::max(base_loop_delay_s + tau_w, 1e-3));
  const double omega_in = std::min(
    std::sqrt(std::max(inner_kp, 0.0) / std::max(eff_inertia, 1e-4)), hf_crossover_radps);
  return std::max(0.0, std::min(f_delay, (0.8 * omega_in) / detail::kTwoPi));
}

// 200 Hz 外环各向同性解耦导纳配置（位于 piper_x_driver 控制循环内，默认关闭以兼容无力传感器场景）
struct CartesianAdmittanceConfig {
  bool enabled{false};
  double mass_kg{2.0};
  double inertia_kgm2{0.06};
  double damping_ratio{1.0};      // 默认严格临界阻尼 (ζ = 1.0，无超调最快收敛)
  double damping_pos{0.0};        // <= 0 时按 damping_ratio 与外环刚度自动推导
  double damping_rot{0.0};        // <= 0 时按 damping_ratio 与外环刚度自动推导
  double min_damping_pos{20.0};   // 零刚度自由拖动轴的最小平动阻尼 (N*s/m)
  double min_damping_rot{1.0};    // 零刚度自由拖动轴的最小转动阻尼 (Nm*s/rad)
  double inner_kp_pos{800.0};     // 开启导纳时的内环平动跟踪刚度 (N/m)
  double inner_kp_rot{24.0};      // 开启导纳时的内环转动跟踪刚度 (Nm/rad)
  double vel_ff_lpf_hz{0.0};      // 速度前馈二阶低通截止 (Hz)：0=按延迟自动推导，<0=关闭，>0=手动指定
  double accel_ff_gain{0.5};      // 参考加速度惯量前馈比例 β：τ += β·M(q)·J⁻¹·a_ff（模型不准时只补一部分，0=关闭）
  double wrench_lpf_hz{25.0};     // 外力一阶低通截止频率 (Hz)，按传感器原始速率逐帧执行
  double force_deadzone_n{0.35};  // 外力各向同性范数死区 (N)，严格保持力的方向不变
  double torque_deadzone_nm{0.02}; // 外力矩各向同性范数死区 (Nm)
  double max_vel_mps{0.5};        // 参考线速度上限 (m/s)，<= 0 不限幅
  double max_omega_radps{2.0};    // 参考角速度上限 (rad/s)，<= 0 不限幅
  double max_pos_lag_m{0.05};     // 防 windup：||p_ref - p_curr|| 上限 (m)，<= 0 不钳位
  double max_rot_lag_rad{0.35};   // 防 windup：||e_r(R_ref, R_curr)|| 上限 (rad)，<= 0 不钳位
  double wrench_timeout_s{0.1};   // 力传感器超时阈值 (s)，超时自动将外力置零安全退化
  Vec3 legacy_sensor_offset_m{{0.0, 0.0, 0.0315}};  // 仅当收到 frame_id=wrench_sensor 时使用
};

struct ExternalWrenchSample {
  Vec6 wrench{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  WrenchFrame frame{WrenchFrame::Link6};
  double received_at{0.0};
  bool valid{false};
};

struct CartesianAdmittanceOutput {
  Eigen::Vector3d position{Eigen::Vector3d::Zero()};
  Eigen::Matrix3d rotation{Eigen::Matrix3d::Identity()};
  Eigen::Vector3d linear_velocity{Eigen::Vector3d::Zero()};
  Eigen::Vector3d angular_velocity{Eigen::Vector3d::Zero()};
  Eigen::Vector3d linear_acceleration{Eigen::Vector3d::Zero()};
  Eigen::Vector3d angular_acceleration{Eigen::Vector3d::Zero()};
  Vec6 kp{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
};

// 6 维标量各向同性、平转完全解耦的 200 Hz 导纳积分器
class CartesianAdmittance {
public:
  void reset() noexcept {
    initialized_ = false;
    v_ref_.setZero();
    w_ref_.setZero();
    v_ff_.reset();
    w_ff_.reset();
    f_filt_.setZero();
    tau_filt_.setZero();
    last_damping_pos_ = 0.0;
    last_damping_rot_ = 0.0;
    last_vel_ff_cutoff_pos_hz_ = 0.0;
    last_vel_ff_cutoff_rot_hz_ = 0.0;
    last_m_eff_ = 1.5;
    last_i_eff_ = 0.03;
    last_step_time_ = 0.0;
    last_tool_offset_.setZero();
  }

  bool initialized() const noexcept { return initialized_; }
  const Eigen::Vector3d & ref_position() const noexcept { return p_ref_; }
  const Eigen::Matrix3d & ref_rotation() const noexcept { return r_ref_; }
  const Eigen::Vector3d & ref_linear_velocity() const noexcept { return v_ref_; }
  const Eigen::Vector3d & ref_angular_velocity() const noexcept { return w_ref_; }
  const Eigen::Vector3d & ff_linear_velocity() const noexcept { return v_ff_.out; }
  const Eigen::Vector3d & ff_angular_velocity() const noexcept { return w_ff_.out; }
  Eigen::Vector3d ff_linear_acceleration() const noexcept {
    return v_ff_.rate(last_vel_ff_cutoff_pos_hz_);
  }
  Eigen::Vector3d ff_angular_acceleration() const noexcept {
    return w_ff_.rate(last_vel_ff_cutoff_rot_hz_);
  }
  const Eigen::Vector3d & filtered_ext_force() const noexcept { return f_filt_; }
  const Eigen::Vector3d & filtered_ext_torque() const noexcept { return tau_filt_; }
  double applied_damping_pos() const noexcept { return last_damping_pos_; }
  double applied_damping_rot() const noexcept { return last_damping_rot_; }
  double vel_ff_cutoff_pos_hz() const noexcept { return last_vel_ff_cutoff_pos_hz_; }
  double vel_ff_cutoff_rot_hz() const noexcept { return last_vel_ff_cutoff_rot_hz_; }
  double effective_mass_kg() const noexcept { return last_m_eff_; }
  double effective_inertia_kgm2() const noexcept { return last_i_eff_; }

  // 更新一步虚拟导纳状态，直接返回供内环任务空间解耦阻尼 MIT 执行的位姿、二阶低通速度前馈与刚度
  CartesianAdmittanceOutput step(
    const CartesianMitTarget & outer_cmd,
    const Eigen::Vector3d & p_curr,
    const Eigen::Matrix3d & r_curr,
    const ExternalWrenchSample & ext_sample,
    const CartesianAdmittanceConfig & cfg,
    double now_s,
    double m_eff = 1.5,
    double i_eff = 0.03) noexcept
  {
    const Eigen::Vector3d tool_off(
      outer_cmd.tool_offset[0], outer_cmd.tool_offset[1], outer_cmd.tool_offset[2]);

    // 首次切入或 tool_offset 发生变化时，平滑对齐当前实测位姿并重置速度与前馈
    const bool reinit = !initialized_ || (tool_off - last_tool_offset_).squaredNorm() > 1e-10;
    if (reinit) {
      p_ref_ = p_curr;
      r_ref_ = r_curr;
      v_ref_.setZero();
      w_ref_.setZero();
      v_ff_.reset();
      w_ff_.reset();
      initialized_ = true;
      last_step_time_ = now_s;
      last_tool_offset_ = tool_off;
    }

    const double dt = std::clamp(reinit ? 0.005 : (now_s - last_step_time_), 1e-4, 0.05);
    last_step_time_ = now_s;

    // 1. 外力（已在传感器原始速率上低通）变换至 base_link 系 tool_offset 处 + 各向同性范数软死区
    f_filt_.setZero();
    tau_filt_.setZero();
    const double age_s = now_s - ext_sample.received_at;
    if (ext_sample.valid &&
      (cfg.wrench_timeout_s <= 0.0 || (age_s >= 0.0 && age_s <= cfg.wrench_timeout_s)))
    {
      const Eigen::Map<const Eigen::Vector3d> f_in(ext_sample.wrench.data());
      const Eigen::Map<const Eigen::Vector3d> m_in(ext_sample.wrench.data() + 3);
      if (ext_sample.frame == WrenchFrame::BaseLink) {
        f_filt_ = f_in;
        tau_filt_ = m_in - (r_curr * tool_off).cross(f_in);
      } else {
        Eigen::Vector3d r_l6 = tool_off;
        if (ext_sample.frame == WrenchFrame::WrenchSensor) {
          r_l6 -= Eigen::Map<const Eigen::Vector3d>(cfg.legacy_sensor_offset_m.data());
        }
        f_filt_ = r_curr * f_in;
        tau_filt_ = r_curr * (m_in - r_l6.cross(f_in));
      }
    }

    const Eigen::Vector3d f_ext = apply_norm_deadzone(f_filt_, cfg.force_deadzone_n);
    const Eigen::Vector3d tau_ext = apply_norm_deadzone(tau_filt_, cfg.torque_deadzone_nm);

    // 2. 外环虚拟弹簧力与力矩
    const Eigen::Map<const Eigen::Vector3d> p_target(outer_cmd.position.data());
    const Eigen::Matrix3d r_target = Eigen::Quaterniond(
      outer_cmd.quat_wxyz[0], outer_cmd.quat_wxyz[1],
      outer_cmd.quat_wxyz[2], outer_cmd.quat_wxyz[3]).normalized().toRotationMatrix();
    const Eigen::Vector3d kp_pos =
      Eigen::Map<const Eigen::Vector3d>(outer_cmd.kp.data()).cwiseMax(0.0);
    const Eigen::Vector3d kp_rot =
      Eigen::Map<const Eigen::Vector3d>(outer_cmd.kp.data() + 3).cwiseMax(0.0);

    // 3. 标量各向同性全隐式后向欧拉积分（弹簧与阻尼同时隐式，对任意参数与大步长 dt 无条件稳定）
    const double m_d = std::max(cfg.mass_kg, 0.2);
    const double i_d = std::max(cfg.inertia_kgm2, 0.005);
    const double zeta = std::max(cfg.damping_ratio, 0.1);
    const double d_v = (cfg.damping_pos > 0.0)
      ? cfg.damping_pos
      : std::max(cfg.min_damping_pos, 2.0 * zeta * std::sqrt(m_d * kp_pos.mean()));
    const double d_w = (cfg.damping_rot > 0.0)
      ? cfg.damping_rot
      : std::max(cfg.min_damping_rot, 2.0 * zeta * std::sqrt(i_d * kp_rot.mean()));
    last_damping_pos_ = d_v;
    last_damping_rot_ = d_w;
    last_m_eff_ = m_eff;
    last_i_eff_ = i_eff;

    // 只在本周期的刚度轴上做隐式求解，跨周期的速度、位姿及滤波状态始终保存在基座系。
    const auto integrate = [&](const Eigen::Vector3d & velocity, const Eigen::Vector3d & error,
                               const Eigen::Vector3d & external, const Eigen::Vector3d & kp,
                               double mass, double damping) -> Eigen::Vector3d {
      if (!outer_cmd.use_tool_frame) {
        return implicit_step_vel(velocity, kp.cwiseProduct(error) + external, kp, mass, damping, dt);
      }
      const Eigen::Vector3d force =
        kp.cwiseProduct(r_curr.transpose() * error) + r_curr.transpose() * external;
      return r_curr * implicit_step_vel(r_curr.transpose() * velocity, force, kp, mass, damping, dt);
    };
    v_ref_ = integrate(v_ref_, p_target - p_ref_, f_ext, kp_pos, m_d, d_v);
    w_ref_ = integrate(w_ref_, rotation_error_vec(r_target, r_ref_), tau_ext, kp_rot, i_d, d_w);

    // 4. 各向同性范数限速（保持运动方向不变）
    clamp_vec_norm(v_ref_, cfg.max_vel_mps);
    clamp_vec_norm(w_ref_, cfg.max_omega_radps);

    // 5. 位姿积分（SO(3) 指数映射保持严格正交）
    p_ref_ += v_ref_ * dt;
    const double w_norm = w_ref_.norm();
    const double dtheta = w_norm * dt;
    if (dtheta > 1e-12) {
      r_ref_ = Eigen::AngleAxisd(dtheta, w_ref_ / w_norm).toRotationMatrix() * r_ref_;
    }

    // 6. 防 windup 钳位：限制参考位姿最大超前量，并同步裁剪参考速度与前馈滤波器的向外分量
    if (cfg.max_pos_lag_m > 0.0) {
      const Eigen::Vector3d lag = p_ref_ - p_curr;
      const double lag_norm = lag.norm();
      if (lag_norm > cfg.max_pos_lag_m) {
        const Eigen::Vector3d dir = lag / lag_norm;
        p_ref_ = p_curr + dir * cfg.max_pos_lag_m;
        strip_outward(v_ref_, dir);
        v_ff_.strip_outward(dir);
      }
    }
    if (cfg.max_rot_lag_rad > 0.0) {
      const Eigen::Vector3d rot_lag = rotation_error_vec(r_ref_, r_curr);
      const double rot_norm = rot_lag.norm();
      if (rot_norm > cfg.max_rot_lag_rad) {
        const Eigen::Vector3d dir = rot_lag / rot_norm;
        r_ref_ = Eigen::AngleAxisd(cfg.max_rot_lag_rad, dir).toRotationMatrix() * r_curr;
        strip_outward(w_ref_, dir);
        w_ff_.strip_outward(dir);
      }
    }

    CartesianAdmittanceOutput out;
    out.position = p_ref_;
    out.rotation = r_ref_;
    for (int a = 0; a < 3; ++a) {
      out.kp[a] = std::max(cfg.inner_kp_pos, outer_cmd.kp[a]);
      out.kp[3 + a] = std::max(cfg.inner_kp_rot, outer_cmd.kp[3 + a]);
    }

    // 7. 二阶临界阻尼低通速度前馈 H(s) = (w_c/(s+w_c))^2；关闭时以 25 ms 常数无扰衰减归零
    const double eff_kp_pos = (out.kp[0] + out.kp[1] + out.kp[2]) / 3.0;
    const double eff_kp_rot = (out.kp[3] + out.kp[4] + out.kp[5]) / 3.0;
    const auto resolve_fc = [&](double eff_kp, double eff_inertia) noexcept {
      if (cfg.vel_ff_lpf_hz > 0.0) return cfg.vel_ff_lpf_hz;
      if (cfg.vel_ff_lpf_hz == 0.0) return auto_vel_ff_cutoff_hz(cfg.wrench_lpf_hz, eff_kp, eff_inertia);
      return 0.0;
    };
    last_vel_ff_cutoff_pos_hz_ = resolve_fc(eff_kp_pos, m_eff);
    last_vel_ff_cutoff_rot_hz_ = resolve_fc(eff_kp_rot, i_eff);

    v_ff_.update(v_ref_, last_vel_ff_cutoff_pos_hz_, dt);
    w_ff_.update(w_ref_, last_vel_ff_cutoff_rot_hz_, dt);
    out.linear_velocity = v_ff_.out;
    out.angular_velocity = w_ff_.out;
    out.linear_acceleration = ff_linear_acceleration();
    out.angular_acceleration = ff_angular_acceleration();
    return out;
  }

private:
  struct VelFfFilter {
    Eigen::Vector3d s1{Eigen::Vector3d::Zero()};
    Eigen::Vector3d out{Eigen::Vector3d::Zero()};

    void reset() noexcept { s1.setZero(); out.setZero(); }

    // 二阶低通输出的连续时间导数 d(out)/dt = ω_c (s1 - out)，即带限参考加速度
    Eigen::Vector3d rate(double fc_hz) const noexcept {
      return (fc_hz > 0.0) ? Eigen::Vector3d((detail::kTwoPi * fc_hz) * (s1 - out))
                           : Eigen::Vector3d::Zero();
    }

    void strip_outward(const Eigen::Vector3d & dir) noexcept {
      CartesianAdmittance::strip_outward(s1, dir);
      CartesianAdmittance::strip_outward(out, dir);
    }

    void update(const Eigen::Vector3d & ref, double fc_hz, double dt) noexcept {
      if (fc_hz > 0.0) {
        const double a = 1.0 - std::exp(-detail::kTwoPi * fc_hz * dt);
        s1 += a * (ref - s1);
        out += a * (s1 - out);
      } else {
        const double decay = std::exp(-dt / 0.025);
        s1 *= decay;
        out *= decay;
        if (s1.squaredNorm() < 1e-12) s1.setZero();
        if (out.squaredNorm() < 1e-12) out.setZero();
      }
    }
  };

  static Eigen::Vector3d implicit_step_vel(
    const Eigen::Vector3d & v,
    const Eigen::Vector3d & force,
    const Eigen::Vector3d & kp,
    double mass,
    double damp,
    double dt) noexcept
  {
    const Eigen::Vector3d denom =
      Eigen::Vector3d::Constant(1.0 + (damp / mass) * dt) + (kp / mass) * (dt * dt);
    return (v + (dt / mass) * force).cwiseQuotient(denom);
  }

  static void strip_outward(Eigen::Vector3d & v, const Eigen::Vector3d & unit_dir) noexcept {
    const double proj = v.dot(unit_dir);
    if (proj > 0.0) v -= proj * unit_dir;
  }

  static Eigen::Vector3d apply_norm_deadzone(const Eigen::Vector3d & v, double dz) noexcept {
    if (dz <= 0.0) return v;
    const double n = v.norm();
    if (n <= dz) return Eigen::Vector3d::Zero();
    return v * ((n - dz) / n);
  }

  static void clamp_vec_norm(Eigen::Vector3d & v, double max_norm) noexcept {
    if (max_norm <= 0.0) return;
    const double n = v.norm();
    if (n > max_norm) v *= (max_norm / n);
  }

  bool initialized_{false};
  Eigen::Vector3d p_ref_{Eigen::Vector3d::Zero()};
  Eigen::Matrix3d r_ref_{Eigen::Matrix3d::Identity()};
  Eigen::Vector3d v_ref_{Eigen::Vector3d::Zero()};
  Eigen::Vector3d w_ref_{Eigen::Vector3d::Zero()};
  VelFfFilter v_ff_;
  VelFfFilter w_ff_;
  Eigen::Vector3d f_filt_{Eigen::Vector3d::Zero()};
  Eigen::Vector3d tau_filt_{Eigen::Vector3d::Zero()};
  double last_damping_pos_{0.0};
  double last_damping_rot_{0.0};
  double last_vel_ff_cutoff_pos_hz_{0.0};
  double last_vel_ff_cutoff_rot_hz_{0.0};
  double last_m_eff_{1.5};
  double last_i_eff_{0.03};
  double last_step_time_{0.0};
  Eigen::Vector3d last_tool_offset_{Eigen::Vector3d::Zero()};
};

}  // namespace piper_x_driver
