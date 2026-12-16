#include "piper_x_driver/controller.hpp"

#include <Eigen/Dense>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace piper_x_driver {
namespace {

constexpr double kPi = 3.14159265358979323846;

double raised(double value, double power) noexcept {
  if (power == 1.0) return value;
  if (power == 2.0) return value * value;
  if (power == 3.0) return value * value * value;
  return std::pow(value, power);
}

bool is_valid_mode(const std::string & m) {
  return m == "standby" || m == "joint" || m == "point" || m == "linear" ||
         m == "mit" || m == "drag" || m == "hold";
}

void check_finite_6(const Vec6 & v, const std::string & name) {
  for (double x : v) {
    if (!std::isfinite(x)) {
      throw std::invalid_argument(name + ": six finite values required");
    }
  }
}

void check_finite_3(const Vec3 & v, const std::string & name) {
  for (double x : v) {
    if (!std::isfinite(x)) {
      throw std::invalid_argument(name + ": three finite values required");
    }
  }
}

}  // namespace

double compute_adaptive_stiffness_scale(
  double position_error,
  double scale,
  double b,
  double power)
{
  if (scale <= 0.0) {
    return 1.0;
  }
  const double ratio = std::abs(position_error) / b;
  return 1.0 + scale / (raised(ratio, power) + 1.0);
}

double RateMeter::hz(double now) noexcept {
  const double cutoff = now - window_;
  while (size_ > 0 && stamps_[head_] < cutoff) {
    head_ = (head_ + 1) & (kCapacity - 1);
    --size_;
  }
  if (size_ < 2) {
    return 0.0;
  }
  const size_t tail = (head_ + size_ - 1) & (kCapacity - 1);
  const double span = stamps_[tail] - stamps_[head_];
  if (span <= 1e-6) {
    return 0.0;
  }
  return std::round(((static_cast<double>(size_) - 1.0) / span) * 10.0) / 10.0;
}

Controller::Controller(
  ArmBackend & arm,
  std::function<double()> clock_fn,
  std::optional<Effector> eff,
  double g_scale,
  std::optional<ArmGravityModel> g_model,
  double f_scale,
  std::optional<ArmFrictionModel> f_model,
  double f_err_eps,
  double f_vel_eps,
  double target_vel_cutoff_hz,
  double s_a,
  double adapt_b,
  double adapt_power,
  double ramp_s,
  const Vec6 & kp_in,
  const Vec6 & kd_in)
: effector(std::move(eff)),
  gravity_model(std::move(g_model)),
  friction_model(std::move(f_model)),
  arm_(arm),
  clock_(std::move(clock_fn))
{
  gravity_scale = bounded(g_scale, "gravity_scale", 0.0, 1.0);
  gravity_scale_applied = gravity_scale;
  friction_scale = bounded(f_scale, "friction_scale", 0.0, 1.0);
  friction_scale_applied = friction_scale;
  friction_error_epsilon = bounded(f_err_eps, "friction_error_epsilon", 0.0, 10.0);
  friction_velocity_epsilon = bounded(f_vel_eps, "friction_velocity_epsilon", 0.0, 100.0);
  target_velocity_cutoff_hz = bounded(
    target_vel_cutoff_hz, "target_velocity_cutoff_hz", 0.0, 1000.0);
  if (target_velocity_cutoff_hz <= 0.0) {
    throw std::invalid_argument("target_velocity_cutoff_hz must be finite and positive");
  }
  adaptive_stiffness_scale_val = bounded(s_a, "s_a", 0.0, 20.0);
  offset_ramp_s = bounded(ramp_s, "offset_ramp_s", 0.0, 30.0);
  adaptive_stiffness_scale_applied =
    (offset_ramp_s > 0.0) ? 0.0 : adaptive_stiffness_scale_val;
  adaptive_stiffness_b = bounded(adapt_b, "adaptive_stiffness_b", 0.0, 10.0);
  if (adaptive_stiffness_b <= 0.0) {
    throw std::invalid_argument("adaptive_stiffness_b must be finite and positive");
  }
  adaptive_stiffness_power = bounded(adapt_power, "adaptive_stiffness_power", 0.0, 20.0);
  if (adaptive_stiffness_power <= 0.0) {
    throw std::invalid_argument("adaptive_stiffness_power must be finite and positive");
  }
  gravity_updated = clock_();
  kp = kp_in;
  kd = resolve_kd(kp, kd_in);
  applied_kp = kp;
  applied_kd = kd;
}

Feedback Controller::feedback(std::optional<Feedback> sample) {
  Feedback s = sample.has_value() ? std::move(*sample) : arm_.snapshot();
  if (!s.status.has_value() || !fresh(s.age)) {
    const std::string details = feedback_problem(s.age);
    throw std::invalid_argument(
      "Complete fresh joint/gripper/status/enable feedback required: " +
      (details.empty() ? std::string("arm status missing") : details));
  }
  if (!s.position.has_value()) {
    throw std::invalid_argument("Complete position feedback required");
  }
  return s;
}

Feedback Controller::healthy(bool require_enabled, std::optional<Feedback> sample) {
  Feedback s = feedback(std::move(sample));
  const int st = s.status->arm_status;
  if (!(st == 0 || st == 11 || st == 12 || st == 13) || s.status->err_code != 0) {
    throw std::invalid_argument(
      "Firmware fault: arm_status=" + std::to_string(st) +
      ", err_code=" + std::to_string(s.status->err_code));
  }
  if (require_enabled) {
    for (int i = 0; i < 6; ++i) {
      if (!s.enabled[i]) {
        throw std::invalid_argument("All six joints must be enabled");
      }
    }
  }
  return s;
}

void Controller::power(bool enabled) {
  if (enabled) {
    arm_.leave_drag();
    const Feedback s = healthy(false);
    arm_.power(true, (*s.position)[6]);
  } else {
    arm_.power(false, 0.0);
    clear_power_state();
  }
}

void Controller::reset_dynamics_state(bool clear_compensation) {
  reset_wrench_estimation();
  target_velocity = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  target_hold_time_ = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  previous_target_.reset();
  damping_dq_ = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  damping_dq_time_ = 0.0;
  if (clear_compensation) {
    gravity = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    friction = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    output_torque = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    last_mit_command_.reset();
    gripper_friction = 0.0;
    gripper_assist_active_ = false;
  }
}

void Controller::clear_power_state() {
  mode = "standby";
  mit_target.reset();
  cartesian_mit_target.reset();
  mit_received.reset();
  gripper_received_.reset();
  admittance_.reset();
  reset_dynamics_state(true);
  hold_reason.clear();
  comp_rate.clear();
  cmd_tx_rate.clear();
  mit_tx_rate.clear();
  grip_tx_rate.clear();
}

void Controller::reconfigure(const ControllerReconfigureArgs & args) {
  const auto validate = [](
    const std::optional<double> & value, const char * name, double upper, bool positive = false)
  {
    if (!value.has_value()) return;
    bounded(*value, name, 0.0, upper);
    if (positive && *value <= 0.0) {
      throw std::invalid_argument(std::string(name) + " must be finite and positive");
    }
  };
  validate(args.gravity_scale, "gravity_scale", 1.0);
  validate(args.friction_scale, "friction_scale", 1.0);
  validate(args.friction_error_epsilon, "friction_error_epsilon", 10.0);
  validate(args.friction_velocity_epsilon, "friction_velocity_epsilon", 100.0);
  validate(args.target_velocity_cutoff_hz, "target_velocity_cutoff_hz", 1000.0, true);
  validate(args.s_a, "s_a", 20.0);
  validate(args.adaptive_stiffness_b, "adaptive_stiffness_b", 10.0, true);
  validate(args.adaptive_stiffness_power, "adaptive_stiffness_power", 20.0, true);
  validate(args.offset_ramp_s, "offset_ramp_s", 30.0);

  if (args.effector.has_value() || args.update_models) {
    effector = args.effector;
    cached_auto_kd_kp_.reset();
  }
  if (args.gravity_scale.has_value()) {
    gravity_scale = *args.gravity_scale;
    if (gravity_scale == 0.0) {
      gravity_scale_applied = 0.0;
    }
  }
  if (args.friction_scale.has_value()) {
    friction_scale = *args.friction_scale;
    if (friction_scale == 0.0) {
      friction_scale_applied = 0.0;
    }
  }
  if (args.friction_error_epsilon.has_value()) {
    friction_error_epsilon = *args.friction_error_epsilon;
  }
  if (args.friction_velocity_epsilon.has_value()) {
    friction_velocity_epsilon = *args.friction_velocity_epsilon;
  }
  if (args.target_velocity_cutoff_hz.has_value()) {
    target_velocity_cutoff_hz = *args.target_velocity_cutoff_hz;
  }
  if (args.s_a.has_value()) {
    adaptive_stiffness_scale_val = *args.s_a;
    if (adaptive_stiffness_scale_val == 0.0) {
      adaptive_stiffness_scale_applied = 0.0;
    }
  }
  if (args.adaptive_stiffness_b.has_value()) {
    adaptive_stiffness_b = *args.adaptive_stiffness_b;
  }
  if (args.adaptive_stiffness_power.has_value()) {
    adaptive_stiffness_power = *args.adaptive_stiffness_power;
  }
  if (args.offset_ramp_s.has_value()) {
    offset_ramp_s = *args.offset_ramp_s;
  }
  if (args.update_models) {
    gravity_model = args.gravity_model;
    friction_model = args.friction_model;
  }
}

bool Controller::shutdown_to_drag() {
  if (mode != "drag" && (mode == "mit" || arm_.is_powered())) {
    arm_.enter_drag();
    clear_power_state();
    mode = "drag";
    return true;
  }
  return false;
}

MitTarget Controller::gravity_command(const Feedback & sample) const {
  Vec6 q{};
  for (int i = 0; i < 6; ++i) {
    q[i] = (*sample.position)[i];
  }
  MitTarget t;
  t.position = q;
  t.kp = kp;
  t.kd = kd;
  return t;
}

void Controller::start_mit() {
  power(true);
  const Feedback sample = healthy();
  if (sample.status->teach_status == 1) {
    arm_.mode("hold");
  }
  const MitTarget command = gravity_command(sample);
  gravity_scale_applied = gravity_scale;
  friction_scale_applied = friction_scale;
  adaptive_stiffness_scale_applied =
    (offset_ramp_s > 0.0) ? 0.0 : adaptive_stiffness_scale_val;
  gravity_updated = clock_();
  prev_velocity_.reset();
  vel_updated_.reset();
  target_velocity = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  target_hold_time_ = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  previous_target_.reset();
  mit_started = clock_();
  mit_ready = (sample.status->ctrl_mode == 1 && sample.status->mode_feedback == 6);
  send_mit(command, sample);
  arm_.mode("mit");
  mode = "mit";
  hold_reason.clear();
}

void Controller::set_mode(const std::string & next_mode, bool preload_mit) {
  if (!is_valid_mode(next_mode)) {
    throw std::invalid_argument("Unknown mode " + next_mode);
  }
  if (next_mode != "drag") {
    arm_.leave_drag();
  }
  if (next_mode != "standby" && next_mode != "drag" && next_mode != "hold") {
    const Feedback sample = healthy();
    if (next_mode == "mit") {
      if (sample.status->teach_status == 1) {
        arm_.mode("hold");
      }
      const double now = clock_();
      const bool has_fresh =
        (mit_target.has_value() || cartesian_mit_target.has_value()) &&
        mit_received.has_value() && (now - *mit_received <= 0.2);
      if (preload_mit && !has_fresh) {
        mit(gravity_command(sample));
      }
      if (!(mit_target.has_value() || cartesian_mit_target.has_value()) ||
          !mit_received.has_value() || clock_() - *mit_received > 0.2)
      {
        throw std::invalid_argument("Publish a fresh six-joint MIT target before entering MIT");
      }
      mit_started = clock_();
      mit_ready = false;
      gravity_scale_applied = gravity_scale;
      friction_scale_applied = friction_scale;
      adaptive_stiffness_scale_applied =
        (offset_ramp_s > 0.0) ? 0.0 : adaptive_stiffness_scale_val;
      gravity_updated = clock_();
      reset_dynamics_state(false);
      Vec6 spring_tau{};
      const MitTarget first_cmd = cartesian_mit_target.has_value()
        ? compute_cartesian_mit(*cartesian_mit_target, sample, spring_tau)
        : *mit_target;
      send_mit(first_cmd, sample, true, spring_tau);
    }
  }
  arm_.mode(next_mode);
  mode = next_mode;
  hold_reason.clear();
  if (next_mode == "mit") {
    mit_started = clock_();
    mit_ready = false;
    gravity_updated = clock_();
  } else {
    reset_dynamics_state(true);
  }
}

Feedback Controller::require_mode(const std::string & m1, const std::string & m2) {
  if (mode != m1 && (m2.empty() || mode != m2)) {
    throw std::invalid_argument("Select the matching mode before sending commands");
  }
  const Feedback sample = healthy();
  const int ctrl = sample.status->ctrl_mode;
  if (ctrl != 0 && ctrl != 1 && ctrl != 2) {
    throw std::invalid_argument(
      "Arm is under non-CAN control (ctrl_mode=" + std::to_string(ctrl) + ")");
  }
  if (sample.status->teach_status == 1) {
    arm_.mode("hold");
  }
  return sample;
}

void Controller::joints(const Vec6 & position, uint8_t speed_percent) {
  check_finite_6(position, "position");
  if (mode == "mit") {
    MitTarget cmd;
    cmd.position = position;
    if (mit_target.has_value()) {
      cmd.velocity = mit_target->velocity;
      cmd.kp = mit_target->kp;
      cmd.kd = mit_target->kd;
      cmd.torque = mit_target->torque;
    } else {
      cmd.kp = kp;
      cmd.kd = kd;
    }
    mit(cmd);
    return;
  }
  if (speed_percent < 1 || speed_percent > 100) {
    throw std::invalid_argument("speed_percent must be in 1..100");
  }
  const double now = clock_();
  ros_cmd_rate.mark(now);
  require_mode("joint");
  arm_.joints(position, speed_percent);
  cmd_tx_rate.mark(now);
}

void Controller::cartesian(const Vec6 & pose, uint8_t speed_percent) {
  check_finite_6(pose, "pose");
  if (speed_percent < 1 || speed_percent > 100) {
    throw std::invalid_argument("speed_percent must be in 1..100");
  }
  const double now = clock_();
  ros_cmd_rate.mark(now);
  require_mode("point", "linear");
  arm_.cartesian(pose, speed_percent, mode);
  cmd_tx_rate.mark(now);
}

Vec6 Controller::resolve_kd(const Vec6 & kp_in, const Vec6 & kd_in) const {
  bool all_nonneg = true;
  for (double v : kd_in) {
    if (v < 0.0) {
      all_nonneg = false;
      break;
    }
  }
  if (all_nonneg) {
    return kd_in;
  }
  if (!cached_auto_kd_kp_.has_value() || *cached_auto_kd_kp_ != kp_in) {
    const std::string eff_name = effector.has_value() ? effector->model : "teaching_handle";
    cached_auto_kd_ = max_critical_kd(
      kp_in, eff_name, gravity_model.has_value() ? &(*gravity_model) : nullptr);
    cached_auto_kd_kp_ = kp_in;
  }
  Vec6 out{};
  for (int i = 0; i < 6; ++i) {
    out[i] = (kd_in[i] < 0.0) ? cached_auto_kd_[i] : kd_in[i];
  }
  return out;
}

std::pair<Vec6, Vec6> Controller::resolve_command_gains(const MitTarget & cmd) const {
  Vec6 kp_vec{};
  bool all_kp_neg = true;
  bool all_kd_neg = true;
  for (int i = 0; i < 6; ++i) {
    if (cmd.kp[i] >= 0.0) all_kp_neg = false;
    if (cmd.kd[i] >= 0.0) all_kd_neg = false;
    kp_vec[i] = (cmd.kp[i] < 0.0) ? kp[i] : cmd.kp[i];
  }
  const Vec6 kd_vec = (all_kp_neg && all_kd_neg) ? kd : resolve_kd(kp_vec, cmd.kd);
  return {kp_vec, kd_vec};
}

void Controller::mit(const MitTarget & raw_cmd) {
  check_finite_6(raw_cmd.position, "position");
  check_finite_6(raw_cmd.velocity, "velocity");
  check_finite_6(raw_cmd.kp, "kp");
  check_finite_6(raw_cmd.kd, "kd");
  check_finite_6(raw_cmd.torque, "torque");

  MitTarget command = raw_cmd;
  bool has_neg_gain = false;
  for (int i = 0; i < 6; ++i) {
    if (command.kp[i] < 0.0 || command.kd[i] < 0.0) {
      has_neg_gain = true;
      break;
    }
  }
  if (has_neg_gain) {
    const auto [kp_res, kd_res] = resolve_command_gains(command);
    command.kp = kp_res;
    command.kd = kd_res;
  }
  for (int i = 0; i < 6; ++i) {
    command.position[i] = std::clamp(command.position[i], -12.5, 12.5);
    command.velocity[i] = std::clamp(command.velocity[i], -45.0, 45.0);
    command.kp[i] = std::clamp(command.kp[i], 0.0, 500.0);
    command.kd[i] = std::clamp(command.kd[i], 0.0, 100.0);
    const double t_max = 8.0 * JOINT_TORQUE_B[i] * JOINT_TORQUE_C[i];
    command.torque[i] = std::clamp(command.torque[i], -t_max, t_max);
  }
  mit_target = command;
  cartesian_mit_target.reset();
  admittance_.reset();
  const double now = clock_();
  mit_received = now;
  ros_cmd_rate.mark(now);
}

void Controller::cartesian_mit(const CartesianMitTarget & raw_cmd) {
  check_finite_3(raw_cmd.position, "position");
  check_finite_3(raw_cmd.tool_offset, "tool_offset");
  check_finite_6(raw_cmd.kp, "kp");
  double q_norm2 = 0.0;
  for (double c : raw_cmd.quat_wxyz) {
    if (!std::isfinite(c)) {
      throw std::invalid_argument("quat_wxyz: four finite values required");
    }
    q_norm2 += c * c;
  }
  const double q_norm = std::sqrt(q_norm2);
  if (q_norm < 1e-9) {
    throw std::invalid_argument("quat_wxyz must have non-zero norm");
  }

  CartesianMitTarget cmd = raw_cmd;
  for (double & c : cmd.quat_wxyz) {
    c /= q_norm;
  }
  for (int i = 0; i < 6; ++i) {
    if (cmd.kp[i] < 0.0) {
      throw std::invalid_argument("Cartesian MIT kp must be non-negative");
    }
  }
  cartesian_mit_target = cmd;
  mit_target.reset();
  const double now = clock_();
  mit_received = now;
  ros_cmd_rate.mark(now);
}

void Controller::update_external_wrench(
  const Vec6 & wrench, std::string_view frame_id, double stamp_s, double now_s) noexcept
{
  for (double v : wrench) {
    if (!std::isfinite(v)) {
      return;
    }
  }
  // 主循环每周期成批处理回调，采样间隔只能取自消息时间戳
  const WrenchFrame frame = parse_wrench_frame(frame_id);
  const double dt = stamp_s - wrench_stamp_;
  const double fc = admittance_config.wrench_lpf_hz;
  const double alpha =
    (external_wrench_.valid && frame == external_wrench_.frame && fc > 0.0 && dt > 0.0)
    ? 1.0 - std::exp(-detail::kTwoPi * fc * dt) : 1.0;
  for (size_t i = 0; i < 6; ++i) {
    external_wrench_.wrench[i] += alpha * (wrench[i] - external_wrench_.wrench[i]);
  }
  wrench_stamp_ = stamp_s;
  external_wrench_.frame = frame;
  external_wrench_.received_at = now_s;
  external_wrench_.valid = true;
}

void Controller::set_admittance_config(const CartesianAdmittanceConfig & cfg) noexcept {
  const bool toggled = (admittance_config.enabled != cfg.enabled);
  admittance_config = cfg;
  if (toggled || !cfg.enabled) {
    admittance_.reset();
  }
}

MitTarget Controller::compute_cartesian_mit(
  const CartesianMitTarget & cart, const Feedback & sample,
  Vec6 & spring_tau)
{
  spring_tau = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  Vec6 q_meas{};
  Vec6 q_eff{};
  for (int i = 0; i < 6; ++i) {
    q_meas[i] = (*sample.position)[i];
    q_eff[i] = q_meas[i] +
      (gravity_model.has_value() ? gravity_model->joint(i + 1).angle_offset : 0.0);
  }
  MitTarget out;
  out.position = q_meas;

  if (!admittance_config.enabled) {
    const Eigen::Map<const Eigen::Matrix<double, 6, 1>> raw_kp(cart.kp.data());
    if (raw_kp.maxCoeff() <= 0.0) {
      return out;
    }
  }

  const FkResult fk = fast_fk(q_eff, cart.tool_offset);
  const Eigen::Map<const Eigen::Vector3d> p_curr(fk.centers[6].data());
  const Eigen::Matrix3d r_curr =
    Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(&fk.rots[5][0][0]);

  Eigen::Matrix<double, 6, 6> j_mat;
  for (int i = 0; i < 6; ++i) {
    const Eigen::Map<const Eigen::Vector3d> z_i(fk.axes[i].data());
    const Eigen::Map<const Eigen::Vector3d> o_i(fk.origins[i].data());
    j_mat.block<3, 1>(0, i) = z_i.cross(p_curr - o_i);
    j_mat.block<3, 1>(3, i) = z_i;
  }

  // 阶段 1：高通 20 kHz 电机 ESC 零延迟稳定阻尼（抑制 >22 rad/s 腕部高频与 10 ms CAN 延迟负阻尼）
  //       + 低频 200 Hz 严格半正定任务空间解耦阻尼（3x3 闭式特征分解，零平转耦合）
  constexpr double kHfCutoffOmega = 22.0;
  constexpr double kHfZeta = 0.70;
  constexpr double kDelayCompS = 0.010;
  constexpr double kTaskDampingZeta = 0.85;
  // 软件环约 20 ms 延迟使 >11 Hz 的软件阻尼反相，低通测量速度以免泵激约 23 Hz 的电机侧传动模态
  constexpr double kDampingVelLpfHz = 10.0;
  // 软件环总延迟（反馈时龄 + 机械臂指令通路 + 零阶保持）实测 19–21 ms，取偏小值避免过度外推
  constexpr double kLoopDelayS = 0.018;
  constexpr double kMaxCanRate = 22.0;
  constexpr double kDlsLambda2 = 1e-4;
  static constexpr std::array<long, 6> kCarrierLsbMult = {{2, 2, 2, 6, 6, 6}};
  static const std::string kDefaultEffector = "teaching_handle";

  const std::string & eff_name = effector.has_value() ? effector->model : kDefaultEffector;
  const std::optional<double> eff_mass =
    effector.has_value() ? std::optional<double>(effector->mass_kg) : std::nullopt;
  const std::optional<Vec3> eff_com =
    effector.has_value() ? std::optional<Vec3>(effector->com_m) : std::nullopt;
  const Mat6 mass_mat = gravity_model.has_value()
    ? gravity_model->mass_matrix(q_meas, eff_name, eff_mass, eff_com)
    : joint_mass_matrix(q_meas, eff_name, eff_mass, eff_com);
  const Eigen::Map<const Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> m_full(&mass_mat[0][0]);

  const Eigen::Matrix<double, 6, 1> m_vec = m_full.diagonal().cwiseMax(1e-6);
  const Eigen::Matrix<double, 6, 1> inv_m = m_vec.cwiseInverse();
  const Eigen::Matrix<double, 6, 1> inv_sqrt_m = inv_m.cwiseSqrt();

  // 任务空间移动度块 A_vv = J_v M^{-1} J_v^T, A_ww = J_w M^{-1} J_w^T（供有效惯量、延迟带宽推导与 3x3 裁剪复用）
  const auto j_v = j_mat.topRows<3>();
  const auto j_w = j_mat.bottomRows<3>();
  const Eigen::Matrix3d a_vv = j_v * inv_m.asDiagonal() * j_v.transpose();
  const Eigen::Matrix3d a_ww = j_w * inv_m.asDiagonal() * j_w.transpose();
  const double m_eff = (a_vv.trace() > 1e-6) ? std::clamp(3.0 / a_vv.trace(), 0.4, 8.0) : 1.5;
  const double i_eff = (a_ww.trace() > 1e-6) ? std::clamp(3.0 / a_ww.trace(), 0.005, 0.5) : 0.03;

  // 阶段 2（可选）：200 Hz 外环标量各向同性解耦导纳（合并在同一控制周期内，默认关闭）
  Eigen::Vector3d p_des;
  Eigen::Matrix3d r_des;
  Eigen::Matrix<double, 6, 1> twist_ff = Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> acc_ff = Eigen::Matrix<double, 6, 1>::Zero();
  Vec6 eff_kp;
  const double now_s = clock_();
  if (admittance_config.enabled) {
    const auto adm = admittance_.step(
      cart, p_curr, r_curr, external_wrench_, admittance_config, now_s, m_eff, i_eff);
    p_des = adm.position;
    r_des = adm.rotation;
    twist_ff << adm.linear_velocity, adm.angular_velocity;
    acc_ff << adm.linear_acceleration, adm.angular_acceleration;
    eff_kp = adm.kp;
  } else {
    p_des = Eigen::Map<const Eigen::Vector3d>(cart.position.data());
    r_des = Eigen::Quaterniond(
      cart.quat_wxyz[0], cart.quat_wxyz[1],
      cart.quat_wxyz[2], cart.quat_wxyz[3]).toRotationMatrix();
    eff_kp = cart.kp;
  }

  const Eigen::Map<const Eigen::Matrix<double, 6, 1>> kp_vec(eff_kp.data());
  if (kp_vec.maxCoeff() <= 0.0) {
    return out;
  }

  const Vec6 dq = sample.has_velocity_torque
    ? sample.velocity
    : Vec6{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  const double dt_d = now_s - damping_dq_time_;
  const double a_d = (dt_d > 0.0 && dt_d < 0.1)
    ? 1.0 - std::exp(-detail::kTwoPi * kDampingVelLpfHz * dt_d) : 1.0;
  for (int i = 0; i < 6; ++i) {
    damping_dq_[i] += a_d * (dq[i] - damping_dq_[i]);
  }
  damping_dq_time_ = now_s;
  const Eigen::Vector3d e_r = rotation_error_vec(r_des, r_curr);

  // 仅将高频模态（w_hf = omega^2 / (omega^2 + omega_c^2)）交给 20 kHz 硬件 ESC 阻尼
  const Eigen::Matrix<double, 6, 6> k_q = j_mat.transpose() * kp_vec.asDiagonal() * j_mat;
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix<double, 6, 6>> eig_k(
    inv_sqrt_m.asDiagonal() * k_q * inv_sqrt_m.asDiagonal());
  Eigen::Matrix<double, 6, 1> kd_hf = Eigen::Matrix<double, 6, 1>::Zero();
  if (eig_k.info() == Eigen::Success) {
    Eigen::Matrix<double, 6, 1> r_hf;
    for (int m = 0; m < 6; ++m) {
      const double w2 = std::max(eig_k.eigenvalues()(m), 0.0);
      const double w_hf = w2 / (w2 + kHfCutoffOmega * kHfCutoffOmega);
      r_hf(m) = w_hf * (2.0 * kHfZeta * std::sqrt(w2) + kDelayCompS * w2);
    }
    kd_hf = m_vec.cwiseProduct(eig_k.eigenvectors().cwiseAbs2() * r_hf);
  }
  for (int i = 0; i < 6; ++i) {
    out.kd[i] = std::clamp(std::max(2.0 * MIT_KD_LSB[i], kd_hf(i)), 0.0, 100.0);
  }

  const Eigen::Vector3d d_v_vec =
    (2.0 * kTaskDampingZeta) * (m_eff * kp_vec.head<3>().cwiseMax(0.0)).cwiseSqrt();
  const Eigen::Vector3d d_w_vec =
    (2.0 * kTaskDampingZeta) * (i_eff * kp_vec.tail<3>().cwiseMax(0.0)).cwiseSqrt();

  // 代数降维：M^{-1/2} J_b^T D_b J_b M^{-1/2} 的 3 个非零特征值恒等于 3x3 对称阵
  // G_b = D_b^{1/2} A_bb D_b^{1/2} 的特征值；用闭式解析 computeDirect(3x3) 裁剪后，
  // J_b^T * f_damp 与原 6x6 特征裁剪在机器精度内完全等价且零平转耦合。
  auto damped_block_wrench = [&](
    const Eigen::Matrix3d & a_bb,
    const Eigen::Vector3d & d_vec,
    const Eigen::Vector3d & v_task) -> Eigen::Vector3d
  {
    const Eigen::Vector3d s = d_vec.cwiseSqrt();
    if (s.maxCoeff() <= 0.0) {
      return Eigen::Vector3d::Zero();
    }
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig;
    eig.computeDirect(s.asDiagonal() * a_bb * s.asDiagonal());
    if (eig.info() != Eigen::Success) {
      return Eigen::Vector3d::Zero();
    }
    Eigen::Vector3d scale;
    for (int k = 0; k < 3; ++k) {
      const double lam = eig.eigenvalues()(k);
      scale(k) = (lam > kMaxCanRate) ? (kMaxCanRate / lam) : 1.0;
    }
    const Eigen::Vector3d z = eig.eigenvectors().transpose() * s.cwiseProduct(v_task);
    return s.cwiseProduct(eig.eigenvectors() * scale.cwiseProduct(z));
  };

  const Eigen::Map<const Eigen::Matrix<double, 6, 1>> dq_vec(damping_dq_.data());
  const Eigen::Matrix<double, 6, 1> v_ee = j_mat * dq_vec;

  Eigen::Matrix<double, 6, 1> wrench_net;
  wrench_net.head<3>() = kp_vec.head<3>().cwiseProduct(p_des - p_curr);
  wrench_net.tail<3>() = kp_vec.tail<3>().cwiseProduct(e_r);

  Eigen::Map<Eigen::Matrix<double, 6, 1>>(spring_tau.data()) =
    j_mat.transpose() * wrench_net;

  wrench_net.head<3>() -=
    damped_block_wrench(a_vv, d_v_vec, v_ee.head<3>() - twist_ff.head<3>());
  wrench_net.tail<3>() -=
    damped_block_wrench(a_ww, d_w_vec, v_ee.tail<3>() - twist_ff.tail<3>());

  Eigen::Matrix<double, 6, 1> tau_raw = j_mat.transpose() * wrench_net;
  if (admittance_config.enabled) {
    // 阻尼最小二乘映射到关节空间，奇异附近不放大
    const Eigen::LDLT<Eigen::Matrix<double, 6, 6>> jjt(
      j_mat * j_mat.transpose() + kDlsLambda2 * Eigen::Matrix<double, 6, 6>::Identity());
    // 硬件 kd 以参考关节速度为目标，否则关节空间阻尼会拖拽运动并带出平转耦合
    Eigen::Map<Eigen::Matrix<double, 6, 1>>(out.velocity.data()) =
      j_mat.transpose() * jjt.solve(twist_ff);
    if (admittance_config.accel_ff_gain > 0.0) {
      tau_raw += admittance_config.accel_ff_gain *
        (m_full * (j_mat.transpose() * jjt.solve(acc_ff)));
    }
  }
  for (int i = 0; i < 6; ++i) {
    const double t_max = 8.0 * JOINT_TORQUE_B[i] * JOINT_TORQUE_C[i];
    const double tau_i = std::clamp(tau_raw(i), -t_max, t_max);
    // 硬件 kp 取 diag(J^T K J)：折叠后总力矩 = tau(q_meas) + kp_foc (q_meas - q)，对角刚度不经软件环延迟
    const double kp_foc = static_cast<double>(std::clamp<long>(
      std::lrint(k_q(i, i) / MIT_KP_LSB[i]), kCarrierLsbMult[i], MIT_KP_STEPS)) * MIT_KP_LSB[i];
    // 弹簧中心按参考速度外推一个环路延迟，跟随参考运动时不产生关节空间拖拽
    const double q_pred = q_meas[i] + kLoopDelayS * out.velocity[i];
    const double dq_fold = std::clamp(
      tau_i / kp_foc,
      std::max(-0.8, -11.5 - q_pred),
      std::min(0.8, 11.5 - q_pred));
    out.kp[i] = kp_foc;
    out.position[i] = q_pred + dq_fold;
    out.torque[i] = tau_i - kp_foc * dq_fold;
  }
  return out;
}

void Controller::release_mit() {
  mit_target.reset();
  cartesian_mit_target.reset();
  mit_received.reset();
  admittance_.reset();
}

void Controller::reset_wrench_estimation() {
  prev_velocity_.reset();
  vel_updated_.reset();
  joint_acceleration = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  inertia_torque = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  external_torque = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  end_wrench = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
}

Vec6 Controller::update_acceleration(
  const Feedback & sample, const MitTarget & command, double now)
{
  const bool has_vel = sample.has_velocity_torque;
  const Vec6 velocity = has_vel ? sample.velocity : command.velocity;
  Vec6 accel{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  if (has_vel) {
    const Vec6 vel_now = sample.velocity;
    if (!prev_velocity_.has_value() || !vel_updated_.has_value()) {
      prev_velocity_ = vel_now;
      vel_updated_ = now;
    } else {
      const double dt_vel = now - *vel_updated_;
      if ((0.0 <= dt_vel && dt_vel < 0.0015) ||
          (vel_now == *prev_velocity_ && 0.0 <= dt_vel && dt_vel < 0.0045))
      {
        accel = joint_acceleration;
      } else if (0.0015 <= dt_vel && dt_vel <= 0.2) {
        const double alpha = dt_vel / (0.04 + dt_vel);
        for (int i = 0; i < 6; ++i) {
          accel[i] = (1.0 - alpha) * joint_acceleration[i] +
                     alpha * ((vel_now[i] - (*prev_velocity_)[i]) / dt_vel);
        }
        prev_velocity_ = vel_now;
        vel_updated_ = now;
      } else {
        prev_velocity_ = vel_now;
        vel_updated_ = now;
      }
    }
  } else {
    prev_velocity_.reset();
    vel_updated_.reset();
  }
  joint_acceleration = accel;
  return velocity;
}

Vec6 Controller::update_target_velocity(const Vec6 & target_position, double elapsed) {
  if (!previous_target_.has_value()) {
    previous_target_ = target_position;
    target_velocity = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    target_hold_time_ = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    return target_velocity;
  }
  if (elapsed <= 0.0) {
    return target_velocity;
  }
  const double alpha = 1.0 - std::exp(-2.0 * kPi * target_velocity_cutoff_hz * elapsed);
  for (int i = 0; i < 6; ++i) {
    target_hold_time_[i] += elapsed;
    if (target_position[i] != (*previous_target_)[i]) {
      const double raw = (target_position[i] - (*previous_target_)[i]) / target_hold_time_[i];
      target_velocity[i] += alpha * (raw - target_velocity[i]);
      (*previous_target_)[i] = target_position[i];
      target_hold_time_[i] = 0.0;
    } else if (target_hold_time_[i] > TARGET_STALE_SECONDS) {
      target_velocity[i] -= alpha * target_velocity[i];
    }
  }
  return target_velocity;
}

std::pair<Vec6, Vec6> Controller::resolve_adaptive_gains(
  const Vec6 & base_kp, const Vec6 & base_kd, const Vec6 & position_errors) const
{
  const double amount = adaptive_stiffness_scale_applied;
  if (amount <= 0.0) {
    return {base_kp, base_kd};
  }
  Vec6 kp_out{}, kd_out{};
  for (int i = 0; i < 6; ++i) {
    const double kp_f = base_kp[i];
    const double kd_f = base_kd[i];
    if (kp_f <= 0.0 || kd_f <= 0.0) {
      kp_out[i] = kp_f;
      kd_out[i] = kd_f;
      continue;
    }
    const double mult = compute_adaptive_stiffness_scale(
      position_errors[i], amount, adaptive_stiffness_b, adaptive_stiffness_power);
    const double kp_new = std::min(500.0, kp_f * mult);
    const double scale_real = kp_new / kp_f;
    const double kd_new = std::min(100.0, kd_f * std::sqrt(scale_real));
    kp_out[i] = kp_new;
    kd_out[i] = kd_new;
  }
  return {kp_out, kd_out};
}

void Controller::update_wrench_estimate(
  const MitTarget & command,
  const Feedback & sample,
  const Vec6 & resolved_kp,
  const Vec6 & resolved_kd,
  const Vec6 & velocity,
  const std::optional<Vec6> & raw_gravity,
  const std::optional<Vec6> & applied_gravity,
  const std::optional<Vec6> & raw_friction,
  const std::optional<Vec6> & applied_friction)
{
  const bool real_hw = arm_.is_real_hardware();
  Vec6 q_meas{};
  for (int i = 0; i < 6; ++i) {
    q_meas[i] = (*sample.position)[i];
  }
  for (int i = 0; i < 6; ++i) {
    const long raw_uint = (resolved_kp[i] > 0.0)
      ? std::lrint(resolved_kp[i] / MIT_KP_LSB[i])
      : 0;
    double kp_eff = 0.0;
    if (raw_uint > 0) {
      kp_eff = real_hw
        ? (static_cast<double>(std::min<long>(4095, raw_uint)) * MIT_KP_LSB[i])
        : resolved_kp[i];
    }
    const double uncomp_g = (raw_gravity.has_value() && applied_gravity.has_value())
      ? ((*raw_gravity)[i] - (*applied_gravity)[i])
      : 0.0;
    const double uncomp_f = (raw_friction.has_value() && applied_friction.has_value())
      ? ((*raw_friction)[i] - (*applied_friction)[i])
      : 0.0;
    external_torque[i] =
      kp_eff * (q_meas[i] - command.position[i]) +
      resolved_kd[i] * (velocity[i] - command.velocity[i]) -
      command.torque[i] +
      inertia_torque[i] +
      uncomp_g +
      uncomp_f;
  }
  end_wrench = end_effector_wrench(
    external_torque, q_meas, gravity_model.has_value() ? &(*gravity_model) : nullptr);
}

void Controller::send_mit(
  const MitTarget & command, const Feedback & sample,
  bool compute_wrench, const Vec6 & spring_tau)
{
  std::optional<double> eff_mass;
  std::optional<Vec3> eff_com;
  if (effector.has_value()) {
    eff_mass = effector->mass_kg;
    eff_com = effector->com_m;
  }
  const double now = clock_();
  const double dt = std::max(0.0, now - gravity_updated);
  gravity_scale_applied += std::clamp(gravity_scale - gravity_scale_applied, -dt, dt);
  friction_scale_applied += std::clamp(friction_scale - friction_scale_applied, -dt, dt);
  if (offset_ramp_s <= 0.0) {
    adaptive_stiffness_scale_applied = adaptive_stiffness_scale_val;
  } else if (mit_ready) {
    const double sa_step = dt * std::max(1.0, std::abs(adaptive_stiffness_scale_val)) / offset_ramp_s;
    adaptive_stiffness_scale_applied += std::clamp(
      adaptive_stiffness_scale_val - adaptive_stiffness_scale_applied, -sa_step, sa_step);
  }
  gravity_updated = now;

  Vec6 q_meas{};
  Vec6 position_errors{};
  for (int i = 0; i < 6; ++i) {
    q_meas[i] = (*sample.position)[i];
    position_errors[i] = command.position[i] - q_meas[i];
  }
  const Vec6 step_target_vel = update_target_velocity(command.position, dt);
  Vec6 target_velocities{};
  for (int i = 0; i < 6; ++i) {
    target_velocities[i] =
      (std::abs(command.velocity[i]) > 1e-9) ? command.velocity[i] : step_target_vel[i];
  }
  const bool is_cart_mit = cartesian_mit_target.has_value();
  const Vec6 base_kd = resolve_kd(command.kp, command.kd);
  const auto [effective_kp, resolved_kd] = is_cart_mit
    ? std::pair<Vec6, Vec6>{command.kp, base_kd}
    : resolve_adaptive_gains(command.kp, base_kd, position_errors);
  applied_kp = effective_kp;
  applied_kd = resolved_kd;

  const Vec6 raw_gravity = gravity_model.has_value()
    ? gravity_model->torques(q_meas, eff_mass, eff_com)
    : gravity_torques(q_meas, eff_mass, eff_com);
  Vec6 g_vec{};
  for (int i = 0; i < 6; ++i) {
    g_vec[i] = gravity_scale_applied * raw_gravity[i];
  }

  const Vec6 velocity = compute_wrench
    ? update_acceleration(sample, command, now)
    : (sample.has_velocity_torque ? sample.velocity : command.velocity);

  Vec6 static_frictions{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  if (gravity_model.has_value()) {
    for (int i = 0; i < 6; ++i) {
      static_frictions[i] = gravity_model->joint(i + 1).static_friction;
    }
  }
  std::array<bool, 6> active_imp{};
  Vec6 stiction_errors{}, stiction_target_vels{};
  // 有速度参考的关节（动、静摩擦）都按参考补偿，不随测量噪声、振动与反馈力矩换向
  Vec6 friction_velocity = velocity;
  for (int i = 0; i < 6; ++i) {
    const bool has_ref_vel = std::abs(command.velocity[i]) > 1e-9;
    if (has_ref_vel) {
      friction_velocity[i] = command.velocity[i];
    }
    active_imp[i] =
      (resolved_kd[i] >= MIT_KD_LSB[i]) && (std::lrint(effective_kp[i] / MIT_KP_LSB[i]) > 0);
    if (!active_imp[i]) {
      continue;
    }
    if (is_cart_mit) {
      const double stiction_kp = (kp[i] > 0.0) ? kp[i] : effective_kp[i];
      stiction_errors[i] = spring_tau[i] / stiction_kp;
      stiction_target_vels[i] = command.velocity[i];
    } else if (has_ref_vel) {
      stiction_target_vels[i] = command.velocity[i];
    } else {
      stiction_errors[i] = position_errors[i];
      stiction_target_vels[i] = target_velocities[i];
    }
  }
  const Vec6 raw_friction = friction_model.has_value()
    ? friction_model->torques(
        q_meas, friction_velocity, stiction_errors, stiction_target_vels,
        raw_gravity, static_frictions,
        friction_error_epsilon, friction_velocity_epsilon, active_imp)
    : Vec6{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  Vec6 f_vec{{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  if (friction_scale_applied != 0.0) {
    for (int i = 0; i < 6; ++i) {
      f_vec[i] = friction_scale_applied * raw_friction[i];
    }
  }

  MitTarget out;
  out.velocity = command.velocity;
  out.kp = effective_kp;
  out.kd = resolved_kd;
  for (int i = 0; i < 6; ++i) {
    const double q = command.position[i];
    const double g = g_vec[i];
    const double f = f_vec[i];
    const double kp_i = effective_kp[i];
    double offset = 0.0;
    double residual = g;
    if (active_imp[i]) {
      const double lo = std::max(-MAX_GRAVITY_OFFSET, -MIT_POSITION_LIMIT - q);
      const double hi = std::min(MAX_GRAVITY_OFFSET, MIT_POSITION_LIMIT - q);
      const double raw = g / kp_i;
      offset = std::clamp(raw, lo, hi);
      residual = (offset == raw) ? 0.0 : (g - offset * kp_i);
    }
    out.gravity_offset[i] = offset;
    out.position[i] = q + offset;
    out.torque[i] = command.torque[i] + residual + f;
  }
  arm_.mit(out);
  comp_rate.mark(now);
  mit_tx_rate.mark(now);
  cmd_tx_rate.mark(now);
  last_mit_command_ = command;
  gravity = g_vec;
  friction = f_vec;
  output_torque = out.torque;

  if (compute_wrench) {
    bool any_acc = false;
    for (double a : joint_acceleration) {
      if (a != 0.0) {
        any_acc = true;
        break;
      }
    }
    if (any_acc) {
      const std::string eff_name = effector.has_value() ? effector->model : "teaching_handle";
      const Vec6 inertias = gravity_model.has_value()
        ? gravity_model->inertias(q_meas, eff_name, eff_mass, eff_com)
        : joint_inertias(q_meas, eff_name, eff_mass, eff_com);
      for (int i = 0; i < 6; ++i) {
        inertia_torque[i] = inertias[i] * joint_acceleration[i];
      }
    } else {
      inertia_torque = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
    }
    update_wrench_estimate(
      command, sample, effective_kp, resolved_kd, velocity,
      raw_gravity, g_vec, raw_friction, f_vec);
  }

  const bool external_grip_active =
    gripper_received_.has_value() && (0.0 <= now - *gripper_received_) &&
    (now - *gripper_received_ <= 0.2);
  if (!external_grip_active) {
    if (!mit_target.has_value() && !cartesian_mit_target.has_value()) {
      apply_gripper((*sample.position)[6], 0.0, sample, false);
    } else if (gripper_assist_active_) {
      arm_.grip((*sample.position)[6], 0.0);
      gripper_friction = 0.0;
      gripper_assist_active_ = false;
    }
  }
}

void Controller::apply_gripper(
  double width_cmd, double effort_cmd, const Feedback & sample, bool explicit_cmd)
{
  double width = width_cmd;
  double effort = effort_cmd;
  const bool was_assist = gripper_assist_active_;
  if (friction_model.has_value() && friction_model->gripper.has_value() &&
      friction_scale_applied > 0.0 && sample.position.has_value())
  {
    std::tie(width, effort, gripper_friction) =
      friction_model->gripper->compensate_command(
        width, effort, (*sample.position)[6], sample.gripper_velocity, friction_scale_applied);
    gripper_assist_active_ = (effort_cmd <= 0.0 && effort > 0.0);
  } else {
    gripper_friction = 0.0;
    gripper_assist_active_ = false;
  }
  if (effort <= 0.0 && !was_assist &&
      (!explicit_cmd || (arm_.is_real_hardware() && !sample.enabled[6])))
  {
    return;
  }
  arm_.grip(width, effort, !gripper_assist_active_);
  grip_tx_rate.mark(clock_());
}

void Controller::gripper(double width, double effort) {
  if (!std::isfinite(width) || !std::isfinite(effort)) {
    throw std::invalid_argument("gripper width and effort must be finite");
  }
  const double clamped_effort = std::clamp(effort, 0.0, 5.0);
  const Feedback sample = healthy(false);
  gripper_received_ = clock_();
  apply_gripper(width, clamped_effort, sample, true);
}

Feedback Controller::watchdog(bool compute_wrench) {
  if (mode == "mit") {
    std::optional<Feedback> sample;
    try {
      sample = healthy();
      const double now = clock_();
      MitTarget command;
      Vec6 spring_tau{};
      const bool fresh_rx = mit_received.has_value() && (now - *mit_received <= 0.2);
      if (fresh_rx && cartesian_mit_target.has_value()) {
        command = compute_cartesian_mit(*cartesian_mit_target, *sample, spring_tau);
      } else if (fresh_rx && mit_target.has_value()) {
        command = *mit_target;
      } else {
        if (mit_target.has_value() || cartesian_mit_target.has_value()) {
          mit_target.reset();
          cartesian_mit_target.reset();
          admittance_.reset();
          arm_.grip((*sample->position)[6], 0.0);
        }
        command = gravity_command(*sample);
      }
      const bool ready = (sample->status->ctrl_mode == 1 && sample->status->mode_feedback == 6);
      if (!ready) {
        if (sample->status->ctrl_mode == 0 || sample->status->ctrl_mode == 2) {
          if (sample->status->teach_status == 1) {
            arm_.mode("hold");
            return *sample;
          }
          send_mit(command, *sample, compute_wrench, spring_tau);
          arm_.mode("mit");
          hold_reason.clear();
          return *sample;
        }
        if (mit_ready || now - mit_started > 0.2) {
          throw std::invalid_argument("Arm did not acknowledge or left external MIT mode");
        }
        return *sample;
      }
      mit_ready = true;
      send_mit(command, *sample, compute_wrench, spring_tau);
      hold_reason.clear();
    } catch (const std::exception & error) {
      hold_reason = error.what();
      try {
        arm_.retain_mit();
        const double now_ret = clock_();
        mit_tx_rate.mark(now_ret);
        cmd_tx_rate.mark(now_ret);
        if (compute_wrench && sample.has_value() && sample->position.has_value() &&
            last_mit_command_.has_value())
        {
          inertia_torque = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
          std::optional<double> eff_mass;
          std::optional<Vec3> eff_com;
          if (effector.has_value()) {
            eff_mass = effector->mass_kg;
            eff_com = effector->com_m;
          }
          Vec6 q_meas{};
          for (int i = 0; i < 6; ++i) q_meas[i] = (*sample->position)[i];
          const Vec6 raw_g = gravity_model.has_value()
            ? gravity_model->torques(q_meas, eff_mass, eff_com)
            : gravity_torques(q_meas, eff_mass, eff_com);
          const Vec6 vel = sample->has_velocity_torque
            ? sample->velocity
            : last_mit_command_->velocity;
          update_wrench_estimate(
            *last_mit_command_, *sample, applied_kp, applied_kd, vel,
            raw_g, gravity, std::nullopt, std::nullopt);
        }
      } catch (const std::exception & send_error) {
        throw std::invalid_argument(
          std::string(error.what()) + "; last MIT output retained locally; retransmission failed: " +
          send_error.what() + "; no disable requested");
      }
      throw std::invalid_argument(
        std::string(error.what()) + "; retaining last MIT output; no disable requested");
    }
    return *sample;
  }
  return arm_.snapshot();
}

}  // namespace piper_x_driver
