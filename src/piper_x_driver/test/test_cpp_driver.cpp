#include <gtest/gtest.h>
#include <yaml-cpp/yaml.h>

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include <rclcpp/rclcpp.hpp>
#include <std_msgs/msg/bool.hpp>
#include <std_msgs/msg/string.hpp>
#include <std_srvs/srv/set_bool.hpp>

#include "piper_x_driver/can_protocol.hpp"
#include "piper_x_driver/configuration.hpp"
#include "piper_x_driver/controller.hpp"
#include "piper_x_driver/node.hpp"
#include "piper_x_interfaces/msg/cartesian_command.hpp"
#include "piper_x_interfaces/msg/joint_command.hpp"
#include "piper_x_interfaces/msg/mit_command.hpp"
#include "piper_x_interfaces/srv/calibrate_effector.hpp"
#include "piper_x_interfaces/srv/configure_arm.hpp"
#include "piper_x_interfaces/srv/enable.hpp"
#include "piper_x_interfaces/srv/set_mode.hpp"

namespace piper_x_driver {
namespace {

class MockArm final : public ArmBackend {
public:
  explicit MockArm(std::string ch = "can0") : ch_(std::move(ch)) {
    pos_ = {{0.0, 0.5, -0.5, 0.0, 0.0, 0.0, 0.02}};
    status_ = ArmStatusFields{0, 0, 1, 0, 0, 0, 0};
  }

  std::string channel() const override { return ch_; }
  bool is_real_hardware() const override { return false; }
  bool is_powered() const override { return powered_; }
  uint64_t can_rx_updates() const override { return updates_; }

  Feedback snapshot() override {
    Feedback fb;
    fb.position = pos_;
    fb.velocity = vel_;
    fb.status = status_;
    fb.enabled = enabled_;
    fb.age.fill(0.0);
    fb.pose = Vec6{{0.2, 0.0, 0.2, 0.0, 0.0, 0.0}};
    fb.has_velocity_torque = true;
    return fb;
  }

  void calibrate_effector() override {
    calls.emplace_back("calibrate_effector");
    pos_[6] = 0.0;
  }

  void power(bool en, double /*width*/) override {
    calls.emplace_back(en ? "power_on" : "power_off");
    powered_ = en;
    enabled_.fill(en);
    if (!en) {
      mode_ = "standby";
      mit_out_.reset();
    }
  }

  void mode(const std::string & name) override {
    calls.emplace_back("mode:" + name);
    mode_ = name;
    if (name == "drag" || name == "hold") {
      status_.ctrl_mode = 2;
      status_.teach_status = (name == "drag") ? 1 : 2;
      status_.mode_feedback = 0;
    } else if (name == "mit") {
      status_.ctrl_mode = 1;
      status_.teach_status = 0;
      status_.mode_feedback = 6;
    } else {
      // Match real arm_3/arm_4 firmware: standalone 0x151 without target frames
      // drops ctrl_mode back to 0 and keeps previous mode_feedback (e.g. 6).
      status_.ctrl_mode = 0;
      status_.teach_status = 0;
    }
  }

  void leave_drag() override {
    if (mode_ == "drag") {
      mode_ = "standby";
    }
  }

  void enter_drag() override {
    mode("drag");
    powered_ = false;
    mit_out_.reset();
  }

  void joints(const Vec6 & p, uint8_t /*speed*/) override {
    calls.emplace_back("joints");
    status_.ctrl_mode = 1;
    status_.mode_feedback = 1;
    for (size_t i = 0; i < 6; ++i) pos_[i] = p[i];
  }

  void cartesian(const Vec6 & p, uint8_t /*speed*/, const std::string & m) override {
    calls.emplace_back("cartesian:" + m);
    status_.ctrl_mode = 1;
    status_.mode_feedback = (m == "point") ? 0 : 2;
    pose_ = p;
  }

  void mit(const MitTarget & cmd) override {
    calls.emplace_back("mit");
    mit_out_ = cmd;
    mit_history.push_back(cmd);
  }

  void retain_mit() override {
    if (!mit_out_.has_value()) {
      throw std::runtime_error("no mit output");
    }
    calls.emplace_back("retain_mit");
  }

  void grip(double w, double eff, bool) override {
    calls.emplace_back("grip");
    if (eff > 0.0) pos_[6] = w;
  }

  void close() override {
    if (mode_ != "drag" && (mode_ == "mit" || powered_)) {
      enter_drag();
    }
  }

  std::string ch_;
  std::array<double, 7> pos_{};
  Vec6 vel_{};
  Vec6 pose_{{0.2, 0.0, 0.2, 0.0, 0.0, 0.0}};
  std::array<bool, 7> enabled_{{false, false, false, false, false, false, false}};
  ArmStatusFields status_{};
  bool powered_{false};
  std::string mode_{"standby"};
  std::optional<MitTarget> mit_out_;
  std::vector<MitTarget> mit_history;
  uint64_t updates_{1};
  std::vector<std::string> calls;
};

TEST(PiperXDriverCppTest, FleetConfigAndDynamicsLoadCleanly) {
  FleetConfig fleet(default_config_path());
  ASSERT_EQ(fleet.arms.size(), 4u);
  EXPECT_EQ(fleet.arms[0].can_port, "can0");
  EXPECT_EQ(fleet.arms[3].can_port, "can3");

  // Example calibration files do not exist, so the arms load uncalibrated.
  const auto & a3 = fleet.arm("arm_3");
  EXPECT_EQ(fleet.friction_model("arm_3"), nullptr);
  const auto * gm = fleet.gravity_model("arm_3");
  ASSERT_NE(gm, nullptr);

  const Vec6 q{{0.1, 0.5, -0.8, 0.2, -0.3, 0.1}};
  const Vec6 g = gm->torques(q, fleet.effectors.at(a3.end_effector).mass_kg,
                             fleet.effectors.at(a3.end_effector).com_m);
  for (double val : g) {
    EXPECT_TRUE(std::isfinite(val));
  }
}

TEST(PiperXDriverCppTest, EccentricPayloadChangesWristGravityAndInertia) {
  auto model = ArmGravityModel{}.for_effector("gripper_with_wrench").with_added_mass(0.1);
  const Vec6 q{{0.0, 0.9, -1.5, 0.0, 0.0, 1.57}};
  const auto centered = model.effector_body();
  const auto old_torque = model.torques(q);
  model.added_com_m = Vec3{{0.0, -0.06, 0.085}};
  const auto path = std::filesystem::current_path() / "eccentric_payload_test.yaml";
  save_gravity_model(model, path.string());
  const auto restored = load_gravity_model(path.string());
  std::filesystem::remove(path);
  EXPECT_EQ(restored.added_com_m, model.added_com_m);
  const auto body = restored.effector_body();
  EXPECT_DOUBLE_EQ(body.mass_kg, centered.mass_kg);
  EXPECT_GT(body.inertia[2][2], centered.inertia[2][2]);
  EXPECT_GT(std::abs(restored.torques(q)[5] - old_torque[5]), 0.01);
}

TEST(PiperXDriverCppTest, CalibratedTerminalReplacesNominalAndManualMass) {
  auto model = ArmGravityModel{}.for_effector("gripper_with_wrench").with_added_mass(0.1);
  model.calibrated_mass_kg = 1.02;
  model.calibrated_com_m = Vec3{{0.002, -0.01, 0.07}};
  const auto path = std::filesystem::current_path() / "calibrated_terminal_test.yaml";
  save_gravity_model(model, path.string());
  const auto loaded = load_gravity_model(path.string());
  std::filesystem::remove(path);
  const auto nominal = terminal_body("gripper_with_wrench");
  const Vec6 q{{0.0, 0.9, -1.5, 0.0, 0.0, 1.57}};
  const auto expected = gravity_torques(q, model.calibrated_mass_kg, model.calibrated_com_m);
  const auto actual = loaded.torques(q, nominal.mass_kg, nominal.com_m);
  for (int i = 0; i < 6; ++i) EXPECT_NEAR(actual[i], expected[i], 1e-12);
  EXPECT_FALSE(loaded.for_effector("gripper").calibrated_mass_kg);
}

TEST(PiperXDriverCppTest, InverseKinematicsAndFeedbackAgeSkewHandling) {
  const Vec6 q_true{{0.25, 0.95, -1.35, 0.2, 0.45, -0.4}};
  const Vec3 tool_off{{0.0, 0.0, 0.16}};
  const FkResult fk = fast_fk(q_true, tool_off);
  const Vec6 q_seed{{0.15, 0.80, -1.15, 0.05, 0.30, -0.20}};
  const IkResult ik = inverse_kinematics(fk.centers[6], fk.rots[5], q_seed, tool_off);
  EXPECT_TRUE(ik.converged);
  EXPECT_LT(ik.position_error_m, 1e-4);
  EXPECT_LT(ik.orientation_error_rad, 1e-3);
  const FkResult fk_sol = fast_fk(ik.joints, tool_off);
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(fk_sol.centers[6][i], fk.centers[6][i], 1e-4);
  }

  // Joint-limit clamping and calibrated joint angle_offset consistency
  const auto & chain = load_arm_chain_model();
  ArmGravityModel gm;
  gm.joints[2] = JointGravityModel{1.0, 0.03, 0.0, 0.0};
  gm.joints[3] = JointGravityModel{1.0, -0.02, 0.0, 0.0};
  Vec6 q_eff_true = q_true;
  q_eff_true[1] += 0.03;
  q_eff_true[2] -= 0.02;
  const FkResult fk_cal = fast_fk(q_eff_true, tool_off);
  const IkResult ik_cal = gm.inverse_kinematics(fk_cal.centers[6], fk_cal.rots[5], q_seed, tool_off);
  EXPECT_TRUE(ik_cal.converged);
  const FkResult fk_cal_check = fast_fk(
    Vec6{{ik_cal.joints[0], ik_cal.joints[1] + 0.03, ik_cal.joints[2] - 0.02,
          ik_cal.joints[3], ik_cal.joints[4], ik_cal.joints[5]}},
    tool_off);
  for (int i = 0; i < 3; ++i) {
    EXPECT_NEAR(fk_cal_check.centers[6][i], fk_cal.centers[6][i], 1e-4);
  }
  const IkResult ik_unreachable = inverse_kinematics(
    Vec3{{2.0, 0.0, 2.0}}, fk.rots[5], q_seed, tool_off);
  EXPECT_FALSE(ik_unreachable.converged);
  for (int i = 0; i < 6; ++i) {
    EXPECT_GE(ik_unreachable.joints[i], chain.joint_lower[i] - 1e-12);
    EXPECT_LE(ik_unreachable.joints[i], chain.joint_upper[i] + 1e-12);
  }

  // Microsecond SO_TIMESTAMPNS vs CLOCK_REALTIME skew clamps cleanly to 0 without failing fresh()
  EXPECT_DOUBLE_EQ(normalize_feedback_age(100.0, -1.0), -1.0);
  EXPECT_DOUBLE_EQ(normalize_feedback_age(100.0, 100.000005), 0.0);
  EXPECT_DOUBLE_EQ(normalize_feedback_age(100.0, 100.000091), 0.0);
  EXPECT_LT(normalize_feedback_age(100.0, 100.200), 0.0);
  std::array<double, 11> ages{};
  ages.fill(normalize_feedback_age(100.0, 100.000005));
  EXPECT_TRUE(fresh(ages));
  EXPECT_TRUE(feedback_problem(ages).empty());
}

TEST(PiperXDriverCppTest, ProtocolMoveBatchesPreserveModeAndFrameOrder) {
  const Vec6 position{{0.25, 0.5, -0.5, 0.0, 0.0, 0.0}};
  const auto joint_batch = encode_joint_move_batch(position, 20, 0xAD);
  EXPECT_EQ(joint_batch[0].can_id, 0x151u);
  EXPECT_EQ(joint_batch[0].data[1], 255u);
  EXPECT_EQ(joint_batch[0].data[2], 20u);
  EXPECT_EQ(joint_batch[0].data[3], 0xADu);
  EXPECT_EQ(joint_batch[1].can_id, 0x151u);
  EXPECT_EQ(joint_batch[1].data[1], 1u);
  EXPECT_EQ(joint_batch[1].data[3], 0x00u);
  EXPECT_EQ(joint_batch[2].can_id, 0x155u);
  EXPECT_EQ(joint_batch[3].can_id, 0x156u);
  EXPECT_EQ(joint_batch[4].can_id, 0x157u);
  EXPECT_EQ(encode_joint_move_batch(position, 20)[0].data[3], 0x00u);

  const Vec6 pose{{0.28, -0.05, 0.24, 0.0, 1.2, 0.0}};
  const auto cartesian_batch = encode_cartesian_move_batch(pose, 15, true, 0xAD);
  EXPECT_EQ(cartesian_batch[0].can_id, 0x151u);
  EXPECT_EQ(cartesian_batch[0].data[1], 255u);
  EXPECT_EQ(cartesian_batch[0].data[2], 15u);
  EXPECT_EQ(cartesian_batch[0].data[3], 0xADu);
  EXPECT_EQ(cartesian_batch[1].can_id, 0x151u);
  EXPECT_EQ(cartesian_batch[1].data[1], 2u);
  EXPECT_EQ(cartesian_batch[1].data[3], 0x00u);
  EXPECT_EQ(cartesian_batch[2].can_id, 0x152u);
  EXPECT_EQ(cartesian_batch[3].can_id, 0x153u);
  EXPECT_EQ(cartesian_batch[4].can_id, 0x154u);

  const auto mit_frames = encode_mit_command(MitTarget{});
  EXPECT_EQ(mit_frames[0].can_id, 0x15Au);
  EXPECT_EQ(mit_frames[5].can_id, 0x15Fu);
}

TEST(PiperXDriverCppTest, DriverNodeServicesCommandsAndShutdownToDrag) {
  if (!rclcpp::ok()) {
    rclcpp::init(0, nullptr);
  }
  auto mock = std::make_unique<MockArm>("can0");
  MockArm * raw_mock = mock.get();

  rclcpp::NodeOptions opts;
  opts.arguments({"--ros-args", "-r", "__ns:=/arm_1"});
  auto driver = std::make_shared<DriverNode>(opts, std::move(mock), true);
  auto client_node = std::make_shared<rclcpp::Node>("cpp_driver_test_client");

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(driver);
  exec.add_node(client_node);

  std::string latest_ctrl;
  auto sub = client_node->create_subscription<std_msgs::msg::String>(
    "/arm_1/control_state", 10,
    [&](const std_msgs::msg::String::SharedPtr msg) { latest_ctrl = msg->data; });

  auto mode_cli = client_node->create_client<piper_x_interfaces::srv::SetMode>("/arm_1/set_mode");
  auto power_cli = client_node->create_client<piper_x_interfaces::srv::Enable>("/arm_1/enable_srv");
  auto j_pub = client_node->create_publisher<piper_x_interfaces::msg::JointCommand>(
    "/arm_1/command/joints", 10);
  auto c_pub = client_node->create_publisher<piper_x_interfaces::msg::CartesianCommand>(
    "/arm_1/command/cartesian", 10);

  auto spin_until = [&](auto pred, double timeout_s = 2.0) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
    while (!pred() && std::chrono::steady_clock::now() < deadline) {
      exec.spin_some();
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return pred();
  };

  ASSERT_TRUE(spin_until([&] {
    return mode_cli->service_is_ready() && power_cli->service_is_ready() && !latest_ctrl.empty();
  }));
  EXPECT_EQ(driver->controller().mode, "mit");
  EXPECT_TRUE(raw_mock->is_powered());

  auto mode_req = std::make_shared<piper_x_interfaces::srv::SetMode::Request>();
  mode_req->mode = "joint";
  auto mode_fut = mode_cli->async_send_request(mode_req).future.share();
  ASSERT_TRUE(spin_until([&] {
    return mode_fut.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  }));
  EXPECT_TRUE(mode_fut.get()->success);
  // Before any JointCommand target is sent, firmware still reports ctrl_mode=0, mode_feedback=6
  EXPECT_EQ(raw_mock->status_.ctrl_mode, 0);
  EXPECT_EQ(raw_mock->status_.mode_feedback, 6);

  piper_x_interfaces::msg::JointCommand jcmd;
  jcmd.position = {{0.25, 0.5, -0.5, 0.0, 0.0, 0.0}};
  jcmd.speed_percent = 20;
  j_pub->publish(jcmd);
  ASSERT_TRUE(spin_until([&] { return std::abs(raw_mock->pos_[0] - 0.25) < 1e-9; }));
  EXPECT_EQ(raw_mock->status_.ctrl_mode, 1);
  EXPECT_EQ(raw_mock->status_.mode_feedback, 1);

  // Switch to point / linear mode: firmware drops back to ctrl_mode=0 until CartesianCommand arrives
  mode_req->mode = "point";
  auto p_mode_fut = mode_cli->async_send_request(mode_req).future.share();
  ASSERT_TRUE(spin_until([&] {
    return p_mode_fut.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  }));
  ASSERT_TRUE(p_mode_fut.get()->success);
  EXPECT_EQ(raw_mock->status_.ctrl_mode, 0);

  piper_x_interfaces::msg::CartesianCommand ccmd;
  ccmd.pose = {{0.28, -0.05, 0.24, 0.0, 1.2, 0.0}};
  ccmd.speed_percent = 15;
  c_pub->publish(ccmd);
  ASSERT_TRUE(spin_until([&] { return std::abs(raw_mock->pose_[0] - 0.28) < 1e-9; }));
  EXPECT_EQ(raw_mock->status_.ctrl_mode, 1);
  EXPECT_EQ(raw_mock->status_.mode_feedback, 0);

  auto p_req = std::make_shared<piper_x_interfaces::srv::Enable::Request>();
  p_req->enable_request = false;
  auto p_fut = power_cli->async_send_request(p_req).future.share();
  ASSERT_TRUE(spin_until([&] {
    return p_fut.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  }));
  EXPECT_TRUE(p_fut.get()->enable_response);
  EXPECT_FALSE(raw_mock->is_powered());

  p_req->enable_request = true;
  auto p_on = power_cli->async_send_request(p_req).future.share();
  ASSERT_TRUE(spin_until([&] {
    return p_on.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  }));
  EXPECT_TRUE(p_on.get()->enable_response);

  exec.remove_node(driver);
  exec.remove_node(client_node);
  driver->shutdown_driver();
  ASSERT_FALSE(raw_mock->calls.empty());
  EXPECT_EQ(raw_mock->calls.back(), "mode:drag");
}

TEST(PiperXDriverCppTest, ControllerAdaptiveStiffnessStictionGripperAndWrenchLaws) {
  MockArm arm("can0");
  double now = 0.0;
  JointFrictionModel j1_fric;
  j1_fric.fc = 0.2;
  j1_fric.fs = 0.4;
  j1_fric.load_ratio = 0.15;
  j1_fric.error_epsilon = 0.05;
  j1_fric.velocity_epsilon = 0.02;
  ArmFrictionModel f_model;
  f_model.arm_id = "arm_4";
  f_model.joints[1] = j1_fric;
  f_model.joints[2] = j1_fric;

  GripperFrictionModel gf;
  gf.fc = 0.4;
  gf.fs = 0.7;
  gf.vs = 0.015;
  gf.fv = 2.0;
  gf.v0 = 0.002;
  gf.vr = 0.08;
  gf.kp_equiv = 100.0;
  gf.w_grid = {0.005, 0.035, 0.065};
  gf.bias_grid = {-0.20, -0.35, -0.55};
  gf.modulation_grid = {0.15, -0.10, 0.20};
  f_model.gripper = gf;

  ArmGravityModel g_model;
  g_model.arm_id = "arm_4";
  g_model.joints[1] = JointGravityModel{1.0, 0.0, 0.0, 0.4};
  g_model.joints[2] = JointGravityModel{1.0, 0.0, 0.0, 0.5};

  const Vec6 base_kp{{17.0, 16.0, 15.0, 4.0, 3.0, 3.0}};
  const Vec6 base_kd{{6.0, 6.0, 3.0, 0.6, 0.4, 0.1}};
  Controller ctrl(
    arm, [&] { return now; }, std::nullopt, 1.0, g_model, 1.0, f_model,
    0.05, 0.02, 5.0, 2.0, 0.05, 2.0, 2.0, base_kp, base_kd);

  ctrl.start_mit();
  EXPECT_DOUBLE_EQ(ctrl.applied_kp[0], base_kp[0]);

  MitTarget cmd;
  for (int i = 0; i < 6; ++i) cmd.position[i] = arm.pos_[i];
  cmd.kp = base_kp;
  cmd.kd = base_kd;

  now = 1.0;
  ctrl.mit(cmd);
  ctrl.watchdog();
  EXPECT_NEAR(ctrl.applied_kp[0], 2.0 * base_kp[0], 1e-9);

  now = 2.5;
  ctrl.mit(cmd);
  ctrl.watchdog();
  EXPECT_NEAR(ctrl.applied_kp[0], 3.0 * base_kp[0], 1e-9);
  EXPECT_NEAR(ctrl.applied_kd[0], std::sqrt(3.0) * base_kd[0], 1e-9);

  // Negative kd auto-derives critical damping
  MitTarget auto_cmd = cmd;
  auto_cmd.kp = {{60.0, 60.0, 60.0, 12.0, 8.0, 8.0}};
  auto_cmd.kd = {{-1.0, -1.0, -1.0, -1.0, -1.0, -1.0}};
  ctrl.mit(auto_cmd);
  ASSERT_TRUE(ctrl.mit_target.has_value());
  EXPECT_DOUBLE_EQ(ctrl.mit_target->kd[0], 9.25);

  // Out-of-range MIT fields clamp cleanly without rejecting execution; release_mit drops target to gravity fallback
  MitTarget over_cmd = cmd;
  over_cmd.position[0] = 20.0;
  over_cmd.kp[0] = 600.0;
  ctrl.mit(over_cmd);
  EXPECT_DOUBLE_EQ(ctrl.mit_target->position[0], 12.5);
  EXPECT_DOUBLE_EQ(ctrl.mit_target->kp[0], 500.0);
  ctrl.release_mit();
  EXPECT_FALSE(ctrl.mit_target.has_value());

  // Simulate arm_3/arm_4 firmware reporting ctrl_mode=0 while in MIT mode:
  // watchdog(!ready) must still send full gravity/friction-compensated MIT frames (never zero offset/torque)
  arm.mit_history.clear();
  arm.status_.ctrl_mode = 0;
  arm.status_.mode_feedback = 6;
  now = 4.0;
  ctrl.watchdog();
  ASSERT_FALSE(arm.mit_history.empty());
  const MitTarget & recovery_mit = arm.mit_history.back();
  const Vec6 expected_g = g_model.torques({{arm.pos_[0], arm.pos_[1], arm.pos_[2], arm.pos_[3], arm.pos_[4], arm.pos_[5]}});
  EXPECT_GT(std::abs(expected_g[1]), 0.4);
  EXPECT_NEAR(
    recovery_mit.gravity_offset[1] * ctrl.applied_kp[1] + recovery_mit.torque[1],
    expected_g[1],
    1e-9);

  const Vec6 estimated_wrench = ctrl.end_wrench;
  Vec6 held_wrench;
  held_wrench.fill(123.0);
  ctrl.end_wrench = held_wrench;
  for (const int control_mode : {1, 0}) {
    arm.status_.ctrl_mode = control_mode;
    now += 0.005;
    ctrl.watchdog(false);
    EXPECT_EQ(ctrl.end_wrench, held_wrench);
  }
  ctrl.watchdog();
  EXPECT_EQ(ctrl.end_wrench, estimated_wrench);

  MitTarget zero_gain_command = cmd;
  zero_gain_command.kp.fill(0.0);
  zero_gain_command.kd.fill(0.0);
  ctrl.mit(zero_gain_command);
  ctrl.watchdog(false);
  ASSERT_TRUE(arm.mit_out_.has_value());
  EXPECT_EQ(arm.mit_out_->gravity_offset, Vec6{});
  EXPECT_EQ(arm.mit_out_->position, zero_gain_command.position);
  for (size_t joint = 0; joint < 6; ++joint) {
    EXPECT_DOUBLE_EQ(arm.mit_out_->torque[joint], ctrl.gravity[joint] + ctrl.friction[joint]);
  }

  // 指令速度参考非零时摩擦补偿（含静摩擦分支）按参考方向，为零时按测量速度与弹簧误差
  arm.vel_[0] = -0.3;
  MitTarget ref_vel_command = zero_gain_command;
  ref_vel_command.velocity[0] = 0.3;
  ctrl.mit(ref_vel_command);
  ctrl.watchdog(false);
  EXPECT_GT(ctrl.friction[0], 0.0);
  ctrl.mit(zero_gain_command);
  ctrl.watchdog(false);
  EXPECT_LT(ctrl.friction[0], 0.0);
  arm.vel_ = Vec6{};
  MitTarget stiction_command = cmd;
  stiction_command.position[0] = arm.pos_[0] - 0.1;
  stiction_command.velocity[0] = 0.002;
  ctrl.mit(stiction_command);
  ctrl.watchdog(false);
  EXPECT_GT(ctrl.friction[0], 0.0);

  // Task-space Cartesian MIT folds J_tip^T F_tip into 20 kHz FOC carrier and auto-derives damping from live tool_offset
  const Vec6 q_now{{arm.pos_[0], arm.pos_[1], arm.pos_[2], arm.pos_[3], arm.pos_[4], arm.pos_[5]}};
  Vec6 q_eff_now = q_now;
  for (int i = 0; i < 6; ++i) {
    q_eff_now[i] += g_model.joint(i + 1).angle_offset;
  }
  const Vec3 tool_off{{0.0, 0.0, 0.220}};
  const FkResult fk_now = fast_fk(q_eff_now, tool_off);
  const Mat6 jac_b = g_model.jacobian(q_now, tool_off, "base_link");
  CartesianMitTarget cart_cmd;
  cart_cmd.position = {{fk_now.centers[6][0] + 0.005, fk_now.centers[6][1] - 0.004, fk_now.centers[6][2] - 0.010}};
  // Identity orientation error by matching current link6 rotation
  const Mat3 & rc = fk_now.rots[5];
  const double tr = rc[0][0] + rc[1][1] + rc[2][2];
  if (tr > 0.0) {
    const double s = std::sqrt(tr + 1.0) * 2.0;
    cart_cmd.quat_wxyz = {{0.25 * s, (rc[2][1] - rc[1][2]) / s, (rc[0][2] - rc[2][0]) / s, (rc[1][0] - rc[0][1]) / s}};
  } else {
    const double s = std::sqrt(1.0 + rc[0][0] - rc[1][1] - rc[2][2]) * 2.0;
    cart_cmd.quat_wxyz = {{(rc[2][1] - rc[1][2]) / s, 0.25 * s, (rc[0][1] + rc[1][0]) / s, (rc[0][2] + rc[2][0]) / s}};
  }
  cart_cmd.tool_offset = tool_off;
  cart_cmd.kp = {{650.0, 650.0, 650.0, 4.8, 4.8, 4.8}};
  ctrl.cartesian_mit(cart_cmd);
  EXPECT_FALSE(ctrl.mit_target.has_value());
  EXPECT_TRUE(ctrl.cartesian_mit_target.has_value());
  arm.status_.ctrl_mode = 1;
  arm.status_.mode_feedback = 6;
  ctrl.watchdog(false);
  ASSERT_TRUE(arm.mit_out_.has_value());
  const Vec6 auto_kd_long = arm.mit_out_->kd;
  const Vec3 expected_fb{{650.0 * 0.005, 650.0 * (-0.004), 650.0 * (-0.010)}};
  for (size_t j = 0; j < 6; ++j) {
    double kq_jj = 0.0;
    for (size_t k = 0; k < 6; ++k) {
      kq_jj += cart_cmd.kp[k] * jac_b[k][j] * jac_b[k][j];
    }
    EXPECT_NEAR(arm.mit_out_->kp[j], kq_jj, 0.5 * MIT_KP_LSB[j] + 1e-9);
    EXPECT_GT(auto_kd_long[j], 0.0);
    const double expected_imp =
      jac_b[0][j] * expected_fb[0] + jac_b[1][j] * expected_fb[1] + jac_b[2][j] * expected_fb[2];
    const double realized_joint_tau =
      arm.mit_out_->kp[j] * (arm.mit_out_->position[j] - q_now[j]) + arm.mit_out_->torque[j];
    EXPECT_NEAR(realized_joint_tau, expected_imp + ctrl.gravity[j] + ctrl.friction[j], 1e-6);
  }
  // Complementary modal CAN damping opposes velocity passively (dq^T * tau_damp > 0)
  arm.vel_ = {{0.2, -0.3, 0.25, 0.1, -0.15, 0.4}};
  ctrl.watchdog(false);
  double damp_power = 0.0;
  for (size_t j = 0; j < 6; ++j) {
    const double expected_imp =
      jac_b[0][j] * expected_fb[0] + jac_b[1][j] * expected_fb[1] + jac_b[2][j] * expected_fb[2];
    const double realized_joint_tau =
      arm.mit_out_->kp[j] * (arm.mit_out_->position[j] - q_now[j]) + arm.mit_out_->torque[j];
    const double tau_damp_j = (expected_imp + ctrl.gravity[j] + ctrl.friction[j]) - realized_joint_tau;
    damp_power += arm.vel_[j] * tau_damp_j;
  }
  EXPECT_GT(damp_power, 0.05);
  arm.vel_ = Vec6{};
  cart_cmd.tool_offset = {{0.0, 0.0, 0.110}};
  ctrl.cartesian_mit(cart_cmd);
  ctrl.watchdog(false);
  const Vec6 auto_kd_short = arm.mit_out_->kd;
  EXPECT_NE(auto_kd_short, auto_kd_long);
  // Zero Cartesian kp cleanly collapses to pure gravity + friction compensation
  cart_cmd.kp = {{0.0, 0.0, 0.0, 0.0, 0.0, 0.0}};
  ctrl.cartesian_mit(cart_cmd);
  ctrl.watchdog(false);
  EXPECT_EQ(arm.mit_out_->kp, Vec6{});
  EXPECT_EQ(arm.mit_out_->kd, Vec6{});
  // Joint MIT command cleanly supersedes Cartesian MIT
  ctrl.mit(zero_gain_command);
  EXPECT_FALSE(ctrl.cartesian_mit_target.has_value());
  EXPECT_TRUE(ctrl.mit_target.has_value());

  ControllerReconfigureArgs invalid_updates;
  invalid_updates.s_a = 0.0;
  invalid_updates.adaptive_stiffness_b = 0.0;
  EXPECT_THROW(ctrl.reconfigure(invalid_updates), std::invalid_argument);
  EXPECT_DOUBLE_EQ(ctrl.adaptive_stiffness_scale_val, 2.0);
  EXPECT_DOUBLE_EQ(ctrl.adaptive_stiffness_scale_applied, 2.0);
}

TEST(PiperXDriverCppTest, CartesianToolFrameImpedance) {
  MockArm arm;
  arm.pos_ = {{0.2, 0.9, -1.1, 0.3, -0.5, 0.4, 0.0}};
  Controller ctrl(
    arm, [] { return 1.0; }, std::nullopt, 0.0, std::nullopt, 0.0, std::nullopt,
    0.05, 0.02, 5.0, 0.0, 0.08, 3.0, 0.0, Vec6{}, Vec6{});
  ctrl.start_mit();
  const Vec6 q{{0.2, 0.9, -1.1, 0.3, -0.5, 0.4}};
  CartesianMitTarget cmd;
  cmd.tool_offset = {{0., 0., 0.14}};
  cmd.kp = {{0., 0., 400., 8., 0., 0.}};
  cmd.use_tool_frame = true;
  const auto fk = fast_fk(q, cmd.tool_offset);
  const auto & r = fk.rots[5];
  const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> axes(&r[0][0]);
  const Eigen::Quaterniond goal(axes * Eigen::AngleAxisd(0.05, Eigen::Vector3d::UnitX()));
  cmd.quat_wxyz = {{goal.w(), goal.x(), goal.y(), goal.z()}};
  for (int i = 0; i < 3; ++i) {
    cmd.position[i] = fk.centers[6][i] + 0.01 * r[i][0] + 0.005 * r[i][2];
  }
  ctrl.cartesian_mit(cmd);
  ctrl.watchdog(false);
  ASSERT_TRUE(arm.mit_out_);
  const auto jac = geometric_jacobian(q, cmd.tool_offset, "base_link");
  for (int j = 0; j < 6; ++j) {
    double z = 0., rx = 0.;
    for (int i = 0; i < 3; ++i) {
      z += r[i][2] * jac[i][j];
      rx += r[i][0] * jac[i + 3][j];
    }
    const auto & out = *arm.mit_out_;
    EXPECT_NEAR(out.kp[j] * (out.position[j] - q[j]) + out.torque[j], 2. * z + 0.4 * rx, 1e-6);
  }
}

TEST(PiperXDriverCppTest, CartesianAdmittanceFollowsMeasuredAxes) {
  CartesianAdmittance adm;
  CartesianAdmittanceConfig cfg;
  cfg.max_rot_lag_rad = 0.;
  CartesianMitTarget cmd;
  cmd.use_tool_frame = true;
  cmd.kp = {{0., 0., 400., 0., 0., 10.}};
  cmd.position = {{0.01, 0., 0.}};
  cmd.quat_wxyz = {{std::cos(0.05), std::sin(0.05), 0., 0.}};
  const auto base = Eigen::Matrix3d::Identity();
  const auto tilted = Eigen::AngleAxisd(detail::kPi / 2, Eigen::Vector3d::UnitY()).toRotationMatrix();
  const auto tick = [&](const Eigen::Matrix3d & measured, double t) {
    adm.step(cmd, Eigen::Vector3d::Zero(), measured, {}, cfg, t);
  };
  tick(base, 1.);
  EXPECT_TRUE(adm.ref_linear_velocity().isZero());
  EXPECT_TRUE(adm.ref_angular_velocity().isZero());
  // Same command: measured link6 +Z now points along base +X.
  tick(tilted, 1.005);
  EXPECT_GT(adm.ref_linear_velocity().x(), 0.);
  EXPECT_GT(adm.ref_angular_velocity().x(), 0.);
  tick(base, 1.010);
  EXPECT_GT(adm.ref_linear_velocity().x(), 0.);
  EXPECT_NEAR(adm.ref_linear_velocity().z(), 0., 1e-12);
}

TEST(PiperXDriverCppTest, CartesianDecoupledDampingAndAdmittance) {
  MockArm arm("can0");
  arm.pos_ = {{0.2, 0.9, -1.1, 0.3, -0.5, 0.4, 0.0}};
  arm.status_.ctrl_mode = 1;
  arm.status_.mode_feedback = 6;
  double now = 1.0;

  const Vec6 base_kp{{17.0, 16.0, 15.0, 4.0, 3.0, 3.0}};
  const Vec6 base_kd{{6.0, 6.0, 3.0, 0.6, 0.4, 0.1}};
  Controller ctrl(
    arm, [&] { return now; }, std::nullopt, 0.0, std::nullopt, 0.0, std::nullopt,
    0.05, 0.02, 5.0, 0.0, 0.08, 3.0, 0.0, base_kp, base_kd);
  ctrl.start_mit();

  const Vec6 q_now{{arm.pos_[0], arm.pos_[1], arm.pos_[2], arm.pos_[3], arm.pos_[4], arm.pos_[5]}};
  const Vec3 tool_off{{0.0, 0.0, 0.14}};
  const FkResult fk0 = fast_fk(q_now, tool_off);
  Eigen::Matrix3d r0;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      r0(r, c) = fk0.rots[5][r][c];
    }
  }
  const Eigen::Quaterniond q0(r0);

  // 1. 阶段 1：纯任务空间平动速度（omega=0）下，200 Hz 任务空间阻尼严格各向同性且零平转耦合
  Eigen::Matrix<double, 6, 6> j_mat;
  for (int i = 0; i < 6; ++i) {
    const Eigen::Vector3d z_i(fk0.axes[i][0], fk0.axes[i][1], fk0.axes[i][2]);
    const Eigen::Vector3d r_i(
      fk0.centers[6][0] - fk0.origins[i][0],
      fk0.centers[6][1] - fk0.origins[i][1],
      fk0.centers[6][2] - fk0.origins[i][2]);
    j_mat.block<3, 1>(0, i) = z_i.cross(r_i);
    j_mat.block<3, 1>(3, i) = z_i;
  }
  Eigen::Matrix<double, 6, 1> twist_pure_lin;
  twist_pure_lin << 0.12, -0.09, 0.05, 0.0, 0.0, 0.0;
  const Eigen::Matrix<double, 6, 1> dq_pure_lin = j_mat.fullPivLu().solve(twist_pure_lin);
  for (int i = 0; i < 6; ++i) {
    arm.vel_[i] = dq_pure_lin(i);
  }
  CartesianMitTarget hold_cmd;
  hold_cmd.position = fk0.centers[6];
  hold_cmd.quat_wxyz = {{q0.w(), q0.x(), q0.y(), q0.z()}};
  hold_cmd.tool_offset = tool_off;
  hold_cmd.kp = {{600.0, 600.0, 600.0, 20.0, 20.0, 20.0}};
  ctrl.cartesian_mit(hold_cmd);
  ctrl.watchdog(false);
  ASSERT_TRUE(arm.mit_out_.has_value());

  Eigen::Matrix<double, 6, 1> tau_realized;
  for (int i = 0; i < 6; ++i) {
    tau_realized(i) =
      arm.mit_out_->kp[i] * (arm.mit_out_->position[i] - q_now[i]) + arm.mit_out_->torque[i];
  }
  const Eigen::Matrix<double, 6, 1> wrench_damp =
    j_mat.transpose().fullPivLu().solve(-tau_realized);
  const Eigen::Vector3d f_damp = wrench_damp.head<3>();
  const Eigen::Vector3d tau_rot_damp = wrench_damp.tail<3>();
  const Eigen::Vector3d v_dir = twist_pure_lin.head<3>().normalized();
  EXPECT_GT(f_damp.dot(v_dir), 0.5);                   // 产生正无源阻尼力对抗末端平动速度
  EXPECT_NEAR(tau_rot_damp.norm(), 0.0, 1e-6);         // 纯平动不产生任何寄生力矩（零耦合）

  // 反向核验：纯转动速度（v=0）不产生任何寄生平动力
  Eigen::Matrix<double, 6, 1> twist_pure_rot;
  twist_pure_rot << 0.0, 0.0, 0.0, 0.2, -0.15, 0.1;
  const Eigen::Matrix<double, 6, 1> dq_pure_rot = j_mat.fullPivLu().solve(twist_pure_rot);
  for (int i = 0; i < 6; ++i) {
    arm.vel_[i] = dq_pure_rot(i);
  }
  ctrl.cartesian_mit(hold_cmd);
  ctrl.watchdog(false);
  ASSERT_TRUE(arm.mit_out_.has_value());
  for (int i = 0; i < 6; ++i) {
    tau_realized(i) =
      arm.mit_out_->kp[i] * (arm.mit_out_->position[i] - q_now[i]) + arm.mit_out_->torque[i];
  }
  const Eigen::Matrix<double, 6, 1> wrench_rot =
    j_mat.transpose().fullPivLu().solve(-tau_realized);
  EXPECT_NEAR(wrench_rot.head<3>().norm(), 0.0, 1e-6);
  EXPECT_GT(wrench_rot.tail<3>().dot(twist_pure_rot.tail<3>().normalized()), 0.05);
  arm.vel_ = Vec6{};

  // 2. 阶段 2：开启 200 Hz 外环各向同性解耦导纳
  CartesianAdmittanceConfig adm;
  adm.enabled = true;
  adm.mass_kg = 2.0;
  adm.inertia_kgm2 = 0.06;
  adm.damping_ratio = 0.95;
  adm.wrench_lpf_hz = 0.0;
  adm.force_deadzone_n = 0.0;
  adm.torque_deadzone_nm = 0.0;
  adm.wrench_timeout_s = 0.1;
  ctrl.set_admittance_config(adm);

  // 2a. 自由空间斜向阶跃：参考轨迹严格沿目标直线推进，且姿态零漂移
  CartesianMitTarget step_cmd = hold_cmd;
  const Eigen::Vector3d delta_p(0.03, -0.02, 0.04);
  step_cmd.position = {{
    fk0.centers[6][0] + delta_p.x(),
    fk0.centers[6][1] + delta_p.y(),
    fk0.centers[6][2] + delta_p.z(),
  }};
  for (int k = 0; k < 20; ++k) {
    now += 0.005;
    ctrl.cartesian_mit(step_cmd);
    ctrl.watchdog(false);
  }
  const Eigen::Vector3d p0(fk0.centers[6][0], fk0.centers[6][1], fk0.centers[6][2]);
  const Eigen::Vector3d disp = ctrl.admittance().ref_position() - p0;
  EXPECT_GT(disp.norm(), 0.005);
  EXPECT_NEAR(disp.cross(delta_p.normalized()).norm(), 0.0, 1e-9);
  EXPECT_NEAR((ctrl.admittance().ref_rotation() * r0.transpose() - Eigen::Matrix3d::Identity()).norm(), 0.0, 1e-9);

  // 2a'. 参考加速度惯量前馈：Δτ = β·M(q)·q̈_ref，且 J·q̈_ref 复现导纳带限参考加速度
  const auto replay_tau = [&](double gain) {
    adm.accel_ff_gain = gain;
    ctrl.set_admittance_config(adm);
    ctrl.reset_admittance();
    for (int k = 0; k < 10; ++k) {
      now += 0.005;
      ctrl.cartesian_mit(step_cmd);
      ctrl.watchdog(false);
    }
    Eigen::Matrix<double, 6, 1> tau;
    for (int i = 0; i < 6; ++i) {
      tau(i) = arm.mit_out_->kp[i] * (arm.mit_out_->position[i] - q_now[i]) + arm.mit_out_->torque[i];
    }
    return tau;
  };
  const Eigen::Matrix<double, 6, 1> tau_ff_off = replay_tau(0.0);
  const Eigen::Matrix<double, 6, 1> tau_ff_on = replay_tau(0.5);
  Eigen::Matrix<double, 6, 1> acc_ref;
  acc_ref << ctrl.admittance().ff_linear_acceleration(), ctrl.admittance().ff_angular_acceleration();
  ASSERT_GT(acc_ref.norm(), 0.05);
  const Mat6 m_arr = joint_mass_matrix(q_now);
  const Eigen::Map<const Eigen::Matrix<double, 6, 6, Eigen::RowMajor>> m_q(&m_arr[0][0]);
  const Eigen::Matrix<double, 6, 1> acc_realized =
    j_mat * m_q.ldlt().solve((tau_ff_on - tau_ff_off) / 0.5);
  EXPECT_LT((acc_realized - acc_ref).norm(), 0.05 * acc_ref.norm());

  // 硬件 kd 速度目标 = 虚拟滑块速度前馈折算的关节速度（而非 0）
  Eigen::Matrix<double, 6, 1> twist_ff;
  twist_ff << ctrl.admittance().ff_linear_velocity(), ctrl.admittance().ff_angular_velocity();
  ASSERT_GT(twist_ff.norm(), 1e-3);
  const Eigen::Map<const Eigen::Matrix<double, 6, 1>> dq_sent(arm.mit_out_->velocity.data());
  EXPECT_LT((j_mat * dq_sent - twist_ff).norm(), 0.05 * twist_ff.norm());

  // 2b. link6 系外力作用在 tool_offset 上（M_L6 = tool_off x F_L6）：力矩搬移后尖端净力矩为 0，仅沿力方向顺应
  ctrl.reset_admittance();
  const Eigen::Vector3d f_l6(3.0, -4.0, 2.0);
  const Eigen::Vector3d r_off(tool_off[0], tool_off[1], tool_off[2]);
  const Eigen::Vector3d m_l6 = r_off.cross(f_l6);
  const Vec6 ext_l6{{f_l6.x(), f_l6.y(), f_l6.z(), m_l6.x(), m_l6.y(), m_l6.z()}};
  const Eigen::Vector3d f_base_dir = (r0 * f_l6).normalized();
  for (int k = 0; k < 20; ++k) {
    now += 0.005;
    ctrl.update_external_wrench(ext_l6, "link6", now, now);
    ctrl.cartesian_mit(hold_cmd);
    ctrl.watchdog(false);
  }
  const Eigen::Vector3d yield_disp = ctrl.admittance().ref_position() - p0;
  EXPECT_GT(yield_disp.dot(f_base_dir), 0.002);
  EXPECT_NEAR(yield_disp.cross(f_base_dir).norm(), 0.0, 1e-9);
  EXPECT_NEAR(ctrl.admittance().ref_angular_velocity().norm(), 0.0, 1e-9);

  // 同一接收时刻成批到达的多帧仍按消息时间戳间隔逐帧一阶低通
  adm.wrench_lpf_hz = 25.0;
  ctrl.set_admittance_config(adm);
  for (int k = 1; k <= 5; ++k) {
    ctrl.update_external_wrench(
      Vec6{{10.0, 0.0, 0.0, 0.0, 0.0, 0.0}}, "link6", now + 0.001 * k, now);
  }
  EXPECT_NEAR(ctrl.external_wrench().wrench[0],
    10.0 + (f_l6.x() - 10.0) * std::exp(-detail::kTwoPi * 25.0 * 0.005), 1e-9);

  // 2c. 力传感器超时后，外力自动清零安全退化
  now += 0.25;
  ctrl.cartesian_mit(hold_cmd);
  ctrl.watchdog(false);
  EXPECT_NEAR(ctrl.admittance().filtered_ext_force().norm(), 0.0, 1e-9);

  // 2d. 默认临界阻尼 ζ=1.0 与延迟自适应二阶速度前馈：
  //     (i) 延迟增大（wrench_lpf_hz 降低）或内环刚度降低时自动下调截止频率
  //     (ii) 二阶低通平稳跟踪低频 v_ref 且单步高频响应显著衰减；vel_ff_lpf_hz < 0 可关闭
  CartesianAdmittanceConfig def_cfg;
  EXPECT_DOUBLE_EQ(def_cfg.damping_ratio, 1.0);
  EXPECT_DOUBLE_EQ(def_cfg.vel_ff_lpf_hz, 0.0);
  const double fc_25 = auto_vel_ff_cutoff_hz(25.0, 800.0, 1.5);
  const double fc_8 = auto_vel_ff_cutoff_hz(8.0, 800.0, 1.5);
  const double fc_low_kp = auto_vel_ff_cutoff_hz(25.0, 150.0, 1.5);
  EXPECT_GT(fc_25, 2.0);
  EXPECT_LT(fc_25, 3.5);
  EXPECT_LT(fc_8, fc_25);
  EXPECT_LT(fc_low_kp, fc_25);

  adm.damping_ratio = 1.0;
  adm.vel_ff_lpf_hz = 0.0;  // 自动延迟推导
  adm.wrench_lpf_hz = 25.0;
  ctrl.set_admittance_config(adm);
  ctrl.reset_admittance();
  now += 0.005;
  ctrl.cartesian_mit(step_cmd);
  ctrl.watchdog(false);
  // 二阶低通对第一步冲击速度有显著抑制（遠小于 v_ref），且自动截止频率已生效
  EXPECT_GT(ctrl.admittance().vel_ff_cutoff_pos_hz(), 2.0);
  EXPECT_LT(ctrl.admittance().ff_linear_velocity().norm(),
    0.15 * ctrl.admittance().ref_linear_velocity().norm());

  for (int k = 0; k < 25; ++k) {
    now += 0.005;
    ctrl.cartesian_mit(step_cmd);
    ctrl.watchdog(false);
  }
  // 低频运动下 v_ff 与 v_ref 同向且显著跟踪
  EXPECT_GT(
    ctrl.admittance().ff_linear_velocity().dot(delta_p.normalized()),
    0.25 * ctrl.admittance().ref_linear_velocity().dot(delta_p.normalized()));

  // vel_ff_lpf_hz < 0 时在线关闭平滑无扰衰减归零（不产生单拍力矩阶跃）
  const double v_ff_before_off = ctrl.admittance().ff_linear_velocity().norm();
  ASSERT_GT(v_ff_before_off, 1e-3);
  adm.vel_ff_lpf_hz = -1.0;
  ctrl.set_admittance_config(adm);
  now += 0.005;
  ctrl.cartesian_mit(step_cmd);
  ctrl.watchdog(false);
  EXPECT_DOUBLE_EQ(ctrl.admittance().vel_ff_cutoff_pos_hz(), 0.0);
  EXPECT_GT(ctrl.admittance().ff_linear_velocity().norm(), 0.5 * v_ff_before_off);
  EXPECT_LT(ctrl.admittance().ff_linear_velocity().norm(), v_ff_before_off);
  for (int k = 0; k < 80; ++k) {
    now += 0.005;
    ctrl.cartesian_mit(step_cmd);
    ctrl.watchdog(false);
  }
  EXPECT_NEAR(ctrl.admittance().ff_linear_velocity().norm(), 0.0, 1e-6);

  // 2e. 防 windup 钳位同步裁剪前馈向外分量 + 改 tool_offset 重置旧力矩滤波 + 大步长 50 ms 全隐式稳定
  adm.vel_ff_lpf_hz = 0.0;
  adm.max_pos_lag_m = 0.015;
  ctrl.set_admittance_config(adm);
  ctrl.reset_admittance();
  CartesianMitTarget far_cmd = step_cmd;
  far_cmd.position = {{p0[0] + 0.15, p0[1], p0[2]}};
  for (int k = 0; k < 60; ++k) {
    now += 0.005;
    ctrl.cartesian_mit(far_cmd);
    ctrl.watchdog(false);
  }
  const Eigen::Vector3d clamp_dir =
    (ctrl.admittance().ref_position() - Eigen::Map<const Eigen::Vector3d>(p0.data())).normalized();
  EXPECT_LE(ctrl.admittance().ff_linear_velocity().dot(clamp_dir), 1e-12);

  // 滤波在 link6 系进行，tool_offset 变更后力臂搬移立即生效（不残留旧力臂产生的力矩）
  CartesianMitTarget offset_cmd = hold_cmd;
  offset_cmd.tool_offset = {{0.0, 0.0, 0.20}};
  ctrl.update_external_wrench(Vec6{{10.0, 0.0, 0.0, 0.0, 0.0, 0.0}}, "link6", now, now);
  now += 0.005;
  ctrl.cartesian_mit(offset_cmd);
  ctrl.watchdog(false);
  ASSERT_GT(ctrl.admittance().filtered_ext_torque().norm(), 1.5);
  offset_cmd.tool_offset = {{0.0, 0.0, 0.0}};
  now += 0.005;
  ctrl.cartesian_mit(offset_cmd);
  ctrl.watchdog(false);
  EXPECT_NEAR(ctrl.admittance().filtered_ext_torque().norm(), 0.0, 1e-9);

  // 极端大步长 dt=50 ms、小惯量 I=0.005、高转动刚度 K=100 下全隐式后向欧拉无发散
  CartesianAdmittanceConfig stiff_cfg;
  stiff_cfg.enabled = true;
  stiff_cfg.inertia_kgm2 = 0.005;
  stiff_cfg.damping_ratio = 1.0;
  stiff_cfg.max_rot_lag_rad = 0.0;
  stiff_cfg.max_omega_radps = 0.0;
  CartesianAdmittance stiff_adm;
  CartesianMitTarget rot_step = hold_cmd;
  rot_step.kp = {{0.0, 0.0, 0.0, 100.0, 100.0, 100.0}};
  const Eigen::Matrix3d r_init = Eigen::Matrix3d::Identity();
  const Eigen::Matrix3d r_goal =
    Eigen::AngleAxisd(0.25, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  const Eigen::Quaterniond q_goal(r_goal);
  rot_step.quat_wxyz = {{q_goal.w(), q_goal.x(), q_goal.y(), q_goal.z()}};
  ExternalWrenchSample no_wrench;
  double t_sim = 1.0;
  stiff_adm.step(rot_step, Eigen::Vector3d::Zero(), r_init, no_wrench, stiff_cfg, t_sim);
  double prev_err = rotation_error_vec(r_goal, stiff_adm.ref_rotation()).norm();
  for (int k = 0; k < 15; ++k) {
    t_sim += 0.05;
    stiff_adm.step(rot_step, Eigen::Vector3d::Zero(), r_init, no_wrench, stiff_cfg, t_sim);
    const double err = rotation_error_vec(r_goal, stiff_adm.ref_rotation()).norm();
    EXPECT_LE(err, prev_err + 1e-9);
    prev_err = err;
  }
  EXPECT_LT(prev_err, 0.05);
}

TEST(PiperXDriverCppTest, CartesianBreakawayCombinesSpringAndMotion) {
  MockArm arm;
  const Vec6 q{{-0.43052, 1.13342, -0.96182, 0.62326, -0.24358, -0.27051}};
  ArmFrictionModel fm;
  for (int i = 0; i < 6; ++i) {
    arm.pos_[i] = q[i];
    fm.joints[i + 1].fs = 1.0;
  }
  const Vec6 base_kp{{17., 16., 15., 4., 3., 3.}};
  Controller ctrl(
    arm, [] { return 1.0; }, std::nullopt, 0.0, std::nullopt, 1.0, fm,
    0.05, 0.02, 5.0, 0.0, 0.08, 3.0, 0.0, base_kp, Vec6{});
  ctrl.start_mit();

  CartesianMitTarget cmd;
  cmd.tool_offset = {{0., 0., 0.22}};
  cmd.kp = {{400., 400., 400., 12., 12., 12.}};
  cmd.use_tool_frame = true;
  const auto fk = fast_fk(q, cmd.tool_offset);
  const Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>> r(&fk.rots[5][0][0]);
  const Eigen::Quaterniond quat(r);
  cmd.quat_wxyz = {{quat.w(), quat.x(), quat.y(), quat.z()}};
  const auto jog = [&](double x, double z) {
    for (int i = 0; i < 3; ++i) {
      cmd.position[i] = fk.centers[6][i] + r(i, 0) * x + r(i, 2) * z;
    }
    ctrl.cartesian_mit(cmd);
    ctrl.watchdog(false);
  };

  // 末端 +Z 10 mm：J2 两路同向；J4 弹簧力矩近零，但保姿态运动需要约 -33 mrad。
  jog(0., 0.01);
  EXPECT_NEAR(ctrl.friction[1], std::tanh(1.276565 / (base_kp[1] * 0.05)), 1e-5);
  EXPECT_NEAR(ctrl.friction[3], std::tanh(-0.033226 / 0.05), 1e-5);
  EXPECT_NEAR(arm.mit_out_->torque[3], ctrl.friction[3], 1e-8);

  // 末端 +X 时 J4 两路反向，在各自归一化后抵消。
  jog(0.01, 0.);
  EXPECT_NEAR(ctrl.friction[3], std::tanh(-0.344325 / (base_kp[3] * 0.05)) +
    std::tanh(0.004953 / 0.05), 1e-5);

  // 只保留 Z 时不再要求保持其余五轴；自由轴上的目标偏差也不驱动补偿。
  cmd.kp = {{0., 0., 400., 0., 0., 0.}};
  jog(0.01, 0.01);
  EXPECT_NEAR(ctrl.friction[3], 0., 1e-7);
  jog(0.01, 0.);
  for (double torque : ctrl.friction) {
    EXPECT_NEAR(torque, 0., 1e-10);
  }
}

TEST(PiperXDriverCppTest, CartesianAdmittanceBreakawayStictionAndDampingIsolation) {
  const Vec6 base_kp{{17.0, 16.0, 15.0, 4.0, 3.0, 3.0}};
  const Vec6 base_kd{{6.0, 6.0, 3.0, 0.6, 0.4, 0.1}};
  const Vec3 tool_off{{0.0, 0.0, 0.14}};
  const std::array<double, 7> start_pos{{0.2, 0.9, -1.1, 0.3, -0.5, 0.4, 0.0}};
  const Vec6 q_now{{start_pos[0], start_pos[1], start_pos[2], start_pos[3], start_pos[4], start_pos[5]}};

  JointFrictionModel j2;
  j2.fc = 0.411633;
  j2.fs = 0.829241;
  j2.vs = 0.141181;
  j2.delta = 2.0;
  j2.fv = 0.811525;
  j2.v0 = 0.0294;
  j2.vr = 0.170634;
  ArmFrictionModel fm;
  fm.joints[2] = j2;

  const FkResult fk0 = fast_fk(q_now, tool_off);
  Eigen::Matrix3d r0;
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      r0(r, c) = fk0.rots[5][r][c];
    }
  }
  const Eigen::Quaterniond q0(r0);
  Eigen::Matrix<double, 6, 6> j_mat;
  for (int i = 0; i < 6; ++i) {
    const Eigen::Vector3d z_i(fk0.axes[i][0], fk0.axes[i][1], fk0.axes[i][2]);
    const Eigen::Vector3d r_i(
      fk0.centers[6][0] - fk0.origins[i][0],
      fk0.centers[6][1] - fk0.origins[i][1],
      fk0.centers[6][2] - fk0.origins[i][2]);
    j_mat.block<3, 1>(0, i) = z_i.cross(r_i);
    j_mat.block<3, 1>(3, i) = z_i;
  }

  auto run_tail = [&](double final_j2_vel) {
    MockArm arm("can0");
    arm.pos_ = start_pos;
    arm.status_.ctrl_mode = 1;
    arm.status_.mode_feedback = 6;
    double now = 1.0;

    Controller ctrl(
      arm, [&] { return now; }, std::nullopt, 0.0, std::nullopt, 0.88, fm,
      0.05, 0.02, 5.0, 0.0, 0.08, 3.0, 0.0, base_kp, base_kd);
    CartesianAdmittanceConfig adm;
    adm.enabled = true;
    ctrl.set_admittance_config(adm);
    ctrl.start_mit();

    CartesianMitTarget cmd;
    cmd.position = {{fk0.centers[6][0], fk0.centers[6][1], fk0.centers[6][2] - 0.003}};
    cmd.quat_wxyz = {{q0.w(), q0.x(), q0.y(), q0.z()}};
    cmd.tool_offset = tool_off;
    cmd.kp = {{650.0, 650.0, 650.0, 4.8, 4.8, 4.8}};
    ctrl.cartesian_mit(cmd);

    for (int k = 0; k < 180; ++k) {
      now += 0.005;
      if (k % 4 == 0) {
        ctrl.cartesian_mit(cmd);
      }
      if (k == 179) {
        arm.vel_[1] = final_j2_vel;
      }
      ctrl.watchdog(false);
    }

    const double v_ref = arm.mit_out_->velocity[1];
    const double tau_s = 800.0 * j_mat(2, 1) *
      (ctrl.admittance().ref_position().z() - fk0.centers[6][2]);
    const double tau_cmd_no_kd =
      arm.mit_out_->kp[1] * (arm.mit_out_->position[1] - q_now[1]) +
      arm.mit_out_->torque[1];
    const double tau_total =
      tau_cmd_no_kd + arm.mit_out_->kd[1] * (arm.mit_out_->velocity[1] - final_j2_vel);
    const double tau_imp = tau_cmd_no_kd - ctrl.friction[1];
    return std::tuple{v_ref, tau_s, ctrl.friction[1], tau_total, tau_imp};
  };

  // 1. 导纳尾段 J2 的运动意图与弹簧反向；抵消后仍要有足够的破静力矩。
  const auto [v_ref, tau_s, f_zero, total_zero, imp_zero] = run_tail(0.0);
  ASSERT_GT(std::abs(v_ref), 1e-9);
  ASSERT_LT(std::abs(v_ref), 1e-4);
  ASSERT_LT(tau_s, j2.fs);
  const double dz = tau_s / (800.0 * j_mat(2, 1));
  const Eigen::Matrix<double, 6, 1> dq =
    (j_mat.transpose() * j_mat + 1e-4 * Eigen::Matrix<double, 6, 6>::Identity())
    .ldlt().solve(j_mat.row(2).transpose() * dz);
  ASSERT_LT(dq[1], 0.);
  const double spring_ff = j2.torque(q_now[1], v_ref, tau_s / base_kp[1], v_ref);
  const double motion_ff = (1.0 - std::abs(std::tanh(v_ref / j2.v0))) * j2.fs * std::tanh(dq[1] / 0.05);
  EXPECT_NEAR(f_zero, 0.88 * (spring_ff + motion_ff), 1e-9);
  EXPECT_GT(total_zero, j2.fs);

  // 2. 实测关节速度只影响软件阻尼阻抗，绝不泄漏到笛卡尔静摩擦补偿
  const auto [v_pos, s_pos, f_pos, total_pos, imp_pos] = run_tail(0.02);
  const auto [v_neg, s_neg, f_neg, total_neg, imp_neg] = run_tail(-0.02);
  EXPECT_NEAR(f_pos, f_zero, 1e-9);
  EXPECT_NEAR(f_neg, f_zero, 1e-9);
  EXPECT_GT(std::abs(imp_pos - imp_neg), 1e-6);
}

TEST(PiperXDriverCppTest, EffectorCalibrationSafetyGatesAndConfigureProtocol) {
  if (!rclcpp::ok()) {
    rclcpp::init(0, nullptr);
  }
  const auto tmp_dir = std::filesystem::temp_directory_path() / "piper_cpp_test_arms";
  const auto arm_file = tmp_dir / "arm_2.yaml";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  std::filesystem::copy_file(std::filesystem::path(default_config_path()) / "arm_2.yaml", arm_file);
  const YAML::Node original = YAML::LoadFile(arm_file.string());
  const FleetConfig copied_fleet(tmp_dir.string());
  const auto & copied_arm = copied_fleet.arm("arm_2");
  copied_fleet.save_arm(copied_arm, copied_arm.end_effector, 0.5);
  const YAML::Node saved = YAML::LoadFile(arm_file.string());
  EXPECT_DOUBLE_EQ(saved["gravity_scale"].as<double>(), 0.5);
  for (const auto * field : {"friction_config", "gravity_config"}) {
    EXPECT_EQ(saved[field].as<std::string>(), original[field].as<std::string>());
  }

  auto mock = std::make_unique<MockArm>("can1");
  MockArm * raw_mock = mock.get();

  rclcpp::NodeOptions opts;
  opts.arguments({"--ros-args", "-r", "__ns:=/arm_2"});
  opts.append_parameter_override("config_file", tmp_dir.string());
  auto driver = std::make_shared<DriverNode>(opts, std::move(mock), true);
  auto client_node = std::make_shared<rclcpp::Node>("cpp_calib_client");

  rclcpp::executors::SingleThreadedExecutor exec;
  exec.add_node(driver);
  exec.add_node(client_node);

  auto cal_cli = client_node->create_client<piper_x_interfaces::srv::CalibrateEffector>(
    "/arm_2/calibrate_effector");
  auto power_cli = client_node->create_client<piper_x_interfaces::srv::Enable>(
    "/arm_2/enable_srv");
  auto cfg_cli = client_node->create_client<piper_x_interfaces::srv::ConfigureArm>(
    "/arm_2/configure_arm");

  auto spin_until = [&](auto pred, double timeout_s = 2.0) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
    while (!pred() && std::chrono::steady_clock::now() < deadline) {
      exec.spin_some();
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    return pred();
  };
  ASSERT_TRUE(spin_until([&] {
    return cal_cli->service_is_ready() && power_cli->service_is_ready() && cfg_cli->service_is_ready();
  }));

  // Temporary calibration override friction_scale=-2.0 zeroes friction & s_a without touching YAML
  auto cfg_req = std::make_shared<piper_x_interfaces::srv::ConfigureArm::Request>();
  cfg_req->end_effector = driver->arm_config().end_effector;
  cfg_req->gravity_scale = 1.0;
  cfg_req->friction_scale = -2.0;
  auto cfg_fut = cfg_cli->async_send_request(cfg_req).future.share();
  ASSERT_TRUE(spin_until([&] {
    return cfg_fut.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  }));
  EXPECT_TRUE(cfg_fut.get()->success);
  EXPECT_DOUBLE_EQ(driver->controller().friction_scale, 0.0);
  EXPECT_DOUBLE_EQ(driver->controller().adaptive_stiffness_scale_val, 0.0);

  // Reject effector calibration while enabled/MIT
  auto cal_req = std::make_shared<piper_x_interfaces::srv::CalibrateEffector::Request>();
  cal_req->confirm_closed = true;
  auto cal_bad = cal_cli->async_send_request(cal_req).future.share();
  ASSERT_TRUE(spin_until([&] {
    return cal_bad.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  }));
  EXPECT_FALSE(cal_bad.get()->success);

  // Disable -> standby -> calibrate succeeds and leaves axes disabled
  auto p_off = std::make_shared<piper_x_interfaces::srv::Enable::Request>();
  p_off->enable_request = false;
  auto p_fut = power_cli->async_send_request(p_off).future.share();
  ASSERT_TRUE(spin_until([&] {
    return p_fut.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  }));
  ASSERT_TRUE(p_fut.get()->enable_response);
  raw_mock->pos_[6] = -0.0108;
  raw_mock->status_.mode_feedback = 1;

  auto cal_ok = cal_cli->async_send_request(cal_req).future.share();
  ASSERT_TRUE(spin_until([&] {
    return cal_ok.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  }));
  EXPECT_TRUE(cal_ok.get()->success);
  EXPECT_DOUBLE_EQ(raw_mock->pos_[6], 0.0);
  EXPECT_FALSE(raw_mock->is_powered());

  exec.remove_node(driver);
  exec.remove_node(client_node);
  driver->shutdown_driver();
  std::filesystem::remove_all(tmp_dir);
}

}  // namespace
}  // namespace piper_x_driver

int main(int argc, char ** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  const int ret = RUN_ALL_TESTS();
  if (rclcpp::ok()) {
    rclcpp::shutdown();
  }
  return ret;
}
