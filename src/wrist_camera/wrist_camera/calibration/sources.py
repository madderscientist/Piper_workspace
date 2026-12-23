"""单臂标定数据源：腕部相机取图与切档位，以及机械臂静止判据与正运动学。"""

from __future__ import annotations

import math
import threading
import time

import numpy as np

from wrist_camera import transforms
from wrist_camera.factory import open_camera, profile_for, select_arm_camera
from wrist_camera.transforms import (
    GRIPPER_BASE_WITHOUT_FLANGE_TOP_Z_M,
    GRIPPER_BASE_WITH_FLANGE_TOP_Z_M,
    GRIPPER_FLANGE_THICKNESS_M,
    GRIPPER_WITH_WRENCH_TOP_Z_M,
    load_arm_angle_offsets,
    piper_fk,
)

_JOINT_NAMES_6 = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']

__all__ = [
    'CameraSource',
    'Frames',
    'GRIPPER_BASE_WITHOUT_FLANGE_TOP_Z_M',
    'GRIPPER_BASE_WITH_FLANGE_TOP_Z_M',
    'GRIPPER_FLANGE_THICKNESS_M',
    'GRIPPER_WITH_WRENCH_TOP_Z_M',
    'MotionGate',
    'load_arm_angle_offsets',
    'piper_fk',
    'select_arm_camera',
]


class CameraSource:
    """一路腕部相机：缓存最新一帧，并支持在线切换分辨率档位。"""

    def __init__(
        self,
        name: str,
        config: dict,
        *,
        auto_start: bool = True,
        poll_period_s: float = 1.0,
    ) -> None:
        self.name = name
        self.config = config
        self.label = config.get('label', name)
        self.role = config.get('role', 'target')
        self.frame = config.get('frame', name)
        self.parent_frame = config.get('parent_frame', 'gripper_base_top')
        self.ip = config.get('ip', '')
        self.arm = config.get('arm', '')
        self.profiles = [dict(p) for p in (config.get('profiles') or [])]
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._frame = None                   # (seq, bgr, stamp)
        self._seq = 0
        self._poll_period = poll_period_s
        self._target_profile = profile_for(config)
        self._error: str | None = None
        self._closed = threading.Event()
        self._wake = threading.Event()
        self._supervisor: threading.Thread | None = None
        if auto_start:
            self._start_supervisor()

    @property
    def switchable(self) -> bool:
        return len(self.profiles) > 1

    def _start_supervisor(self) -> None:
        if self._supervisor is None and not self._closed.is_set():
            self._supervisor = threading.Thread(target=self._capture, daemon=True, name=f'calib-{self.name}')
            self._supervisor.start()

    def _capture(self) -> None:
        while not self._closed.is_set():
            with self._lock:
                self._wake.clear()
                profile = self._target_profile
            try:
                camera = open_camera(self.config, stream=profile['name'])
                try:
                    while not self._closed.is_set() and not self._wake.is_set():
                        try:
                            image = camera.grab(timeout=1.0)
                        except TimeoutError as exc:
                            self._error = str(exc)
                            continue
                        if not self._wake.is_set():
                            self.push_bgr(image)
                finally:
                    camera.close()
            except (OSError, RuntimeError, ValueError) as exc:
                self._error = str(exc)
                self._wake.wait(self._poll_period)

    def push_bgr(self, image: np.ndarray, *, copy: bool = False) -> None:
        with self._cond:
            self._error = None
            self._seq += 1
            self._frame = (self._seq, image.copy() if copy else image, time.monotonic())
            self._cond.notify_all()

    def wait_frame(self, after_seq: int, timeout: float = 1.0):
        with self._cond:
            if self._frame is None or self._frame[0] <= after_seq:
                self._cond.wait(timeout)
            frame = self._frame
        if frame is None or frame[0] <= after_seq:
            return None
        return frame

    def latest(self):
        with self._lock:
            return self._frame

    def grab(self, timeout: float = 3.0):
        with self._lock:
            start = self._seq
        frame = self.wait_frame(start, timeout=timeout)
        return None if frame is None else frame[1]

    def status(self) -> dict:
        base = {'name': self.name, 'label': self.label, 'role': self.role,
                'arm': self.arm, 'ip': self.ip}
        frame = self.latest()
        if frame is None:
            return {**base, 'online': False, 'message': self._error or '还没收到图'}
        height, width = frame[1].shape[:2]
        age = time.monotonic() - frame[2]
        online = age < 3.0
        extra = {} if online else {'message': self._error or f'最近一帧已过期 ({age:.1f} s)'}
        return {**base, 'online': online, 'width': width, 'height': height,
                'age_s': round(age, 2), **extra}

    def find_profile(self, width: int, height: int) -> dict | None:
        for profile in self.profiles:
            if (profile['width'], profile['height']) == (width, height):
                return profile
        return None

    def apply_profile(self, width: int, height: int, timeout: float = 25.0) -> dict:
        profile = self.find_profile(width, height)
        if profile is None:
            raise ValueError(f'{self.label} 没有 {width}x{height} 这个档位')
        with self._lock:
            if profile != self._target_profile:
                self._target_profile = profile
                self._frame = None
                self._wake.set()
            seq = self._seq
        self._start_supervisor()

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            remaining = deadline - time.monotonic()
            frame = self.wait_frame(seq, timeout=min(1.0, max(0.05, remaining)))
            if frame is None:
                continue
            seq, image, _ = frame
            if image.shape[1] == width and image.shape[0] == height:
                return {'width': width, 'height': height}
        raise RuntimeError(f'{self.label} 切到 {width}x{height} 后 {timeout:.0f} s 内没等到对应尺寸的图')

    def close(self) -> None:
        self._closed.set()
        self._wake.set()
        if self._supervisor is not None and self._supervisor is not threading.current_thread():
            self._supervisor.join(timeout=3.0)
        with self._cond:
            self._cond.notify_all()


class MotionGate:
    """所选机械臂静止判据与实时六轴关节角缓存（外参标定时按需在独立后台上下文监听驱动关节反馈）。"""

    def __init__(
        self,
        config: dict,
        default_topic: str = '/joint_states',
        *,
        subscribe_ros: bool = True,
    ) -> None:
        self.max_speed = float(config.get('max_joint_speed', 0.1))
        self.settle = float(config.get('settle_seconds', 0.5))
        self.topic = str(config.get('joint_states_topic') or default_topic)
        self._lock = threading.Lock()
        self._speed: float | None = None
        self._still_since: float | None = None
        self._stamp = 0.0
        self._previous: tuple[np.ndarray, float] | None = None
        self._joints: tuple[float, ...] | None = None
        self._stop = threading.Event()
        self._ros_thread: threading.Thread | None = None
        if subscribe_ros:
            self._ros_thread = threading.Thread(
                target=self._spin_joint_listener, daemon=True, name='calib-joint-sub')
            self._ros_thread.start()

    def _spin_joint_listener(self) -> None:
        try:
            import rclpy
            from rclpy.context import Context
            from rclpy.executors import SingleThreadedExecutor
            from rclpy.node import Node
            from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
            from sensor_msgs.msg import JointState
        except ImportError:
            return

        ctx = Context()
        rclpy.init(context=ctx)
        node = Node('wrist_camera_joint_listener', context=ctx)
        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.VOLATILE,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )
        node.create_subscription(JointState, self.topic, self._on_joints_msg, qos)
        executor = SingleThreadedExecutor(context=ctx)
        executor.add_node(node)
        try:
            while not self._stop.is_set() and ctx.ok():
                executor.spin_once(timeout_sec=0.1)
        except Exception:
            pass
        finally:
            executor.remove_node(node)
            node.destroy_node()
            if ctx.ok():
                rclpy.shutdown(context=ctx)

    def _extract_six_joints(self, names: list[str], pos, vel) -> tuple[np.ndarray, np.ndarray | None]:
        if names[:6] == _JOINT_NAMES_6 and len(pos) >= 6:
            positions = np.array([float(pos[i]) for i in range(6)], dtype=float)
            velocities = (
                np.array([float(vel[i]) for i in range(6)], dtype=float)
                if len(vel) >= 6 else None
            )
            return positions, velocities
        if names and all(f'joint{i}' in names for i in range(1, 7)):
            order = [names.index(f'joint{i}') for i in range(1, 7)]
            positions = np.array([float(pos[i]) for i in order], dtype=float)
            velocities = (
                np.array([float(vel[i]) for i in order], dtype=float)
                if all(i < len(vel) for i in order) and len(vel) >= 6 else None
            )
            return positions, velocities
        positions = np.asarray(pos[:6] if len(pos) >= 6 else pos, dtype=float)
        velocities = np.asarray(vel[:6] if len(vel) >= 6 else vel, dtype=float) if vel else None
        return positions, velocities

    def _on_joints_msg(self, message) -> None:
        positions, velocities = self._extract_six_joints(
            list(message.name), message.position, message.velocity)
        self.update_joints(positions, velocities)

    def update_joints(self, positions, velocities=None) -> None:
        now = time.monotonic()
        positions = np.asarray(positions, dtype=float)
        if velocities is not None and len(velocities) > 0:
            speed = float(np.max(np.abs(velocities)))
        else:
            speed = 0.0
            if self._previous is not None:
                previous, stamp = self._previous
                span = now - stamp
                if span > 1e-3 and previous.shape == positions.shape and len(positions) > 0:
                    speed = float(np.max(np.abs(positions - previous)) / span)
            self._previous = (positions, now)
        with self._lock:
            self._speed = speed
            self._stamp = now
            if len(positions) >= 6 and np.all(np.isfinite(positions[:6])):
                self._joints = tuple(float(v) for v in positions[:6])
            if speed <= self.max_speed:
                if self._still_since is None:
                    self._still_since = now
            else:
                self._still_since = None

    def latest_joints(self, max_age: float = 2.0) -> tuple[float, ...] | None:
        with self._lock:
            joints, stamp = self._joints, self._stamp
        if joints is None or (time.monotonic() - stamp) > max_age:
            return None
        return joints

    def state(self) -> dict:
        with self._lock:
            speed, since, stamp = self._speed, self._still_since, self._stamp
        if speed is None:
            return {'ok': False, 'topic': self.topic, 'reason': f'收不到 {self.topic}'}
        if time.monotonic() - stamp > 2.0:
            return {'ok': False, 'topic': self.topic,
                    'reason': f'{self.topic} 已经 2 秒没更新', 'speed': speed}
        if since is None:
            return {'ok': False, 'topic': self.topic, 'speed': round(speed, 5),
                    'reason': f'手臂在动（{speed:.3f} rad/s > {self.max_speed}）'}
        held = time.monotonic() - since
        if held < self.settle:
            return {'ok': False, 'topic': self.topic, 'speed': round(speed, 5),
                    'reason': f'刚停稳 {held:.2f} s，再等 {self.settle - held:.2f} s'}
        return {'ok': True, 'topic': self.topic, 'speed': round(speed, 5), 'still_s': round(held, 2)}

    def close(self) -> None:
        self._stop.set()
        if self._ros_thread is not None:
            self._ros_thread.join(timeout=2.0)


class Frames:
    """机械臂末端位姿查询：由六轴关节角正运动学计算 base_link -> gripper_base_top。"""

    def __init__(
        self,
        arm_id: str = 'arm_3',
        link6_to_top_z_m: float = GRIPPER_WITH_WRENCH_TOP_Z_M,
    ) -> None:
        self.arm_id = arm_id
        self.link6_to_top_z_m = float(link6_to_top_z_m)
        self.angle_offsets = load_arm_angle_offsets(arm_id)

    def _offset_for_child(self, child: str) -> float:
        return self.link6_to_top_z_m if child == 'gripper_base_top' else 0.0

    def lookup(self, parent: str, child: str, gate: MotionGate | None = None) -> np.ndarray:
        dz = self._offset_for_child(child)
        if gate is not None:
            joints = gate.latest_joints()
            if joints is not None:
                return piper_fk(joints, self.angle_offsets, tool_offset_z_m=dz)
        raise RuntimeError(f'尚未收到新鲜的 {self.arm_id} 关节反馈，无法计算 {parent} -> {child}')

    def status(self, parent: str, child: str, gate: MotionGate | None = None) -> dict:
        dz = self._offset_for_child(child)
        if gate is not None:
            joints = gate.latest_joints()
            if joints is not None:
                pose = piper_fk(joints, self.angle_offsets, tool_offset_z_m=dz)
                info = transforms.matrix_to_dict(pose)
                return {
                    'frame': child, 'ok': True, 'source': 'fk',
                    'link6_to_top_z_mm': round(dz * 1000.0, 2),
                    'xyz': [round(v, 4) for v in info['translation']],
                    'rpy_deg': [round(math.degrees(v), 2) for v in info['rpy']],
                }
        return {'frame': child, 'ok': False, 'source': 'none',
                'link6_to_top_z_mm': round(dz * 1000.0, 2)}
