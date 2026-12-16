"""Built-in ROS 2 + HTTP workbench for PiPER-X Cartesian impedance & admittance tuning."""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import socket
import threading
import time
from typing import Any, Sequence
from urllib.parse import parse_qs, urlsplit

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
import numpy as np

from piper_x_driver.configuration import ArmConfig, FleetConfig, default_config_path
from piper_x_driver.gravity import ArmGravityModel, forward_kinematics

DEFAULT_WEB_HOST = '0.0.0.0'
DEFAULT_WEB_PORT = 8094
COMMAND_HZ = 50.0
HISTORY_MAXLEN = 360
HISTORY_PERIOD_S = 0.05
JOINT_SUB_MIN_PERIOD_S = 0.025  # 40 Hz cap for UI/history (avoids 200 Hz Python callback churn)

ADMITTANCE_BOOL_PARAMS = ('admittance_enabled',)
ADMITTANCE_FLOAT_PARAMS = (
    'admittance_mass_kg',
    'admittance_inertia_kgm2',
    'admittance_damping_ratio',
    'admittance_damping_pos',
    'admittance_damping_rot',
    'admittance_min_damping_pos',
    'admittance_min_damping_rot',
    'admittance_inner_kp_pos',
    'admittance_inner_kp_rot',
    'admittance_vel_ff_lpf_hz',
    'admittance_accel_ff_gain',
    'admittance_wrench_lpf_hz',
    'admittance_force_deadzone_n',
    'admittance_torque_deadzone_nm',
    'admittance_max_vel_mps',
    'admittance_max_omega_radps',
    'admittance_max_pos_lag_m',
    'admittance_max_rot_lag_rad',
    'admittance_wrench_timeout_s',
)
DEFAULT_KP = (400.0, 400.0, 400.0, 12.0, 12.0, 12.0)
GRIPPER_IN_LINK6 = np.diag([-1.0, -1.0, 1.0])  # +X left, +Y up, +Z forward


def web_root_path() -> Path:
    try:
        share = Path(get_package_share_directory('piper_x_driver')) / 'web'
        if (share / 'index.html').is_file():
            return share
    except PackageNotFoundError:
        pass
    return Path(__file__).resolve().parent.parent / 'web'


def _norm_quat_wxyz(quat_wxyz: Sequence[float]) -> tuple[float, float, float, float]:
    w, x, y, z = (float(quat_wxyz[0]), float(quat_wxyz[1]), float(quat_wxyz[2]), float(quat_wxyz[3]))
    if len(quat_wxyz) != 4 or not all(math.isfinite(v) for v in (w, x, y, z)):
        raise ValueError('quat_wxyz must be a non-zero finite quaternion')
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if not math.isfinite(n) or n < 1e-12:
        raise ValueError('quat_wxyz must be a non-zero finite quaternion')
    if w < 0.0:
        n = -n
    return (w / n, x / n, y / n, z / n)


def quat_wxyz_to_rot(quat_wxyz: Sequence[float]) -> np.ndarray:
    w, x, y, z = _norm_quat_wxyz(quat_wxyz)
    return np.array([
        [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
        [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
        [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
    ], dtype=np.float64)


def rot_to_quat_wxyz(rot: np.ndarray) -> tuple[float, float, float, float]:
    r00, r01, r02 = float(rot[0, 0]), float(rot[0, 1]), float(rot[0, 2])
    r10, r11, r12 = float(rot[1, 0]), float(rot[1, 1]), float(rot[1, 2])
    r20, r21, r22 = float(rot[2, 0]), float(rot[2, 1]), float(rot[2, 2])
    tr = r00 + r11 + r22
    if tr > 0.0:
        s = 2.0 * math.sqrt(tr + 1.0)
        q = (0.25 * s, (r21 - r12) / s, (r02 - r20) / s, (r10 - r01) / s)
    elif r00 > r11 and r00 > r22:
        s = 2.0 * math.sqrt(1.0 + r00 - r11 - r22)
        q = ((r21 - r12) / s, 0.25 * s, (r01 + r10) / s, (r02 + r20) / s)
    elif r11 > r22:
        s = 2.0 * math.sqrt(1.0 + r11 - r00 - r22)
        q = ((r02 - r20) / s, (r01 + r10) / s, 0.25 * s, (r12 + r21) / s)
    else:
        s = 2.0 * math.sqrt(1.0 + r22 - r00 - r11)
        q = ((r10 - r01) / s, (r02 + r20) / s, (r12 + r21) / s, 0.25 * s)
    return _norm_quat_wxyz(q)


def _rpy_deg_to_rot(rpy_deg: Sequence[float]) -> np.ndarray:
    rpy = [float(v) for v in rpy_deg]
    if len(rpy) != 3 or not all(math.isfinite(v) for v in rpy):
        raise ValueError('rpy_deg must contain 3 finite numbers')
    rx, ry, rz = (math.radians(rpy[0]), math.radians(rpy[1]), math.radians(rpy[2]))
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    return np.array([
        [cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx],
        [sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx],
        [-sy, cy * sx, cy * cx],
    ], dtype=np.float64)


def rpy_deg_to_quat_wxyz(rpy_deg: Sequence[float]) -> tuple[float, float, float, float]:
    return rot_to_quat_wxyz(_rpy_deg_to_rot(rpy_deg))


def rot_to_rpy_deg(rot: np.ndarray) -> list[float]:
    sy = max(-1.0, min(1.0, -float(rot[2, 0])))
    pitch = math.asin(sy)
    if abs(abs(sy) - 1.0) > 1e-12:
        roll = math.atan2(float(rot[2, 1]), float(rot[2, 2]))
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
    else:
        roll = math.atan2(-float(rot[1, 2]), float(rot[1, 1]))
        yaw = 0.0
    return [math.degrees(roll), math.degrees(pitch), math.degrees(yaw)]


def rotation_error_deg(r_des: np.ndarray, r_cur: np.ndarray) -> float:
    tr = 0.5 * (float(np.trace(r_des @ r_cur.T)) - 1.0)
    return math.degrees(math.acos(max(-1.0, min(1.0, tr))))


def _parse_vec(
    raw: Sequence[Any], size: int, name: str, *, scale: float = 1.0, non_negative: bool = False,
) -> tuple[float, ...]:
    vals = [float(v) * scale for v in raw]
    if len(vals) != size or not all(math.isfinite(v) and (not non_negative or v >= 0.0) for v in vals):
        cond = 'finite non-negative' if non_negative else 'finite'
        raise ValueError(f'{name} must contain {size} {cond} numbers')
    return tuple(vals)


def _pose_dict(pos: Sequence[float], rot: np.ndarray) -> dict[str, Any]:
    p = [float(pos[0]), float(pos[1]), float(pos[2])]
    return {
        'position_m': p,
        'position_mm': [v * 1e3 for v in p],
        'quat_wxyz': list(rot_to_quat_wxyz(rot)),
        'rpy_deg': rot_to_rpy_deg(rot),
    }


def default_tool_offset_for_arm(arm: ArmConfig) -> tuple[float, float, float]:
    return {'gripper_with_wrench': (0.0, 0.0, 0.22), 'gripper': (0.0, 0.0, 0.16)}.get(
        arm.end_effector, (0.0, 0.0, 0.0))


@dataclass
class TargetCommandState:
    active: bool = False
    position: tuple[float, float, float] = (0.0, 0.0, 0.0)
    quat_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)
    tool_offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    kp: tuple[float, float, float, float, float, float] = DEFAULT_KP
    use_tool_frame: bool = False
    has_target: bool = False
    updated_at: float = 0.0


@dataclass
class ArmRuntimeState:
    config: ArmConfig
    gravity_model: ArmGravityModel | None
    cmd: TargetCommandState = field(default_factory=TargetCommandState)
    joints: list[float] | None = None
    gripper_width_m: float | None = None
    joints_at: float = 0.0
    control_state: dict[str, Any] | None = None
    control_state_raw: str | None = None
    control_state_dirty: bool = False
    control_at: float = 0.0
    status: dict[str, Any] | None = None
    wrench: list[float] | None = None
    wrench_frame: str = ''
    wrench_at: float = 0.0
    history: deque[dict[str, Any]] = field(default_factory=lambda: deque(maxlen=HISTORY_MAXLEN))
    history_seq: int = 0
    last_history_at: float = 0.0
    _fk_cache_key: tuple[tuple[float, ...], tuple[float, float, float]] | None = None
    _fk_cache_val: tuple[np.ndarray, np.ndarray] | None = None

    def fk(self, tool_offset: Sequence[float] | None = None) -> tuple[np.ndarray, np.ndarray] | None:
        if self.joints is None or len(self.joints) < 6:
            return None
        off = tuple(float(v) for v in (self.cmd.tool_offset if tool_offset is None else tool_offset))
        key = (tuple(self.joints[:6]), off)
        if self._fk_cache_key == key and self._fk_cache_val is not None:
            return self._fk_cache_val
        fn = self.gravity_model.forward_kinematics if self.gravity_model is not None else forward_kinematics
        T = fn(key[0], tool_offset_m=off)
        val = (np.asarray(T[:3, 3], dtype=np.float64), np.asarray(T[:3, :3], dtype=np.float64))
        self._fk_cache_key, self._fk_cache_val = key, val
        return val


class DriverWebCore:
    """Protocol-agnostic state & control core (unit-testable without ROS or hardware)."""

    def __init__(self, fleet: FleetConfig, backend: Any | None = None) -> None:
        self.fleet = fleet
        self.backend = backend
        self.lock = threading.RLock()
        self.started_at = time.monotonic()
        self.arms: dict[str, ArmRuntimeState] = {}
        self.arm_order: list[str] = []
        self._any_active: bool = False
        for arm in fleet.arms:
            gm = fleet.gravity_model(arm)
            st = ArmRuntimeState(
                config=arm,
                gravity_model=gm,
                cmd=TargetCommandState(tool_offset=default_tool_offset_for_arm(arm)),
            )
            self.arms[arm.id] = st
            self.arm_order.append(arm.id)
        default_arm = next(
            (a.id for a in fleet.arms if a.end_effector == 'gripper_with_wrench'),
            self.arm_order[0],
        )
        self.default_arm_id = default_arm

    def _arm(self, arm_id: str) -> ArmRuntimeState:
        if arm_id not in self.arms:
            raise KeyError(f"Unknown arm '{arm_id}'")
        return self.arms[arm_id]

    def _ensure_control_state_locked(self, st: ArmRuntimeState) -> dict[str, Any] | None:
        if st.control_state_dirty and st.control_state_raw is not None:
            raw = st.control_state_raw
            st.control_state_dirty = False
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    st.control_state = parsed
            except json.JSONDecodeError:
                pass
        return st.control_state

    def update_joints(
        self,
        arm_id: str,
        positions: Sequence[float],
        velocities: Sequence[float] | None = None,
        efforts: Sequence[float] | None = None,
        now: float | None = None,
    ) -> None:
        t = time.monotonic() if now is None else float(now)
        with self.lock:
            st = self._arm(arm_id)
            pos = [float(v) for v in positions]
            if len(pos) >= 6:
                st.joints = pos[:6]
            if len(pos) >= 7:
                st.gripper_width_m = pos[6]
            st.joints_at = t
            self._maybe_record_history_locked(st, t)

    def update_control_state(self, arm_id: str, payload: dict[str, Any], now: float | None = None) -> None:
        t = time.monotonic() if now is None else float(now)
        with self.lock:
            st = self._arm(arm_id)
            st.control_state, st.control_state_raw, st.control_state_dirty, st.control_at = payload, None, False, t

    def update_control_state_raw(self, arm_id: str, raw: str, now: float | None = None) -> None:
        t = time.monotonic() if now is None else float(now)
        with self.lock:
            st = self._arm(arm_id)
            st.control_state_raw, st.control_state_dirty, st.control_at = raw, True, t

    def update_status(self, arm_id: str, payload: dict[str, Any], now: float | None = None) -> None:
        _ = now
        with self.lock:
            self._arm(arm_id).status = payload

    def update_wrench(
        self, arm_id: str, wrench6: Sequence[float], frame_id: str, now: float | None = None,
    ) -> None:
        t = time.monotonic() if now is None else float(now)
        with self.lock:
            st = self._arm(arm_id)
            st.wrench = [float(v) for v in wrench6[:6]]
            st.wrench_frame = str(frame_id or '')
            st.wrench_at = t

    @staticmethod
    def _seed_from_fk_locked(st: ArmRuntimeState, cmd: TargetCommandState, err_msg: str) -> np.ndarray:
        fk_res = st.fk(cmd.tool_offset)
        if fk_res is None:
            raise ValueError(err_msg)
        p_cur, r_cur = fk_res
        cmd.position = (float(p_cur[0]), float(p_cur[1]), float(p_cur[2]))
        cmd.quat_wxyz = rot_to_quat_wxyz(r_cur)
        cmd.has_target = True
        return r_cur

    def _maybe_record_history_locked(self, st: ArmRuntimeState, now: float) -> None:
        if now - st.last_history_at < HISTORY_PERIOD_S:
            return
        fk_res = st.fk()
        if fk_res is None:
            return
        p_cur, _ = fk_res
        cs = self._ensure_control_state_locked(st)
        adm = cs.get('admittance') if isinstance(cs, dict) else None
        p_ref = adm.get('ref_position') if isinstance(adm, dict) else None
        if st.cmd.active and st.cmd.has_target:
            p_tgt = st.cmd.position
            dx = p_tgt[0] - float(p_cur[0])
            dy = p_tgt[1] - float(p_cur[1])
            dz = p_tgt[2] - float(p_cur[2])
            err_mm = math.sqrt(dx * dx + dy * dy + dz * dz) * 1e3
            p_tgt_mm = [round(p_tgt[0] * 1e3, 3), round(p_tgt[1] * 1e3, 3), round(p_tgt[2] * 1e3, 3)]
        else:
            err_mm = 0.0
            p_tgt_mm = None
        force = frame = None
        if isinstance(adm, dict) and adm.get('wrench_fresh') and now - st.control_at < 1.5:
            # The integrator clears ext_force on reset even when the global switch stays on.
            if adm.get('enabled') and adm.get('initialized') and cs.get('cartesian_mit_active'):
                force = adm.get('ext_force')
                frame = 'base_link'
            if not isinstance(force, list) or len(force) != 3:
                force = adm.get('raw_wrench')
                frame = adm.get('wrench_frame') or 'link6'
        if force is None and st.wrench is not None and now - st.wrench_at <= 0.3:
            force, frame = st.wrench, st.wrench_frame
        force_n = [round(float(v), 3) for v in force[:3]] if isinstance(force, list) and len(force) >= 3 else None
        st.history_seq += 1
        st.history.append({
            'seq': st.history_seq,
            't': round(now - self.started_at, 3),
            'p_mm': [round(float(v) * 1e3, 3) for v in p_cur],
            'p_ref_mm': [round(float(v) * 1e3, 3) for v in p_ref] if isinstance(p_ref, list) and len(p_ref) == 3 else None,
            'p_tgt_mm': p_tgt_mm,
            'err_mm': round(err_mm, 3),
            'f_n': force_n,
            'f_frame': frame if force_n is not None else None,
        })
        st.last_history_at = now

    def clear_history(self, arm_id: str) -> None:
        with self.lock:
            st = self._arm(arm_id)
            st.history.clear()
            st.history_seq += 1

    def parse_admittance_updates(self, body: dict[str, Any]) -> dict[str, bool | float]:
        updates: dict[str, bool | float] = {}
        for key in ADMITTANCE_BOOL_PARAMS:
            short = key.removeprefix('admittance_')
            raw = body[key] if key in body else body.get(short)
            if raw is not None:
                if not isinstance(raw, bool):
                    raise ValueError(f'{key} must be boolean')
                updates[key] = raw
        for key in ADMITTANCE_FLOAT_PARAMS:
            short = key.removeprefix('admittance_')
            raw = body[key] if key in body else body.get(short)
            if raw is not None:
                if isinstance(raw, bool):
                    raise ValueError(f'{key} must be a finite number')
                val = float(raw)
                if not math.isfinite(val):
                    raise ValueError(f'{key} must be finite')
                updates[key] = val
        if not updates:
            raise ValueError('No admittance parameters provided')
        return updates

    def apply_admittance(self, arm_id: str, body: dict[str, Any]) -> dict[str, Any]:
        self._arm(arm_id)
        updates = self.parse_admittance_updates(body)
        if self.backend is None:
            raise RuntimeError('ROS 2 backend not connected')
        ok, message = self.backend.set_admittance_parameters(arm_id, updates)
        return {'ok': bool(ok), 'message': str(message), 'applied': updates}

    def set_target(self, arm_id: str, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            st = self._arm(arm_id)
            cmd = replace(st.cmd)
            use_tool_frame = body.get('use_tool_frame', cmd.use_tool_frame)
            if not isinstance(use_tool_frame, bool):
                raise ValueError('use_tool_frame must be boolean')

            if body.get('tool_offset_m') is not None:
                cmd.tool_offset = _parse_vec(body['tool_offset_m'], 3, 'tool_offset_m')  # type: ignore[assignment]
            elif body.get('tool_offset_mm') is not None:
                cmd.tool_offset = _parse_vec(body['tool_offset_mm'], 3, 'tool_offset_mm', scale=1e-3)  # type: ignore[assignment]

            if body.get('kp') is not None:
                cmd.kp = _parse_vec(body['kp'], 6, 'kp', non_negative=True)  # type: ignore[assignment]

            update_only = bool(body.get('update_only', False))
            if body.get('lock_current', False):
                self._seed_from_fk_locked(st, cmd, 'No fresh joint feedback available to lock current pose')
            elif any(k in body for k in ('delta_mm', 'delta_m', 'delta_rpy_deg')):
                dp = (
                    _parse_vec(body['delta_mm'], 3, 'delta_mm', scale=1e-3)
                    if body.get('delta_mm') is not None
                    else _parse_vec(body['delta_m'], 3, 'delta_m')
                    if body.get('delta_m') is not None
                    else (0.0, 0.0, 0.0)
                )
                dr = _rpy_deg_to_rot(body['delta_rpy_deg']) if body.get('delta_rpy_deg') is not None else None
                if use_tool_frame or not cmd.has_target:
                    rot = self._seed_from_fk_locked(st, cmd, 'No joint feedback available for relative jog')
                else:
                    rot = quat_wxyz_to_rot(cmd.quat_wxyz)
                if use_tool_frame:
                    dp = GRIPPER_IN_LINK6 @ dp
                    if dr is not None:
                        dr = GRIPPER_IN_LINK6 @ dr @ GRIPPER_IN_LINK6.T
                delta = rot @ dp if use_tool_frame else dp
                cmd.position = (cmd.position[0] + delta[0], cmd.position[1] + delta[1], cmd.position[2] + delta[2])
                if dr is not None:
                    cmd.quat_wxyz = rot_to_quat_wxyz(rot @ dr if use_tool_frame else dr @ rot)
            elif not update_only:
                if body.get('position_m') is not None:
                    cmd.position = _parse_vec(body['position_m'], 3, 'position')  # type: ignore[assignment]
                    cmd.has_target = True
                elif body.get('position_mm') is not None:
                    cmd.position = _parse_vec(body['position_mm'], 3, 'position', scale=1e-3)  # type: ignore[assignment]
                    cmd.has_target = True
                if body.get('quat_wxyz') is not None:
                    cmd.quat_wxyz = _norm_quat_wxyz(body['quat_wxyz'])
                    cmd.has_target = True
                elif body.get('rpy_deg') is not None:
                    cmd.quat_wxyz = rpy_deg_to_quat_wxyz(body['rpy_deg'])
                    cmd.has_target = True

            if not update_only:
                if not cmd.has_target:
                    self._seed_from_fk_locked(st, cmd, 'Specify target position or wait for joint feedback')
                cmd.active = bool(body.get('active', True))
            cmd.use_tool_frame = use_tool_frame
            cmd.updated_at = time.monotonic()
            st.cmd = cmd
            self._any_active = any(a.cmd.active and a.cmd.has_target for a in self.arms.values())
            cmd_to_send = replace(cmd) if (cmd.active and cmd.has_target) else None
            result = {
                'ok': True,
                'active': cmd.active,
                **_pose_dict(cmd.position, quat_wxyz_to_rot(cmd.quat_wxyz)),
                'tool_offset_m': list(cmd.tool_offset),
                'kp': list(cmd.kp),
                'use_tool_frame': cmd.use_tool_frame,
            }

        if cmd_to_send is not None and self.backend is not None and hasattr(self.backend, 'publish_target'):
            self.backend.publish_target(arm_id, cmd_to_send)
        return result

    def stop_target(self, arm_id: str) -> dict[str, Any]:
        with self.lock:
            st = self._arm(arm_id)
            st.cmd.active = False
            st.cmd.updated_at = time.monotonic()
            self._any_active = any(a.cmd.active and a.cmd.has_target for a in self.arms.values())
            return {'ok': True, 'active': False}

    def has_active_commands(self) -> bool:
        return self._any_active

    def active_commands(self) -> list[tuple[str, TargetCommandState]]:
        if not self._any_active:
            return []
        with self.lock:
            return [
                (arm_id, replace(st.cmd))
                for arm_id, st in self.arms.items()
                if st.cmd.active and st.cmd.has_target
            ]

    def snapshot(
        self, arm_id: str | None = None, now: float | None = None, since: int | None = None,
    ) -> dict[str, Any]:
        t = time.monotonic() if now is None else float(now)
        with self.lock:
            selected_id = arm_id if arm_id in self.arms else self.default_arm_id
            st = self.arms[selected_id]
            cs_selected = self._ensure_control_state_locked(st)
            fk_res = st.fk()
            actual_pose = _pose_dict(fk_res[0], fk_res[1]) if fk_res is not None else None
            r_tgt = quat_wxyz_to_rot(st.cmd.quat_wxyz) if st.cmd.has_target else None
            target_pose = _pose_dict(st.cmd.position, r_tgt) if r_tgt is not None else None

            if actual_pose is not None and target_pose is not None and r_tgt is not None and fk_res is not None:
                dp_mm = [target_pose['position_mm'][i] - actual_pose['position_mm'][i] for i in range(3)]
                tracking = {
                    'dp_mm': dp_mm,
                    'norm_mm': float(math.sqrt(sum(v * v for v in dp_mm))),
                    'att_deg': rotation_error_deg(r_tgt, fk_res[1]),
                }
            else:
                tracking = None

            arms_summary = []
            for aid in self.arm_order:
                a = self.arms[aid]
                cs = self._ensure_control_state_locked(a) or {}
                arms_summary.append({
                    'id': aid,
                    'namespace': a.config.namespace,
                    'can_port': a.config.can_port,
                    'end_effector': a.config.end_effector,
                    'online': (t - a.control_at) < 1.5 if a.control_at > 0 else False,
                    'mode': cs.get('mode', 'offline'),
                    'streaming': a.cmd.active,
                })

            adm = cs_selected.get('admittance') if isinstance(cs_selected, dict) else None
            direct_fresh = (t - st.wrench_at) < 0.5 if st.wrench_at > 0 else False
            if direct_fresh:
                paxini_info = {
                    'fresh': True,
                    'frame_id': st.wrench_frame,
                    'wrench': st.wrench,
                }
            elif isinstance(adm, dict) and adm.get('wrench_fresh') and (t - st.control_at) < 1.5:
                paxini_info = {
                    'fresh': True,
                    'frame_id': str(adm.get('wrench_frame') or 'link6'),
                    'wrench': adm.get('raw_wrench'),
                }
            else:
                paxini_info = {
                    'fresh': False,
                    'frame_id': st.wrench_frame,
                    'wrench': st.wrench,
                }

            arm_payload: dict[str, Any] = {
                'id': st.config.id,
                'namespace': st.config.namespace,
                'can_port': st.config.can_port,
                'end_effector': st.config.end_effector,
                'online': (t - st.control_at) < 1.5 if st.control_at > 0 else False,
                'joints_fresh': (t - st.joints_at) < 0.5 if st.joints_at > 0 else False,
                'joints_rad': st.joints,
                'joints_deg': [math.degrees(v) for v in st.joints] if st.joints else None,
                'gripper_width_mm': st.gripper_width_m * 1e3 if st.gripper_width_m is not None else None,
                'actual_pose': actual_pose,
                'command': {
                    'active': st.cmd.active,
                    'has_target': st.cmd.has_target,
                    'tool_offset_m': list(st.cmd.tool_offset),
                    'tool_offset_mm': [v * 1e3 for v in st.cmd.tool_offset],
                    'kp': list(st.cmd.kp),
                    'use_tool_frame': st.cmd.use_tool_frame,
                    'tool_jog_frame': 'gripper',
                    'target_pose': target_pose,
                },
                'tracking': tracking,
                'control_state': cs_selected,
                'status': st.status,
                'paxini': paxini_info,
                'history_seq': st.history_seq,
            }
            if since is None:
                arm_payload['history'] = list(st.history)
            else:
                oldest_seq = st.history[0]['seq'] if st.history else (st.history_seq + 1)
                if since > st.history_seq or (st.history and since < oldest_seq - 1) or (not st.history and since < st.history_seq):
                    arm_payload['history_reset'] = True
                    arm_payload['history_delta'] = list(st.history)
                else:
                    arm_payload['history_reset'] = False
                    arm_payload['history_delta'] = [h for h in st.history if h['seq'] > since]

            return {
                'selected_arm': selected_id,
                'arms': arms_summary,
                'arm': arm_payload,
            }


def _call_ros_service(client: Any, request: Any, timeout_s: float = 3.0) -> Any:
    if not client.wait_for_service(timeout_sec=min(1.0, timeout_s)):
        raise RuntimeError(f'ROS 2 service {client.srv_name} not available')
    done = threading.Event()
    future = client.call_async(request)
    future.add_done_callback(lambda _: done.set())
    if not done.wait(timeout=timeout_s):
        raise TimeoutError(f'ROS 2 service {client.srv_name} timed out after {timeout_s:.1f}s')
    exc = future.exception()
    if exc is not None:
        raise RuntimeError(str(exc))
    return future.result()


def _arm_status_to_dict(msg: Any) -> dict[str, Any]:
    valid = [bool(v) for v in msg.motor_enable_valid]
    enabled = [bool(v) for v in msg.motor_enabled] if len(valid) == 6 and all(valid) else None
    return {
        'ctrl_mode': int(msg.ctrl_mode),
        'arm_status': int(msg.arm_status),
        'mode_feedback': int(msg.mode_feedback),
        'teach_status': int(msg.teach_status),
        'motion_status': int(msg.motion_status),
        'err_code': int(msg.err_code),
        'enabled': enabled,
        'motor_enable_valid': valid,
        'gripper_enabled': bool(msg.gripper_enabled) if bool(msg.gripper_valid) else None,
        'last_error': str(msg.last_error),
    }


def create_ros_bridge(fleet: FleetConfig, core: DriverWebCore) -> Any:
    """Create the ROS 2 client node attached to DriverWebCore."""
    import rclpy
    from rclpy.node import Node
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
    from piper_x_interfaces.msg import ArmStatus, CartesianMitCommand, GripperCommand
    from piper_x_interfaces.srv import Enable, SetMode
    from rcl_interfaces.msg import Parameter, ParameterType, ParameterValue
    from rcl_interfaces.srv import SetParametersAtomically
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from std_srvs.srv import Trigger

    class DriverWebRosNode(Node):
        def __init__(self) -> None:
            super().__init__('piper_x_driver_web')
            self._core = core
            self._cart_pubs: dict[str, Any] = {}
            self._grip_pubs: dict[str, Any] = {}
            self._param_clients: dict[str, Any] = {}
            self._enable_clients: dict[str, Any] = {}
            self._mode_clients: dict[str, Any] = {}
            self._tare_clients: dict[str, Any] = {}
            self._clear_tare_clients: dict[str, Any] = {}
            self._last_joint_cb: dict[str, float] = {}

            rt_qos = QoSProfile(
                history=HistoryPolicy.KEEP_LAST,
                depth=5,
                reliability=ReliabilityPolicy.BEST_EFFORT,
            )

            for arm in fleet.arms:
                ns = '' if arm.namespace == '/' else arm.namespace.rstrip('/')
                aid = arm.id
                self._last_joint_cb[aid] = 0.0

                self.create_subscription(
                    JointState, f'{ns}/joint_states_feedback',
                    lambda msg, _aid=aid: self._on_joints(_aid, msg),
                    5,
                )
                self.create_subscription(
                    String, f'{ns}/control_state',
                    lambda msg, _aid=aid: self._core.update_control_state_raw(_aid, msg.data),
                    5,
                )
                self.create_subscription(
                    ArmStatus, f'{ns}/arm_status',
                    lambda msg, _aid=aid: self._core.update_status(_aid, _arm_status_to_dict(msg)),
                    5,
                )

                self._cart_pubs[aid] = self.create_publisher(
                    CartesianMitCommand, f'{ns}/command/cartesian_mit', rt_qos)
                self._grip_pubs[aid] = self.create_publisher(
                    GripperCommand, f'{ns}/command/gripper', rt_qos)
                self._param_clients[aid] = self.create_client(
                    SetParametersAtomically, f'{ns}/piper_x_driver/set_parameters_atomically')
                self._enable_clients[aid] = self.create_client(Enable, f'{ns}/enable_srv')
                self._mode_clients[aid] = self.create_client(SetMode, f'{ns}/set_mode')
                self._tare_clients[aid] = self.create_client(Trigger, f'{ns}/tare')
                self._clear_tare_clients[aid] = self.create_client(Trigger, f'{ns}/clear_tare')

            self._stop_evt = threading.Event()
            self._wake_evt = threading.Event()
            self._pub_thread = threading.Thread(
                target=self._command_loop, name='piper-web-cmd', daemon=True)
            self._pub_thread.start()

        def stop_background(self) -> None:
            self._stop_evt.set()
            self._wake_evt.set()
            self._pub_thread.join(timeout=1.0)

        def _on_joints(self, arm_id: str, msg: Any) -> None:
            now = time.monotonic()
            if now - self._last_joint_cb[arm_id] < JOINT_SUB_MIN_PERIOD_S:
                return
            self._last_joint_cb[arm_id] = now
            self._core.update_joints(arm_id, msg.position, msg.velocity, msg.effort, now=now)

        def publish_target(self, arm_id: str, cmd: TargetCommandState) -> None:
            self._publish_cartesian(arm_id, cmd)
            self._wake_evt.set()

        def _publish_cartesian(self, arm_id: str, cmd: TargetCommandState) -> None:
            msg = CartesianMitCommand()
            msg.position = list(cmd.position)
            msg.quat_wxyz = list(cmd.quat_wxyz)
            msg.tool_offset = list(cmd.tool_offset)
            msg.kp = list(cmd.kp)
            msg.use_tool_frame = cmd.use_tool_frame
            self._cart_pubs[arm_id].publish(msg)

        def _command_loop(self) -> None:
            period = 1.0 / COMMAND_HZ
            while not self._stop_evt.is_set():
                if not self._core.has_active_commands():
                    self._wake_evt.wait(timeout=1.0)
                    self._wake_evt.clear()
                    continue
                t0 = time.monotonic()
                for arm_id, cmd in self._core.active_commands():
                    if self._stop_evt.is_set():
                        return
                    self._publish_cartesian(arm_id, cmd)
                remaining = period - (time.monotonic() - t0)
                if remaining > 0.0:
                    self._stop_evt.wait(timeout=remaining)

        def set_admittance_parameters(
            self, arm_id: str, updates: dict[str, bool | float],
        ) -> tuple[bool, str]:
            req = SetParametersAtomically.Request()
            for name, val in updates.items():
                p = Parameter()
                p.name = name
                pv = ParameterValue()
                if isinstance(val, bool):
                    pv.type = ParameterType.PARAMETER_BOOL
                    pv.bool_value = val
                else:
                    pv.type = ParameterType.PARAMETER_DOUBLE
                    pv.double_value = float(val)
                p.value = pv
                req.parameters.append(p)
            resp = _call_ros_service(self._param_clients[arm_id], req, timeout_s=3.0)
            if not resp.result.successful:
                return False, str(resp.result.reason or 'Atomic parameter update rejected')
            return True, f'Updated {len(updates)} parameter(s)'

        def set_enable(self, arm_id: str, enabled: bool) -> tuple[bool, str]:
            req = Enable.Request()
            req.enable_request = bool(enabled)
            resp = _call_ros_service(self._enable_clients[arm_id], req, timeout_s=4.0)
            return bool(resp.enable_response), str(resp.message)

        def set_mode(self, arm_id: str, mode: str) -> tuple[bool, str]:
            req = SetMode.Request()
            req.mode = str(mode)
            resp = _call_ros_service(self._mode_clients[arm_id], req, timeout_s=3.0)
            return bool(resp.success), str(resp.message)

        def tare(self, arm_id: str, clear: bool = False) -> tuple[bool, str]:
            client = self._clear_tare_clients[arm_id] if clear else self._tare_clients[arm_id]
            resp = _call_ros_service(client, Trigger.Request(), timeout_s=3.0)
            return bool(resp.success), str(resp.message)

        def send_gripper(self, arm_id: str, width_m: float, effort: float) -> None:
            msg = GripperCommand()
            msg.width = float(width_m)
            msg.effort = float(effort)
            self._grip_pubs[arm_id].publish(msg)

    _ = rclpy
    return DriverWebRosNode()


class _DaemonThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def create_http_server(
    core: DriverWebCore,
    host: str = DEFAULT_WEB_HOST,
    port: int = DEFAULT_WEB_PORT,
    static_dir: Path | None = None,
) -> ThreadingHTTPServer:
    root = static_dir or web_root_path()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'
        timeout = 15.0

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_bytes(self, status: int, content_type: str, data: bytes) -> None:
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, allow_nan=False, separators=(',', ':')).encode('utf-8')
            self._send_bytes(status, 'application/json; charset=utf-8', body)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get('Content-Length', '0') or '0')
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            parsed = json.loads(raw.decode('utf-8'))
            if not isinstance(parsed, dict):
                raise ValueError('JSON body must be an object')
            return parsed

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            path = parsed.path
            if path == '/api/state':
                qs = parse_qs(parsed.query)
                arm_id = qs.get('arm', [None])[0]
                since_raw = qs.get('since', [None])[0]
                since: int | None = None
                if since_raw is not None:
                    try:
                        since = int(since_raw)
                    except ValueError:
                        since = None
                self._send_json(200, core.snapshot(arm_id, since=since))
                return
            static_map = {
                '/': ('index.html', 'text/html; charset=utf-8'),
                '/index.html': ('index.html', 'text/html; charset=utf-8'),
                '/styles.css': ('styles.css', 'text/css; charset=utf-8'),
                '/app.js': ('app.js', 'application/javascript; charset=utf-8'),
            }
            if path in static_map:
                filename, ctype = static_map[path]
                file_path = root / filename
                if file_path.is_file():
                    self._send_bytes(200, ctype, file_path.read_bytes())
                    return
            self._send_json(404, {'ok': False, 'error': 'Not found'})

        def do_POST(self) -> None:
            parsed = urlsplit(self.path)
            parts = [p for p in parsed.path.split('/') if p]
            if len(parts) != 4 or parts[0] != 'api' or parts[1] != 'arm':
                self._send_json(404, {'ok': False, 'error': 'Not found'})
                return
            arm_id, action = parts[2], parts[3]
            try:
                body = self._read_json()
                if action == 'admittance':
                    res = core.apply_admittance(arm_id, body)
                    self._send_json(200 if res['ok'] else 400, res)
                    return
                if action == 'target':
                    res = core.set_target(arm_id, body)
                    self._send_json(200, res)
                    return
                if action == 'stop':
                    self._send_json(200, core.stop_target(arm_id))
                    return
                if action == 'clear_history':
                    core.clear_history(arm_id)
                    self._send_json(200, {'ok': True})
                    return
                if core.backend is None:
                    raise RuntimeError('ROS 2 backend not connected')
                if action == 'enable':
                    ok, msg = core.backend.set_enable(arm_id, bool(body.get('enabled', True)))
                    self._send_json(200 if ok else 400, {'ok': ok, 'message': msg})
                    return
                if action == 'mode':
                    ok, msg = core.backend.set_mode(arm_id, str(body.get('mode', 'mit')))
                    self._send_json(200 if ok else 400, {'ok': ok, 'message': msg})
                    return
                if action == 'tare':
                    ok, msg = core.backend.tare(arm_id, clear=bool(body.get('clear', False)))
                    self._send_json(200 if ok else 400, {'ok': ok, 'message': msg})
                    return
                if action == 'gripper':
                    width_m = float(body.get('width_m', 0.0))
                    effort = float(body.get('effort', 1.0))
                    if not (math.isfinite(width_m) and math.isfinite(effort)):
                        raise ValueError('width_m and effort must be finite')
                    core.backend.send_gripper(arm_id, width_m, effort)
                    self._send_json(200, {'ok': True})
                    return
                self._send_json(404, {'ok': False, 'error': f'Unknown action {action}'})
            except KeyError as exc:
                self._send_json(404, {'ok': False, 'error': str(exc)})
            except (ValueError, json.JSONDecodeError) as exc:
                self._send_json(400, {'ok': False, 'error': str(exc)})
            except (RuntimeError, TimeoutError) as exc:
                self._send_json(503, {'ok': False, 'error': str(exc)})

    return _DaemonThreadingHTTPServer((host, int(port)), Handler)


def _detect_lan_ip() -> str | None:
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(('10.255.255.255', 1))
            ip = s.getsockname()[0]
            if ip and not ip.startswith('127.'):
                return ip
    except OSError:
        pass
    return None


def main(argv: Sequence[str] | None = None) -> int:
    import rclpy
    from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
    from rclpy.utilities import remove_ros_args

    clean_argv = remove_ros_args(list(argv) if argv is not None else None)[1:]
    parser = argparse.ArgumentParser(
        description='Built-in PiPER-X Cartesian impedance & admittance web workbench.')
    parser.add_argument('--config', default=str(default_config_path()), help='Arm config directory')
    parser.add_argument('--host', default=DEFAULT_WEB_HOST, help=f'HTTP host (default: {DEFAULT_WEB_HOST})')
    parser.add_argument('--port', type=int, default=DEFAULT_WEB_PORT, help=f'HTTP port (default: {DEFAULT_WEB_PORT})')
    args = parser.parse_args(clean_argv)

    fleet = FleetConfig(Path(args.config))
    core = DriverWebCore(fleet)

    rclpy.init(args=list(argv) if argv is not None else None)
    ros_node = create_ros_bridge(fleet, core)
    core.backend = ros_node

    server = create_http_server(core, host=args.host, port=args.port)
    http_thread = threading.Thread(target=server.serve_forever, daemon=True)
    http_thread.start()

    actual_port = server.server_address[1]
    urls = [f'http://{args.host}:{actual_port}/']
    if args.host in ('0.0.0.0', '::'):
        urls = [f'http://127.0.0.1:{actual_port}/']
        lan_ip = _detect_lan_ip()
        if lan_ip:
            urls.append(f'http://{lan_ip}:{actual_port}/')
    ros_node.get_logger().info(
        f'PiPER-X driver web workbench listening on {" or ".join(urls)} '
        f'(bind={args.host}:{actual_port}, arms: {", ".join(core.arm_order)})')

    executor = SingleThreadedExecutor()
    executor.add_node(ros_node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        for aid in list(core.arm_order):
            core.stop_target(aid)
        ros_node.stop_background()
        server.shutdown()
        server.server_close()
        executor.remove_node(ros_node)
        ros_node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
