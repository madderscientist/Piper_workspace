"""ROS 2 + HTTP server for vision-guided peg-in-hole insertion."""

from __future__ import annotations

import argparse
from collections import deque
from copy import copy
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
import threading
import time
from typing import Any, Sequence
from urllib.parse import urlsplit

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.utilities import remove_ros_args
from wrist_camera import WristCamera

from insert.policy import (
    DEFAULT_TIP_LENGTH_M,
    POLICY_PERIOD_S,
    GoalPose,
    canonical_quat,
    forward_tip_pose,
    hole_target_to_base,
    quat_inv,
    quat_mul,
    quat_rotvec,
    quat_to_mat,
    relative_pose_in_hole,
    rotate,
    rotvec_quat,
)
from insert.web import WRENCH_SOURCES, InsertDashboardNode
from .controller import (
    DEFAULT_VISION_ENDPOINT_URL,
    DEFAULT_VISION_TIMEOUT_S,
    AxisGizmo,
    PlanarSearchPlanner,
    SearchStepDecision,
    VisionModelClient,
    VisionModelResponseError,
    VisionPrediction,
    finite_float,
    read_json_object,
    recover_box_alignment,
    rotate_image_cw,
)

DEFAULT_APPROACH_KP: tuple[float, ...] = (700.0, 700.0, 700.0, 20.0, 20.0, 20.0)
DEFAULT_SEARCH_KP = DEFAULT_APPROACH_KP
DEFAULT_PUSH_KP: tuple[float, ...] = (0.0, 0.0, 700.0, 0.0, 0.0, 0.0)
DEFAULT_OPENING_SIDE_MM = 12.42  # USB-A, per deploy.md
DONE_ACTIONS = ('hold', 'drag', 'open_gripper')


def vision_web_root_path() -> Path:
    local = Path(__file__).resolve().parent.parent / 'web'
    if (local / 'index.html').is_file():
        return local
    try:
        share = Path(get_package_share_directory('vision_insert')) / 'web'
        if (share / 'index.html').is_file():
            return share
    except PackageNotFoundError:
        pass
    return local


def _encode_jpeg(image_bgr: np.ndarray, quality: int = 82) -> bytes:
    ok, buf = cv2.imencode('.jpg', image_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError('JPEG encode failed')
    return buf.tobytes()


def _smoothstep(t: float) -> float:
    s = max(0.0, min(1.0, float(t)))
    return s * s * (3.0 - 2.0 * s)


def _slerp_quat(q0: np.ndarray, q1: np.ndarray, s: float) -> np.ndarray:
    a = canonical_quat(q0)
    b = canonical_quat(q1)
    if float(np.dot(a, b)) < 0.0:
        b = -b
    rel = quat_mul(quat_inv(a), b)
    rv = quat_rotvec(rel)
    return canonical_quat(quat_mul(a, rotvec_quat(rv * float(s))))


class VisionInsertNode(InsertDashboardNode):
    """Vision-guided planar search with a 50 Hz Cartesian target."""

    def __init__(
        self,
        *,
        config_file: str | Path | None = None,
        arm_selector: str = '',
        namespace_override: str = '',
        tip_length_m: float = DEFAULT_TIP_LENGTH_M,
        tip_offset_m: Sequence[float] | None = None,
        wrench_source: str = 'paxini',
        vision_url: str | None = None,
        camera_stream: str = '',
        settings_path: Path | None = None,
    ) -> None:
        super().__init__(
            config_file=config_file,
            arm_selector=arm_selector,
            namespace_override=namespace_override,
            tip_length_m=tip_length_m,
            tip_offset_m=tip_offset_m,
            wrench_source=wrench_source,
        )
        self.mode = 'drag'
        self.status_message = '就绪：夹紧插头后可零力拖动记录孔位，单次读数可查看插头方向'

        self.settings_path = settings_path or self.fleet.path.parent / 'vision_insert' / f'{self.arm_id}.json'
        self._settings_lock = threading.Lock()
        self.gizmo, self._saved_settings = self._load_visual_settings()
        self.search_planner = PlanarSearchPlanner()
        saved_url = self._saved_settings.get('vision_url', DEFAULT_VISION_ENDPOINT_URL)
        self.vision_client = VisionModelClient(
            endpoint_url=saved_url if vision_url is None else vision_url,
            timeout_s=self._saved_settings.get('vision_timeout_s', DEFAULT_VISION_TIMEOUT_S),
        )
        self.opening_side_mm = float(self._saved_settings.get('opening_side_mm', DEFAULT_OPENING_SIDE_MM))

        # Task parameters (all editable live from Web UI; no unsolicited abort limits)
        self.search_force_n: float = 4.0
        self.push_force_n: float = 10.0
        self.touch_force_n: float = 0.6
        self.standoff_mm: float = 10.0
        self.approach_speed_mm_s: float = 35.0
        self.touch_speed_mm_s: float = 15.0
        self.step_duration_s: float = 0.25
        self.settle_wait_s: float = 0.25
        self.entry_drop_mm: float = 3.0
        self.target_depth_offset_mm: float = 0.0
        self.auto_tare_at_standoff: bool = True
        self.auto_entry_enabled: bool = True
        self.vision_auto_enabled: bool = True
        self.on_done_action: str = 'hold'

        self.approach_kp: tuple[float, ...] = DEFAULT_APPROACH_KP
        self.search_kp: tuple[float, ...] = DEFAULT_SEARCH_KP
        self.push_kp: tuple[float, ...] = DEFAULT_PUSH_KP
        self.cart_use_tool_frame: bool = True

        # State machine runtime state
        self.stage: str = 'idle'
        self._manual_run = False
        self._active_goal: GoalPose | None = None
        self._taught_goal = False
        self._run_id = 0
        self._admittance_lock = threading.Lock()
        self._vision_generation: int = 0
        self.gizmo_revision = int('gizmo' in self._saved_settings)
        self._last_tick_at: float | None = None
        self._seg_start_at: float = 0.0
        self._seg_duration_s: float = 0.5
        self._seg_p0_h: np.ndarray | None = None
        self._seg_q0_ht: np.ndarray | None = None
        self._seg_p1_h: np.ndarray | None = None
        self._seg_q1_ht: np.ndarray | None = None
        self._cur_xy_h: np.ndarray = np.zeros(2, dtype=np.float64)
        self._cur_q_ht: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._touch_z_h: float = 0.0
        self._touch_confirm_count: int = 0
        self._standoff_tare_state: str = 'idle'
        self.z_board_h: float | None = None
        self._step_settled_at: float = 0.0
        self._entry_confirm_count: int = 0
        self._done_confirm_count: int = 0
        self._push_started_at: float = 0.0
        self._active_target_force_n: float = 0.0
        self._press_offset_m = 0.0
        self._done_frozen_target: tuple[np.ndarray, np.ndarray] | None = None

        self.last_prediction: VisionPrediction | None = None
        self.last_mapped_delta: dict[str, float] | None = None
        self.last_decision: SearchStepDecision | None = None
        self._vision_requests = 0
        self.vision_last_error: str = ''
        self.last_vision_health: dict[str, Any] | None = None
        self.force_history: deque[dict[str, float]] = deque(maxlen=150)
        self.step_history: deque[dict[str, Any]] = deque(maxlen=40)

        # Wrist camera stream state
        self._camera_stream_override = str(camera_stream or '').strip()
        self._wrist_camera = None
        self._wrist_camera_lock = threading.Lock()
        self.wrist_preview_enabled: bool = True
        self.camera_size: tuple[int, int] = (480, 720) if self.gizmo.image_rot_deg % 180 else (720, 480)
        self.camera_online: bool = False
        self.stop_event = threading.Event()

        self._worker = threading.Thread(
            target=self._vision_worker_loop, daemon=True, name='vision-insert-worker',
        )
        self._worker.start()

    def _load_visual_settings(self) -> tuple[AxisGizmo, dict[str, Any]]:
        try:
            body = read_json_object(self.settings_path.read_text(encoding='utf-8'))
            gizmo = AxisGizmo()
            settings = {}
            if 'gizmo' in body:
                if not isinstance(body['gizmo'], dict):
                    raise ValueError('gizmo must be a JSON object')
                gizmo.update_from_dict(body['gizmo'])
                settings['gizmo'] = gizmo.calibration_dict()
            if 'vision_url' in body:
                if not isinstance(body['vision_url'], str):
                    raise ValueError('vision_url must be a string')
                settings['vision_url'] = body['vision_url'].strip()
            if 'vision_timeout_s' in body:
                timeout = finite_float(body['vision_timeout_s'])
                if timeout <= 0:
                    raise ValueError('视觉请求超时必须为正数')
                settings['vision_timeout_s'] = timeout
            if 'opening_side_mm' in body:
                opening_side = finite_float(body['opening_side_mm'])
                if opening_side < 0:
                    raise ValueError('插孔 Box 实际边长不能为负数')
                settings['opening_side_mm'] = opening_side
            return gizmo, settings
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, OverflowError, np.linalg.LinAlgError) as error:
            message = f'无法读取视觉标定配置 {self.settings_path}，使用默认值：{error}'
            self._log('WARN', message)
            self.get_logger().warning(message)
        return AxisGizmo(), {}

    def _save_visual_settings(self, **changes: Any) -> None:
        # The settings lock serializes writers without blocking the control timer on disk IO.
        settings = {**self._saved_settings, **changes}
        if settings == self._saved_settings:
            return
        path = self.settings_path
        tmp = None
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as stream:
                tmp = Path(stream.name)
                json.dump(settings, stream, ensure_ascii=False, allow_nan=False, indent=2)
                stream.write('\n')
                stream.flush()
                os.fsync(stream.fileno())
            tmp.replace(path)
        except (OSError, ValueError) as error:
            raise RuntimeError(f'无法保存视觉标定配置 {path}：{error}') from error
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        self._saved_settings = settings

    def shutdown_streams(self) -> None:
        self.stop_event.set()
        with self.lock:
            self._run_id += 1
            self._vision_generation += 1
        with self._wrist_camera_lock:
            wrist = self._wrist_camera
            self._wrist_camera = None
            self.camera_online = False
        if wrist is not None:
            try:
                wrist.close()
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Wrist Camera Access (with CW rotation synced to UI & vision model)
    # ------------------------------------------------------------------

    def _ensure_wrist_camera(self, *, fresh: bool):
        with self._wrist_camera_lock:
            if self.stop_event.is_set() or (not fresh and not self.wrist_preview_enabled):
                return None
            if self._wrist_camera is None:
                self._wrist_camera = WristCamera(self.arm_id, stream=self._camera_stream_override, fps=15)
            return self._wrist_camera

    def set_wrist_preview(self, enabled: bool) -> dict[str, Any]:
        wrist = None
        with self._wrist_camera_lock:
            self.wrist_preview_enabled = bool(enabled)
            if not enabled:
                wrist = self._wrist_camera
                self._wrist_camera = None
                self.camera_online = False
        if wrist is not None:
            wrist.close()
        msg = '已开启腕部相机预览' if enabled else '已暂停腕部相机预览，视觉请求仍可取图'
        self._log('INFO', msg)
        return {'ok': True, 'wrist_preview_enabled': self.wrist_preview_enabled, 'message': msg}

    def grab_wrist_bgr(self, *, fresh: bool = False) -> np.ndarray | None:
        wrist = None
        try:
            wrist = self._ensure_wrist_camera(fresh=fresh)
            if wrist is None:
                return None
            frame = wrist.grab(timeout=2.5, fresh=fresh)
            h, w = frame.shape[:2]
            with self._wrist_camera_lock, self.lock:
                if self._wrist_camera is not wrist:
                    return None
                rot_deg = self.gizmo.image_rot_deg
                self.camera_size = (h, w) if rot_deg % 180 else (w, h)
                if not self.gizmo_revision:
                    self.gizmo.origin_u, self.gizmo.origin_v = (v / 2 for v in self.camera_size)
                self.camera_online = True
            return rotate_image_cw(frame, rot_deg)
        except Exception:
            with self._wrist_camera_lock:
                if self._wrist_camera is wrist:
                    self.camera_online = False
            return None

    # ------------------------------------------------------------------
    # Cartesian MIT Publishing with use_tool_frame Support
    # ------------------------------------------------------------------

    def _publish_cartesian_mit(
        self,
        p_target_b: Sequence[float] | np.ndarray,
        q_target_bt: Sequence[float] | np.ndarray,
        *,
        use_tool_frame: bool | None = None,
    ) -> None:
        self._cart_mit_msg.use_tool_frame = (
            self.cart_use_tool_frame if use_tool_frame is None else bool(use_tool_frame)
        )
        super()._publish_cartesian_mit(p_target_b, q_target_bt)

    # ------------------------------------------------------------------
    # 50 Hz Real-Time Control Loop
    # ------------------------------------------------------------------

    def _tick(self) -> None:
        now = time.monotonic()
        with self.lock:
            if self.joint_positions is None:
                return
            if self.mode == 'vision_insert':
                self._tick_vision_insert_locked(now, self.joint_positions)
                return
        super()._tick()

    def _commit_cartesian_target_locked(
        self,
        p_target_h: np.ndarray,
        q_target_ht: np.ndarray,
        kp: tuple[float, ...],
        *,
        use_tool_frame: bool = True,
    ) -> None:
        assert self._active_goal is not None
        p_b, q_bt = hole_target_to_base(
            p_target_h, q_target_ht, self._active_goal.p_bh, self._active_goal.q_bh,
        )
        self.cartesian_kp = kp
        self.cart_use_tool_frame = use_tool_frame
        self.last_cart_target = (p_b.copy(), q_bt.copy())
        self._publish_cartesian_mit(p_b, q_bt, use_tool_frame=use_tool_frame)
        self._ensure_driver_mit_mode()

    def _commit_press_target_locked(
        self, p_ht: np.ndarray, force_n: float, kp: tuple[float, ...], *,
        q_ht: np.ndarray | None = None,
    ) -> None:
        self._active_target_force_n = force_n
        self._press_offset_m = force_n / kp[2]
        if q_ht is None:
            p_cmd = np.array([*self._cur_xy_h, p_ht[2] - self._press_offset_m])
            q_cmd = self._cur_q_ht
        else:
            # Final push applies the offset on the same measured tool axis as the driver's stiffness.
            p_cmd = p_ht + rotate(q_ht, [0.0, 0.0, -self._press_offset_m])
            q_cmd = q_ht
        self._commit_cartesian_target_locked(p_cmd, q_cmd, kp)

    def _start_standoff_tare_async(self, run_id: int) -> None:
        source = self.wrench_source

        def _current() -> bool:
            return (run_id == self._run_id and self.mode == 'vision_insert'
                    and self.stage == 'approach' and self._standoff_tare_state == 'running')

        def _run() -> None:
            try:
                with self.lock:
                    if not _current():
                        return
                driver_tared = source == 'paxini' and self._call_paxini_trigger(self.paxini_tare_client)[0]
                with self.lock, self._wrench_lock:
                    if not _current() or source != self.wrench_source:
                        return
                    if driver_tared:
                        self.wrench_filter.clear_tare()
                        self.wrench_filter.reset()
                    else:
                        self.wrench_filter.tare()
                    self._log('INFO', '悬停自动清零完成：' + ('paxini_driver' if driver_tared else '本地滤波器'))
            except Exception as exc:
                with self.lock:
                    if _current():
                        self._log('WARN', f'悬停自动力清零失败：{exc}')
            finally:
                with self.lock:
                    if _current():
                        self._standoff_tare_state = 'done' if source == self.wrench_source else 'idle'

        threading.Thread(target=_run, daemon=True, name='vision-standoff-tare').start()

    def _tick_vision_insert_locked(self, now: float, q_meas: tuple[float, ...]) -> None:
        goal = self._active_goal
        if goal is None:
            self.mode = 'drag'
            self.stage = 'idle'
            return

        prev_t = self._last_tick_at
        self._last_tick_at = now
        dt = POLICY_PERIOD_S if prev_t is None else min(0.06, max(0.005, now - prev_t))

        p_bt, q_bt = forward_tip_pose(q_meas, tip_offset_m=self.tip_offset_m, gravity_model=self.gravity_model)
        p_ht, q_ht = relative_pose_in_hole(p_bt, q_bt, goal.p_bh, goal.q_bh)
        with self._wrench_lock:
            wrench_t = self.wrench_filter.tip_wrench(tip_offset_m=self.tip_offset_m)
        fz = float(wrench_t[2])

        # A correctly aligned plug can bypass the board entirely and touch the bottom first.
        check_depth = self.stage == 'final_push' or (
            self.stage == 'search' and self.auto_entry_enabled and self._taught_goal
        )
        at_depth = check_depth and float(p_ht[2]) <= self.target_depth_offset_mm / 1000.0
        self._done_confirm_count = self._done_confirm_count + 1 if at_depth else 0
        if self._done_confirm_count >= 5:
            self._complete_insertion_locked(q_meas, p_bt, q_bt, p_ht, fz)

        if self.stage in ('approach', 'standoff', 'jog'):
            assert self._seg_p0_h is not None and self._seg_q0_ht is not None
            assert self._seg_p1_h is not None and self._seg_q1_ht is not None
            frac = _smoothstep((now - self._seg_start_at) / max(self._seg_duration_s, 1e-3))
            p_cmd = self._seg_p0_h + frac * (self._seg_p1_h - self._seg_p0_h)
            q_cmd = _slerp_quat(self._seg_q0_ht, self._seg_q1_ht, frac)
            self._cur_xy_h = p_cmd[:2].copy()
            self._cur_q_ht = q_cmd.copy()
            self._active_target_force_n = 0.0
            self._commit_cartesian_target_locked(p_cmd, q_cmd, self.approach_kp, use_tool_frame=True)

            if self.stage == 'approach' and frac >= 1.0:
                if self.auto_tare_at_standoff and self._standoff_tare_state == 'idle':
                    self._standoff_tare_state = 'running'
                    self.status_message = '已到达孔正上方悬停点，正在执行力传感器归零…'
                    self._start_standoff_tare_async(self._run_id)
                elif self._standoff_tare_state != 'running':
                    if self._manual_run:
                        self.stage = 'standoff'
                        self.status_message = '预接近轨迹完成，保持悬停目标，等待点击「缓降找面」'
                    else:
                        self._begin_touchdown_locked(float(p_cmd[2]))
                    self._log('INFO', self.status_message)

        elif self.stage == 'touchdown':
            if fz >= self.touch_force_n:
                self._touch_confirm_count += 1
            else:
                self._touch_confirm_count = 0

            if self._touch_confirm_count >= 2:
                self.z_board_h = float(p_ht[2])
                self._commit_press_target_locked(p_ht, self.search_force_n, self.search_kp)
                self.search_planner.reset()
                self._seg_p0_h = np.array([self._cur_xy_h[0], self._cur_xy_h[1], 0.0], dtype=np.float64)
                self._seg_p1_h = self._seg_p0_h.copy()
                self._seg_q0_ht = self._cur_q_ht.copy()
                self._seg_q1_ht = self._cur_q_ht.copy()
                self._seg_start_at = now
                self._seg_duration_s = 0.01
                self._step_settled_at = now + self.settle_wait_s
                self._entry_confirm_count = 0
                self._vision_generation += 1
                self.stage = 'force_hold' if self._manual_run else 'search'
                self.status_message = (
                    f'已压到板面（z_board = {self.z_board_h * 1000:.1f} mm，Fz = {fz:.2f} N），'
                    f'开启标称 {self.search_force_n:.1f} N 下压'
                    + ('，等待手动视觉步进' if self._manual_run else '与视觉搜索')
                )
                self._log('INFO', self.status_message)
            else:
                self._touch_z_h -= (self.touch_speed_mm_s / 1000.0) * dt
                p_cmd = np.array([*self._cur_xy_h, self._touch_z_h])
                self._active_target_force_n = self.touch_force_n
                self._commit_cartesian_target_locked(p_cmd, self._cur_q_ht, self.search_kp, use_tool_frame=True)

        elif self.stage in ('search', 'force_hold'):
            # Smoothly interpolate planar XY and Rz step targets
            if self._seg_p0_h is not None and self._seg_p1_h is not None and self._seg_q0_ht is not None and self._seg_q1_ht is not None:
                frac = _smoothstep((now - self._seg_start_at) / max(self._seg_duration_s, 1e-3))
                self._cur_xy_h = self._seg_p0_h[:2] + frac * (self._seg_p1_h[:2] - self._seg_p0_h[:2])
                self._cur_q_ht = _slerp_quat(self._seg_q0_ht, self._seg_q1_ht, frac)

            self._commit_press_target_locked(p_ht, self.search_force_n, self.search_kp)

            # Auto hole-entry detection during active search
            if self.stage == 'search' and self.auto_entry_enabled and self.z_board_h is not None:
                drop_mm = (self.z_board_h - float(p_ht[2])) * 1000.0
                if drop_mm >= self.entry_drop_mm:
                    self._entry_confirm_count += 1
                else:
                    self._entry_confirm_count = 0
                if self._entry_confirm_count >= 5:
                    self._enter_final_push_locked(now, reason=f'相对板面下沉 {drop_mm:.1f} mm')
            else:
                self._entry_confirm_count = 0

        elif self.stage == 'final_push':
            ramp = min(1.0, (now - self._push_started_at) / 0.30)
            target_f = self.search_force_n + ramp * (self.push_force_n - self.search_force_n)
            self._commit_press_target_locked(p_ht, target_f, self.push_kp, q_ht=q_ht)

        elif self.stage == 'done' and self._done_frozen_target is not None:
            self.cartesian_kp = self.approach_kp
            self.last_cart_target = self._done_frozen_target
            self._publish_cartesian_mit(*self.last_cart_target, use_tool_frame=True)
            self._ensure_driver_mit_mode()

        self.policy_rate.mark(now)
        self.force_history.append({
            't': round(now, 3),
            'fz_n': round(fz, 3),
            'target_f_n': round(self._active_target_force_n, 3),
            'z_mm': round(float(p_ht[2] * 1000.0), 2),
            'drop_mm': round((self.z_board_h - float(p_ht[2])) * 1000.0, 2) if self.z_board_h is not None else 0.0,
        })

    def _enter_final_push_locked(self, now: float, *, reason: str) -> None:
        self._vision_generation += 1
        self.reached_goal = False
        self._push_started_at = now
        self._done_confirm_count = 0
        self.stage = 'final_push'
        self.status_message = (
            f'已判定入孔（{reason}），冻结视觉步进，开启柔顺大力下压 ({self.push_force_n:.1f} N) 至目标深度'
        )
        self._log('INFO', self.status_message)

    def _complete_insertion_locked(
        self, q_meas: tuple[float, ...], p_bt: np.ndarray, q_bt: np.ndarray, p_ht: np.ndarray, fz: float,
    ) -> None:
        self._vision_generation += 1
        self.stage = 'done'
        self.reached_goal = True
        self._active_target_force_n = 0.0
        self._press_offset_m = 0.0
        depth_mm = float(p_ht[2] * 1000.0)
        if self.on_done_action == 'drag':
            self._done_frozen_target = None
            self.mode = 'drag'
            self.last_cart_target = None
            self._publish_mit(q_meas, (0.0,) * 6, (0.0,) * 6)
            self.status_message = f'插入完成（相对孔底 z = {depth_mm:.2f} mm，Fz = {fz:.2f} N），已切回零力拖动'
        elif self.on_done_action == 'open_gripper':
            self._done_frozen_target = (p_bt.copy(), q_bt.copy())
            self.gripper_cmd_width_m = self.gripper_open_width_m
            self.gripper_cmd_effort = self.gripper_effort
            self.gripper_state = 'open'
            self._publish_gripper(self.gripper_cmd_width_m, self.gripper_cmd_effort)
            self.status_message = f'插入完成（相对孔底 z = {depth_mm:.2f} mm，Fz = {fz:.2f} N），已锁位并打开夹爪'
        else:
            self._done_frozen_target = (p_bt.copy(), q_bt.copy())
            self.status_message = f'插入完成（相对孔底 z = {depth_mm:.2f} mm，Fz = {fz:.2f} N），已原位保持'
        self._log('INFO', self.status_message)

    def _queue_planar_step_locked(
        self, dx_mm: float, dy_mm: float, cw_deg: float, now: float, *,
        reversed_axes: tuple[str, ...] = (),
    ) -> None:
        """Apply (dx_mm, dy_mm, cw_deg) in the current tool tangent plane smoothly."""
        # Accumulate successive clicks at the requested endpoint, interpolate from the live command.
        base_xy = self._seg_p1_h[:2] if self._seg_p1_h is not None else self._cur_xy_h
        base_q = self._seg_q1_ht if self._seg_q1_ht is not None else self._cur_q_ht
        start_xy, start_q = self._cur_xy_h, self._cur_q_ht
        axes_h = quat_to_mat(base_q)[:2, :2]

        if reversed_axes:
            goal, joints = self._active_goal, self.joint_positions
            if goal is None or joints is None:
                raise RuntimeError('缺少实测位姿，无法重设反向步进基准')
            p_bt, q_bt = forward_tip_pose(joints, tip_offset_m=self.tip_offset_m, gravity_model=self.gravity_model)
            p_ht, q_ht = relative_pose_in_hole(p_bt, q_bt, goal.p_bh, goal.q_bh)
            reset_xy = [i for i, axis in enumerate(('x', 'y')) if axis in reversed_axes]
            if len(reset_xy) == 2:
                start_xy = base_xy = p_ht[:2]
            elif reset_xy:
                i = reset_xy[0]
                # Resolve along the projected tool axes, which are not necessarily orthogonal on the board.
                project = np.outer(axes_h[:, i], np.linalg.pinv(axes_h)[i])
                start_xy = start_xy + project @ (p_ht[:2] - start_xy)
                base_xy = base_xy + project @ (p_ht[:2] - base_xy)
            if 'rz' in reversed_axes:
                # Replace only local Z twist; the start and endpoint share the commanded tilt.
                w, _, _, z = quat_mul(quat_inv(base_q), q_ht)
                base_q = start_q = quat_mul(base_q, rotvec_quat([0.0, 0.0, 2.0 * math.atan2(z, w)]))

        new_xy = base_xy + axes_h @ (np.array([dx_mm, dy_mm]) / 1000.0)
        # Looking along insertion (-Z_T = +Z_link6), clockwise is negative rotation around +Z_T.
        new_q = canonical_quat(quat_mul(base_q, rotvec_quat(np.array([0.0, 0.0, -math.radians(cw_deg)]))))
        self._vision_generation += 1
        z_h = float(self._seg_p1_h[2]) if self.stage in ('jog', 'standoff') and self._seg_p1_h is not None else 0.0
        self._seg_p0_h = np.array([*start_xy, z_h])
        self._seg_p1_h = np.array([*new_xy, z_h])
        self._seg_q0_ht = canonical_quat(start_q)
        self._seg_q1_ht = new_q
        self._seg_start_at = now
        self._seg_duration_s = self.step_duration_s
        self._step_settled_at = now + self._seg_duration_s + max(0.0, float(self.settle_wait_s))

    # ------------------------------------------------------------------
    # Background Vision Inference Worker (Never Blocks 50 Hz Publisher)
    # ------------------------------------------------------------------

    @property
    def vision_busy(self) -> bool:
        return self._vision_requests > 0

    def _vision_worker_loop(self) -> None:
        while not self.stop_event.wait(0.04):
            with self.lock:
                if not (
                    self.mode == 'vision_insert'
                    and self.stage == 'search'
                    and self.vision_auto_enabled
                    and self.vision_client.configured
                    and self.opening_side_mm > 0
                    and not self.vision_busy
                    and time.monotonic() >= self._step_settled_at
                ):
                    continue
                generation = self._vision_generation
                client = self.vision_client
                self._vision_requests += 1
            try:
                self._query_vision(client, generation, execute_step=True, automatic=True)
            except Exception as exc:
                self.stop_event.wait(0.2 if isinstance(exc, VisionModelResponseError) else 0.4)

    def _query_vision(
        self, client: VisionModelClient, generation: int, *, execute_step: bool, automatic: bool,
    ) -> dict[str, Any]:
        try:
            for attempt in range(2):
                frame = self.grab_wrist_bgr(fresh=True)
                with self.lock:
                    if generation != self._vision_generation or self.stop_event.is_set():
                        return {'ok': True, 'executed': False, 'message': '已丢弃过期视觉帧'}
                    stage = self.stage
                if frame is None:
                    raise RuntimeError('无法获取腕部相机最新图像')
                try:
                    pred = client.predict(frame, meta={'arm_id': self.arm_id, 'stage': stage})
                except VisionModelResponseError as exc:
                    # The automatic loop already retries with a fresh frame.
                    if automatic or attempt or exc.status_code != 502 or exc.error_code != 'invalid_model_output':
                        raise
                    continue
                return self._apply_prediction(pred, generation=generation, execute_step=execute_step)
        except Exception as exc:
            with self.lock:
                if generation == self._vision_generation:
                    self.vision_last_error = str(exc)
                    self._log('WARN', f'视觉请求失败：{exc}')
            raise
        finally:
            with self.lock:
                self._vision_requests -= 1

    def _apply_prediction(
        self,
        pred: VisionPrediction,
        *,
        generation: int | None = None,
        execute_step: bool = True,
    ) -> dict[str, Any]:
        now = time.monotonic()
        with self.lock:
            if generation is not None and generation != self._vision_generation:
                return {'ok': True, 'executed': False, 'message': '已丢弃过期视觉帧'}
            can_step = execute_step and self.mode == 'vision_insert' and self.stage in ('search', 'force_hold')
            if pred.source == 'manual':
                dx_mm, dy_mm = self.gizmo.pixel_delta_to_tool_mm(pred.du_px, pred.dv_px)
            else:
                if self.opening_side_mm <= 0:
                    self.last_prediction = pred
                    self.last_mapped_delta = None
                    self.last_decision = None
                    message = '请先配置插孔 Box 实际边长 (mm)，才能换算平面位移'
                    if can_step:
                        raise RuntimeError(message)
                    self.vision_last_error = ''
                    return {
                        'ok': True,
                        'prediction': pred.to_dict(),
                        'mapped_delta': None,
                        'executed': False,
                        'message': message,
                    }
                delta_mm, axes_uv = recover_box_alignment(pred, self.opening_side_mm)
                pred = replace(pred, box_delta_mm=delta_mm, tool_axes_uv=axes_uv)
                dx_mm, dy_mm = delta_mm
            cw_deg = pred.cw_deg
            self.last_prediction = pred
            self.last_mapped_delta = {
                'dx_mm': round(dx_mm, 3),
                'dy_mm': round(dy_mm, 3),
                'cw_deg': round(cw_deg, 3),
            }
            self.vision_last_error = ''
            self.last_decision = None

            if not can_step:
                return {
                    'ok': True,
                    'prediction': pred.to_dict(),
                    'mapped_delta': dict(self.last_mapped_delta),
                    'executed': False,
                    'message': '当前阶段仅预览，未步进' if execute_step else '已更新视觉读数',
                }

            decision = self.search_planner.decide(dx_mm, dy_mm, cw_deg)
            self.last_decision = decision
            if not decision.aligned:
                self._queue_planar_step_locked(
                    decision.dx_mm, decision.dy_mm, decision.cw_deg, now, reversed_axes=decision.reversed_axes,
                )
                label = (
                    f'步 #{decision.iteration} [{decision.axis.upper()}]：'
                    f'Δx={decision.dx_mm:+.2f} mm, Δy={decision.dy_mm:+.2f} mm, 顺时针={decision.cw_deg:+.2f}°'
                    + (f'（{"+".join(decision.reversed_axes).upper()} 从实测重算）' if decision.reversed_axes else '')
                    + (f'（{"+".join(decision.halved_axes).upper()} 变号折半）' if decision.halved_axes else '')
                )
            else:
                self._vision_generation += 1
                self._step_settled_at = now + max(0.15, self.settle_wait_s)
                label = f'步 #{decision.iteration}：视觉误差在死区内，保持 {self.search_force_n:.1f} N 下压等待入孔'
            self.step_history.append({
                'time': time.strftime('%H:%M:%S'),
                'prediction': pred.to_dict(),
                'mapped': dict(self.last_mapped_delta),
                'decision': decision.to_dict(),
            })
            self.status_message = label
            self._log('INFO', label)
            return {
                'ok': True,
                'prediction': pred.to_dict(),
                'mapped_delta': dict(self.last_mapped_delta),
                'decision': decision.to_dict(),
                'executed': not decision.aligned,
                'message': label,
            }

    # ------------------------------------------------------------------
    # Public Actions Exposed via HTTP API
    # ------------------------------------------------------------------

    def _disable_driver_admittance(self) -> None:
        # Never hold the control lock while waiting on the ROS parameter service.
        with self._admittance_lock:
            ok, error = self._apply_driver_admittance({'admittance_enabled': False})
            if not ok:
                raise RuntimeError(f'无法关闭驱动力反馈导纳：{error}')

    def start_vision_insert(self, *, start_stage: str = 'approach', manual: bool = False) -> dict[str, Any]:
        stage_req = str(start_stage or 'approach').strip().lower()
        if stage_req not in ('approach', 'force_hold', 'touchdown', 'search'):
            raise ValueError(f'Unsupported start_stage: {stage_req}')
        if manual and stage_req == 'search':
            stage_req = 'force_hold'

        with self.lock:
            if self.joint_positions is None:
                raise RuntimeError(f'尚未收到 {self.arm_namespace}/joint_states_feedback 关节反馈')
            if stage_req == 'approach' and self.goal is None:
                raise RuntimeError('请先将插头放入孔中并点击“记录孔位”')
            self._run_id += 1
            run_id = self._run_id

        self._disable_driver_admittance()

        now = time.monotonic()
        with self.lock:
            if run_id != self._run_id or self.stop_event.is_set():
                return {'ok': True, 'mode': self.mode, 'stage': self.stage, 'message': '启动请求已取消'}
            if self.joint_positions is None:
                raise RuntimeError('启动期间关节反馈失效')
            if stage_req == 'approach' and self.goal is None:
                raise RuntimeError('启动期间孔位已清除')
            q_now = tuple(float(v) for v in self.joint_positions[:6])
            active_goal = self.goal if self.goal is not None else self._build_goal(q_now, time.time())
            p_bt, q_bt = forward_tip_pose(q_now, tip_offset_m=self.tip_offset_m, gravity_model=self.gravity_model)
            p_ht, q_ht = relative_pose_in_hole(p_bt, q_bt, active_goal.p_bh, active_goal.q_bh)
            self._taught_goal = self.goal is not None
            self._active_goal = active_goal
            self._manual_run = manual
            self._vision_generation += 1
            self._last_tick_at = now
            self.reached_goal = False
            self.last_error = ''
            self.vision_last_error = ''
            self._done_frozen_target = None
            self._active_target_force_n = 0.0
            self.last_prediction = self.last_mapped_delta = self.last_decision = None
            self._entry_confirm_count = 0
            self._done_confirm_count = 0
            self._touch_confirm_count = 0
            self._standoff_tare_state = 'idle'
            self._press_offset_m = 0.0
            self.search_planner.reset()
            self.force_history.clear()
            self.step_history.clear()

            if stage_req == 'approach':
                p_end = np.array([0.0, 0.0, self.standoff_mm / 1000.0], dtype=np.float64)
                q_end = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                dist = float(np.linalg.norm(p_end - p_ht))
                ang = float(np.linalg.norm(quat_rotvec(quat_mul(quat_inv(q_ht), q_end))))
                dur = max(0.5, dist * 1000.0 / self.approach_speed_mm_s, ang / math.radians(45.0))
                self._seg_p0_h = p_ht.copy()
                self._seg_q0_ht = q_ht.copy()
                self._seg_p1_h = p_end
                self._seg_q1_ht = q_end
                self._seg_start_at = now
                self._seg_duration_s = dur
                self._cur_xy_h = p_ht[:2].copy()
                self._cur_q_ht = q_ht.copy()
                self.z_board_h = None
                self.stage = 'approach'
                self._commit_cartesian_target_locked(p_ht, q_ht, self.approach_kp, use_tool_frame=True)
                msg = f'开始全流程：向孔正上方 {self.standoff_mm:.1f} mm 预接近（预计 {dur:.1f} s）'
            elif stage_req == 'touchdown':
                self._cur_xy_h = p_ht[:2].copy()
                self._cur_q_ht = q_ht.copy()
                self._touch_z_h = float(p_ht[2])
                self._active_target_force_n = self.touch_force_n
                self.z_board_h = None
                self.stage = 'touchdown'
                self._commit_cartesian_target_locked(p_ht, q_ht, self.search_kp, use_tool_frame=True)
                msg = f'从当前位置开始缓降找面（阈值 {self.touch_force_n:.2f} N）'
            else:
                self._cur_xy_h = p_ht[:2].copy()
                self._cur_q_ht = q_ht.copy()
                self._seg_p0_h = np.array([p_ht[0], p_ht[1], 0.0], dtype=np.float64)
                self._seg_p1_h = self._seg_p0_h.copy()
                self._seg_q0_ht = q_ht.copy()
                self._seg_q1_ht = q_ht.copy()
                self._seg_start_at = now
                self._seg_duration_s = 0.01
                self._step_settled_at = now + self.settle_wait_s
                self.z_board_h = float(p_ht[2])
                self.stage = stage_req
                self._commit_press_target_locked(p_ht, self.search_force_n, self.search_kp)
                msg = (
                    f'已开启原地标称 {self.search_force_n:.1f} N 下压（可手动点动）'
                    if stage_req == 'force_hold'
                    else f'从当前位置开始标称 {self.search_force_n:.1f} N 下压与视觉搜索'
                )

            self.mode = 'vision_insert'
            self.status_message = msg
        self._log('INFO', msg)
        return {'ok': True, 'mode': self.mode, 'stage': self.stage, 'message': msg}

    def _begin_touchdown_locked(self, z_h: float) -> None:
        self._touch_z_h = z_h
        self._touch_confirm_count = 0
        self._active_target_force_n = self.touch_force_n
        self.stage = 'touchdown'
        self.status_message = f'开始缓降接触板面（目标接触阈值 {self.touch_force_n:.2f} N）'

    def continue_touchdown(self) -> dict[str, Any]:
        with self.lock:
            if self.mode != 'vision_insert' or self.stage != 'standoff':
                raise RuntimeError('请先完成孔位预接近')
            assert self._seg_p1_h is not None
            self._last_tick_at = time.monotonic()
            self._begin_touchdown_locked(float(self._seg_p1_h[2]))
            self._log('INFO', self.status_message)
            return {'ok': True, 'stage': self.stage, 'message': self.status_message}

    def trigger_final_push(self) -> dict[str, Any]:
        now = time.monotonic()
        with self.lock:
            if self.mode != 'vision_insert' or self._active_goal is None or self.joint_positions is None:
                raise RuntimeError('当前未处于视觉力控模式，无法切入大力终插')
            if self.stage == 'jog' or (self._manual_run and self.stage != 'force_hold'):
                raise RuntimeError('请先进入下压阶段，再确认开始终插')
            self._enter_final_push_locked(now, reason='手动触发')
            msg = self.status_message
        return {'ok': True, 'stage': self.stage, 'message': msg}

    def _clear_run_locked(self) -> None:
        self._run_id += 1
        self._vision_generation += 1
        self.stage = 'idle'
        self._manual_run = False
        self._standoff_tare_state = 'idle'
        self._active_goal = None
        self._done_frozen_target = None
        self._active_target_force_n = 0.0
        self.last_cart_target = None
        self.vision_last_error = ''
        self.z_board_h = None
        self._press_offset_m = 0.0

    def record_goal(
        self, tip_length_m: float | None = None, *, tip_offset_m: Sequence[float] | None = None,
        joints: Sequence[float] | None = None,
    ) -> dict[str, Any]:
        with self.lock:
            if joints is not None:
                joints = tuple(finite_float(v) for v in joints[:6])
            old_offset = self.tip_offset_m
            result = super().record_goal(tip_length_m, tip_offset_m=tip_offset_m, joints=joints)
            self._update_active_offset_locked(old_offset)
            self.status_message = result['message'] = '已记录孔底位置。移出插头后可启动自动插孔。'
            return result

    def update_parameters(self, body: dict[str, Any]) -> dict[str, Any]:
        with self.lock:
            old_offset = self.tip_offset_m
            if body.get('tip_length_m') is not None:
                finite_float(body['tip_length_m'])
            result = super().update_parameters(body)
            self._update_active_offset_locked(old_offset)
            self.status_message = result['message'] = f'尖端与力反馈参数已更新，力来源：{self.wrench_source}'
            return result

    def _update_active_offset_locked(self, old_offset: Sequence[float]) -> None:
        if self.tip_offset_m == old_offset or self._active_goal is None:
            return
        # The taught frame and every live TCP target move with the new gripper offset.
        goal = self._active_goal
        self._active_goal = self._build_goal(goal.joints, goal.recorded_at)
        delta_t = (np.array(self.tip_offset_m) - old_offset) * [1, -1, -1]
        shift = rotate(self._cur_q_ht, delta_t) - delta_t
        self._cur_xy_h += shift[:2]
        self._touch_z_h += shift[2]
        if self.z_board_h is not None:
            self.z_board_h += shift[2]
        for p, q in ((self._seg_p0_h, self._seg_q0_ht), (self._seg_p1_h, self._seg_q1_ht)):
            if p is not None and q is not None:
                p += rotate(q, delta_t) - delta_t
        if self._done_frozen_target is not None:
            p, q = self._done_frozen_target
            self._done_frozen_target = (p + rotate(q, delta_t), q)
        self._vision_generation += 1

    def set_power(self, enable: bool, timeout: float = 3.5) -> dict[str, Any]:
        if not enable and self.enable_client.service_is_ready():
            with self.lock:
                self._clear_run_locked()
                self.mode = 'idle'
        return super().set_power(enable, timeout)

    def enter_drag(self) -> dict[str, Any]:
        with self.lock:
            self._clear_run_locked()
            return super().enter_drag()

    def stop_vision_insert(self, next_mode: str = 'hold') -> dict[str, Any]:
        with self.lock:
            result = self.stop_policy(next_mode)
            self._clear_run_locked()
            return result

    def manual_jog(self, *, dx_mm: float = 0.0, dy_mm: float = 0.0, cw_deg: float = 0.0) -> dict[str, Any]:
        dx_mm, dy_mm, cw_deg = map(finite_float, (dx_mm, dy_mm, cw_deg))
        jog_stages = ('jog', 'standoff', 'search', 'force_hold')
        with self.lock:
            run_id = self._run_id
            starting = self.mode != 'vision_insert' or self.stage not in jog_stages
            if self.joint_positions is None:
                raise RuntimeError('尚未收到关节反馈，无法点动')
        if starting:
            self._disable_driver_admittance()
        with self.lock:
            now = time.monotonic()
            if run_id != self._run_id or self.joint_positions is None or self.stop_event.is_set():
                raise RuntimeError('点动请求已取消：控制状态已改变')
            if self.mode != 'vision_insert' or self.stage not in jog_stages:
                if not starting:
                    raise RuntimeError('点动请求已取消：控制状态已改变')
                self._clear_run_locked()
                self._active_goal = self._build_goal(tuple(self.joint_positions[:6]), time.time())
                self._cur_xy_h = np.zeros(2)
                self._cur_q_ht = np.array([1.0, 0.0, 0.0, 0.0])
                self._seg_p1_h = None
                self._seg_q1_ht = None
                self._last_tick_at = now
                self.mode = 'vision_insert'
                self.stage = 'jog'
                self.last_error = ''
            self._queue_planar_step_locked(dx_mm, dy_mm, cw_deg, now)
            msg = f'手动点动：Δx={dx_mm:+.2f} mm, Δy={dy_mm:+.2f} mm, 顺时针={cw_deg:+.2f}°'
            self.status_message = msg
        self._log('INFO', msg)
        return {'ok': True, 'dx_mm': float(dx_mm), 'dy_mm': float(dy_mm), 'cw_deg': float(cw_deg), 'message': msg}

    def check_vision_health(self, *, timeout_s: float = 5.0) -> dict[str, Any]:
        client = self.vision_client
        try:
            health = client.check_health(timeout_s=timeout_s)
        except Exception as exc:
            err = str(exc)
            with self.lock:
                if client is self.vision_client:
                    self.last_vision_health = {
                        'ok': False,
                        'url': client.endpoint_url,
                        'error': err,
                        'checked_at': time.strftime('%H:%M:%S'),
                    }
            raise RuntimeError(err) from exc
        info = {
            **health,
            'checked_at': time.strftime('%H:%M:%S'),
        }
        model_id = info.get('model_id', '')
        device = info.get('device', '')
        msg = f'视觉服务在线 ({device} · {model_id}, {info.get("latency_ms", 0):.0f} ms)'
        with self.lock:
            if client is self.vision_client:
                self.last_vision_health = info
        self._log('INFO', msg)
        return {'ok': bool(info.get('ok')), 'health': info, 'message': msg}

    def query_vision_once(self, *, execute_step: bool = False) -> dict[str, Any]:
        with self.lock:
            if self.vision_busy:
                raise RuntimeError('已有视觉请求进行中，请等待当前读数完成')
            if execute_step and self._manual_run and time.monotonic() < self._step_settled_at:
                raise RuntimeError('请等待当前动作结束后再取图步进')
            generation = self._vision_generation
            client = self.vision_client
            self._vision_requests += 1
        return self._query_vision(client, generation, execute_step=execute_step, automatic=False)

    def submit_manual_prediction(
        self,
        *,
        du_px: float,
        dv_px: float,
        angle_deg: float,
        plug_uv: Sequence[float] | None = None,
        hole_uv: Sequence[float] | None = None,
        execute_step: bool = False,
    ) -> dict[str, Any]:
        with self.lock:
            generation = self._vision_generation
        pred = VisionPrediction(
            plug_uv=(finite_float(plug_uv[0]), finite_float(plug_uv[1])) if plug_uv and len(plug_uv) >= 2 else None,
            hole_uv=(finite_float(hole_uv[0]), finite_float(hole_uv[1])) if hole_uv and len(hole_uv) >= 2 else None,
            du_px=finite_float(du_px),
            dv_px=finite_float(dv_px),
            angle_deg=finite_float(angle_deg),
            latency_ms=0.0,
            timestamp=time.time(),
            source='manual',
            raw={'du_px': float(du_px), 'dv_px': float(dv_px), 'angle_deg': float(angle_deg)},
        )
        return self._apply_prediction(pred, generation=generation, execute_step=execute_step)

    def update_gizmo(self, body: dict[str, Any]) -> dict[str, Any]:
        with self._settings_lock:
            if body.get('restore') and self.gizmo_revision:
                return {'ok': True, 'gizmo': self.gizmo.to_dict(), 'gizmo_revision': self.gizmo_revision}
            with self.lock:
                gizmo = copy(self.gizmo)
                w, h = self.camera_size
            old_angle = gizmo.image_rot_deg
            if body.get('reset'):
                gizmo.reset_orientation()
            if body.get('rotate_cw_deg') is not None:
                gizmo.rotate_screen_cw(finite_float(body['rotate_cw_deg']))
            if body.get('rotate_image_cw_90'):
                gizmo.image_rot_deg = (old_angle + 90) % 360
            if body.get('image_rot_deg') is not None:
                gizmo.update_from_dict({'image_rot_deg': body['image_rot_deg']})
            turns = (gizmo.image_rot_deg - old_angle) % 360 // 90
            for _ in range(turns):
                gizmo.origin_u, gizmo.origin_v = h - gizmo.origin_v, gizmo.origin_u
                gizmo.rotate_screen_cw(90)
                w, h = h, w
            # Explicit coordinates from the UI already refer to the rotated image.
            gizmo.update_from_dict(body)
            self._save_visual_settings(gizmo=gizmo.calibration_dict())
            with self.lock:
                self.gizmo = gizmo
                self.gizmo_revision += 1
                if turns % 2:
                    self.camera_size = self.camera_size[::-1]
                self._vision_generation += 1
                self.last_decision = None
                if turns:
                    self.last_prediction = self.last_mapped_delta = None
                elif self.last_prediction is not None and self.last_prediction.source == 'manual':
                    pred = self.last_prediction
                    dx, dy = gizmo.pixel_delta_to_tool_mm(pred.du_px, pred.dv_px)
                    self.last_mapped_delta = dict(
                        dx_mm=round(dx, 3), dy_mm=round(dy, 3),
                        cw_deg=round(pred.cw_deg, 3),
                    )
                return {'ok': True, 'gizmo': gizmo.to_dict(), 'gizmo_revision': self.gizmo_revision,
                        'mapped_delta': self.last_mapped_delta}

    def update_vision_config(self, body: dict[str, Any]) -> dict[str, Any]:
        def _parse_kp6(val: Any, name: str) -> tuple[float, ...]:
            arr = [float(v) for v in val]
            if len(arr) != 6 or any((not math.isfinite(v) or v < 0.0) for v in arr):
                raise ValueError(f'{name} requires 6 non-negative numbers')
            if arr[2] == 0.0:
                raise ValueError(f'{name}: Kz 必须大于 0 才能换算下压偏差')
            return tuple(arr)

        scalar_keys = ('search_force_n', 'push_force_n', 'touch_force_n', 'standoff_mm', 'entry_drop_mm',
                       'target_depth_offset_mm', 'approach_speed_mm_s', 'touch_speed_mm_s', 'step_duration_s',
                       'settle_wait_s')
        flags = ('auto_tare_at_standoff', 'auto_entry_enabled', 'vision_auto_enabled')
        updates = {k: finite_float(body[k]) for k in scalar_keys if body.get(k) is not None}
        if updates.get('approach_speed_mm_s', 1) <= 0:
            updates['approach_speed_mm_s'] = 1.0
        for key in ('touch_speed_mm_s', 'step_duration_s', 'settle_wait_s'):
            if key in updates:
                updates[key] = max(0.0, updates[key])
        for k in flags:
            if k in body:
                if not isinstance(body[k], bool):
                    raise ValueError(f'{k} must be boolean')
                updates[k] = body[k]
        for k in ('search_kp', 'push_kp'):
            if body.get(k) is not None:
                kp = _parse_kp6(body[k], k)
                if k == 'push_kp' and any(kp[:2] + kp[3:]):
                    raise ValueError('终插只允许 Z 轴刚度非零')
                updates[k] = kp
        if body.get('on_done_action') is not None:
            updates['on_done_action'] = str(body['on_done_action']).strip().lower()
            if updates['on_done_action'] not in DONE_ACTIONS:
                raise ValueError(f'on_done_action must be one of {DONE_ACTIONS}')
        planner_fields = ('step_xy_mm', 'min_step_xy_mm', 'max_step_rot_deg', 'pos_deadband_mm', 'angle_deadband_deg')
        planner_updates: dict[str, float | str] = {
            k: max(0.0, finite_float(body[k])) for k in planner_fields if body.get(k) is not None
        }
        if body.get('step_mode') is not None:
            planner_updates['step_mode'] = PlanarSearchPlanner._normalize_mode(body['step_mode'])
        new_url = str(body['vision_url'] or '').strip() if 'vision_url' in body else None
        new_timeout = finite_float(body['vision_timeout_s']) if body.get('vision_timeout_s') is not None else None
        if new_timeout is not None and new_timeout <= 0:
            raise ValueError('视觉请求超时必须为正数')
        new_opening_side = finite_float(body['opening_side_mm']) if body.get('opening_side_mm') is not None else None
        if new_opening_side is not None and new_opening_side < 0:
            raise ValueError('插孔 Box 实际边长不能为负数')
        vision_updates = {k: v for k, v in (
            ('vision_url', new_url), ('vision_timeout_s', new_timeout), ('opening_side_mm', new_opening_side),
        ) if v is not None}
        shared_keys = ('tip_offset_m', 'tip_offset_cm', 'tip_length_m', 'wrench_source', 'filter_tau_s')
        shared = {k: body[k] for k in shared_keys if body.get(k) is not None}
        with self._settings_lock:
            if shared:
                self.update_parameters(shared)
            self._save_visual_settings(**vision_updates)
            with self.lock:
                planner = self.search_planner
                reset = bool(body.get('reset_planner')) or any(
                    k in planner_updates and planner_updates[k] != getattr(planner, k) for k in planner_fields[:3]
                )
                for key, value in planner_updates.items():
                    setattr(planner, key, value)
                if reset:
                    planner.reset()
                url = self.vision_client.endpoint_url if new_url is None else new_url
                timeout = self.vision_client.timeout_s if new_timeout is None else new_timeout
                if url != self.vision_client.endpoint_url or timeout != self.vision_client.timeout_s:
                    self.vision_client = VisionModelClient(url, timeout)
                    self.last_vision_health = self.last_prediction = self.last_mapped_delta = self.last_decision = None
                    self.vision_last_error = ''
                    self._vision_generation += 1
                if new_opening_side is not None and new_opening_side != self.opening_side_mm:
                    self.opening_side_mm = new_opening_side
                    self.last_prediction = self.last_mapped_delta = self.last_decision = None
                    self.vision_last_error = ''
                    self._vision_generation += 1
                if reset or updates.get('vision_auto_enabled', self.vision_auto_enabled) != self.vision_auto_enabled:
                    self._vision_generation += 1
                for key, value in updates.items():
                    setattr(self, key, value)
                config = self._vision_config_dict()
        return {'ok': True, 'config': config, 'message': '视觉力控参数已更新'}

    def _vision_config_dict(self) -> dict[str, Any]:
        return {
            'vision_url': self.vision_client.endpoint_url,
            'vision_configured': self.vision_client.configured,
            'vision_timeout_s': self.vision_client.timeout_s,
            'opening_side_mm': self.opening_side_mm,
            'search_force_n': self.search_force_n,
            'push_force_n': self.push_force_n,
            'touch_force_n': self.touch_force_n,
            'standoff_mm': self.standoff_mm,
            'approach_speed_mm_s': self.approach_speed_mm_s,
            'touch_speed_mm_s': self.touch_speed_mm_s,
            'step_duration_s': self.step_duration_s,
            'settle_wait_s': self.settle_wait_s,
            'entry_drop_mm': self.entry_drop_mm,
            'target_depth_offset_mm': self.target_depth_offset_mm,
            'auto_tare_at_standoff': self.auto_tare_at_standoff,
            'auto_entry_enabled': self.auto_entry_enabled,
            'vision_auto_enabled': self.vision_auto_enabled,
            'on_done_action': self.on_done_action,
            'step_xy_mm': self.search_planner.step_xy_mm,
            'min_step_xy_mm': self.search_planner.min_step_xy_mm,
            'max_step_rot_deg': self.search_planner.max_step_rot_deg,
            'pos_deadband_mm': self.search_planner.pos_deadband_mm,
            'angle_deadband_deg': self.search_planner.angle_deadband_deg,
            'step_mode': self.search_planner.step_mode,
            'search_kp': list(self.search_kp),
            'push_kp': list(self.push_kp),
        }

    def status_payload(self) -> dict[str, Any]:
        with self.lock:
            base = super().status_payload()
            cw_rel_deg = None
            drop_below_board_mm = None
            hole_rel = base['arm'].get('hole_relative')
            tip = base['arm']['tip_pose']
            z_h = None
            if self._active_goal is not None and tip is not None:
                p_ht, q_ht = relative_pose_in_hole(
                    tip['position_m'], tip['quaternion_wxyz'], self._active_goal.p_bh, self._active_goal.q_bh,
                )
                z_h = float(p_ht[2])
            elif hole_rel is not None:
                z_h, q_ht = hole_rel['p_ht_m'][2], hole_rel['q_ht_wxyz']
            if z_h is not None:
                x_axis = rotate(q_ht, [1, 0, 0])
                cw_rel_deg = round(math.degrees(math.atan2(-x_axis[1], x_axis[0])), 2)
                if self.z_board_h is not None:
                    drop_below_board_mm = round((self.z_board_h - z_h) * 1000.0, 2)
            base['vision_insert'] = {
                'stage': self.stage,
                'z_h_mm': round(z_h * 1000.0, 2) if z_h is not None else None,
                'active_target_force_n': round(self._active_target_force_n, 3),
                'z_board_mm': round(self.z_board_h * 1000.0, 2) if self.z_board_h is not None else None,
                'drop_below_board_mm': drop_below_board_mm,
                'tool_cw_deg': cw_rel_deg,
                'vision_busy': self.vision_busy,
                'step_ready': time.monotonic() >= self._step_settled_at,
                'vision_last_error': self.vision_last_error,
                'vision_health': self.last_vision_health,
                'camera_online': self.camera_online,
                'wrist_preview_enabled': self.wrist_preview_enabled,
                'camera_size': list(self.camera_size),
                'gizmo': self.gizmo.to_dict(),
                'gizmo_revision': self.gizmo_revision,
                'press_offset_mm': round(self._press_offset_m * 1000.0, 2),
                'planner': self.search_planner.state_dict(),
                'config': self._vision_config_dict(),
                'last_prediction': self.last_prediction.to_dict() if self.last_prediction is not None else None,
                'last_mapped_delta': self.last_mapped_delta,
                'last_decision': self.last_decision.to_dict() if self.last_decision is not None else None,
                'force_history': list(self.force_history),
                'step_history': list(self.step_history),
            }
        return base


class _DaemonThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


class _VisionInsertHTTPHandler(BaseHTTPRequestHandler):
    node: VisionInsertNode
    static_dir: Path

    def log_message(self, format: str, *args: Any) -> None:
        return

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode('utf-8')
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(body)

    def _send_bytes(self, status: int, data: bytes, content_type: str) -> None:
        self.send_response(status)
        self.send_header('Content-Type', content_type)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get('Content-Length', '0'))
        raw = self.rfile.read(length).decode('utf-8') if length > 0 else '{}'
        return read_json_object(raw or '{}')

    def _stream_wrist_mjpeg(self) -> None:
        boundary = b'wristframe'
        self.send_response(200)
        self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=wristframe')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        try:
            while not self.node.stop_event.is_set():
                frame = self.node.grab_wrist_bgr(fresh=False)
                if frame is None:
                    w, h = self.node.camera_size
                    canvas = np.zeros((h, w, 3), dtype=np.uint8)
                    canvas[:] = (22, 29, 44)
                    # Draw subtle alignment grid even while camera is offline
                    for x in range(0, w, 60):
                        cv2.line(canvas, (x, 0), (x, h), (34, 44, 66), 1)
                    for y in range(0, h, 60):
                        cv2.line(canvas, (0, y), (w, y), (34, 44, 66), 1)
                    txt = (
                        'Wrist Camera Paused'
                        if not self.node.wrist_preview_enabled
                        else f'Waiting for wrist camera ({self.node.arm_id})...'
                    )
                    width = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]
                    cv2.putText(canvas, txt, ((w - width) // 2, h // 2), cv2.FONT_HERSHEY_SIMPLEX,
                                0.8, (165, 190, 220), 2, cv2.LINE_AA)
                    jpg = _encode_jpeg(canvas, quality=75)
                    sleep_s = 0.45
                else:
                    jpg = _encode_jpeg(frame, quality=78)
                    sleep_s = 0.06
                header = (
                    b'--' + boundary + b'\r\n'
                    b'Content-Type: image/jpeg\r\n'
                    b'Content-Length: ' + str(len(jpg)).encode('ascii') + b'\r\n\r\n'
                )
                self.wfile.write(header + jpg + b'\r\n')
                self.wfile.flush()
                time.sleep(sleep_s)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def do_GET(self) -> None:
        path = urlsplit(self.path).path
        if path == '/api/status':
            self._send_json(200, self.node.status_payload())
            return
        if path == '/api/vision/health':
            try:
                self._send_json(200, self.node.check_vision_health())
            except Exception as error:
                self._send_json(503, {'ok': False, 'error': str(error), 'health': self.node.last_vision_health})
            return
        if path == '/api/stream/wrist':
            self._stream_wrist_mjpeg()
            return
        if path in ('/api/frame/wrist', '/api/vision/input.png'):
            frame = self.node.grab_wrist_bgr(fresh=False)
            if frame is None:
                self._send_json(503, {'ok': False, 'error': '腕部相机当前无画面'})
                return
            if path == '/api/vision/input.png':
                try:
                    png, _ = self.node.vision_client.encode_input_png(frame)
                except (ValueError, RuntimeError, cv2.error) as error:
                    self._send_json(503, {'ok': False, 'error': str(error)})
                    return
                self._send_bytes(200, png, 'image/png')
            else:
                self._send_bytes(200, _encode_jpeg(frame, quality=88), 'image/jpeg')
            return

        rel_path = Path('index.html' if path in ('', '/') else path.lstrip('/'))
        if '..' in rel_path.parts or not (self.static_dir / rel_path).is_file():
            self._send_json(404, {'ok': False, 'error': f'Not found: {path}'})
            return
        file_path = self.static_dir / rel_path
        mime = {
            '.html': 'text/html; charset=utf-8',
            '.css': 'text/css; charset=utf-8',
            '.js': 'application/javascript; charset=utf-8',
        }.get(file_path.suffix, 'application/octet-stream')
        self._send_bytes(200, file_path.read_bytes(), mime)

    def do_POST(self) -> None:
        path = urlsplit(self.path).path
        try:
            body = self._read_json()
            if path == '/api/power':
                res = self.node.set_power(bool(body.get('enable', True)))
            elif path == '/api/gripper':
                w, e = body.get('width_m'), body.get('effort')
                res = self.node.set_gripper(
                    str(body.get('action', 'open')),
                    width_m=None if w is None else float(w),
                    effort=None if e is None else float(e),
                )
            elif path == '/api/drag':
                res = self.node.enter_drag()
            elif path in ('/api/goal/record', '/api/record_goal'):
                tip_len = body.get('tip_length_m')
                tip_off = body.get('tip_offset_m')
                if tip_off is None and body.get('tip_offset_cm') is not None:
                    tip_off = [float(v) / 100.0 for v in body['tip_offset_cm']]
                res = self.node.record_goal(
                    tip_length_m=None if tip_len is None else float(tip_len),
                    tip_offset_m=tip_off,
                    joints=body.get('joints'),
                )
            elif path in ('/api/goal/clear', '/api/clear_goal'):
                res = self.node.clear_goal()
            elif path == '/api/wrench/tare':
                res = self.node.tare_wrench()
            elif path == '/api/wrench/clear_tare':
                res = self.node.clear_tare_wrench()
            elif path == '/api/wrench/source':
                res = self.node.update_parameters({'wrench_source': body.get('source', body.get('wrench_source'))})
            elif path == '/api/wrist/preview':
                res = self.node.set_wrist_preview(bool(body.get('enabled', True)))
            elif path == '/api/gizmo':
                res = self.node.update_gizmo(body)
            elif path == '/api/vision/config':
                res = self.node.update_vision_config(body)
            elif path == '/api/vision_insert/start':
                res = self.node.start_vision_insert(
                    start_stage=str(body.get('start_stage', 'approach')), manual=bool(body.get('manual', False)),
                )
            elif path == '/api/vision_insert/touchdown':
                res = self.node.continue_touchdown()
            elif path == '/api/vision_insert/stop':
                res = self.node.stop_vision_insert(str(body.get('mode', 'hold')))
            elif path == '/api/vision_insert/force_push':
                res = self.node.trigger_final_push()
            elif path == '/api/vision_insert/jog':
                res = self.node.manual_jog(
                    dx_mm=float(body.get('dx_mm', 0.0)),
                    dy_mm=float(body.get('dy_mm', 0.0)),
                    cw_deg=float(body.get('cw_deg', 0.0)),
                )
            elif path == '/api/vision/health':
                res = self.node.check_vision_health(timeout_s=float(body.get('timeout_s', 5.0)))
            elif path == '/api/vision/query':
                res = self.node.query_vision_once(execute_step=bool(body.get('execute_step', False)))
            elif path == '/api/vision/manual_predict':
                res = self.node.submit_manual_prediction(
                    du_px=float(body.get('du_px', 0.0)),
                    dv_px=float(body.get('dv_px', 0.0)),
                    angle_deg=float(body.get('angle_deg', 0.0)),
                    plug_uv=body.get('plug_uv'),
                    hole_uv=body.get('hole_uv'),
                    execute_step=bool(body.get('execute_step', False)),
                )
            elif path == '/api/parameters':
                res = self.node.update_parameters(body)
            else:
                self._send_json(404, {'ok': False, 'error': f'Unknown endpoint: {path}'})
                return
            self._send_json(200, res)
        except Exception as error:
            self._send_json(400, {'ok': False, 'error': str(error)})


def create_vision_http_server(
    node: VisionInsertNode,
    host: str = '0.0.0.0',
    port: int = 8094,
) -> ThreadingHTTPServer:
    handler = type(
        'BoundVisionInsertHTTPHandler',
        (_VisionInsertHTTPHandler,),
        {'node': node, 'static_dir': vision_web_root_path()},
    )
    return _DaemonThreadingHTTPServer((host, port), handler)


def vision_web_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description='Launch the vision-guided peg-in-hole Web dashboard for PiPER-X.',
    )
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8094)
    parser.add_argument('--config', default=None)
    parser.add_argument('--arm', default='')
    parser.add_argument('--namespace', default='')
    parser.add_argument('--tip-length', type=float, default=DEFAULT_TIP_LENGTH_M)
    parser.add_argument('--wrench-source', default='paxini', choices=WRENCH_SOURCES)
    parser.add_argument(
        '--vision-url',
        default=None,
        help='Override the saved vision model endpoint for this run (empty disables it)',
    )
    parser.add_argument('--camera-stream', default='', help='Optional wrist camera profile override')
    clean_argv = remove_ros_args(list(argv) if argv is not None else None)
    args = parser.parse_args(clean_argv[1:] if argv is None else clean_argv)

    rclpy.init(args=list(argv) if argv is not None else None)
    node = VisionInsertNode(
        config_file=args.config,
        arm_selector=args.arm,
        namespace_override=args.namespace,
        tip_length_m=args.tip_length,
        wrench_source=args.wrench_source,
        vision_url=args.vision_url,
        camera_stream=args.camera_stream,
    )
    server = create_vision_http_server(node, host=args.host, port=args.port)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    node.get_logger().info(
        f'Vision-Guided Insert Dashboard ({node.can_port} -> {node.arm_namespace}) '
        f'listening on http://{args.host}:{server.server_port}/'
    )
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.shutdown_streams()
        executor.shutdown()
        server.shutdown()
        server.server_close()
        node.destroy_node()
        rclpy.try_shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(vision_web_main())
