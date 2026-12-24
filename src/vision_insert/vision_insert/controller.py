"""3D unit-axis pixel mapping, planar search, and HTTP vision client."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import time
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen

import cv2
import numpy as np

from insert.policy import orthonormalize_rot

DEFAULT_VISION_ENDPOINT_URL = 'http://10.172.148.45:18000/predict'
DEFAULT_VISION_TIMEOUT_S = 30.0
MODEL_INPUT_SIZE: tuple[int, int] = (640, 480)
MAX_VISION_PAYLOAD_BYTES = 32 * 1024 * 1024


def finite_float(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError('Expected a finite number')
    return number


def read_json_object(raw: str) -> dict[str, Any]:
    data = json.loads(raw, parse_constant=finite_float, parse_float=finite_float)
    if not isinstance(data, dict):
        raise ValueError('Expected JSON object')
    return data


def compute_center_crop_4_3(
    width: int, height: int, target_size: tuple[int, int] = MODEL_INPUT_SIZE,
) -> tuple[int, int, int, int]:
    """Return center-crop box (x0, y0, w_crop, h_crop) matching target 4:3 aspect ratio without stretching."""
    w = int(width)
    h = int(height)
    if w <= 0 or h <= 0:
        raise ValueError(f'Invalid image dimensions: {w}x{h}')
    tw, th = int(target_size[0]), int(target_size[1])
    if tw <= 0 or th <= 0:
        raise ValueError(f'Invalid target dimensions: {tw}x{th}')
    divisor = math.gcd(tw, th)
    rw, rh = tw // divisor, th // divisor
    scale = min(w // rw, h // rh)
    if not scale:
        raise ValueError(f'Image {w}x{h} cannot contain a {rw}:{rh} crop')
    w_c, h_c = rw * scale, rh * scale
    return (w - w_c) // 2, (h - h_c) // 2, w_c, h_c


def prepare_model_image(
    image_bgr: np.ndarray, target_size: tuple[int, int] = MODEL_INPUT_SIZE,
) -> tuple[np.ndarray, tuple[int, int, int, int]]:
    """Center-crop a BGR frame to 4:3 and proportionally resize to 640x480 for the vision model."""
    h, w = image_bgr.shape[:2]
    x0, y0, w_c, h_c = compute_center_crop_4_3(w, h, target_size=target_size)
    crop = image_bgr[y0 : y0 + h_c, x0 : x0 + w_c]
    tw, th = int(target_size[0]), int(target_size[1])
    if w_c == tw and h_c == th:
        return crop.copy(), (x0, y0, w_c, h_c)
    interp = cv2.INTER_AREA if (w_c > tw or h_c > th) else cv2.INTER_LINEAR
    resized = cv2.resize(crop, (tw, th), interpolation=interp)
    return resized, (x0, y0, w_c, h_c)


def rotate_image_cw(image_bgr: np.ndarray, angle_deg: int) -> np.ndarray:
    """Rotate a BGR image clockwise by a multiple of 90 degrees."""
    step = int(round(angle_deg / 90.0)) % 4
    if step == 1:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_CLOCKWISE)
    if step == 2:
        return cv2.rotate(image_bgr, cv2.ROTATE_180)
    if step == 3:
        return cv2.rotate(image_bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return image_bgr


def _wrap_deg(angle_deg: float) -> float:
    wrapped = (float(angle_deg) + 180.0) % 360.0 - 180.0
    return 180.0 if wrapped == -180.0 else wrapped


@dataclass
class AxisGizmo:
    """User-aligned 3D unit coordinate triad overlaid on the wrist camera image.

    Screen-aligned right-handed frame:
      +x_screen -> image right (+u)
      +y_screen -> image up    (-v)
      +z_screen -> out of image toward viewer
    Columns of `rot_mat` are the unit triad's +X, +Y, +Z axes in screen coordinates.
    """

    origin_u: float = 360.0
    origin_v: float = 240.0
    rot_mat: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=np.float64))
    unit_px: float = 100.0
    unit_mm: float = 10.0
    image_rot_deg: int = 0

    def __post_init__(self) -> None:
        self.rot_mat = orthonormalize_rot(np.asarray(self.rot_mat, dtype=np.float64).reshape(3, 3))
        self.unit_px = max(1.0, float(self.unit_px))
        self.unit_mm = max(1e-3, float(self.unit_mm))
        self.image_rot_deg = (int(round(self.image_rot_deg / 90.0)) % 4) * 90

    @property
    def px_per_mm(self) -> float:
        return self.unit_px / self.unit_mm

    def plane_jacobian_px_per_mm(self) -> np.ndarray:
        """2x2 matrix mapping board-plane tool [dx_mm, dy_mm] -> image [du_px, dv_px]."""
        s = self.px_per_mm
        r = self.rot_mat
        return np.array(
            [
                [s * r[0, 0], s * r[0, 1]],
                [-s * r[1, 0], -s * r[1, 1]],
            ],
            dtype=np.float64,
        )

    def tool_mm_to_pixel_delta(self, dx_mm: float, dy_mm: float) -> tuple[float, float]:
        vec = self.plane_jacobian_px_per_mm() @ np.array([float(dx_mm), float(dy_mm)], dtype=np.float64)
        return float(vec[0]), float(vec[1])

    def pixel_delta_to_tool_mm(self, du_px: float, dv_px: float) -> tuple[float, float]:
        """Invert the projected XY plane Jacobian (with gentle SVD damping if edge-on)."""
        m = self.plane_jacobian_px_per_mm()
        u, s, vt = np.linalg.svd(m)
        min_s = max(1e-6, 1e-3 * self.px_per_mm)
        inv_s = np.where(s > min_s, 1.0 / np.maximum(s, min_s), s / (s * s + min_s * min_s))
        sol = vt.T @ (inv_s * (u.T @ np.array([float(du_px), float(dv_px)], dtype=np.float64)))
        return float(sol[0]), float(sol[1])

    def cw_roll_deg(self) -> float:
        """Clockwise angle (deg) of the projected +X axis relative to image +u (right)."""
        return math.degrees(math.atan2(-float(self.rot_mat[1, 0]), float(self.rot_mat[0, 0])))

    def rotate_screen_cw(self, delta_cw_deg: float) -> None:
        """Rotate the 3D triad clockwise around the viewing normal (+z_screen)."""
        rad = -math.radians(float(delta_cw_deg))
        c, s = math.cos(rad), math.sin(rad)
        rz = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.rot_mat = orthonormalize_rot(rz @ self.rot_mat)

    def reset_orientation(self) -> None:
        self.rot_mat = np.eye(3, dtype=np.float64)

    def update_from_dict(self, data: dict[str, Any]) -> None:
        for key in ('origin_u', 'origin_v'):
            if data.get(key) is not None and not math.isfinite(float(data[key])):
                raise ValueError(f'{key} must be finite')
        if 'origin_u' in data and data['origin_u'] is not None:
            self.origin_u = float(data['origin_u'])
        if 'origin_v' in data and data['origin_v'] is not None:
            self.origin_v = float(data['origin_v'])
        if 'rot_mat' in data and data['rot_mat'] is not None:
            mat = np.asarray(data['rot_mat'], dtype=np.float64).reshape(3, 3)
            if not np.isfinite(mat).all():
                raise ValueError('rot_mat must contain finite numbers')
            self.rot_mat = orthonormalize_rot(mat)
        if 'unit_px' in data and data['unit_px'] is not None:
            val = float(data['unit_px'])
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError('unit_px must be positive')
            self.unit_px = val
        if 'unit_mm' in data and data['unit_mm'] is not None:
            val = float(data['unit_mm'])
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError('unit_mm must be positive')
            self.unit_mm = val
        if 'image_rot_deg' in data and data['image_rot_deg'] is not None:
            self.image_rot_deg = (int(round(float(data['image_rot_deg']) / 90.0)) % 4) * 90

    def calibration_dict(self) -> dict[str, Any]:
        return {
            'origin_u': float(self.origin_u),
            'origin_v': float(self.origin_v),
            'rot_mat': [[float(v) for v in row] for row in self.rot_mat],
            'unit_px': float(self.unit_px),
            'unit_mm': float(self.unit_mm),
            'image_rot_deg': int(self.image_rot_deg),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.calibration_dict(),
            'px_per_mm': float(self.px_per_mm),
            'cw_roll_deg': round(self.cw_roll_deg(), 2),
            'plane_jacobian': self.plane_jacobian_px_per_mm().tolist(),
        }


@dataclass(frozen=True)
class SearchStepDecision:
    axis: str
    dx_mm: float
    dy_mm: float
    cw_deg: float
    reversed_axes: tuple[str, ...]
    halved_axes: tuple[str, ...]
    aligned: bool
    iteration: int

    def to_dict(self) -> dict[str, Any]:
        return {
            'axis': self.axis,
            'dx_mm': round(self.dx_mm, 3),
            'dy_mm': round(self.dy_mm, 3),
            'cw_deg': round(self.cw_deg, 3),
            'reversed_axes': list(self.reversed_axes),
            'halved_axes': list(self.halved_axes),
            'halved': bool(self.halved_axes),
            'aligned': bool(self.aligned),
            'iteration': int(self.iteration),
        }


class PlanarSearchPlanner:
    """Combine all active axes in one step, halving each cap independently on reversal."""

    def __init__(
        self,
        *,
        step_xy_mm: float = 5.0,
        min_step_xy_mm: float = 0.5,
        max_step_rot_deg: float = 15.0,
        min_step_rot_deg: float = 0.5,
        pos_deadband_mm: float = 0.5,
        angle_deadband_deg: float = 1.0,
        step_mode: str = 'proportional_halving',
    ) -> None:
        self.step_xy_mm = float(step_xy_mm)
        self.min_step_xy_mm = float(min_step_xy_mm)
        self.max_step_rot_deg = float(max_step_rot_deg)
        self.min_step_rot_deg = float(min_step_rot_deg)
        self.pos_deadband_mm = float(pos_deadband_mm)
        self.angle_deadband_deg = float(angle_deadband_deg)
        self.step_mode = self._normalize_mode(step_mode)
        self.step_cap: dict[str, float] = {}
        self.last_sign: dict[str, int] = {}
        self.iteration: int = 0
        self.reset()

    @staticmethod
    def _normalize_mode(mode: str) -> str:
        raw = str(mode or 'proportional_halving').strip().lower()
        if raw in ('sign', 'sign_halving', 'fixed'):
            return 'sign_halving'
        return 'proportional_halving'

    def reset(self) -> None:
        self.step_cap = {
            'rz': float(self.max_step_rot_deg),
            'x': float(self.step_xy_mm),
            'y': float(self.step_xy_mm),
        }
        self.last_sign = {'rz': 0, 'x': 0, 'y': 0}
        self.iteration = 0

    def decide(self, dx_mm: float, dy_mm: float, cw_deg: float) -> SearchStepDecision:
        errors = {'rz': float(cw_deg), 'x': float(dx_mm), 'y': float(dy_mm)}
        deadbands = {
            'rz': self.angle_deadband_deg,
            'x': self.pos_deadband_mm,
            'y': self.pos_deadband_mm,
        }
        mins = {
            'rz': self.min_step_rot_deg,
            'x': self.min_step_xy_mm,
            'y': self.min_step_xy_mm,
        }

        deltas = {}
        reversed_axes = []
        halved_axes = []
        for axis, err in errors.items():
            if abs(err) <= deadbands[axis]:
                continue

            sign = 1 if err > 0.0 else -1
            if self.last_sign[axis] != 0 and sign != self.last_sign[axis]:
                reversed_axes.append(axis)
                old_cap = self.step_cap[axis]
                self.step_cap[axis] = min(old_cap, max(mins[axis], old_cap * 0.5))
                if self.step_cap[axis] < old_cap:
                    halved_axes.append(axis)
            self.last_sign[axis] = sign

            cap = self.step_cap[axis]
            fixed = axis != 'rz' and self.step_mode == 'sign_halving'
            deltas[axis] = sign * (cap if fixed else min(abs(err), cap))

        self.iteration += 1
        return SearchStepDecision(
            axis='+'.join(deltas) or 'aligned',
            dx_mm=deltas.get('x', 0.0),
            dy_mm=deltas.get('y', 0.0),
            cw_deg=deltas.get('rz', 0.0),
            reversed_axes=tuple(reversed_axes),
            halved_axes=tuple(halved_axes),
            aligned=not deltas,
            iteration=self.iteration,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            'iteration': int(self.iteration),
            'step_mode': self.step_mode,
            'step_cap': {k: round(float(v), 3) for k, v in self.step_cap.items()},
            'last_sign': dict(self.last_sign),
        }


class VisionModelNotConfiguredError(RuntimeError):
    """Raised when the HTTP vision model endpoint has not been configured yet."""


class VisionModelResponseError(RuntimeError):
    """Raised when the HTTP vision service returns an error status (e.g. 502 invalid_model_output)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int = 0,
        error_code: str = '',
        raw_text: str = '',
    ) -> None:
        super().__init__(message)
        self.status_code = int(status_code)
        self.error_code = str(error_code)
        self.raw_text = str(raw_text)


@dataclass(frozen=True)
class VisionPrediction:
    plug_uv: tuple[float, float] | None
    hole_uv: tuple[float, float] | None
    du_px: float
    dv_px: float
    angle_deg: float
    latency_ms: float
    timestamp: float
    source: str = 'http'
    model_latency_ms: float | None = None
    crop_box: tuple[int, int, int, int] | None = None
    raw: dict[str, Any] = field(default_factory=dict)
    socket_quad_uv: tuple[tuple[float, float], ...] | None = None
    box_delta_mm: tuple[float, float] | None = None
    tool_axes_uv: tuple[tuple[float, float], tuple[float, float]] | None = None

    @property
    def cw_deg(self) -> float:
        """PlugAlign yaw is counterclockwise-positive when facing the socket."""
        return _wrap_deg(-self.angle_deg)

    def to_dict(self) -> dict[str, Any]:
        return {
            'plug_uv': [round(float(v), 2) for v in self.plug_uv] if self.plug_uv is not None else None,
            'hole_uv': [round(float(v), 2) for v in self.hole_uv] if self.hole_uv is not None else None,
            'socket_quad_uv': (
                [[round(v, 2) for v in point] for point in self.socket_quad_uv]
                if self.socket_quad_uv is not None else None
            ),
            'box_delta_mm': (
                [round(float(v), 3) for v in self.box_delta_mm] if self.box_delta_mm is not None else None
            ),
            'tool_axes_uv': (
                [[round(v, 2) for v in point] for point in self.tool_axes_uv]
                if self.tool_axes_uv is not None else None
            ),
            'du_px': round(float(self.du_px), 2),
            'dv_px': round(float(self.dv_px), 2),
            'angle_deg': round(float(self.angle_deg), 2),
            'latency_ms': round(float(self.latency_ms), 1),
            'model_latency_ms': round(float(self.model_latency_ms), 1) if self.model_latency_ms is not None else None,
            'crop_box': list(self.crop_box) if self.crop_box is not None else None,
            'timestamp': float(self.timestamp),
            'source': self.source,
            'raw': self.raw,
        }


def recover_box_alignment(
    prediction: VisionPrediction,
    side_mm: float,
) -> tuple[tuple[float, float], tuple[tuple[float, float], tuple[float, float]]]:
    """Recover insertion-frame XY error from the per-frame socket box and plug yaw."""
    side = finite_float(side_mm)
    if side <= 0:
        raise ValueError('孔口 Box 实际边长必须为正数')
    if prediction.plug_uv is None or prediction.socket_quad_uv is None:
        raise ValueError('Box 换算需要插头接触点和插孔四角')

    plug = np.asarray(prediction.plug_uv, dtype=np.float64)
    quad = np.asarray(prediction.socket_quad_uv, dtype=np.float32)
    square = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    transform = cv2.getPerspectiveTransform(square, quad)
    if not np.isfinite(transform).all() or abs(float(transform[2, 2])) < 1e-12:
        raise ValueError('socket_quad 无法恢复有效透视变换')
    transform /= transform[2, 2]
    inverse = np.linalg.inv(transform)

    def project(plane_xy: np.ndarray) -> np.ndarray:
        point = transform @ np.array([plane_xy[0], plane_xy[1], 1.0])
        if abs(float(point[2])) < 1e-12:
            raise ValueError('插头坐标轴投影无效')
        return point[:2] / point[2]

    plug_h = inverse @ np.array([plug[0], plug[1], 1.0])
    if abs(float(plug_h[2])) < 1e-12:
        raise ValueError('插头接触点反投影无效')
    plug_plane = plug_h[:2] / plug_h[2]
    theta = -math.radians(prediction.angle_deg)
    c, s = math.cos(theta), math.sin(theta)
    plug_axes = (np.array([c, s]), np.array([-s, c]))
    eps = 0.01
    image_dirs = tuple(project(plug_plane + eps * axis) - plug for axis in plug_axes)
    horizontalness = tuple(abs(float(vec[0])) / max(float(np.linalg.norm(vec)), 1e-12) for vec in image_dirs)
    x_index = 0 if horizontalness[0] >= horizontalness[1] else 1
    y_index = 1 - x_index
    axis_x = plug_axes[x_index].copy()
    axis_y = plug_axes[y_index].copy()
    if image_dirs[x_index][0] < 0:
        axis_x *= -1
    if image_dirs[y_index][1] > 0:
        axis_y *= -1

    correction_plane_mm = -plug_plane * (side / 2)
    delta_x = float(np.dot(correction_plane_mm, axis_x))
    delta_y = float(np.dot(correction_plane_mm, axis_y))
    ux, vx = project(plug_plane + axis_x)
    uy, vy = project(plug_plane + axis_y)
    if not all(math.isfinite(value) for value in (delta_x, delta_y, ux, vx, uy, vy)):
        raise ValueError('Box 位移换算出现非有限数值')
    return (delta_x, delta_y), ((float(ux), float(vx)), (float(uy), float(vy)))


class VisionModelClient:
    """PlugAlign 2B image-quad client; see deploy.md for the HTTP contract."""

    def __init__(
        self,
        endpoint_url: str = DEFAULT_VISION_ENDPOINT_URL,
        timeout_s: float = DEFAULT_VISION_TIMEOUT_S,
        input_size: tuple[int, int] = MODEL_INPUT_SIZE,
    ) -> None:
        self.endpoint_url = str(endpoint_url or '').strip()
        self.timeout_s = finite_float(timeout_s)
        self.input_size = (int(input_size[0]), int(input_size[1]))
        self._health_verified = False

    @property
    def configured(self) -> bool:
        return bool(self.endpoint_url.strip())

    @property
    def predict_url(self) -> str:
        url = self.endpoint_url.strip()
        if not url:
            return ''
        parts = urlsplit(url)
        path = parts.path.rstrip('/')
        if not path:
            path = '/predict'
        elif path.endswith('/health'):
            path = path[:-7] + '/predict'
        return urlunsplit((parts.scheme, parts.netloc, path, parts.query, ''))

    @property
    def health_url(self) -> str:
        url = self.endpoint_url.strip()
        if not url:
            return ''
        parts = urlsplit(url)
        path = parts.path.rstrip('/')
        if path.endswith('/predict'):
            path = path[:-8] + '/health'
        elif not path.endswith('/health'):
            path = '/health'
        return urlunsplit((parts.scheme, parts.netloc, path, '', ''))

    def check_health(self, *, timeout_s: float = 5.0) -> dict[str, Any]:
        self._health_verified = False
        url = self.health_url
        if not url:
            raise VisionModelNotConfiguredError('视觉模型 URL 留空，无法检查健康状态')
        t0 = time.perf_counter_ns()
        req = Request(url, method='GET')
        try:
            with urlopen(req, timeout=finite_float(timeout_s)) as resp:
                if resp.status != 200:
                    raise VisionModelResponseError(f'健康检查返回 HTTP {resp.status}', status_code=resp.status)
                raw_text = resp.read().decode('utf-8')
        except HTTPError as exc:
            err_body = exc.read().decode('utf-8', errors='replace')
            raise VisionModelResponseError(
                f'健康检查返回 HTTP {exc.code}: {err_body}',
                status_code=exc.code,
                raw_text=err_body,
            ) from exc
        except TimeoutError as exc:
            raise RuntimeError(f'视觉服务健康检查超时 ({url})') from exc
        except URLError as exc:
            raise RuntimeError(f'无法连接视觉服务 ({url}): {exc.reason}') from exc
        data = read_json_object(raw_text)
        for field_name, expected in (('status', 'ok'), ('task', 'image-quad'), ('model_id', 'Qwen/Qwen3.5-2B')):
            actual = data.get(field_name)
            if actual != expected:
                raise ValueError(f'视觉服务健康检查不匹配：{field_name}={actual!r}，期望 {expected!r}')
        self._health_verified = True
        return {
            **data,
            'ok': True,
            'url': url,
            'latency_ms': round((time.perf_counter_ns() - t0) / 1e6, 1),
        }

    def encode_input_png(self, image_bgr: np.ndarray) -> tuple[bytes, tuple[int, int, int, int]]:
        prepared, crop_box = prepare_model_image(image_bgr, target_size=self.input_size)
        ok, buf = cv2.imencode('.png', prepared)
        if not ok:
            raise RuntimeError('腕部图像 PNG 编码失败')
        png_bytes = buf.tobytes()
        if len(png_bytes) > MAX_VISION_PAYLOAD_BYTES:
            raise RuntimeError(f'编码后的图像体积超限 ({len(png_bytes)} > {MAX_VISION_PAYLOAD_BYTES} bytes)')
        return png_bytes, crop_box

    @staticmethod
    def _pair(value: Any, name: str) -> tuple[int, int]:
        if not (isinstance(value, list) and len(value) == 2 and all(type(v) is int for v in value)):
            raise ValueError(f'{name} 必须是两个整数')
        return value[0], value[1]

    @staticmethod
    def _quad_center(
        quad: tuple[tuple[int, int], ...],
    ) -> tuple[float, float]:
        def cross(a: tuple[int, int], b: tuple[int, int]) -> int:
            return a[0] * b[1] - a[1] * b[0]

        def diff(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int]:
            return a[0] - b[0], a[1] - b[1]

        p0, p1, p2, p3 = quad
        edges = (diff(p1, p0), diff(p2, p1), diff(p3, p2), diff(p0, p3))
        if any(cross(edges[i - 1], edge) >= 0 for i, edge in enumerate(edges)):
            raise ValueError('socket_quad 必须是非退化凸四边形，绕向为左下、右下、右上、左上')

        d02, d13 = diff(p2, p0), diff(p3, p1)
        t = cross(diff(p1, p0), d13) / cross(d02, d13)
        return p0[0] + t * d02[0], p0[1] + t * d02[1]

    def _parse_response(
        self,
        data: dict[str, Any],
        *,
        crop_box: tuple[int, int, int, int],
        latency_ms: float,
        model_latency_ms: float | None,
    ) -> VisionPrediction:
        plug_norm = self._pair(data.get('plug'), 'plug')
        if not all(0 <= v <= 1000 for v in plug_norm):
            raise ValueError('plug 必须在 [0,1000] 范围内')
        quad = data.get('socket_quad')
        if not isinstance(quad, list) or len(quad) != 4:
            raise ValueError('socket_quad 必须包含四个角点')
        quad_norm = tuple(self._pair(point, 'socket_quad 角点') for point in quad)
        center_norm = self._quad_center(quad_norm)
        if not all(0 <= v <= 1000 for v in center_norm):
            raise ValueError('socket_quad 的对角线交点必须在上传图像内')

        x0, y0, w_c, h_c = crop_box
        # The inverse crop/resize is affine, so it preserves the diagonal intersection.
        def to_display(u: float, v: float) -> tuple[float, float]:
            return x0 + u * w_c / 1000, y0 + v * h_c / 1000

        plug_uv = to_display(*plug_norm)
        hole_uv = to_display(*center_norm)
        du_px = hole_uv[0] - plug_uv[0]
        dv_px = hole_uv[1] - plug_uv[1]

        yaw_deg = data.get('yaw_deg')
        if type(yaw_deg) is not int or not -45 <= yaw_deg <= 45:
            raise ValueError(f'yaw_deg 必须是 [-45,45] 范围内的整数：{yaw_deg!r}')

        return VisionPrediction(
            plug_uv=plug_uv,
            hole_uv=hole_uv,
            du_px=du_px,
            dv_px=dv_px,
            angle_deg=yaw_deg,
            latency_ms=latency_ms,
            model_latency_ms=model_latency_ms,
            crop_box=crop_box,
            timestamp=time.time(),
            source='http',
            raw=data,
            socket_quad_uv=tuple(to_display(*point) for point in quad_norm),
        )

    def predict(self, image_bgr: np.ndarray, meta: dict[str, Any] | None = None) -> VisionPrediction:
        del meta
        url = self.predict_url
        if not url:
            raise VisionModelNotConfiguredError(
                '视觉模型 HTTP 接口留空，请配置模型 URL'
            )
        if not self._health_verified:
            self.check_health()
        t0 = time.perf_counter_ns()
        png_bytes, crop_box = self.encode_input_png(image_bgr)
        req = Request(
            url,
            data=png_bytes,
            headers={
                'Content-Type': 'image/png',
                'Content-Length': str(len(png_bytes)),
            },
            method='POST',
        )
        try:
            with urlopen(req, timeout=self.timeout_s) as resp:
                if resp.status != 200:
                    raise VisionModelResponseError(f'视觉服务返回 HTTP {resp.status}', status_code=resp.status)
                raw_text = resp.read().decode('utf-8')
                hdr_lat = resp.headers.get('X-Latency-Ms')
                try:
                    model_latency_ms = finite_float(hdr_lat) if hdr_lat is not None else None
                except ValueError:
                    model_latency_ms = None
        except HTTPError as exc:
            err_body = exc.read().decode('utf-8', errors='replace')
            err_code = ''
            raw_model_out = ''
            try:
                err_json = json.loads(err_body or '{}')
                if isinstance(err_json, dict):
                    err_code = str(err_json.get('error') or '')
                    raw_model_out = str(err_json.get('raw') or '')
            except json.JSONDecodeError:
                pass
            if exc.code == 502 and err_code == 'invalid_model_output':
                msg = f'模型输出未通过 image-quad 校验 (502 invalid_model_output)，本帧已丢弃：{raw_model_out[:120]}'
            else:
                msg = f'视觉服务返回 HTTP {exc.code} ({err_code or err_body[:120]})'
            raise VisionModelResponseError(
                msg, status_code=exc.code, error_code=err_code, raw_text=raw_model_out or err_body,
            ) from exc
        except TimeoutError as exc:
            self._health_verified = False
            raise RuntimeError(f'视觉模型请求超时 ({url})') from exc
        except ConnectionError as exc:
            self._health_verified = False
            raise RuntimeError(f'视觉模型连接中断 ({url}): {exc}') from exc
        except URLError as exc:
            self._health_verified = False
            raise RuntimeError(f'请求视觉模型失败 ({url}): {exc.reason}') from exc

        data = read_json_object(raw_text)
        latency_ms = (time.perf_counter_ns() - t0) / 1e6
        return self._parse_response(
            data,
            crop_box=crop_box,
            latency_ms=latency_ms,
            model_latency_ms=model_latency_ms,
        )
