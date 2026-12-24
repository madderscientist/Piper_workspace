"""Focused tests for the standalone vision_insert package."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import threading
import time
from types import SimpleNamespace
from urllib.request import Request, urlopen

import cv2
import numpy as np
import pytest
import rclpy

import vision_insert.controller as vision_controller
from insert.policy import forward_tip_pose, hole_target_to_base, quat_mul, quat_to_mat, rotvec_quat, solve_tip_ik
from vision_insert.controller import (
    DEFAULT_VISION_ENDPOINT_URL,
    PlanarSearchPlanner,
    AxisGizmo,
    VisionModelClient,
    VisionModelNotConfiguredError,
    VisionModelResponseError,
    VisionPrediction,
    compute_center_crop_4_3,
    prepare_model_image,
    recover_box_alignment,
    rotate_image_cw,
)
from vision_insert.server import VisionInsertNode, create_vision_http_server


def _http_json(base_url: str, path: str, payload: dict | None = None) -> dict:
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    req = Request(
        base_url + path,
        data=data,
        headers={'Content-Type': 'application/json'} if data is not None else {},
        method='POST' if data is not None else 'GET',
    )
    with urlopen(req, timeout=5.0) as resp:
        return json.loads(resp.read().decode('utf-8'))


def test_axis_gizmo_3d_mapping_cw_roll_and_edge_on_stability():
    gizmo = AxisGizmo(unit_px=100.0, unit_mm=10.0)
    assert gizmo.tool_mm_to_pixel_delta(5.0, 2.0) == pytest.approx((50.0, -20.0))
    assert gizmo.pixel_delta_to_tool_mm(50.0, -20.0) == pytest.approx((5.0, 2.0))

    # Apply screen-normal CW rotation + 3D tilt (pitch & yaw) and verify exact XY round-trip.
    gizmo.rotate_screen_cw(35.0)
    assert gizmo.cw_roll_deg() == pytest.approx(35.0, abs=1e-6)
    pitch = math.radians(28.0)
    rx = np.array([
        [1.0, 0.0, 0.0],
        [0.0, math.cos(pitch), -math.sin(pitch)],
        [0.0, math.sin(pitch), math.cos(pitch)],
    ])
    gizmo.rot_mat = rx @ gizmo.rot_mat
    du, dv = gizmo.tool_mm_to_pixel_delta(-4.2, 6.5)
    dx_mm, dy_mm = gizmo.pixel_delta_to_tool_mm(du, dv)
    assert (dx_mm, dy_mm) == pytest.approx((-4.2, 6.5), abs=1e-6)

    # Edge-on (90 deg tilt) projection remains numerically finite via SVD damping.
    gizmo.rot_mat = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])
    dx_edge, dy_edge = gizmo.pixel_delta_to_tool_mm(20.0, -15.0)
    assert math.isfinite(dx_edge) and math.isfinite(dy_edge)
    assert dx_edge == pytest.approx(2.0, abs=1e-4)

    # Image CW rotation preserves geometry cleanly.
    img = np.zeros((10, 20, 3), dtype=np.uint8)
    assert rotate_image_cw(img, 90).shape == (20, 10, 3)
    assert rotate_image_cw(img, 180).shape == (10, 20, 3)


def test_planar_search_combines_axes_and_halves_only_reversed_axes():
    planner = PlanarSearchPlanner(
        step_xy_mm=5.0,
        min_step_xy_mm=1.25,
        max_step_rot_deg=10.0,
        pos_deadband_mm=0.5,
        angle_deadband_deg=1.0,
        step_mode='sign_halving',
    )
    d1 = planner.decide(dx_mm=8.0, dy_mm=-7.0, cw_deg=14.0)
    assert (d1.cw_deg, d1.dx_mm, d1.dy_mm) == (10.0, 5.0, -5.0)

    d2 = planner.decide(dx_mm=-1.0, dy_mm=-7.0, cw_deg=0.4)
    assert (d2.cw_deg, d2.dx_mm, d2.dy_mm) == (0.0, -2.5, -5.0)
    assert d2.halved_axes == ('x',)

    d3 = planner.decide(dx_mm=1.8, dy_mm=0.1, cw_deg=-9.0)
    assert (d3.cw_deg, d3.dx_mm, d3.dy_mm) == (-5.0, 1.25, 0.0)
    d4 = planner.decide(dx_mm=-1.8, dy_mm=0.1, cw_deg=0.0)
    assert d4.dx_mm == -1.25 and d4.reversed_axes == ('x',) and not d4.halved_axes
    assert planner.decide(dx_mm=0.2, dy_mm=-0.3, cw_deg=0.4).aligned


def test_vision_model_client_image_quad_crop_health_and_errors(monkeypatch):
    empty_client = VisionModelClient('')
    img_hd = np.zeros((720, 1280, 3), dtype=np.uint8)
    with pytest.raises(VisionModelNotConfiguredError):
        empty_client.predict(img_hd)

    # Verify 16:9 -> 4:3 center crop & 640x480 resize without stretching
    assert compute_center_crop_4_3(1280, 720) == (160, 0, 960, 720)
    prepared, crop_box = prepare_model_image(img_hd)
    assert prepared.shape == (480, 640, 3) and crop_box == (160, 0, 960, 720)
    assert compute_center_crop_4_3(721, 1280) == (0, 370, 720, 540)

    captured: dict = {}
    de9 = {'plug': [474, 548], 'socket_quad': [[357, 576], [585, 622], [646, 496], [452, 467]], 'yaw_deg': -10}
    usb_a = {'plug': [470, 473], 'socket_quad': [[451, 1180], [1051, 667], [644, 147], [158, 408]], 'yaw_deg': 30}
    mode = {'task': 'socket-quad', 'prediction': de9, 'return_502': False}
    requests = []

    class _MockImageQuadHandler(BaseHTTPRequestHandler):
        def log_message(self, format, *args):
            return

        def do_GET(self):
            if self.path == '/health':
                requests.append('health')
                out = json.dumps({
                    'status': 'ok',
                    'task': mode['task'],
                    'device': 'cuda:0',
                    'model_id': 'Qwen/Qwen3.5-2B',
                    'lora_dir': 'mixed_79_box_2b_r64_step020000_lora',
                }).encode('utf-8')
                self.send_response(200)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self):
            if self.path != '/predict':
                self.send_response(404)
                self.end_headers()
                return
            requests.append('predict')
            cl = self.headers.get('Content-Length')
            assert cl is not None and int(cl) > 0
            body = self.rfile.read(int(cl))
            captured['content_type'] = self.headers.get('Content-Type')
            captured['content_length'] = int(cl)
            decoded = cv2.imdecode(np.frombuffer(body, dtype=np.uint8), cv2.IMREAD_COLOR)
            captured['decoded_shape'] = None if decoded is None else decoded.shape

            if mode['return_502']:
                out = json.dumps({'error': 'invalid_model_output', 'raw': 'bad json'}).encode('utf-8')
                self.send_response(502)
                self.send_header('Content-Type', 'application/json')
                self.send_header('Content-Length', str(len(out)))
                self.end_headers()
                self.wfile.write(out)
                return

            out = json.dumps(mode['prediction']).encode('utf-8')
            self.send_response(200)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('X-Latency-Ms', mode.get('latency', '1180.7'))
            self.send_header('Content-Length', str(len(out)))
            self.end_headers()
            self.wfile.write(out)

    srv = ThreadingHTTPServer(('127.0.0.1', 0), _MockImageQuadHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        client = VisionModelClient(f'http://127.0.0.1:{srv.server_port}/predict/', timeout_s=5.0)
        with pytest.raises(ValueError, match='task=.*socket-quad'):
            client.predict(img_hd)
        assert requests == ['health']
        mode['task'] = 'image-quad'

        pred = client.predict(img_hd)
        assert requests[-2:] == ['health', 'predict']
        assert captured['content_type'] == 'image/png'
        assert captured['decoded_shape'] == (480, 640, 3)
        assert pred.crop_box == (160, 0, 960, 720)
        assert pred.plug_uv == pytest.approx((160 + 303.36 * 1.5, 263.04 * 1.5))
        assert pred.hole_uv == pytest.approx((160 + 325.980 * 1.5, 256.238 * 1.5), abs=0.0015)
        assert (pred.du_px, pred.dv_px) == pytest.approx((22.620 * 1.5, -6.802 * 1.5), abs=0.0015)
        assert pred.angle_deg == -10
        assert pred.model_latency_ms == pytest.approx(1180.7)
        assert pred.cw_deg == pytest.approx(10.0)

        mode['prediction'] = usb_a
        mode['latency'] = 'NaN'
        pred = client.predict(prepared)
        assert requests[-2:] == ['predict', 'predict']
        assert pred.hole_uv == pytest.approx((366.567, 253.581), abs=0.001)
        assert pred.angle_deg == 30 and pred.model_latency_ms is None
        assert pred.to_dict()['socket_quad_uv'] == [
            [288.64, 566.4], [672.64, 320.16], [412.16, 70.56], [101.12, 195.84],
        ]

        for invalid in (
            {'plug': [1, 1001]}, {'plug': [1.0, 2]},
            {'socket_quad': [[1, 2]] * 4},
            {'socket_quad': de9['socket_quad'][::-1]},
            {'socket_quad': None, 'socket': [443, 757]},
            {'yaw_deg': 46}, {'yaw_deg': 1.5},
        ):
            mode['prediction'] = {**de9, **invalid}
            with pytest.raises(ValueError):
                client.predict(img_hd)

        # 502 invalid_model_output raises structured VisionModelResponseError so worker drops frame
        mode['return_502'] = True
        with pytest.raises(VisionModelResponseError) as exc_info:
            client.predict(img_hd)
        assert exc_info.value.status_code == 502
        assert exc_info.value.error_code == 'invalid_model_output'

        def timeout(*args, **kwargs):
            raise TimeoutError

        with monkeypatch.context() as patch:
            patch.setattr(vision_controller, 'urlopen', timeout)
            with pytest.raises(RuntimeError, match='视觉模型请求超时'):
                client.predict(img_hd)
        mode.update(return_502=False, prediction=de9)
        client.predict(img_hd)
        assert requests[-2:] == ['health', 'predict']
    finally:
        srv.shutdown()
        srv.server_close()


def test_recover_box_alignment_uses_per_frame_perspective_and_yaw_axes():
    quad_px = np.float32([[260, 400], [660, 430], [630, 100], [290, 130]])
    square = np.float32([[-1, -1], [1, -1], [1, 1], [-1, 1]])
    transform = cv2.getPerspectiveTransform(square, quad_px)
    plug_px, hole_px = cv2.perspectiveTransform(np.float32([[[1 / 3, -0.5], [0, 0]]]), transform)[0]
    prediction = VisionPrediction(
        plug_uv=tuple(map(float, plug_px)),
        hole_uv=tuple(map(float, hole_px)),
        du_px=float(hole_px[0] - plug_px[0]),
        dv_px=float(hole_px[1] - plug_px[1]),
        angle_deg=30,
        latency_ms=0.0,
        timestamp=time.time(),
        crop_box=(160, 0, 640, 480),
        socket_quad_uv=tuple((float(u), float(v)) for u, v in quad_px),
    )
    delta, axes_uv = recover_box_alignment(prediction, 12.0)
    assert delta == pytest.approx((-3.232, 1.598), abs=0.01)
    assert axes_uv[0][0] > plug_px[0]
    assert axes_uv[1][1] < plug_px[1]


@pytest.fixture
def node(tmp_path):
    rclpy.init()
    node = VisionInsertNode(namespace_override='/vision_insert_test', wrench_source='paxini',
                            settings_path=tmp_path / 'vision_insert' / 'settings.json')
    node._timer.cancel()
    node._command_timer.cancel()
    node._apply_driver_admittance = lambda params: (True, '')
    node.auto_tare_at_standoff = False
    node.vision_auto_enabled = False  # keep unit test offline without hitting 10.172.148.45
    node.joint_positions = (0.0, 0.85, -1.35, 0.0, 0.50, 0.0)
    try:
        yield node
    finally:
        node.shutdown_streams()
        node.destroy_node()
        rclpy.try_shutdown()


def test_manual_jog_without_taught_goal_holds_tool_plane(node):
    p_start, q_start = forward_tip_pose(
        node.joint_positions, tip_offset_m=node.tip_offset_m, gravity_model=node.gravity_model,
    )
    assert node.mode == 'drag' and node.goal is None
    node.manual_jog(dx_mm=5, dy_mm=-2, cw_deg=10)
    node._seg_start_at -= node.step_duration_s
    node._tick()

    assert node.stage == 'jog' and node.goal is None
    assert node._active_target_force_n == 0 and node._press_offset_m == 0
    p_target, q_target = node.last_cart_target
    assert p_target == pytest.approx(p_start + quat_to_mat(q_start) @ [0.005, -0.002, 0.0])
    expected_q = quat_mul(q_start, rotvec_quat([0, 0, -math.radians(10)]))
    assert quat_to_mat(q_target) == pytest.approx(quat_to_mat(expected_q))
    node.stop_vision_insert('drag')
    assert node.mode == 'drag' and node.last_cart_target is None


def test_visual_settings_survive_node_restart(node):
    url = 'http://127.0.0.1:18001/predict'
    node.update_vision_config({
        'vision_url': url, 'vision_timeout_s': 7.5, 'opening_side_mm': 8.72, 'search_force_n': 3.0,
    })
    node.update_gizmo({
        'image_rot_deg': 90, 'origin_u': 106, 'origin_v': 211, 'unit_px': 84, 'unit_mm': 8,
        'rot_mat': [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
    })
    saved = node.gizmo.calibration_dict()
    for override in (None, ''):
        reopened = VisionInsertNode(namespace_override='/vision_insert_test_reload',
                                    settings_path=node.settings_path, vision_url=override)
        try:
            result = reopened.update_gizmo({'restore': True, 'origin_u': 1})
            assert result['gizmo_revision'] > 0
            assert reopened.gizmo.calibration_dict() == saved
            assert reopened.camera_size == (480, 720)
            assert reopened.vision_client.endpoint_url == (url if override is None else override)
            assert reopened.vision_client.timeout_s == 7.5
            assert reopened.opening_side_mm == pytest.approx(8.72)
            assert reopened.search_force_n == 4.0
        finally:
            reopened.shutdown_streams()
            reopened.destroy_node()
    assert json.loads(node.settings_path.read_text(encoding='utf-8'))['vision_url'] == url


def test_http_prediction_uses_usb_a_box_scale_by_default(node):
    pred = VisionPrediction(
        plug_uv=(366.667, 325.0), hole_uv=(300.0, 250.0), du_px=-66.667, dv_px=-75.0,
        angle_deg=30, latency_ms=0.0, timestamp=time.time(), crop_box=(0, 0, 640, 480),
        socket_quad_uv=((100, 400), (500, 400), (500, 100), (100, 100)),
    )
    node.update_gizmo({'cw_angle_sign': 1, 'angle_offset_deg': -6})
    result = node._apply_prediction(pred, execute_step=False)
    assert result['mapped_delta']['cw_deg'] == -30
    assert result['mapped_delta']['dx_mm'] == pytest.approx(-3.345, abs=0.001)
    assert result['mapped_delta']['dy_mm'] == pytest.approx(1.654, abs=0.001)
    assert result['prediction']['tool_axes_uv']

    node.update_vision_config({'opening_side_mm': 0})
    assert node._apply_prediction(pred, execute_step=False)['mapped_delta'] is None
    node.mode, node.stage = 'vision_insert', 'search'
    with pytest.raises(RuntimeError, match='实际边长'):
        node._apply_prediction(pred, execute_step=True)
    assert node.last_decision is None


def test_visual_settings_write_error_does_not_apply_edit(node, monkeypatch):
    node.update_gizmo({'origin_u': 123})
    original = node.settings_path.read_bytes()

    def fail_replace(*_):
        raise PermissionError('test write refused')

    monkeypatch.setattr(type(node.settings_path), 'replace', fail_replace)
    with pytest.raises(RuntimeError, match='无法保存视觉标定配置'):
        node.update_gizmo({'origin_u': 456})
    assert node.gizmo.origin_u == 123
    assert node.settings_path.read_bytes() == original


def test_visual_reversal_discards_old_reference_for_only_the_reversed_axes(node, monkeypatch):
    node.start_vision_insert(start_stage='force_hold', manual=True)
    goal = node._active_goal
    node.submit_manual_prediction(du_px=80, dv_px=-40, angle_deg=10, execute_step=True)
    node._tick_vision_insert_locked(node._step_settled_at, node.joint_positions)

    q_old = rotvec_quat([0, 0, math.radians(10)])
    axes = quat_to_mat(q_old)[:2, :2]
    measured_xy = np.array([0.005, 0.004]) - axes @ [0.004, 0.003]
    q_measured_yaw = rotvec_quat([0, 0, math.radians(2)])
    q_measured = quat_mul(rotvec_quat([math.radians(8), 0, 0]), q_measured_yaw)
    measured_tip = hole_target_to_base([*measured_xy, 0.0], q_measured, goal.p_bh, goal.q_bh)
    monkeypatch.setattr('vision_insert.server.forward_tip_pose', lambda *_, **__: measured_tip)

    result = node.submit_manual_prediction(du_px=-50, dv_px=-30, angle_deg=-10, execute_step=True)
    assert result['decision']['reversed_axes'] == ['rz', 'x']
    assert result['decision']['halved_axes'] == ['rz', 'x']
    node._tick_vision_insert_locked(node._seg_start_at, node.joint_positions)
    assert node._cur_xy_h == pytest.approx(measured_xy + axes @ [0.0, 0.003])
    assert quat_to_mat(node._cur_q_ht) == pytest.approx(quat_to_mat(q_measured_yaw))

    node._tick_vision_insert_locked(node._step_settled_at, node.joint_positions)
    assert node._cur_xy_h == pytest.approx(measured_xy + axes @ [-0.0025, 0.006])
    assert quat_to_mat(node._cur_q_ht) == pytest.approx(quat_to_mat(rotvec_quat([0, 0, math.radians(-5.5)])))


def test_vision_insert_node_lifecycle_and_http_api(node, monkeypatch):
    published_cart: list[dict] = []
    orig_pub = node.cartesian_mit_pub.publish

    def _capture_cart(msg):
        published_cart.append({
            'use_tool_frame': bool(msg.use_tool_frame),
            'kp': list(msg.kp),
            'position': list(msg.position),
            'rotation': quat_to_mat(msg.quat_wxyz),
            'offset': list(msg.tool_offset),
        })
        orig_pub(msg)

    node.cartesian_mit_pub.publish = _capture_cart

    server = create_vision_http_server(node, host='127.0.0.1', port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f'http://127.0.0.1:{server.server_port}'

    try:
        # 1. Static files and initial status (default search force = 4.0 N)
        with urlopen(base + '/', timeout=5.0) as resp:
            assert resp.status == 200 and 'vision-overlay' in resp.read().decode('utf-8')
        status = _http_json(base, '/api/status')
        assert status['vision_insert']['config']['search_force_n'] == pytest.approx(4.0)
        assert status['vision_insert']['config']['vision_url'] == DEFAULT_VISION_ENDPOINT_URL

        frame = np.zeros((480, 640, 3), dtype=np.uint8)
        frame[240:, :] = (19, 83, 201)
        camera = SimpleNamespace(grab=lambda **_: frame, close=lambda: None)
        monkeypatch.setattr(node, '_wrist_camera', camera)
        _http_json(base, '/api/gizmo', {'image_rot_deg': 180})
        with urlopen(base + '/api/vision/input.png', timeout=5.0) as resp:
            assert resp.headers.get_content_type() == 'image/png'
            preview = cv2.imdecode(np.frombuffer(resp.read(), dtype=np.uint8), cv2.IMREAD_COLOR)
        assert preview.shape == (480, 640, 3)
        assert tuple(preview[100, 300]) == (19, 83, 201)
        assert tuple(preview[380, 300]) == (0, 0, 0)

        def capture_model_frame(image, **_):
            assert np.array_equal(image, preview)
            return node.vision_client._parse_response({
                'plug': [500, 500], 'socket_quad': [[250, 625], [750, 625], [750, 375], [250, 375]],
                'yaw_deg': 0,
            }, crop_box=(0, 0, 640, 480), latency_ms=0, model_latency_ms=None)

        monkeypatch.setattr(node.vision_client, 'predict', capture_model_frame)
        assert _http_json(base, '/api/vision/query', {})['executed'] is False
        _http_json(base, '/api/gizmo', {'image_rot_deg': 0})

        # 2. Record hole pose, then start from >12 cm away (verify no unsolicited distance refusal)
        q_hole = node.joint_positions
        rec = _http_json(base, '/api/goal/record', {'tip_offset_cm': [1, -2, 22]})
        assert rec['ok'] is True
        goal = node.goal
        assert goal is not None

        def _set_tip_in_hole(p_h: tuple[float, float, float], tilt_deg: float = 0.0) -> None:
            p_b, q_bt = hole_target_to_base(
                np.array(p_h, dtype=np.float64),
                rotvec_quat([math.radians(tilt_deg), 0.0, 0.0]),
                goal.p_bh,
                goal.q_bh,
            )
            node.joint_positions = solve_tip_ik(
                q_hole, p_b, q_bt, tip_offset_m=node.tip_offset_m, gravity_model=node.gravity_model,
            )

        def _set_fz(fz_n: float) -> None:
            with node._wrench_lock:
                # Tip +Z is -link6 +Z; directly set filtered wrench in sensor frame via helper
                node.wrench_filter.filtered_s = np.array([0.0, 0.0, -float(fz_n), 0.0, 0.0, 0.0])

        _set_tip_in_hole((0.05, -0.04, 0.13))  # ~14.5 cm away from recorded hole
        admittance_requests = []

        def apply_admittance(params):
            admittance_requests.append(params)
            return True, ''

        node._apply_driver_admittance = apply_admittance
        started = _http_json(base, '/api/vision_insert/start', {'start_stage': 'approach', 'manual': True})
        assert started['ok'] and started['stage'] == 'approach'
        assert admittance_requests == [{'admittance_enabled': False}]

        # Update 3D gizmo via HTTP API
        gz = _http_json(base, '/api/gizmo', {'rotate_cw_deg': 20.0, 'unit_px': 120.0, 'unit_mm': 12.0})
        assert gz['ok'] and gz['gizmo']['cw_roll_deg'] == pytest.approx(20.0, abs=0.1)

        # 3. Approach holds its endpoint until the operator starts touchdown.
        node._seg_start_at = time.monotonic() - 10.0
        _set_tip_in_hole((0.0, 0.0, 0.010))
        _set_fz(0.0)
        node._tick()
        node._tick()
        assert node.stage == 'standoff'
        assert published_cart[-1]['use_tool_frame'] is True
        assert published_cart[-1]['kp'] == pytest.approx([700, 700, 700, 20, 20, 20])
        assert published_cart[-1]['offset'] == pytest.approx([-0.01, 0.02, 0.22])
        r_bh = quat_to_mat(goal.q_bh)
        assert published_cart[-1]['rotation'] == pytest.approx(r_bh @ np.diag([-1, 1, -1]))
        assert published_cart[-1]['position'] == pytest.approx(goal.p_bh + 0.010 * r_bh[:, 2])
        count = len(published_cart)
        node._publish_last_target()
        assert len(published_cart) == count
        assert _http_json(base, '/api/vision_insert/touchdown', {})['stage'] == 'touchdown'

        # 4. Contact switches to force hold without starting vision search.
        _set_fz(0.9)
        node._tick()
        node._tick()
        assert node.stage == 'force_hold'
        assert node.z_board_h == pytest.approx(0.010, abs=1e-3)
        assert published_cart[-1]['position'] == pytest.approx(
            goal.p_bh + (node.z_board_h - node.search_force_n / node.search_kp[2]) * r_bh[:, 2]
        )

        # 5. Manual prediction & manual jog during search
        pred_res = _http_json(base, '/api/vision/manual_predict', {
            'du_px': 40.0, 'dv_px': -10.0, 'angle_deg': 6.0, 'execute_step': True,
        })
        assert pred_res['ok'] and pred_res['decision']['axis'] == 'rz+x+y'
        assert pred_res['decision']['cw_deg'] == -6
        xy_mm = node.gizmo.pixel_delta_to_tool_mm(40.0, -10.0)
        node.update_vision_config(node._vision_config_dict())
        assert node.search_planner.iteration == 1
        jog_res = _http_json(base, '/api/vision_insert/jog', {'dx_mm': 5.0, 'dy_mm': 0.0, 'cw_deg': 0.0})
        assert jog_res['ok']
        node._seg_start_at -= 1
        node._tick()
        # A positive model yaw turns +X toward +Y; the queued X click uses that rotated axis.
        x_h = np.array([math.cos(math.radians(6)), math.sin(math.radians(6)), 0])
        assert quat_to_mat(node._cur_q_ht)[:, 0] == pytest.approx(x_h)
        assert node._cur_xy_h == pytest.approx(np.array(xy_mm) / 1000 + 0.005 * x_h[:2])
        p_cmd_h = r_bh.T @ (np.array(published_cart[-1]['position']) - goal.p_bh)
        assert p_cmd_h[2] == pytest.approx(node.z_board_h - node.search_force_n / node.search_kp[2])
        _set_fz(8.0)
        node._tick()
        assert published_cart[-1]['position'] == pytest.approx(goal.p_bh + r_bh @ p_cmd_h)
        assert published_cart[-1]['use_tool_frame'] is True
        assert published_cart[-1]['kp'] == pytest.approx([700, 700, 700, 20, 20, 20])

        # 6. A depth drop does not start final push in the manual workflow.
        _set_tip_in_hole((0.0, 0.0, 0.006))  # 4 mm drop below 10 mm board
        _set_fz(1.2)
        for _ in range(5):
            node._tick()
        assert node.stage == 'force_hold'
        measured, _ = forward_tip_pose(node.joint_positions, tip_offset_m=node.tip_offset_m, gravity_model=node.gravity_model)
        measured_z = (r_bh.T @ (measured - goal.p_bh))[2]
        p_cmd_h = r_bh.T @ (np.array(published_cart[-1]['position']) - goal.p_bh)
        assert p_cmd_h[2] == pytest.approx(measured_z - node.search_force_n / node.search_kp[2])
        assert _http_json(base, '/api/vision_insert/force_push', {})['stage'] == 'final_push'

        # The final push follows live tool Z even if the plug tilts and shifts after entry.
        _set_tip_in_hole((0.002, -0.001, 0.006), tilt_deg=8)
        node._push_started_at -= 1.0
        node._tick()
        measured, measured_q = forward_tip_pose(
            node.joint_positions, tip_offset_m=node.tip_offset_m, gravity_model=node.gravity_model,
        )
        assert published_cart[-1]['use_tool_frame'] is True
        assert published_cart[-1]['kp'] == [0.0, 0.0, 700.0, 0.0, 0.0, 0.0]
        assert published_cart[-1]['position'] == pytest.approx(measured - (10 / 700) * quat_to_mat(measured_q)[:, 2])

        # 7. Reach target depth (z <= 0 for 5 ticks) -> done
        _set_tip_in_hole((0.0, 0.0, -0.0005))
        _set_fz(9.5)
        for _ in range(5):
            node._tick()
        assert node.stage == 'done'
        assert node.reached_goal is True
        measured, _ = forward_tip_pose(node.joint_positions, tip_offset_m=node.tip_offset_m, gravity_model=node.gravity_model)
        assert published_cart[-1]['position'] == pytest.approx(measured)
        assert node._active_target_force_n == 0
        node.update_parameters({'tip_offset_cm': [1, -2, 23]})
        node._tick()
        assert published_cart[-1]['position'] == pytest.approx(measured - 0.01 * r_bh[:, 2], abs=1e-6)
        node.stop_vision_insert()
        assert node.mode == 'hold' and node.last_cart_target is None and node.z_board_h is None
    finally:
        server.shutdown()
        server.server_close()


def test_late_service_responses_cannot_restart_or_retare_a_stopped_run(node):
    node.record_goal()
    waiting, resume = threading.Event(), threading.Event()
    workers = []

    def delayed(_):
        workers.append(threading.current_thread())
        waiting.set()
        assert resume.wait(2)
        return True, ''

    node._apply_driver_admittance = delayed
    start = threading.Thread(target=node.start_vision_insert)
    start.start()
    assert waiting.wait(2)
    node.enter_drag()
    resume.set()
    start.join(2)
    assert not start.is_alive() and node.mode == 'drag' and node.stage == 'idle'

    node.auto_tare_at_standoff = True
    node._apply_driver_admittance = lambda _: (True, '')
    waiting.clear()
    resume.clear()
    node._call_paxini_trigger = delayed
    node.start_vision_insert()
    node._seg_start_at -= 5
    node._tick()
    assert waiting.wait(2)
    thread = workers[-1]
    node.auto_tare_at_standoff = False
    node._tick()
    assert node.stage == 'approach'
    node.stop_vision_insert()
    node.wrench_filter.update([0, 0, -5, 0, 0, 0])
    resume.set()
    thread.join(2)
    assert not thread.is_alive() and not node.wrench_filter.bias_s.any() and node.stage == 'idle'


def test_fresh_retry_and_stale_frame_after_rotation(node, monkeypatch):
    frames = []

    class Camera:
        def grab(self, *, timeout, fresh):
            assert fresh
            img = np.zeros((6, 8, 3), np.uint8)
            img[-1, -1] = len(frames) + 1
            return img

        def close(self):
            pass

    def predict(frame, meta):
        frames.append(frame[0, 0, 0])
        if len(frames) == 1:
            with pytest.raises(RuntimeError, match='已有视觉请求进行中'):
                node.query_vision_once()
            raise VisionModelResponseError('bad output', status_code=502, error_code='invalid_model_output')
        if len(frames) == 3:
            node.update_gizmo({'rotate_image_cw_90': True})
        return node.vision_client._parse_response({
            'plug': [750, 500], 'socket_quad': [[0, 1000], [1000, 1000], [1000, 0], [0, 0]],
            'yaw_deg': 0,
        }, crop_box=(0, 0, 8, 6), latency_ms=1, model_latency_ms=None)

    monkeypatch.setattr(node.vision_client, 'predict', predict)
    node._wrist_camera = Camera()
    node.update_gizmo({'image_rot_deg': 180})
    node.start_vision_insert(start_stage='force_hold')
    assert node.query_vision_once()['mapped_delta']['dx_mm'] == pytest.approx(-3.105)
    assert frames == [1, 2]
    assert not node.query_vision_once(execute_step=True)['executed']
    assert node.last_prediction is None and not node.vision_busy and not node.search_planner.iteration
    assert node.gizmo.pixel_delta_to_tool_mm(0, 40) == pytest.approx((-4, 0))


def test_force_hold_and_direct_bottom_contact(node):
    node.record_goal()
    node.update_vision_config({'on_done_action': 'open_gripper', 'target_depth_offset_mm': 0.1})
    node.start_vision_insert(start_stage='force_hold')
    node.z_board_h = 0.01
    for _ in range(6):
        node._tick()
    assert node.stage == 'force_hold'
    node.start_vision_insert(start_stage='search')
    for _ in range(5):
        node._tick()
    assert node.stage == 'done' and node.gripper_state == 'open' and node.last_cart_target is not None
    node.on_done_action = 'drag'
    node.start_vision_insert(start_stage='force_hold')
    node.trigger_final_push()
    for _ in range(5):
        node._tick()
    assert node.mode == 'drag' and node.stage == 'done' and node.last_cart_target is None
