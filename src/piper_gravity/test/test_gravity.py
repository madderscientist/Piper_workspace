"""End-to-end tests for bidirectional quasi-static gravity & static friction calibration."""

from dataclasses import replace
import json
import sys
import threading
from urllib.request import Request, urlopen

from piper_gravity.cli import fit_main
from piper_gravity.collector import ProbeConfig, SAFE_ANCHOR_POSE
from piper_gravity.identification import (
    ProbeSample,
    identify_arm_gravity,
    identify_joint_gravity,
    load_probe_samples_csv,
    save_probe_samples_csv,
)
from piper_gravity.model import (
    ArmGravityModel,
    JointGravityModel,
    calibration_model,
    gravity_torques,
    load_gravity_model,
    save_gravity_model,
)
from piper_gravity.web import GravityWorkbenchNode, create_http_server, synthesize_demo_probe_samples
from piper_x_driver.configuration import default_config_path, FleetConfig
from piper_x_driver.gravity import estimate_joint_torques
from piper_x_driver.terminal import terminal_for_model
import numpy as np
import yaml
import pytest
import rclpy


def composite_samples(baseline, scales):
    truth = baseline
    for joint, scale in scales.items():
        truth = truth.with_joint(joint, JointGravityModel(scale=scale))
    rows = {}
    for joint, limits in ((2, (0.55, 1.2)), (3, (-1.8, -1.15))):
        rows[joint] = []
        for direction in (1, -1):
            for angle in np.linspace(*limits, 7):
                q = [0.0, 0.9, -1.5, 0.1, -0.1, 0.2]
                q[joint - 1] = angle
                torque = truth.torques(q)[joint - 1] + direction * 0.12
                rows[joint].append(ProbeSample(
                    t=len(rows[joint]) * 0.1, joint=joint, direction=direction,
                    q_target=angle, q=angle, dq=0.0, tau_meas=torque, tau_kp=torque,
                    tau_gravity=baseline.torques(q)[joint - 1], q_full=tuple(q)))
    return rows


def test_composite_effector_fits_joints_and_keeps_configured_added_mass(tmp_path):
    fleet = FleetConfig(default_config_path())
    baseline = replace(fleet.gravity_model('arm_3'), joints={}).with_added_mass(0.1)
    scales = {2: 1.08, 3: 0.95}
    samples = composite_samples(baseline, scales)
    paths = [save_probe_samples_csv(rows, tmp_path / f'j{j}.csv') for j, rows in samples.items()]
    output = tmp_path / 'arm3.yaml'
    save_gravity_model(baseline, output)  # added_mass_kg configured by hand before fitting
    assert fit_main([*map(str, paths), '--arm-id', 'arm_3', '-o', str(output)]) == 0
    restored = load_gravity_model(output)
    assert restored.added_mass_kg == pytest.approx(0.1)
    for joint, scale in scales.items():
        assert restored.joint(joint).scale == pytest.approx(scale, abs=2e-3)
        assert restored.joint(joint).static_friction == pytest.approx(0.12, abs=1e-3)
    q = (0.0, 0.8, -1.3, 0.1, -0.2, 0.4)
    assert estimate_joint_torques(
        q, (0,) * 6, q, (0,) * 6, (0,) * 6, (0,) * 6,
        acceleration=(1,) * 6, gravity_model=restored,
    ) == pytest.approx(restored.inertias(q))
    config_path = tmp_path / 'arms'
    config_path.mkdir()
    arm3 = yaml.safe_load((default_config_path() / 'arm_3.yaml').read_text())
    (config_path / 'arm_3.yaml').write_text(yaml.safe_dump({**arm3, 'gravity_config': str(output)}))
    loaded_fleet = FleetConfig(config_path)
    payload = loaded_fleet.public(loaded_fleet.arm('arm_3'))['gravity_payload']
    assert payload['total_mass_kg'] == pytest.approx(baseline.with_added_mass(0).effector_body().mass_kg + 0.1)


def test_fit_refreshes_tool_from_bound_sensor_without_counting_gripper_twice(tmp_path, monkeypatch):
    arms = tmp_path / 'arms'
    arms.mkdir()
    (arms / 'arm_4.yaml').write_text((default_config_path() / 'arm_4.yaml').read_text())
    sensors = tmp_path / 'paxini_driver'
    sensors.mkdir()
    (sensors / 'wrist.yaml').write_text(yaml.safe_dump({
        'arm': 'arm_4', 'calibration': '../tool.yaml', 'sensor_offset_m': [0.001, 0, 0.032]}))
    result = tmp_path / 'tool.yaml'
    result.write_text(yaml.safe_dump({'tool_mass_kg': 0.8, 'tool_com_m': [0.0, -0.01, 0.04]}))

    nominal = FleetConfig(arms).gravity_model('arm_4')
    model = nominal.effector_model
    parts = terminal_for_model(model).components
    fixed = [parts['arm_sensor_flange'], parts['wrench_sensor']]
    mass = 0.8 + sum(b.mass_kg for b in fixed)
    moment = 0.8 * np.array([0.001, -0.01, 0.072]) + sum(b.mass_kg * np.array(b.com_m) for b in fixed)
    truth = replace(nominal, calibrated_mass_kg=mass, calibrated_com_m=tuple(moment / mass))
    samples = composite_samples(truth, {2: 1.08, 3: 0.95})
    paths = [save_probe_samples_csv(rows, tmp_path / f'j{j}.csv') for j, rows in samples.items()]
    output = tmp_path / 'gravity.yaml'
    save_gravity_model(nominal.with_added_mass(0.1), output)
    assert fit_main([*map(str, paths), '--config-file', str(arms), '--arm-id', 'arm_4',
                     '-o', str(output)]) == 0
    fitted = load_gravity_model(output)
    body = fitted.effector_body()
    assert body.mass_kg == pytest.approx(mass)
    assert body.com_m == pytest.approx(moment / mass)
    assert fitted.joint(2).scale == pytest.approx(1.08, abs=0.002)
    assert fitted.joint(3).scale == pytest.approx(0.95, abs=0.002)

    result.write_text(yaml.safe_dump({
        'tool_mass_kg': 0.8, 'tool_com_m': [0, 0, 0],
        'calibration_quality': {'com_identifiable': False}}))
    manual = calibration_model(fitted, model, 'arm_4', tmp_path)
    assert manual.effector_body().mass_kg == pytest.approx(nominal.effector_body().mass_kg + 0.1)
    result.unlink()
    fallback = calibration_model(truth, model, 'arm_4', tmp_path)
    assert fallback == nominal
    monkeypatch.setitem(sys.modules, 'paxini_driver.configuration', None)
    assert calibration_model(truth, model, 'arm_4', tmp_path) == nominal


def test_joint_fit_uses_full_pose_and_keeps_eccentric_payload():
    prior = replace(
        FleetConfig(default_config_path()).gravity_model('arm_4'),
        added_mass_kg=0.095, added_com_m=(0.0, -0.062, 0.085),
        joints={2: JointGravityModel(1.16, 0.008), 3: JointGravityModel(1.15, 0.025),
                4: JointGravityModel(1.2, -0.012)})
    truth = prior.with_joint(2, JointGravityModel(1.09, -0.003)).with_joint(
        3, JointGravityModel(1.08, 0.013))
    rows = composite_samples(truth, {})
    # The captured nominal column must not override the physical model.
    rows = {j: [replace(s, tau_gravity=0.0) for s in samples] for j, samples in rows.items()}
    rows[6] = synthesize_demo_probe_samples(joint=6)
    fitted, reports = identify_arm_gravity(rows, prior)
    assert fitted.added_com_m == prior.added_com_m
    assert fitted.joint(4) == prior.joint(4)
    assert fitted.joint(6).scale == prior.joint(6).scale
    for j in (2, 3):
        assert reports[j].rmse_calibrated < 0.05 * reports[j].rmse_initial
    for q in [(0, 0.67, -1.4, -0.3, 0.35, 1.3), (0, 1.1, -1.7, 0.45, -0.2, -1.2)]:
        assert fitted.torques(q)[1:3] == pytest.approx(truth.torques(q)[1:3], abs=0.01)


def test_noisy_joint_does_not_gain_weight_from_denser_interpolation():
    prior = ArmGravityModel()
    rows = composite_samples(prior, {2: 1.1})
    # One disturbed stop on J3, in both directions.
    target = rows[3][4].q_target
    rows[3] = [replace(s, tau_kp=s.tau_kp + 0.8) if s.q_target == target else s
               for s in rows[3]]
    coarse, _ = identify_arm_gravity(rows, prior, grid_step=0.01)
    fine, _ = identify_arm_gravity(rows, prior, grid_step=0.001)
    assert fine.joint(2).scale == pytest.approx(1.1, abs=0.002)
    for j in (2, 3):
        assert fine.joint(j).scale == pytest.approx(coarse.joint(j).scale, abs=0.0002)
        assert fine.joint(j).angle_offset == pytest.approx(coarse.joint(j).angle_offset, abs=0.0001)


@pytest.mark.parametrize('lateral, optimize', [(-0.006, False), (-0.06, True)])
def test_j6_measures_stiction_and_uses_eccentric_gravity(lateral, optimize):
    prior = replace(FleetConfig(default_config_path()).gravity_model('arm_4'),
                    calibrated_mass_kg=1.0, calibrated_com_m=(0.0, lateral, 0.06),
                    joints={6: JointGravityModel(scale=0.0)})
    truth = prior.with_joint(6, JointGravityModel(scale=1.12))
    rows = []
    for direction in (1, -1):
        for angle in np.linspace(-0.5, 0.5, 9):
            q = (*SAFE_ANCHOR_POSE[:5], angle)
            tau = truth.torques(q)[5] + direction * 0.1
            rows.append(ProbeSample(len(rows), 6, direction, angle, angle, 0, tau, tau, 0, q))
    report = identify_joint_gravity(rows, current=prior)
    assert report.model.static_friction == pytest.approx(0.1)
    assert report.gravity_optimized is optimize
    assert report.rmse_calibrated < report.rmse_initial
    if optimize:
        assert report.model.scale == pytest.approx(1.12, abs=0.03)
    else:
        assert report.model.scale == 1.0


def test_probe_spring_torque_survives_zero_damping_feedback():
    cfg = ProbeConfig(joint=6)
    idle = (0.0,) * 6
    kp, kd = cfg.feedback_gains(cfg.kp, idle)
    assert kp * 0.02 == pytest.approx(0.12, abs=0.002)
    assert kd == 0.0
    assert cfg.feedback_gains(idle, idle) == cfg.feedback_gains(None, None)


def test_legacy_sweep_does_not_apply_existing_scale_twice(tmp_path):
    prior = ArmGravityModel().with_joint(2, JointGravityModel(1.17, 0.012))
    rows = [replace(s, q_full=(), tau_gravity=prior.torques(s.q_full)[1],
                    tau_kp=prior.torques(s.q_full)[1] + 0.1 * s.direction)
            for s in synthesize_demo_probe_samples(joint=2)]
    loaded = load_probe_samples_csv(save_probe_samples_csv(rows, tmp_path / 'legacy.csv'))
    report = identify_joint_gravity(loaded, current=prior)
    assert report.rmse_initial < 1e-7
    assert report.model.scale == pytest.approx(1.17)
    assert report.model.angle_offset == pytest.approx(0.012)


def test_identify_gravity_and_static_friction_and_yaml_roundtrip(tmp_path):
    raw_samples = synthesize_demo_probe_samples(joint=2, num_points=13)
    csv_path = save_probe_samples_csv(raw_samples, tmp_path / 'j2_probe.csv')
    loaded_samples = load_probe_samples_csv(csv_path)

    report = identify_joint_gravity(loaded_samples)
    est = report.model

    assert est.scale == pytest.approx(1.08, abs=0.04)
    assert est.angle_offset == pytest.approx(-0.015, abs=0.015)
    assert est.static_friction == pytest.approx(0.72, abs=0.02)
    assert report.rmse_calibrated < report.rmse_cad * 0.35

    # Upright J1 must lock scale=1.0 and angle_offset=0.0
    j1_samples = synthesize_demo_probe_samples(joint=1, num_points=9)
    j1_report = identify_joint_gravity(j1_samples)
    assert j1_report.model.scale == 1.0
    assert j1_report.model.angle_offset == 0.0
    assert j1_report.model.bias == 0.0
    assert j1_report.model.static_friction == pytest.approx(0.38, abs=0.02)

    yaml_path = tmp_path / 'gravity.yaml'
    arm_model = ArmGravityModel(arm_id='arm_1').with_joint(2, est)
    save_gravity_model(arm_model, yaml_path)
    restored = load_gravity_model(yaml_path)
    q_test = (0.0, 0.75, -1.45, 0.15, -0.10, 0.0)
    torques = restored.torques(q_test)
    cad = gravity_torques(q_test)
    assert torques[0] == pytest.approx(cad[0])
    assert torques[1] != pytest.approx(cad[1])

    # Inertia tensors and pose-dependent joint inertias scale proportionally without changing shape
    from piper_gravity.model import joint_inertias
    q_eff = (q_test[0], q_test[1] + est.angle_offset, *q_test[2:])
    base_inertias = joint_inertias(q_eff)
    scaled_inertias = restored.inertias(q_test)
    assert scaled_inertias[0] == pytest.approx(base_inertias[0])
    assert scaled_inertias[1] == pytest.approx(est.scale * base_inertias[1])
    tensors_base = ArmGravityModel(arm_id='arm_1').scaled_inertia_tensors()
    tensors_cal = restored.scaled_inertia_tensors()
    assert tensors_cal[1] == pytest.approx(est.scale * tensors_base[1])


def test_gravity_web_workbench(tmp_path):
    rclpy.init()
    web_node = GravityWorkbenchNode(config_file=default_config_path())
    server = create_http_server(web_node, host='127.0.0.1', port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base_url = f'http://127.0.0.1:{server.server_port}'
    try:
        html = urlopen(f'{base_url}/', timeout=3).read().decode('utf-8')
        assert '关节重力补偿与静摩擦标定工作台' in html

        req = Request(
            f'{base_url}/api/fit',
            data=json.dumps({'source': 'demo_all', 'arm_id': 'arm_1'}).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
            method='POST',
        )
        fit_resp = json.loads(urlopen(req, timeout=10).read().decode('utf-8'))
        assert fit_resp['ok'] is True
        assert set(fit_resp['joint_fits'].keys()) == {'1', '2', '3', '4', '5', '6'}
        arm = web_node.status_payload()['arms'][0]
        assert set(arm['static_friction']) == set(range(1, 7))
        assert arm['static_friction'][1] == pytest.approx(0.38, abs=0.02)
        assert arm['static_friction'][6] == pytest.approx(0.075, abs=0.02)

        # Only this queue's data belongs in the new fit, not the six-axis demo.
        runner = web_node.runners['/arm_4']
        model = replace(web_node.arm_models['arm_4'], added_mass_kg=0.1, added_com_m=(0, -0.06, 0.08))
        web_node.arm_models['arm_4'] = model
        runner.batch = composite_samples(model, {2: 1.08, 3: 0.95})
        runner.fit_output = str(tmp_path / 'arm_4.yaml')
        web_node._start_fit_locked('/arm_4', runner)
        runner.pending_future.result(timeout=5)
        web_node._tick_probe()
        assert runner.phase == 'completed'
        restored = load_gravity_model(runner.fit_output)
        assert restored.added_com_m == model.added_com_m
        assert set(restored.joints) == {2, 3}
        assert restored.joint(3).scale == pytest.approx(0.95, abs=0.002)

        # Starting arm_1 and arm_2 concurrently succeeds without blocking each other
        for ns in ('/arm_1', '/arm_2'):
            start_req = Request(
                f'{base_url}/api/probe/start',
                data=json.dumps({
                    'namespace': ns,
                    'joint': 2,
                    'q_min': 0.6,
                    'q_max': 1.2,
                    'num_points': 3,
                }).encode('utf-8'),
                headers={'Content-Type': 'application/json'},
                method='POST',
            )
            start_resp = json.loads(urlopen(start_req, timeout=3).read().decode('utf-8'))
            assert start_resp['ok'] is True
        status_resp = json.loads(urlopen(f'{base_url}/api/status', timeout=3).read().decode('utf-8'))
        assert status_resp['probes_by_ns']['/arm_1']['phase'] == 'waiting_feedback'
        assert status_resp['probes_by_ns']['/arm_2']['phase'] == 'waiting_feedback'
    finally:
        server.shutdown()
        server.server_close()
        web_node.destroy_node()
        rclpy.shutdown()
