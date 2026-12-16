"""Bidirectional quasi-static decomposition and regularized gravity + static friction fitting."""

import csv
from dataclasses import dataclass, replace
import math
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
from piper_x_driver.gravity import ArmGravityModel, JointGravityModel, gravity_torques
from scipy.optimize import least_squares


@dataclass(frozen=True)
class ProbeSample:
    """One recorded sample from a bidirectional quasi-static probe or slow sweep."""

    t: float
    joint: int
    direction: int
    q_target: float
    q: float
    dq: float
    tau_meas: float
    tau_kp: float
    tau_gravity: float
    q_full: tuple[float, ...] = ()

    def selected_torque(self, source: str = 'auto') -> float:
        if source == 'kp_error':
            return self.tau_kp if abs(self.tau_kp) > 1e-9 else self.tau_meas
        if source == 'motor_torque':
            return self.tau_meas
        return self.tau_meas if abs(self.tau_kp) <= 1e-9 else self.tau_kp


@dataclass(frozen=True)
class GravityDecompositionResult:
    """Angle-aligned bidirectional half-sum (gravity) and half-difference (static friction)."""

    theta_grid: np.ndarray
    tau_pos: np.ndarray
    tau_neg: np.ndarray
    gravity_measured: np.ndarray
    gravity_cad: np.ndarray
    gravity_fitted: np.ndarray
    stiction_profile: np.ndarray


@dataclass(frozen=True)
class GravityIdentificationReport:
    """Identified joint gravity and static friction model with fit diagnostics."""

    joint: int
    model: JointGravityModel
    decomposition: GravityDecompositionResult
    rmse_cad: float
    rmse_calibrated: float
    static_friction_mean: float
    static_friction_p85: float
    gravity_initial: np.ndarray
    rmse_initial: float
    gravity_span: float
    gravity_optimized: bool


CSV_COLUMNS = (
    't', 'joint', 'direction', 'q_target', 'q', 'dq',
    'tau_meas', 'tau_kp', 'tau_gravity',
    'q1', 'q2', 'q3', 'q4', 'q5', 'q6',
)


def save_probe_samples_csv(samples: Iterable[ProbeSample], path: str | Path) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_COLUMNS)
        for s in samples:
            writer.writerow([
                f'{s.t:.6f}',
                int(s.joint),
                int(s.direction),
                f'{s.q_target:.8f}',
                f'{s.q:.8f}',
                f'{s.dq:.8f}',
                f'{s.tau_meas:.8f}',
                f'{s.tau_kp:.8f}',
                f'{s.tau_gravity:.8f}',
                *pose_columns(s),
            ])
    return target


def pose_columns(sample: ProbeSample) -> list[str]:
    # Do not turn a legacy single-axis sweep into a fictitious six-axis pose.
    return [f'{v:.8f}' for v in sample.q_full[:6]] if len(sample.q_full) >= 6 else [''] * 6


def load_probe_samples_csv(path: str | Path) -> list[ProbeSample]:
    source = Path(path)
    with source.open(encoding='utf-8', newline='') as stream:
        return parse_probe_samples_csv_reader(csv.DictReader(stream))


def parse_probe_samples_csv_reader(reader: csv.DictReader) -> list[ProbeSample]:
    rows: list[ProbeSample] = []
    for row in reader:
        if 'direction' in row and row['direction'] not in ('', None):
            direction = int(float(row['direction']))
        else:
            dq_des = float(row.get('dq_des', 0.0) or 0.0)
            if abs(dq_des) <= 1e-6:
                continue
            direction = 1 if dq_des > 0 else -1
        if direction == 0:
            continue
        q = float(row['q'])
        q_target = float(row.get('q_target') or row.get('q_des') or q)
        tau_meas = float(row['tau_meas'])
        tau_kp = float(row.get('tau_kp', 0.0) or 0.0)
        tau_gravity = float(row.get('tau_gravity', 0.0) or 0.0)
        q_full: tuple[float, ...] = ()
        if all(f'q{i}' in row and row[f'q{i}'] not in ('', None) for i in range(1, 7)):
            q_full = tuple(float(row[f'q{i}']) for i in range(1, 7))
        rows.append(ProbeSample(
            t=float(row['t']),
            joint=int(row['joint']),
            direction=1 if direction > 0 else -1,
            q_target=q_target,
            q=q,
            dq=float(row.get('dq', 0.0) or 0.0),
            tau_meas=tau_meas,
            tau_kp=tau_kp,
            tau_gravity=tau_gravity,
            q_full=q_full,
        ))
    return rows


def _interp_sorted(qs: Sequence[float], vs: Sequence[float], grid: np.ndarray) -> np.ndarray:
    pairs = sorted(zip(qs, vs), key=lambda p: p[0])
    q_arr = np.array([p[0] for p in pairs], dtype=float)
    v_arr = np.array([p[1] for p in pairs], dtype=float)
    uq, inv = np.unique(q_arr, return_inverse=True)
    if len(uq) != len(q_arr):
        acc = np.zeros_like(uq)
        cnt = np.zeros_like(uq)
        np.add.at(acc, inv, v_arr)
        np.add.at(cnt, inv, 1.0)
        v_arr = acc / cnt
        q_arr = uq
    return np.interp(grid, q_arr, v_arr)


def _extract_quasi_static_subsets(
    samples: Sequence[ProbeSample],
    trim_ratio: float = 0.08,
) -> tuple[list[ProbeSample], list[ProbeSample]]:
    """Extract positive-approach and negative-approach quasi-static samples."""
    if not samples:
        raise ValueError('No gravity probe samples provided')
    pos_all = [s for s in samples if s.direction > 0]
    neg_all = [s for s in samples if s.direction < 0]
    if not pos_all or not neg_all:
        raise ValueError('Both positive (+1) and negative (-1) approach samples are required')

    # If data comes from multi-speed sweeps, prefer the slowest quasi-static speed pass
    pos_settled = [s for s in pos_all if abs(s.dq) <= 0.15]
    neg_settled = [s for s in neg_all if abs(s.dq) <= 0.15]
    pos_use = pos_settled if len(pos_settled) >= 6 else pos_all
    neg_use = neg_settled if len(neg_settled) >= 6 else neg_all

    is_staircase_probe = all(abs(s.dq) <= 0.03 for s in samples)

    def trim_ends(seq: list[ProbeSample]) -> list[ProbeSample]:
        if is_staircase_probe or trim_ratio <= 0.0:
            return seq
        qs = [s.q for s in seq]
        lo, hi = min(qs), max(qs)
        span = hi - lo
        if span <= 1e-4 or len(seq) <= 16:
            return seq
        return [s for s in seq if lo + trim_ratio * span <= s.q <= hi - trim_ratio * span]

    return trim_ends(pos_use), trim_ends(neg_use)


def decompose_bidirectional_gravity(
    samples: Sequence[ProbeSample],
    *,
    torque_source: str = 'auto',
    trim_ratio: float = 0.08,
    grid_step: float = 0.005,
) -> GravityDecompositionResult:
    """Interpolate bidirectional approach torques onto a common angle grid and decouple gravity & Fs."""
    if grid_step <= 0 or not math.isfinite(grid_step):
        raise ValueError('grid_step must be finite and positive')
    pos_samples, neg_samples = _extract_quasi_static_subsets(samples, trim_ratio=trim_ratio)

    lo = max(min(s.q for s in pos_samples), min(s.q for s in neg_samples))
    hi = min(max(s.q for s in pos_samples), max(s.q for s in neg_samples))
    if hi - lo <= 2.0 * grid_step:
        raise ValueError(f'Insufficient bidirectional angular overlap [{lo:.4f}, {hi:.4f}] rad')

    theta_grid = np.linspace(lo, hi, math.ceil((hi - lo) / grid_step) + 1)
    tau_pos = _interp_sorted(
        [s.q for s in pos_samples],
        [s.selected_torque(torque_source) for s in pos_samples],
        theta_grid,
    )
    tau_neg = _interp_sorted(
        [s.q for s in neg_samples],
        [s.selected_torque(torque_source) for s in neg_samples],
        theta_grid,
    )
    cad_pos = _interp_sorted(
        [s.q for s in pos_samples],
        [s.tau_gravity for s in pos_samples],
        theta_grid,
    )
    cad_neg = _interp_sorted(
        [s.q for s in neg_samples],
        [s.tau_gravity for s in neg_samples],
        theta_grid,
    )
    gravity_cad = 0.5 * (cad_pos + cad_neg)
    gravity_measured = 0.5 * (tau_pos + tau_neg)
    stiction_profile = np.maximum(0.0, 0.5 * np.abs(tau_pos - tau_neg))

    return GravityDecompositionResult(
        theta_grid=theta_grid,
        tau_pos=tau_pos,
        tau_neg=tau_neg,
        gravity_measured=gravity_measured,
        gravity_cad=gravity_cad,
        gravity_fitted=gravity_cad.copy(),
        stiction_profile=stiction_profile,
    )


def _gravity_curve(
    samples: Sequence[ProbeSample], decomp: GravityDecompositionResult,
    trim_ratio: float, mass_kg: float, com_m: tuple[float, ...], prior: JointGravityModel,
) -> Callable[[np.ndarray], np.ndarray]:
    """Project the model onto the same bidirectional angle grid as the observations."""
    index = samples[0].joint - 1
    if not all(len(s.q_full) >= 6 for s in samples):
        # Legacy friction sweeps store applied gravity, not the unscaled CAD curve.
        recorded = (decomp.gravity_cad - prior.bias) / (prior.scale or 1.0)
        slope = np.gradient(recorded, decomp.theta_grid)
        return lambda offsets: recorded + slope * (offsets[index] - prior.angle_offset)

    directions = _extract_quasi_static_subsets(samples, trim_ratio)
    poses, inverse = np.unique(
        [s.q_full[:6] for group in directions for s in group], axis=0, return_inverse=True)
    indices = np.split(inverse.ravel(), [len(directions[0])])
    angles = [np.unique([s.q for s in group], return_inverse=True, return_counts=True)
              for group in directions]

    def curve(offsets: np.ndarray) -> np.ndarray:
        values = np.fromiter(
            (gravity_torques(q, mass_kg, com_m)[index] for q in poses + offsets),
            dtype=float, count=len(poses))
        prediction = np.zeros_like(decomp.theta_grid)
        for rows, (q, group, counts) in zip(indices, angles):
            means = np.bincount(group, weights=values[rows]) / counts
            prediction += 0.5 * np.interp(decomp.theta_grid, q, means)
        return prediction

    return curve


def _fit_weights(
    samples: Sequence[ProbeSample], theta: np.ndarray, error: np.ndarray,
) -> tuple[float, np.ndarray]:
    # Estimate scatter without treating the scale/offset trend as measurement noise.
    centered = theta - theta.mean()
    slope = (centered @ error) / (centered @ centered)
    sigma = max(0.05, float(np.std(error - slope * centered)))
    # Repeated feedback and denser interpolation do not add independent approaches.
    points = min(len({s.q_target for s in samples if s.direction == d}) for d in (-1, 1))
    weights = np.full(len(theta), min(points, 25) / (len(theta) - 1))
    weights[[0, -1]] *= 0.5
    return sigma, weights


def identify_arm_gravity(
    by_joint: dict[int, Sequence[ProbeSample]],
    current: ArmGravityModel,
    *,
    mass_kg: float | None = None,
    com_m: Sequence[float] | None = None,
    torque_source: str = 'auto',
    trim_ratio: float = 0.08,
    grid_step: float = 0.005,
) -> tuple[ArmGravityModel, dict[int, GravityIdentificationReport]]:
    """Jointly fit selected axes, keeping the current payload and all unprobed axes."""
    if not by_joint:
        raise ValueError('No gravity probe samples provided')
    body = current.effector_body(mass_kg, com_m)
    offsets = np.array([current.joint(j).angle_offset for j in range(1, 7)], dtype=float)
    decompositions = {}
    curves = {}
    initial = {}
    spans = {}
    weights = {}
    active = []
    updated = current
    for j, samples in sorted(by_joint.items()):
        if not samples or any(s.joint != j for s in samples):
            raise ValueError(f'Expected nonempty J{j} samples')
        prev = current.joint(j)
        d = decompose_bidirectional_gravity(
            samples, torque_source=torque_source, trim_ratio=trim_ratio, grid_step=grid_step)
        decompositions[j] = d
        curves[j] = _gravity_curve(samples, d, trim_ratio, body.mass_kg, body.com_m, prev)
        nominal = curves[j](offsets)
        initial[j] = prev.scale * nominal + prev.bias
        spans[j] = float(np.ptp(nominal))
        if j == 1:
            updated = updated.with_joint(j, JointGravityModel())
            continue
        if j == 6 and prev.scale == 0.0 and (
            current.calibrated_com_m is not None or (current.added_mass_kg and current.added_com_m is not None)
        ):
            # Old concentric-tool calibrations disabled J6 even for later eccentric tools.
            updated = updated.with_joint(j, replace(prev, scale=1.0))
        if spans[j] >= 0.15:
            active.append(j)
            weights[j] = _fit_weights(samples, d.theta_grid, initial[j] - d.gravity_measured)

    offsets = np.array([updated.joint(j).angle_offset for j in range(1, 7)], dtype=float)
    if active:
        indices = np.array(active) - 1
        start = np.array([(updated.joint(j).scale, offsets[j - 1]) for j in active]).ravel()

        def residuals(params: np.ndarray) -> np.ndarray:
            shifted = offsets.copy()
            shifted[indices] = params[1::2]
            errors = []
            for j, scale in zip(active, params[::2]):
                predicted = scale * curves[j](shifted) + current.joint(j).bias
                sigma, weight = weights[j]
                z = (predicted - decompositions[j].gravity_measured) / sigma
                # Apply soft_l1 before quadrature; keep the parameter prior quadratic.
                errors.append(z * np.sqrt(2 * weight / (1 + np.hypot(1, z))))
            prior = (params - start).reshape(-1, 2) / [0.25, 0.025]
            return np.concatenate([*errors, prior.ravel()])

        lower = np.minimum(start, np.tile([0.75, -0.025], len(active)))
        upper = np.maximum(start, np.tile([1.25, 0.025], len(active)))
        opt = least_squares(residuals, start, bounds=(lower, upper))
        if not opt.success:
            raise RuntimeError(f'Gravity fit failed: {opt.message}')
        candidate = opt.x.round(6)
        if np.linalg.norm(residuals(candidate)) < np.linalg.norm(residuals(start)):
            offsets[indices] = candidate[1::2]
            for j, (scale, angle) in zip(active, candidate.reshape(-1, 2)):
                updated = updated.with_joint(j, replace(
                    current.joint(j), scale=float(scale), angle_offset=float(angle)))

    reports = {}
    for j, d in decompositions.items():
        fs = float(np.mean(d.stiction_profile))
        joint = replace(updated.joint(j), static_friction=round(fs, 6))
        updated = updated.with_joint(j, joint)
        fitted = joint.scale * curves[j](offsets) + joint.bias
        reports[j] = GravityIdentificationReport(
            joint=j, model=joint, decomposition=replace(d, gravity_fitted=fitted),
            gravity_initial=initial[j],
            gravity_span=spans[j], gravity_optimized=j in active,
            rmse_initial=float(np.sqrt(np.mean((initial[j] - d.gravity_measured) ** 2))),
            rmse_cad=float(np.sqrt(np.mean((d.gravity_cad - d.gravity_measured) ** 2))),
            rmse_calibrated=float(np.sqrt(np.mean((fitted - d.gravity_measured) ** 2))),
            static_friction_mean=fs, static_friction_p85=float(np.percentile(d.stiction_profile, 85)),
        )
    return updated, reports


def identify_joint_gravity(
    samples: Sequence[ProbeSample],
    *,
    current: ArmGravityModel | None = None,
    torque_source: str = 'auto',
    trim_ratio: float = 0.08,
    grid_step: float = 0.005,
) -> GravityIdentificationReport:
    """Identify per-joint gravity calibration (scale, angle_offset, bias) and static friction Fs."""
    if not samples:
        raise ValueError('Cannot identify gravity from empty sample sequence')
    joints = {s.joint for s in samples}
    if len(joints) != 1:
        raise ValueError(f'Samples must belong to a single joint, got {sorted(joints)}')
    joint_idx = next(iter(joints))

    _, reports = identify_arm_gravity(
        {joint_idx: samples}, current or ArmGravityModel(), torque_source=torque_source,
        trim_ratio=trim_ratio, grid_step=grid_step)
    return reports[joint_idx]
