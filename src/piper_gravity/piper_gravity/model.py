"""Resolve calibration inputs separately from the shared dynamics model."""

from dataclasses import replace
from pathlib import Path

from piper_x_driver.terminal import terminal_for_model

from piper_x_driver.gravity import (
    ArmGravityModel,
    JointGravityModel,
    gravity_torques,
    joint_inertias,
    load_gravity_model,
    save_gravity_model,
)


def calibration_model(
    current: ArmGravityModel, model: str, arm_id: str, config_dir: Path,
) -> ArmGravityModel:
    """Resolve the terminal once per fit, not on the control loop.

    A measured tool replaces all parts downstream of the sensor. Without a
    measurement use URDF plus any explicit attachment, never a stale snapshot.
    The saved model is self-contained and needs no sensor driver at runtime.
    """
    current = replace(current.for_effector(model), calibrated_mass_kg=None, calibrated_com_m=None)
    terminal = terminal_for_model(model)
    if terminal is None or 'wrench_sensor' not in terminal.components:
        return current
    try:
        from paxini_driver.configuration import calibrated_tool
    except ModuleNotFoundError as error:
        if error.name not in ('paxini_driver', 'paxini_driver.configuration'):
            raise
        return current

    tool = calibrated_tool(arm_id, config_dir / 'paxini_driver')
    if tool is None:
        return current
    # The sensor measures everything after its output face, including the gripper flange.
    mass, center = tool
    fixed = [terminal.components[name] for name in ('arm_sensor_flange', 'wrench_sensor')]
    total = mass + sum(part.mass_kg for part in fixed)
    com = tuple(
        (mass * x + sum(part.mass_kg * part.com_m[i] for part in fixed)) / total
        for i, x in enumerate(center))
    return replace(current, calibrated_mass_kg=total, calibrated_com_m=com)


__all__ = [
    'ArmGravityModel',
    'JointGravityModel',
    'calibration_model',
    'gravity_torques',
    'joint_inertias',
    'load_gravity_model',
    'save_gravity_model',
]
