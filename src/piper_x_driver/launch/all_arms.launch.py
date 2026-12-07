from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from piper_x_driver.configuration import default_config_path, FleetConfig


def _drivers(context):
    fleet = FleetConfig(LaunchConfiguration('config_file').perform(context))
    extra = {}
    if 'rate_hz' in context.launch_configurations:
        extra['rate_hz'] = float(LaunchConfiguration('rate_hz').perform(context))
    if 'telemetry_hz' in context.launch_configurations:
        extra['telemetry_hz'] = float(LaunchConfiguration('telemetry_hz').perform(context))
    if 'wrench_estimation_enabled' in context.launch_configurations:
        extra['wrench_estimation_enabled'] = LaunchConfiguration('wrench_estimation_enabled').perform(context).lower() in ('true', '1', 'yes')
    return [
        Node(
            package='piper_x_driver', executable='driver',
            namespace=arm.namespace, output='screen',
            parameters=[{
                'config_file': str(fleet.path),
                'arm_id': arm.id,
                **extra,
            }],
        ) for arm in fleet.arms
    ]


def _web_node(context):
    enabled = LaunchConfiguration('web').perform(context).strip().lower() in ('true', '1', 'yes')
    if not enabled:
        return []
    fleet = FleetConfig(LaunchConfiguration('config_file').perform(context))
    host = LaunchConfiguration('web_host').perform(context)
    port = LaunchConfiguration('web_port').perform(context)
    return [
        Node(
            package='piper_x_driver',
            executable='web',
            output='screen',
            arguments=['--config', str(fleet.path), '--host', host, '--port', port],
        )
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value=str(default_config_path())),
        DeclareLaunchArgument('rate_hz', default_value='200.0'),
        DeclareLaunchArgument('telemetry_hz', default_value='200.0'),
        DeclareLaunchArgument('wrench_estimation_enabled', default_value='false'),
        DeclareLaunchArgument('web', default_value='true'),
        DeclareLaunchArgument('web_host', default_value='0.0.0.0'),
        DeclareLaunchArgument('web_port', default_value='8094'),
        OpaqueFunction(function=_drivers),
        OpaqueFunction(function=_web_node),
    ])
