from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from piper_x_driver.configuration import default_config_path, FleetConfig


def _launch_nodes(context):
    config_file = LaunchConfiguration('config_file').perform(context)
    from insert.web import resolve_target_arm

    arm_id, namespace, _, _ = resolve_target_arm(
        FleetConfig(config_file),
        LaunchConfiguration('arm_id').perform(context),
        LaunchConfiguration('namespace').perform(context),
    )
    host = LaunchConfiguration('host').perform(context)
    port = LaunchConfiguration('port').perform(context)
    wrench_source = LaunchConfiguration('wrench_source').perform(context)
    vision_url = LaunchConfiguration('vision_url').perform(context).strip()
    camera_stream = LaunchConfiguration('camera_stream').perform(context).strip()
    start_driver = LaunchConfiguration('start_driver').perform(context).lower() in ('1', 'true', 'yes')

    nodes = []
    if start_driver:
        nodes.append(
            Node(
                package='piper_x_driver',
                executable='driver',
                namespace=namespace,
                output='screen',
                parameters=[{
                    'config_file': config_file,
                    'arm_id': arm_id,
                }],
            )
        )
    args = [
        '--config', config_file,
        '--arm', arm_id,
        '--namespace', namespace,
        '--host', host,
        '--port', port,
        '--wrench-source', wrench_source,
    ]
    if vision_url != 'saved':
        args.append(f'--vision-url={vision_url}')
    if camera_stream:
        args += ['--camera-stream', camera_stream]

    nodes.append(
        Node(
            package='vision_insert',
            executable='web',
            output='screen',
            arguments=args,
        )
    )
    return nodes


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('config_file', default_value=str(default_config_path())),
        DeclareLaunchArgument('arm_id', default_value=''),
        DeclareLaunchArgument('namespace', default_value=''),
        DeclareLaunchArgument('host', default_value='0.0.0.0'),
        DeclareLaunchArgument('port', default_value='8094'),
        DeclareLaunchArgument('wrench_source', default_value='paxini'),
        DeclareLaunchArgument('vision_url', default_value='saved',
                              description='Use the saved endpoint, or override it for this run (empty disables it).'),
        DeclareLaunchArgument('camera_stream', default_value=''),
        DeclareLaunchArgument('start_driver', default_value='false'),
        OpaqueFunction(function=_launch_nodes),
    ])
