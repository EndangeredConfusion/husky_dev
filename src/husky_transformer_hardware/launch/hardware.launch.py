"""Physical sensors -> validated state -> policy transactions; no motor adapter."""
from pathlib import Path
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def start(context):
    value = lambda k: str(Path(LaunchConfiguration(k).perform(context)).expanduser())
    if LaunchConfiguration('enable_controller').perform(context).lower() != 'false':
        raise ValueError('Only controller-disabled physical bench operation is implemented')
    config = value('config')
    socket = value('socket_path')
    return [
        ExecuteProcess(cmd=[value('gpu_python'), '-m', 'husky_transformer_policy.policy_worker',
                            '--model-dir', value('model_dir'), '--socket', socket], output='screen'),
        Node(package='husky_transformer_hardware', executable='hardware_state',
             namespace='transformer_hw', parameters=[config], output='screen'),
        Node(package='husky_transformer_hardware', executable='hardware_coordinator',
             namespace='transformer_hw', parameters=[config, {'socket_path': socket,
                                                             'enable_controller': False}], output='screen')]


def generate_launch_description():
    defaults = dict(enable_controller='false', gpu_python='~/transformer_deployment/venv/bin/python',
                    model_dir='~/husky_ws/models/transformer', socket_path='/tmp/husky_policy_hardware.sock',
                    config=get_package_share_directory('husky_transformer_hardware')+'/config/hardware.yaml')
    return LaunchDescription([DeclareLaunchArgument(k, default_value=v) for k, v in defaults.items()]
                             + [OpaqueFunction(function=start)])
