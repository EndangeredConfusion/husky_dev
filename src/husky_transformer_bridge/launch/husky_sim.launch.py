"""Transformer execution on the full Clearpath Husky in rpi_86_field. Simulation only.

Starts Gazebo + Husky spawned on the centre of start_cell, the Husky adapters and an
executor. The policy worker runs separately (Jetson GPU); pass its socket to also start
the coordinator.

executor:
  nav2      (default) Nav2 drives cell to cell continuously, avoiding obstacles with the
            lidar costmaps; training primitives are counted, not driven (nav2_executor).
            Nav2 runs in map = cell-table frame, anchored by gps_map_odom. Needs pose_source gps.
  primitive the stop-and-go primitive controller (sim_executor); Clearpath's Nav2 stays off.

    export ROS_DOMAIN_ID=74 ROS_LOCALHOST_ONLY=1 GZ_PARTITION=husky_transformer_stage67
    ros2 launch husky_transformer_bridge husky_sim.launch.py
    ros2 launch husky_transformer_bridge husky_sim.launch.py use_rviz:=true    # also RViz, map frame
    ros2 launch husky_transformer_bridge husky_sim.launch.py socket_path:=/tmp/run1/policy.sock

The rpi_86_field world frame is the field86 cell-table frame (origin cell (1,1), x east,
y north), so the spawn pose is also where Husky odometry starts in that frame.

pose_source:
  gps  (default) Gazebo true pose -> sim_gps (NavSatFix + heading) -> gps_pose (EkfState)
       -> executor: the real robot's GPS-to-cell-table conversion, without odometry drift.
       Topics are under /transformer_sim/gps/, so they never share names with the robot's.
  odom <ns>/platform/odom/filtered placed at the spawn pose. Skid-steer odometry drifts,
       so this measures how far the executor gets without GPS.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription, OpaqueFunction, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.substitutions import FindPackageShare


def setup(context):
    if not 1 <= int(os.environ.get('ROS_DOMAIN_ID', '0')) <= 232 or \
            not os.environ.get('GZ_PARTITION', '').startswith('husky_transformer_stage67'):
        raise RuntimeError('Set an unused nonzero ROS_DOMAIN_ID and GZ_PARTITION=husky_transformer_stage67')
    from husky_rl.cell_table import CellTable, default_table_path

    arg = lambda name: context.launch_configurations[name]
    cell = [int(v) for v in arg('start_cell').split(',')]
    x, y = CellTable.load(default_table_path()).center(cell)
    yaw = float(arg('yaw'))
    ns = arg('namespace')
    sim = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(PathJoinSubstitution(
            [FindPackageShare('husky_bringup'), 'launch', 'sim.launch.py'])),
        launch_arguments={'use_nav2': 'false', 'world': arg('world'), 'headless': arg('headless'), 'use_rviz': arg('use_rviz'), 'namespace': ns,
                          # nav2: gps_map_odom publishes map (cell-table frame); odom drifts by metres.
                          'rviz_frame': 'map' if arg('executor') == 'nav2' else 'odom',
                          'x': str(x), 'y': str(y), 'yaw': str(yaw)}.items())

    def node(name, executable, **params):
        return Node(package='husky_transformer_bridge', executable=executable, name=name,
                    parameters=[params], output='screen')

    gps = '/transformer_sim/gps/'
    source = arg('pose_source')
    executor = arg('executor')
    if executor not in ('nav2', 'primitive'):
        raise ValueError("executor must be 'nav2' or 'primitive'")
    if executor == 'nav2' and source != 'gps':
        raise ValueError('executor nav2 needs pose_source gps (Nav2 runs in the GPS-anchored map frame)')
    if source == 'gps':
        pose = [
            Node(package='husky_localization', executable='sim_gps', name='transformer_sim_gps', output='screen',
                 parameters=[{'pose_source': 'gazebo', 'gz_world': arg('world'), 'gz_model': ns + '/robot',
                              'gps_fix_topic': gps + 'fix', 'heading_topic': gps + 'heading',
                              'noise_std_m': float(arg('gps_noise_std_m'))}]),
            Node(package='husky_localization', executable='gps_pose', name='transformer_gps_pose', output='screen',
                 parameters=[{'gps_fix_topic': gps + 'fix', 'heading_topic': gps + 'heading',
                              'pose_topic': gps + 'local_pose'}]),
            node('transformer_husky_pose', 'husky_sim_adapter', mode='gps_pose', gps_pose_topic=gps + 'local_pose'),
        ]
        origin = [0.0, 0.0, 0.0]  # gps_pose already reports cell-table metres
    elif source == 'odom':
        pose = [node('transformer_husky_pose', 'husky_sim_adapter', mode='pose', namespace=ns)]
        origin = [x, y, yaw]
    else:
        raise ValueError("pose_source must be 'gps' or 'odom'")
    executor_params = dict(pose_frame='map', start_cell=cell, start_direction=int(arg('start_direction')),
                           odom_origin=origin, reach_radius_m=float(arg('reach_radius_m')))
    actions = [
        sim,
        # Separate processes: losing the pose channel keeps the stop command path.
        node('transformer_husky_command', 'husky_sim_adapter', mode='command', namespace=ns),
        *pose,
    ]
    if executor == 'nav2':
        share = FindPackageShare('husky_transformer_bridge')
        nav2 = GroupAction([PushRosNamespace(ns), IncludeLaunchDescription(
            PythonLaunchDescriptionSource(PathJoinSubstitution(
                [FindPackageShare('nav2_bringup'), 'launch', 'navigation_launch.py'])),
            launch_arguments={'namespace': ns, 'use_sim_time': 'true', 'autostart': 'true',
                              'use_composition': 'False',
                              'params_file': PathJoinSubstitution([share, 'config', 'nav2_field86.yaml'])
                              }.items())])
        actions += [
            Node(package='husky_transformer_bridge', executable='gps_map_odom', name='transformer_gps_map_odom',
                 parameters=[{'namespace': ns, 'gps_pose_topic': gps + 'local_pose'}],
                 output='screen'),
            TimerAction(period=float(arg('nav2_delay')), actions=[nav2]),
            node('transformer_sim_executor', 'nav2_executor', namespace=ns, **executor_params),
        ]
    else:
        actions.append(node('transformer_sim_executor', 'sim_executor', **executor_params))
    if arg('ground_truth') == 'true':
        # Gazebo true pose on <ns>/ground_truth/pose, for checking runs (husky_scripted_run.py).
        actions.append(Node(package='ros_gz_bridge', executable='parameter_bridge', name='transformer_ground_truth',
                            arguments=[f'/model/{ns}/robot/pose@tf2_msgs/msg/TFMessage[gz.msgs.Pose_V'],
                            remappings=[(f'/model/{ns}/robot/pose', f'/{ns}/ground_truth/pose')], output='screen'))
    if arg('socket_path'):
        actions.append(TimerAction(period=float(arg('coordinator_delay')), actions=[
            node('transformer_sim_coordinator', 'sim_coordinator', socket_path=arg('socket_path'))]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('start_cell', default_value='4,3', description='Training grid cell "x,y"'),
        DeclareLaunchArgument('start_direction', default_value='0', description='0 right, 1 down, 2 left, 3 up'),
        DeclareLaunchArgument('yaw', default_value='0.0', description='Spawn heading, world frame (rad, 0 = east)'),
        DeclareLaunchArgument('namespace', default_value='a200_0000', description='Must match robot.yaml'),
        DeclareLaunchArgument('world', default_value='rpi_86_field', description='Must be in the cell-table frame'),
        DeclareLaunchArgument('executor', default_value='nav2', description="'nav2' or 'primitive' (see docstring)"),
        DeclareLaunchArgument('nav2_delay', default_value='15.0', description='Seconds before starting Nav2'),
        DeclareLaunchArgument('ground_truth', default_value='true', description='Bridge Gazebo true pose for checks'),
        DeclareLaunchArgument('pose_source', default_value='gps', description="'gps' or 'odom' (see docstring)"),
        DeclareLaunchArgument('gps_noise_std_m', default_value='0.0', description='Fake GPS noise, metres (gps only)'),
        DeclareLaunchArgument('reach_radius_m', default_value='1.2',
                              description='Forward step counts as reached within this distance of the cell centre'),
        DeclareLaunchArgument('use_rviz', default_value='false', description='true = also open RViz'),
        DeclareLaunchArgument('headless', default_value='false', description='true = no Gazebo GUI (faster)'),
        DeclareLaunchArgument('socket_path', default_value='', description='Policy worker socket; empty = no coordinator'),
        DeclareLaunchArgument('coordinator_delay', default_value='30.0', description='Seconds before the coordinator'),
        OpaqueFunction(function=setup),
    ])
