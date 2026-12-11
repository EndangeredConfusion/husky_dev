"""Transformer execution on the full Clearpath Husky in rpi_86_field. Simulation only.

Starts Gazebo + Husky spawned on the centre of start_cell, the Husky adapters and an
executor. Decisions come from one of:
  policy:=cpu       the Transformer policy worker on this machine's CPU (no NVIDIA GPU needed;
                    logits can differ slightly from the Jetson's) plus the coordinator.
                    Needs a CPU torch venv at policy_python (see bench/transformer_execution/README.md).
  policy:=cuda      the same with the GPU worker (Jetson).
  socket_path:=...  the coordinator only, talking to a worker started separately.
  (none)            nothing: drive it with husky_scripted_run.py.

executor:
  nav2      (default) Nav2 drives cell to cell continuously, avoiding obstacles with the
            lidar costmaps; training primitives are counted, not driven (nav2_executor).
            Nav2 runs in map = cell-table frame, anchored by gps_map_odom.
  primitive the stop-and-go primitive controller (sim_executor); Clearpath's Nav2 stays off.

    export ROS_DOMAIN_ID=74 ROS_LOCALHOST_ONLY=1 GZ_PARTITION=husky_transformer_stage67
    ros2 launch husky_transformer_bridge husky_sim.launch.py
    ros2 launch husky_transformer_bridge husky_sim.launch.py use_rviz:=true    # also RViz, map frame
    ros2 launch husky_transformer_bridge husky_sim.launch.py headless:=true policy:=cpu
    ros2 launch husky_transformer_bridge husky_sim.launch.py socket_path:=/tmp/run1/policy.sock

The rpi_86_field world frame is the field86 cell-table frame (origin cell (1,1), x east,
y north), so the spawn pose is also where Husky odometry starts in that frame.

grass_source (nav2 only):
  camera (default) grass_camera marks grass as the simulated ZED sees it; the rest is unknown.
  world  grass_mask draws all of it at startup from the world file (ground truth, for comparison).

Pose: Gazebo true pose -> sim_gps (NavSatFix + heading) -> gps_pose (EkfState) -> executor, the
real robot's GPS-to-cell-table conversion. Topics are under /transformer_sim/gps/, so they never
share names with the robot's.
"""
import os
import tempfile
import time

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription,
                            OpaqueFunction, TimerAction)
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import PathJoinSubstitution
from launch_ros.actions import Node, PushRosNamespace
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory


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
        launch_arguments={'use_nav2': 'false', 'world': arg('world'), 'headless': arg('headless'), 'record_path': arg('record_path'), 'use_rviz': arg('use_rviz'), 'namespace': ns,
                          # nav2: gps_map_odom publishes map (cell-table frame); odom drifts by metres.
                          'rviz_frame': 'map' if arg('executor') == 'nav2' else 'odom',
                          'x': str(x), 'y': str(y), 'yaw': str(yaw)}.items())

    def node(name, executable, **params):
        return Node(package='husky_transformer_bridge', executable=executable, name=name,
                    parameters=[params], output='screen')

    gps = '/transformer_sim/gps/'
    executor = arg('executor')
    if executor not in ('nav2', 'primitive'):
        raise ValueError("executor must be 'nav2' or 'primitive'")
    pose = [
        Node(package='husky_localization', executable='sim_gps', name='transformer_sim_gps', output='screen',
             parameters=[{'use_sim_time': True, 'pose_source': 'gazebo', 'gz_world': arg('world'), 'gz_model': ns + '/robot',
                          'gps_fix_topic': gps + 'fix', 'heading_topic': gps + 'heading',
                          'noise_std_m': float(arg('gps_noise_std_m'))}]),
        Node(package='husky_localization', executable='gps_pose', name='transformer_gps_pose', output='screen',
             parameters=[{'use_sim_time': True, 'gps_fix_topic': gps + 'fix', 'heading_topic': gps + 'heading',
                          'pose_topic': gps + 'local_pose'}]),
        node('transformer_husky_pose', 'husky_sim_adapter', mode='gps_pose', gps_pose_topic=gps + 'local_pose'),
    ]
    executor_params = dict(pose_frame='map', start_cell=cell, start_direction=int(arg('start_direction')),
                           reach_radius_m=float(arg('reach_radius_m')))
    actions = [
        sim,
        # Separate processes: losing the pose channel keeps the stop command path.
        node('transformer_husky_command', 'husky_sim_adapter', mode='command', namespace=ns),
        *pose,
    ]
    if executor == 'nav2':
        share = FindPackageShare('husky_transformer_bridge')
        grass_source = arg('grass_source')
        if grass_source == 'camera':
            grass = [Node(package='husky_transformer_bridge', executable='grass_camera', name='transformer_grass_camera',
                          parameters=[{'namespace': ns}], output='screen',
                          remappings=[('/tf', f'/{ns}/tf'), ('/tf_static', f'/{ns}/tf_static')])]
        elif grass_source == 'world':
            grass = [node('transformer_grass_mask', 'grass_mask', namespace=ns, world=arg('world'))]
        else:
            raise ValueError("grass_source must be 'camera' or 'world'")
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
            *grass,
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
    policy = arg('policy')
    if policy not in ('none', 'cpu', 'cuda'):
        raise ValueError("policy must be 'none', 'cpu' or 'cuda'")
    weights = [float(v) for v in arg('lambda_values').split(',')]
    if len(weights) != 4 or not all(0 <= v <= 10 for v in weights):
        raise ValueError('lambda_values requires four comma-separated weights in [0,10]')
    socket_path = arg('socket_path')
    if policy != 'none':
        if socket_path:
            raise ValueError('Give policy or socket_path, not both')
        # Fresh directory per launch: the worker refuses to replace an existing socket.
        socket_path = os.path.join(tempfile.mkdtemp(prefix='husky_policy_'), 'policy.sock')
        python = os.path.expanduser(arg('policy_python') or (
            '~/transformer_deployment/venv-cpu/bin/python' if policy == 'cpu' else '~/transformer_deployment/venv/bin/python'))
        model_dir = os.path.expanduser(arg('model_dir') or os.path.join(
            # <ws>/install/husky_transformer_bridge/share/husky_transformer_bridge -> <ws>/models/transformer
            get_package_share_directory('husky_transformer_bridge'), *['..']*4, 'models', 'transformer'))
        if not os.path.isfile(python):
            raise RuntimeError(f'No policy Python at {python}; set policy_python:=...')
        if not os.path.isfile(os.path.join(model_dir, 'model.pt')):
            raise RuntimeError(f'No model.pt in {os.path.normpath(model_dir)}; set model_dir:=...')
        actions.append(ExecuteProcess(
            cmd=[python, '-m', 'husky_transformer_policy.policy_worker', '--device', policy,
                 '--model-dir', os.path.normpath(model_dir), '--socket', socket_path],
            name='policy_worker', output='screen'))
    if socket_path:
        actions.append(TimerAction(period=float(arg('coordinator_delay')), actions=[
            node('transformer_sim_coordinator', 'sim_coordinator', socket_path=socket_path, lambda_values=weights,
                 max_decisions=int(arg('max_decisions')), csv_path=arg('csv_path'),
                 display_events_path=arg('display_events_path'),
                 rpc_timeout_s=5.0 if policy == 'cpu' else 1.0)]))
    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('lambda_values', default_value='7,2,2,2', description='Four fixed goal weights'),
        DeclareLaunchArgument('start_cell', default_value='4,3', description='Training grid cell "x,y"'),
        DeclareLaunchArgument('start_direction', default_value='0', description='0 right, 1 down, 2 left, 3 up'),
        DeclareLaunchArgument('yaw', default_value='0.0', description='Spawn heading, world frame (rad, 0 = east)'),
        DeclareLaunchArgument('namespace', default_value='a200_0000', description='Must match robot.yaml'),
        DeclareLaunchArgument('world', default_value='rpi_86_field', description='Must be in the cell-table frame'),
        DeclareLaunchArgument('executor', default_value='nav2', description="'nav2' or 'primitive' (see docstring)"),
        DeclareLaunchArgument('grass_source', default_value='camera',
                              description="'camera' (grass seen by the ZED so far) or 'world' (whole map from the world file)"),
        DeclareLaunchArgument('nav2_delay', default_value='15.0', description='Seconds before starting Nav2'),
        DeclareLaunchArgument('ground_truth', default_value='true', description='Bridge Gazebo true pose for checks'),
        DeclareLaunchArgument('gps_noise_std_m', default_value='0.0', description='Fake GPS noise, metres'),
        DeclareLaunchArgument('reach_radius_m', default_value='1.2',
                              description='Forward step counts as reached within this distance of the cell centre'),
        DeclareLaunchArgument('use_rviz', default_value='false', description='true = also open RViz'),
        DeclareLaunchArgument('headless', default_value='false', description='true = no Gazebo GUI (faster)'),
        DeclareLaunchArgument('record_path', default_value='',
                              description='New folder for a Gazebo state log (needs headless:=true)'),
        DeclareLaunchArgument('policy', default_value='none', description="'cpu', 'cuda' or 'none' (see docstring)"),
        DeclareLaunchArgument('policy_python', default_value='', description='Worker Python (default: the venv for policy)'),
        DeclareLaunchArgument('model_dir', default_value='', description='Default: <workspace>/models/transformer'),
        DeclareLaunchArgument('max_decisions', default_value='20', description='Decision cap (0 runs to episode end)'),
        DeclareLaunchArgument('socket_path', default_value='', description='Separately started worker socket; empty = none'),
        DeclareLaunchArgument('display_events_path', default_value='', description='Live demo event log'),
        DeclareLaunchArgument('csv_path', default_value=os.path.normpath(os.path.join(
            # <ws>/install/husky_transformer_bridge/share/husky_transformer_bridge -> <ws>/runs
            get_package_share_directory('husky_transformer_bridge'), *['..']*4, 'runs',
            time.strftime('decisions_%Y%m%d_%H%M%S.csv'))),
            description='One row per policy decision; empty = no file'),
        DeclareLaunchArgument('coordinator_delay', default_value='30.0', description='Seconds before the coordinator'),
        OpaqueFunction(function=setup),
    ])
