"""Sim in one command: Gazebo + Husky, sensor bridge, Nav2 (odom frame), RViz.

Worlds are found in husky_bringup/worlds/ first, then Clearpath's own worlds.

    ros2 launch husky_bringup sim.launch.py
    ros2 launch husky_bringup sim.launch.py world:=warehouse use_rviz:=false
    ros2 launch husky_bringup sim.launch.py use_nav2:=false x:=19.01 y:=-11.84
"""
import os

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, IncludeLaunchDescription, OpaqueFunction,
                            SetEnvironmentVariable, TimerAction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    world = LaunchConfiguration('world')
    namespace = LaunchConfiguration('namespace')
    setup_path = LaunchConfiguration('setup_path')
    rviz = LaunchConfiguration('use_rviz')  # not 'rviz': Clearpath's spawn sets that one to false
    nav2_delay = LaunchConfiguration('nav2_delay')

    def clearpath(pkg, launch_file):
        return PythonLaunchDescriptionSource(PathJoinSubstitution([FindPackageShare(pkg), 'launch', launch_file]))

    # Gazebo with the world, then the Husky built from ~/clearpath/robot.yaml.
    # Calls Clearpath's two inner launch files directly (simulation.launch.py only accepts its own world names).
    # Clearpath's gz_sim.launch.py overwrites GZ_SIM_RESOURCE_PATH, so a world in husky_bringup/worlds is
    # passed to Gazebo as a full path (Clearpath adds '.sdf'). Other names fall through to Clearpath's worlds.
    # The spawn below still gets the bare name: it builds /world/<name>/... topics from it.
    # headless:=true runs only the Gazebo server, with the same resource path and clock bridge as
    # Clearpath's launch (which always opens the GUI). Without a GPU the GUI can take several cores
    # and drag the simulation well below real time.
    def gazebo(context):
        name = world.perform(context)
        ours = os.path.join(get_package_share_directory('husky_bringup'), 'worlds', name)
        world_arg = ours if os.path.isfile(ours + '.sdf') else name
        record = os.path.expanduser(LaunchConfiguration('record_path').perform(context))
        if record and os.path.exists(record):
            raise RuntimeError(f'record_path {record} already exists')
        if LaunchConfiguration('headless').perform(context) != 'true':
            if record:
                raise RuntimeError('record_path needs headless:=true')
            return [IncludeLaunchDescription(
                clearpath('clearpath_gz', 'gz_sim.launch.py'),
                launch_arguments={'world': world_arg, 'setup_path': setup_path}.items())]
        pkg_clearpath_gz = get_package_share_directory('clearpath_gz')
        shares = [os.path.join(p, 'share') for p in os.environ['AMENT_PREFIX_PATH'].split(':')]
        return [
            SetEnvironmentVariable('GZ_SIM_RESOURCE_PATH', ':'.join(
                [os.path.join(pkg_clearpath_gz, 'worlds'), os.path.join(pkg_clearpath_gz, 'meshes')] + shares)),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(PathJoinSubstitution(
                    [FindPackageShare('ros_gz_sim'), 'launch', 'gz_sim.launch.py'])),
                launch_arguments={'gz_args': world_arg + '.sdf -r -s -v 2' + (
                        f' --record-path {record} --record-period 0.05' if record else '')}.items()),
            Node(package='ros_gz_bridge', executable='parameter_bridge', name='clock_bridge', output='screen',
                 arguments=['/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock']),
        ]

    gz = OpaqueFunction(function=gazebo)
    spawn = IncludeLaunchDescription(
        clearpath('clearpath_gz', 'robot_spawn.launch.py'),
        launch_arguments={'use_sim_time': 'true', 'setup_path': setup_path, 'world': world, 'rviz': 'false',
                          'x': LaunchConfiguration('x'), 'y': LaunchConfiguration('y'), 'z': '0.3',
                          'yaw': LaunchConfiguration('yaw')}.items())

    # Gazebo -> ROS for our own sensors (RPLidar S2E, GPS antennas)
    bridge = Node(
        package='ros_gz_bridge', executable='parameter_bridge', name='husky_extras_bridge',
        parameters=[{'config_file': PathJoinSubstitution([FindPackageShare('husky_bringup'), 'config', 'gz_bridge.yaml']),
                     'use_sim_time': True}],
        output='screen')

    # Nav2: slam:=true gives a rolling global costmap (no SLAM map needed for the open field).
    # Delayed so the sim is up first; raise nav2_delay if your sim starts slowly.
    nav2 = TimerAction(period=nav2_delay, condition=IfCondition(LaunchConfiguration('use_nav2')), actions=[IncludeLaunchDescription(
        clearpath('clearpath_nav2_demos', 'nav2.launch.py'),
        launch_arguments={'setup_path': setup_path, 'use_sim_time': 'true', 'slam': 'true'}.items())])

    # RViz with our saved view (config/sim.rviz). Namespaced like Clearpath's view_navigation,
    # so the Nav2 panel, Nav2 Goal tool and relative topics work.
    rviz_node = Node(
        package='rviz2', executable='rviz2', name='rviz2', namespace=namespace,
        arguments=['-d', PathJoinSubstitution([FindPackageShare('husky_bringup'), 'config', 'sim.rviz']),
                   '-f', LaunchConfiguration('rviz_frame')],
        parameters=[{'use_sim_time': True}],
        remappings=[('/tf', 'tf'), ('/tf_static', 'tf_static'),
                    ('/goal_pose', 'goal_pose'), ('/clicked_point', 'clicked_point'),
                    ('/initialpose', 'initialpose')],
        condition=IfCondition(rviz),
        output='screen')

    return LaunchDescription([
        DeclareLaunchArgument('world', default_value='rpi_86_field'),
        DeclareLaunchArgument('namespace', default_value='a200_0000', description='Must match robot.yaml'),
        DeclareLaunchArgument('setup_path', default_value=os.path.expanduser('~/clearpath/')),
        DeclareLaunchArgument('use_rviz', default_value='true'),
        DeclareLaunchArgument('rviz_frame', default_value='odom',
                              description="RViz fixed frame; 'map' when something publishes map -> odom"),
        DeclareLaunchArgument('headless', default_value='false', description='true = Gazebo server only, no GUI'),
        DeclareLaunchArgument('record_path', default_value='',
                              description='New folder for a Gazebo state log (headless only); replay with gz sim --playback'),
        DeclareLaunchArgument('nav2_delay', default_value='20.0', description='Seconds to wait before starting Nav2'),
        DeclareLaunchArgument('use_nav2', default_value='true',
                              description='false for the Transformer executor, so Nav2 does not also drive cmd_vel'),
        DeclareLaunchArgument('x', default_value='0.0', description='Spawn position, world frame (m, east)'),
        DeclareLaunchArgument('y', default_value='0.0', description='Spawn position, world frame (m, north)'),
        DeclareLaunchArgument('yaw', default_value='0.0', description='Spawn heading, world frame (rad, 0 = east)'),
        gz, spawn, bridge, nav2, rviz_node,
    ])
