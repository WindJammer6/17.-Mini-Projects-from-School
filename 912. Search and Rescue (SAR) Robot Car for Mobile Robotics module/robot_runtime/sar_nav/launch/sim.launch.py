"""PC test: fake car + map_server + AMCL + mission, no hardware.

  ros2 launch sar_nav sim.launch.py
  ros2 launch sar_nav sim.launch.py start_color:=blue rviz:=true
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Made-up target placements next to obstacles in the scanned map (for testing only)
# (2_12_2026 map; each sits on the free side of an obstacle)
DEFAULT_TARGETS = ['SAFE:-0.45:1.95', 'INJURED:-0.90:-3.12', 'HOSTAGE:1.40:1.30', 'THREAT:-1.40:-1.13']
DEFAULT_EXIT_SIGN = 'yellow:0.75:-2.70'


def generate_launch_description():
    share = get_package_share_directory('sar_nav')
    cfg = lambda n: os.path.join(share, 'config', n)  # noqa: E731
    map_yaml = os.path.join(share, 'maps', 'map.yaml')
    start_color = LaunchConfiguration('start_color')

    sim = Node(package='sar_nav', executable='fake_car_sim', name='fake_car_sim', output='screen',
               parameters=[{
                   'map_yaml': map_yaml,
                   'waypoints_file': cfg('waypoints.yaml'),
                   'start_color': start_color,
                   'start_yaw': 'wall',
                   'start_offset': [0.0, -0.12, 0.08],  # true pose error vs. the square, to exercise AMCL
                   'wheelbase_m': 0.27,          # the real car (mission.yaml), so the sim turns like it
                   'min_turn_radius_m': 0.49,
                   'targets': DEFAULT_TARGETS,
                   'exit_sign': LaunchConfiguration('exit_sign'),
                   'fake_snapshot_dir': LaunchConfiguration('fake_snapshot_dir'),
               }])
    localization = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'localization.launch.py')),
        launch_arguments={'map': map_yaml, 'base_frame': 'zed_camera_link', 'scan_topic': 'scan',
                          'start_color': start_color,
                          'start_camera_ahead_m': '0.0'}.items())   # sim car starts with its base frame on the centre
    mission = Node(package='sar_nav', executable='mission_node', name='sar_mission', output='screen',
                   parameters=[cfg('mission.yaml'), {
                       'waypoints_file': cfg('waypoints.yaml'),
                       'viewpoints_file': cfg('viewpoints_10.yaml'),
                       'plan_file': LaunchConfiguration('plan'),
                       'start_color': start_color,
                       'control_point_offset_m': 0.0,   # sim's base frame is the rear axle
                       'start_camera_ahead_m': 0.0,
                       'report_dir': os.path.expanduser('~/sar_reports/sim'),
                       'map_yaml': map_yaml,
                       'exit_when_done': True,
                       'time_limit_s': LaunchConfiguration('time_limit_s'),
                       'viewpoint_done_radius_m': LaunchConfiguration('done_radius'),
                   }])
    dashboard = Node(package='sar_nav', executable='dashboard', name='sar_dashboard', output='screen',
                     parameters=[{'port': LaunchConfiguration('dashboard_port'), 'axle_offset_m': 0.0,
                                  'waypoints_file': cfg('waypoints.yaml'),
                                  'viewpoints_file': cfg('viewpoints_10.yaml'),
                                  'report_dir': os.path.expanduser('~/sar_reports/sim')}],
                     condition=IfCondition(LaunchConfiguration('dashboard')))
    stop_all = RegisterEventHandler(OnProcessExit(target_action=mission, on_exit=[Shutdown(reason='mission done')]))
    rviz = Node(package='rviz2', executable='rviz2', name='rviz2', output='log',
                arguments=['-d', os.path.join(share, 'rviz', 'localization.rviz')],
                condition=IfCondition(LaunchConfiguration('rviz')))

    return LaunchDescription([
        DeclareLaunchArgument('start_color', default_value='red'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('fake_snapshot_dir', default_value=''),
        DeclareLaunchArgument('exit_sign', default_value=DEFAULT_EXIT_SIGN, description="'none' = no star anywhere"),
        DeclareLaunchArgument('time_limit_s', default_value='240.0'),
        DeclareLaunchArgument('done_radius', default_value='0.0',
                              description='viewpoint counts as done within this distance (0 = reach and dwell)'),
        DeclareLaunchArgument('plan', default_value='viewpoints',
                              description="lanes (default) = lawnmower lane route config/plans_lanes (tools/lane_route.py); viewpoints (or none) = the original planning: config/viewpoints.yaml + A*; "
                                          "auto = config/plans/plan_start_<start_color>.json (coverage planner); "
                                          "auto_real = config/plans_real/... (measured car); a path; or '' = use viewpoints"),
        DeclareLaunchArgument('dashboard', default_value='false'),
        DeclareLaunchArgument('dashboard_port', default_value='8080'),
        sim, localization, mission, rviz, dashboard, stop_all,
    ])
