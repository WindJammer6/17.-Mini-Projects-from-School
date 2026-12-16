"""Everything on the Jetson except car_control (start that the usual way, per the course manual).

  ros2 launch sar_nav robot.launch.py start_color:=red
  ros2 launch sar_nav robot.launch.py start_color:=red mission:=false   # localization only, to check AMCL
  ros2 launch sar_nav robot.launch.py perception:=false                 # without the CV model

Then press the controller's O button to hand control to /cmd_vel.
"""
import os

from ament_index_python.packages import PackageNotFoundError, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription, LogInfo
from launch.conditions import IfCondition, LaunchConfigurationEquals
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def _running_zed():
    """PIDs of zed_wrapper processes already running (a separate `ros2 launch zed_wrapper ...` grabs the camera and
    publishes its own map -> odom, which fights AMCL: the car's map pose jumps by metres)."""
    import subprocess
    try:
        out = subprocess.run(['pgrep', '-f', 'lib/zed_wrapper/zed_wrapper'], capture_output=True, text=True).stdout
    except Exception:  # noqa: BLE001
        return []
    return [p for p in out.split() if p.strip()]


def generate_launch_description():
    pids = _running_zed()
    import sys
    own_zed = 'zed:=false' not in [a.lower() for a in sys.argv]
    if pids and own_zed and os.environ.get('SAR_ALLOW_SECOND_ZED') != '1':
        raise RuntimeError('\n\n  Another ZED node is already running (pid %s).\n'
                           '  This launch starts its own ZED; two of them fight over the camera and the map pose.\n'
                           '  Stop it first (Ctrl+C in its terminal, or: kill %s), then launch again.\n'
                           % (' '.join(pids), ' '.join(pids)))
    share = get_package_share_directory('sar_nav')
    zed_launch = os.path.join(get_package_share_directory('zed_wrapper'), 'launch', 'zed_camera.launch.py')
    cfg = lambda n: os.path.join(share, 'config', n)  # noqa: E731

    # Python nodes buffer stdout under launch: without this their log lines only appear when they exit.
    unbuffered = {'PYTHONUNBUFFERED': '1'}

    start_color = LaunchConfiguration('start_color')
    map_yaml = LaunchConfiguration('map')
    viewpoints = LaunchConfiguration('viewpoints')

    zed = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(zed_launch),
        launch_arguments={
            'camera_model': 'zed2',
            'publish_map_tf': 'false',
            'publish_tf': 'false',   # odom_filter publishes odom -> zed_camera_link (ZED odometry minus its glitches)
            'ros_params_override_path': cfg('zed_override.yaml'),
        }.items(),
        condition=IfCondition(LaunchConfiguration('zed')))

    # depthimage_to_laserscan is the apt build (system image_geometry + OpenCV 4.2). ~/ros2_ws also builds
    # vision_opencv's image_geometry against OpenCV 4.5; if that copy is on LD_LIBRARY_PATH the node loads both
    # OpenCV versions and every scan comes out with NaN angles (no scan in RViz, AMCL never corrects).
    # So this node runs with the workspace image_geometry removed from its library path.
    d2s_lib_path = ':'.join(p for p in os.environ.get('LD_LIBRARY_PATH', '').split(':')
                            if p and not p.rstrip('/').endswith('/install/image_geometry/lib'))
    depth_to_scan = Node(
        package='depthimage_to_laserscan', executable='depthimage_to_laserscan_node',
        name='depthimage_to_laserscan', output='screen',
        additional_env={'LD_LIBRARY_PATH': d2s_lib_path},
        parameters=[cfg('depth_to_scan.yaml')],
        remappings=[('depth', '/zed/zed_node/depth/depth_registered'),
                    ('depth_camera_info', '/scan_level/camera_info'),
                    ('scan', '/scan')],
        condition=LaunchConfigurationEquals('scan_source', 'row'))

    odom_filter = Node(
        package='sar_nav', executable='odom_filter', name='odom_filter', output='screen', additional_env=unbuffered,
        condition=IfCondition(LaunchConfiguration('zed')))

    # The ZED on the car is pitched (about 6 deg nose up on 2026-12-02): scan_level moves the scan rows to the
    # horizon using the IMU, so the scan stays horizontal at camera height. scan_pitch_deg:=<deg> fixes it instead.
    scan_level = Node(
        package='sar_nav', executable='scan_level', name='scan_level', output='screen', additional_env=unbuffered,
        parameters=[{'pitch_deg': LaunchConfiguration('scan_pitch_deg')}],
        condition=LaunchConfigurationEquals('scan_source', 'row'))

    # Default scan: only points 4-40 cm above the floor (floor plane fitted from the depth image at start), so the
    # floor and the ceiling never show up and low obstacles are caught. scan_source:=row = the old one-row scan.
    obstacle_scan = Node(
        package='sar_nav', executable='obstacle_scan', name='obstacle_scan', output='screen', additional_env=unbuffered,
        condition=LaunchConfigurationEquals('scan_source', 'floor'))

    # /scan_obstacles: /scan minus the court walls (uses AMCL's pose), for viewing / reacting to obstacles only.
    scan_obstacles = Node(
        package='sar_nav', executable='scan_obstacles', name='scan_obstacles', output='screen',
        additional_env=unbuffered)

    localization = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(os.path.join(share, 'launch', 'localization.launch.py')),
        launch_arguments={'map': map_yaml, 'base_frame': 'zed_camera_link', 'scan_topic': 'scan',
                          'start_color': start_color,
                          'start_forward_m': LaunchConfiguration('start_forward_m')}.items())

    mission = Node(
        package='sar_nav', executable='mission_node', name='sar_mission', output='screen', additional_env=unbuffered,
        parameters=[cfg('mission.yaml'), {
            'waypoints_file': cfg('waypoints.yaml'),
            'viewpoints_file': viewpoints,
            'plan_file': LaunchConfiguration('plan'),
            'start_color': start_color,
            'start_forward_m': LaunchConfiguration('start_forward_m'),
            'auto_start': LaunchConfiguration('auto_start'),
            'map_yaml': map_yaml,
        }],
        condition=IfCondition(LaunchConfiguration('mission')))

    # draws the coverage plan (camera frame) on /plan/path and /plan/markers, to check localization against it
    plan_viz = Node(
        package='sar_nav', executable='plan_viz', name='plan_viz', output='screen', additional_env=unbuffered,
        parameters=[{'plan_file': LaunchConfiguration('plan'), 'start_color': start_color}],
        condition=IfCondition(LaunchConfiguration('plan_viz')))


    # live web dashboard: http://<car-ip>:8080 (read only)
    dashboard = Node(
        package='sar_nav', executable='dashboard', name='sar_dashboard', output='screen', additional_env=unbuffered,
        parameters=[{'port': LaunchConfiguration('dashboard_port'), 'waypoints_file': cfg('waypoints.yaml'),
                     'viewpoints_file': viewpoints}],
        condition=IfCondition(LaunchConfiguration('dashboard')))

    try:
        perception = IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(get_package_share_directory('sar_perception'), 'launch',
                                                       'perception.launch.py')),
            launch_arguments={'debug_image': LaunchConfiguration('debug_image')}.items(),
            condition=IfCondition(LaunchConfiguration('perception')))
    except PackageNotFoundError:
        perception = LogInfo(msg='sar_perception is not installed: running without the CV model',
                             condition=IfCondition(LaunchConfiguration('perception')))

    return LaunchDescription([
        DeclareLaunchArgument('start_color', default_value='red'),
        DeclareLaunchArgument('start_forward_m', default_value='0.0',
                              description='how far the car sits forward of the start square centre (0 = centred)'),
        DeclareLaunchArgument('map', default_value=os.path.join(share, 'maps', 'map.yaml')),
        DeclareLaunchArgument('viewpoints', default_value=cfg('viewpoints_10.yaml'),
                              description='viewpoints_10.yaml = 10 viewpoints (default, tools/choose_viewpoints.py); viewpoints_fast.yaml = the old 18; viewpoints.yaml = all 33'),
        DeclareLaunchArgument('plan', default_value='viewpoints',
                              description="lanes (default) = lawnmower lane route config/plans_lanes (tools/lane_route.py); viewpoints (or none) = the original planning: config/viewpoints.yaml + A*; "
                                          "auto = config/plans/plan_start_<start_color>.json (coverage planner); "
                                          "auto_real = config/plans_real/... (measured car); a path; or '' = use viewpoints"),
        DeclareLaunchArgument('plan_viz', default_value='false', description='draw the plan on /plan/path, /plan/markers'),
        DeclareLaunchArgument('zed', default_value='true'),
        DeclareLaunchArgument('scan_source', default_value='floor',
                              description='floor = obstacle_scan (points 4-40 cm above the fitted floor); '
                                          'row = depthimage_to_laserscan on one levelled image row'),
        DeclareLaunchArgument('scan_pitch_deg', default_value='.nan',
                              description='camera pitch in deg, nose up +; .nan = measure with the ZED IMU'),
        DeclareLaunchArgument('mission', default_value='true'),
        DeclareLaunchArgument('perception', default_value='true'),
        DeclareLaunchArgument('debug_image', default_value='false'),
        DeclareLaunchArgument('auto_start', default_value='true',
                              description='false = wait for: ros2 topic pub --once /mission/command std_msgs/String "{data: start}"'),
        DeclareLaunchArgument('dashboard', default_value='true', description='live web dashboard on dashboard_port'),
        DeclareLaunchArgument('dashboard_port', default_value='8080'),
        zed, odom_filter, scan_level, depth_to_scan, obstacle_scan, scan_obstacles, localization, perception, mission, plan_viz, dashboard,
    ])
