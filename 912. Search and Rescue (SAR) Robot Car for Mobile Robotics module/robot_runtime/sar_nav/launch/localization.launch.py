"""map_server + AMCL + lifecycle manager + travelled-path trail (Foxy and Humble).

start_color:=red|green|blue|yellow gives AMCL its initial pose on that square (heading from start_yaw in
config/mission.yaml, 'wall' by default), so localization works without the mission node or a
"2D Pose Estimate" click. Empty = no initial pose (set it in RViz, or the mission node sends it).
"""
import math
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from sar_nav.start_pose import camera_ahead_of_centre, mission_start_yaw, start_pose


def _amcl(context, share, params, model, sim_time):
    color = LaunchConfiguration('start_color').perform(context).strip()
    p = {'robot_model_type': model,
         'base_frame_id': LaunchConfiguration('base_frame').perform(context),
         'scan_topic': LaunchConfiguration('scan_topic').perform(context)}
    actions = []
    if color:
        mission_yaml = os.path.join(share, 'config', 'mission.yaml')
        # AMCL tracks the camera: with the car centred on the square the camera is ahead of the centre.
        # start_forward_m adds any extra distance the car itself sits forward of the centre.
        cam = LaunchConfiguration('start_camera_ahead_m').perform(context).strip().lower()
        cam = camera_ahead_of_centre(mission_yaml) if cam in ('', 'auto') else float(cam)
        fwd = cam + float(LaunchConfiguration('start_forward_m').perform(context))
        x, y, yaw = start_pose(os.path.join(share, 'config', 'waypoints.yaml'), color,
                               mission_start_yaw(mission_yaml), fwd)
        p.update({'set_initial_pose': True, 'always_reset_initial_pose': False,
                  'initial_pose.x': x, 'initial_pose.y': y, 'initial_pose.z': 0.0, 'initial_pose.yaw': yaw})
        actions.append(LogInfo(msg='AMCL initial pose: %s square, camera %.2f m ahead of its centre: (%.2f, %.2f), '
                                   'heading %.0f deg' % (color, fwd, x, y, math.degrees(yaw))))
    actions.append(Node(package='nav2_amcl', executable='amcl', name='amcl', output='screen',
                        parameters=[params, p, sim_time]))
    return actions


def generate_launch_description():
    share = get_package_share_directory('sar_nav')
    params = os.path.join(share, 'config', 'localization.yaml')
    distro = os.environ.get('ROS_DISTRO', 'foxy')
    model = 'differential' if distro in ('foxy', 'eloquent', 'dashing') else 'nav2_amcl::DifferentialMotionModel'

    map_yaml = LaunchConfiguration('map')
    sim_time = {'use_sim_time': LaunchConfiguration('use_sim_time')}

    return LaunchDescription([
        DeclareLaunchArgument('map', default_value=os.path.join(share, 'maps', 'map.yaml')),
        DeclareLaunchArgument('base_frame', default_value='zed_camera_link'),
        DeclareLaunchArgument('scan_topic', default_value='scan'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        DeclareLaunchArgument('start_color', default_value=''),
        DeclareLaunchArgument('start_forward_m', default_value='0.0',
                              description='how far the car sits forward of the square centre (0 = centred)'),
        DeclareLaunchArgument('start_camera_ahead_m', default_value='auto',
                              description='base frame ahead of the car middle; auto = from mission.yaml geometry'),
        Node(package='nav2_map_server', executable='map_server', name='map_server', output='screen',
             parameters=[params, {'yaml_filename': map_yaml}, sim_time]),
        OpaqueFunction(function=_amcl, args=[share, params, model, sim_time]),
        Node(package='sar_nav', executable='pose_trail', name='pose_trail', output='log',
             parameters=[sim_time]),
        Node(package='nav2_lifecycle_manager', executable='lifecycle_manager',
             name='lifecycle_manager_localization', output='screen', parameters=[params, sim_time]),
    ])
