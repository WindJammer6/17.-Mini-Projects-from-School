"""ros2 launch sar_perception perception.launch.py [debug_image:=true] [device:=auto|cuda|cpu]

Runs the team's model as trained: models/last.pt (detector), models/svm_final.npz (the team's svm_final.pkl,
converted), models/dinov2-small.
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('sar_perception')
    models = os.path.join(share, 'models')
    return LaunchDescription([
        DeclareLaunchArgument('debug_image', default_value='false'),
        DeclareLaunchArgument('device', default_value='auto'),
        DeclareLaunchArgument('use_sim_time', default_value='false'),
        Node(package='sar_perception', executable='perception_node', name='sar_perception', output='screen',
             parameters=[os.path.join(share, 'config', 'perception.yaml'), {
                 'detector_weights': os.path.join(models, 'last.pt'),
                 'svm_path': os.path.join(models, 'svm_final.npz'),
                 'dino_path': os.path.join(models, 'dinov2-small'),
                 'publish_debug_image': LaunchConfiguration('debug_image'),
                 'device': LaunchConfiguration('device'),
                 'use_sim_time': LaunchConfiguration('use_sim_time'),
             }]),
    ])
