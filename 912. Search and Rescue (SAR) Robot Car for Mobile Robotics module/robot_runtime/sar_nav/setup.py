from glob import glob
from setuptools import setup

package_name = 'sar_nav'

setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
        ('share/' + package_name + '/config/plans', glob('config/plans/*.json')),
        ('share/' + package_name + '/config/plans_real', glob('config/plans_real/*.json')),
        ('share/' + package_name + '/config/plans_lanes', glob('config/plans_lanes/*.json')),
        ('share/' + package_name + '/maps', glob('maps/*')),
        ('share/' + package_name + '/rviz', glob('rviz/*.rviz')),
        ('share/' + package_name + '/web', ['sar_nav/dashboard.html']),
    ],
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='team',
    maintainer_email='team@example.com',
    description='Search-and-rescue localization + mission for the ZED2 RC car',
    license='MIT',
    entry_points={
        'console_scripts': [
            'mission_node = sar_nav.mission_node:main',
            'fake_car_sim = sar_nav.fake_car_sim:main',
            'viewpoint_gen = sar_nav.viewpoint_gen:main',
            'pose_trail = sar_nav.pose_trail:main',
            'scan_level = sar_nav.scan_level:main',
            'odom_filter = sar_nav.odom_filter:main',
            'obstacle_scan = sar_nav.obstacle_scan:main',
            'scan_obstacles = sar_nav.scan_obstacles:main',
            'plan_viz = sar_nav.plan_viz:main',
            'make_report = sar_nav.report_writer:main',
            'dashboard = sar_nav.dashboard_node:main',
        ],
    },
)
