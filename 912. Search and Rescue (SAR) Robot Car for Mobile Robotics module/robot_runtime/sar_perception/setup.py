import os
from glob import glob
from setuptools import setup

package_name = 'sar_perception'


def tree(src):
    out = []
    for root, _, files in os.walk(src):
        if files:
            out.append((os.path.join('share', package_name, root), [os.path.join(root, f) for f in files]))
    return out


setup(
    name=package_name,
    version='0.1.0',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        ('share/' + package_name + '/launch', glob('launch/*.launch.py')),
        ('share/' + package_name + '/config', glob('config/*.yaml')),
    ] + tree('models'),
    install_requires=['setuptools'],
    zip_safe=True,
    maintainer='team',
    maintainer_email='team@example.com',
    description='Team CV pipeline as a ROS 2 node',
    license='MIT',
    entry_points={'console_scripts': [
        'perception_node = sar_perception.perception_node:main',
        'save_frames = sar_perception.save_frames:main',
    ]},
)
