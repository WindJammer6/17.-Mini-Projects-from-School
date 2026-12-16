"""Save camera frames to disk (for checking the sim camera, or building a training set).

  ros2 run sar_perception save_frames --ros-args -p out_dir:=/tmp/frames -p period_s:=1.0
Saves PNGs from /zed/zed_node/rgb/image_rect_color every period_s seconds (max_frames, 0 = unlimited).
"""
import os
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
import numpy as np


class Saver(Node):
    def __init__(self):
        super().__init__('save_frames')
        self.declare_parameter('out_dir', os.path.expanduser('~/sar_frames'))
        self.declare_parameter('period_s', 1.0)
        self.declare_parameter('max_frames', 0)
        self.declare_parameter('topic', '/zed/zed_node/rgb/image_rect_color')
        self.out = self.get_parameter('out_dir').value
        os.makedirs(self.out, exist_ok=True)
        self.last = 0.0
        self.n = 0
        self.create_subscription(Image, self.get_parameter('topic').value, self._on_img, qos_profile_sensor_data)

    def _on_img(self, msg):
        now = time.time()
        if now - self.last < self.get_parameter('period_s').value:
            return
        mx = self.get_parameter('max_frames').value
        if mx and self.n >= mx:
            raise SystemExit(0)
        self.last = now
        ch = 4 if msg.encoding in ('rgba8', 'bgra8') else 3
        a = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
        a = a.reshape(msg.height, msg.width, ch)[:, :, :3]
        if msg.encoding.startswith('bgr'):
            a = a[:, :, ::-1]
        from PIL import Image as PImage
        path = os.path.join(self.out, 'frame_%05d.png' % self.n)
        PImage.fromarray(np.ascontiguousarray(a)).save(path)
        self.n += 1
        self.get_logger().info('saved %s' % path)


def main(args=None):
    rclpy.init(args=args)
    n = Saver()
    try:
        rclpy.spin(n)
    except (KeyboardInterrupt, SystemExit):
        pass
    n.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()


if __name__ == '__main__':
    main()
