"""Travelled-path trail for RViz: records the AMCL pose and publishes it as arrows (PoseArray).

A new arrow is added each time the car has moved `min_dist_m` or turned `min_angle_deg` since the last one.
Topic out: /amcl_trail (geometry_msgs/PoseArray, frame map). Clear it with:
  ros2 topic pub --once /amcl_trail/clear std_msgs/Empty
"""
import math

import rclpy
from geometry_msgs.msg import PoseArray, PoseWithCovarianceStamped
from rclpy.node import Node
from std_msgs.msg import Empty


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class PoseTrail(Node):
    def __init__(self):
        super().__init__('pose_trail')
        self.min_dist = self.declare_parameter('min_dist_m', 0.10).value
        self.min_ang = math.radians(self.declare_parameter('min_angle_deg', 10.0).value)
        self.max_poses = self.declare_parameter('max_poses', 3000).value
        self.trail = PoseArray()
        self.trail.header.frame_id = 'map'
        self.pub = self.create_publisher(PoseArray, '/amcl_trail', 10)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self._on_pose, 10)
        self.create_subscription(Empty, '/amcl_trail/clear', self._on_clear, 10)
        self.create_timer(1.0, self._publish)  # republish so a late RViz still gets it

    def _on_pose(self, msg):
        p = msg.pose.pose
        if self.trail.poses:
            last = self.trail.poses[-1]
            d = math.hypot(p.position.x - last.position.x, p.position.y - last.position.y)
            da = abs(math.atan2(math.sin(_yaw(p.orientation) - _yaw(last.orientation)),
                                math.cos(_yaw(p.orientation) - _yaw(last.orientation))))
            if d < self.min_dist and da < self.min_ang:
                return
        self.trail.header.frame_id = msg.header.frame_id or 'map'
        self.trail.poses.append(p)
        if len(self.trail.poses) > self.max_poses:
            del self.trail.poses[0]
        self._publish()

    def _on_clear(self, _msg):
        self.trail.poses = []
        self._publish()

    def _publish(self):
        self.trail.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(self.trail)


def main(args=None):
    rclpy.init(args=args)
    node = PoseTrail()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
