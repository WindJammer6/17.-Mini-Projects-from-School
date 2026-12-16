"""ZED odometry with the tracking glitches removed, as the odom -> base TF that AMCL uses.

On the car the ZED visual odometry sometimes jumps (2026-12-02: 76 steps faster than 1.5 m/s in one 3-minute lap,
up to 0.5 m in 0.07 s, once 9 m in 10 s). AMCL trusts each odometry step, so a jump throws it off. This node
replays the ZED odometry step by step (in the car's own frame) and drops any step the car cannot physically do.

  in : /zed/zed_node/odom (nav_msgs/Odometry)
  out: TF odom -> zed_camera_link (planar), /odom_filtered (nav_msgs/Odometry)
The ZED must not publish its own odom TF (robot.launch.py starts it with publish_tf:=false).

Parameters: max_speed_mps (1.5), max_yaw_rate_dps (170), odom_frame (odom), base_frame (zed_camera_link).
"""
import math

import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from tf2_ros import TransformBroadcaster


def _yaw(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class OdomFilter(Node):
    def __init__(self):
        super().__init__('odom_filter')
        self.max_v = float(self.declare_parameter('max_speed_mps', 1.5).value)
        self.max_w = math.radians(float(self.declare_parameter('max_yaw_rate_dps', 170.0).value))
        self.odom_frame = self.declare_parameter('odom_frame', 'odom').value
        self.base_frame = self.declare_parameter('base_frame', 'zed_camera_link').value
        self.prev = None                  # last raw (t, x, y, yaw)
        self.x = self.y = self.th = 0.0   # filtered pose
        self.rejected = 0
        self.accepted = 0
        self.last_report = None
        self.tfb = TransformBroadcaster(self)
        self.pub = self.create_publisher(Odometry, '/odom_filtered', 10)
        self.create_subscription(Odometry, '/zed/zed_node/odom', self._on_odom, qos_profile_sensor_data)

    def _on_odom(self, m):
        p = m.pose.pose
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        raw = (t, p.position.x, p.position.y, _yaw(p.orientation))
        if self.prev is None:
            self.prev = raw
            self.th = raw[3]              # keep the ZED's starting heading (0 at start)
            self.x, self.y = raw[1], raw[2]
        else:
            t0, x0, y0, th0 = self.prev
            dt = t - t0
            if dt <= 0.0:
                return
            # step in the car's frame at the previous raw pose
            dxw, dyw = raw[1] - x0, raw[2] - y0
            fwd = math.cos(th0) * dxw + math.sin(th0) * dyw
            left = -math.sin(th0) * dxw + math.cos(th0) * dyw
            dth = _wrap(raw[3] - th0)
            if math.hypot(fwd, left) / dt <= self.max_v and abs(dth) / dt <= self.max_w:
                self.x += math.cos(self.th) * fwd - math.sin(self.th) * left
                self.y += math.sin(self.th) * fwd + math.cos(self.th) * left
                self.th = _wrap(self.th + dth)
                self.accepted += 1
            else:
                self.rejected += 1        # glitch: the car stays where it was for this step
            self.prev = raw
        self._publish(m)
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.last_report is None or now - self.last_report > 30.0:
            self.last_report = now
            self.get_logger().info('odometry steps kept %d, dropped as glitches %d' % (self.accepted, self.rejected))

    def _publish(self, m):
        qz, qw = math.sin(self.th / 2.0), math.cos(self.th / 2.0)
        tf = TransformStamped()
        tf.header.stamp = m.header.stamp
        tf.header.frame_id = self.odom_frame
        tf.child_frame_id = self.base_frame
        tf.transform.translation.x, tf.transform.translation.y = self.x, self.y
        tf.transform.rotation.z, tf.transform.rotation.w = qz, qw
        self.tfb.sendTransform(tf)
        o = Odometry()
        o.header.stamp = m.header.stamp
        o.header.frame_id = self.odom_frame
        o.child_frame_id = self.base_frame
        o.pose.pose.position.x, o.pose.pose.position.y = self.x, self.y
        o.pose.pose.orientation.z, o.pose.pose.orientation.w = qz, qw
        o.twist = m.twist
        self.pub.publish(o)


def main(args=None):
    rclpy.init(args=args)
    node = OdomFilter()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
