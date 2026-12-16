"""Keep the depth-to-laser scan horizontal when the ZED is not mounted level.

depthimage_to_laserscan builds the scan from the image rows around the camera_info principal point (cy).
If the camera is pitched, those rows are a tilted line through the room: with the nose up it passes over
cones and low walls further away and returns things outside the court; with the nose down it hits the floor.

This node republishes the depth camera_info with cy (and P[6]) moved to the horizon row, computed from the
pitch the ZED IMU measures against gravity:  row = cy + fy * tan(pitch_up).

  in : /zed/zed_node/depth/camera_info, /zed/zed_node/imu/data
  out: /scan_level/camera_info  (give this to depthimage_to_laserscan as depth_camera_info)

Parameters: pitch_deg (float, nose up positive; NaN = measure once with the IMU at start, default; keep the car
still for the first few seconds), max_pitch_deg (clamp).
"""
import math

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Imu


class ScanLevel(Node):
    def __init__(self):
        super().__init__('scan_level')
        self.fixed = float(self.declare_parameter('pitch_deg', float('nan')).value)
        self.max_pitch = math.radians(float(self.declare_parameter('max_pitch_deg', 20.0).value))
        self.pitch = None if math.isnan(self.fixed) else math.radians(self.fixed)
        self.last_log = None
        self.pub = self.create_publisher(CameraInfo, '/scan_level/camera_info', qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/zed/zed_node/depth/camera_info', self._on_info, qos_profile_sensor_data)
        self.imu_sub = None
        if self.pitch is None:
            # The mount does not move: measure once from ~2 s of IMU data at rest, then stop listening
            # (the IMU runs at 200 Hz and processing every sample costs real CPU on the Jetson).
            self.samples = []
            self.imu_sub = self.create_subscription(Imu, '/zed/zed_node/imu/data', self._on_imu,
                                                    qos_profile_sensor_data)
        else:
            self.get_logger().info('scan row levelled with fixed pitch %.1f deg (nose up +)' % self.fixed)

    def _on_imu(self, m):
        if self.imu_sub is None:          # already measured (a queued message after unsubscribing)
            return
        a = m.linear_acceleration
        g = math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z)
        if abs(g - 9.81) > 0.4:          # accelerating or bumping: not a clean gravity reading
            return
        self.samples.append(math.atan2(a.x, a.z))   # zed_imu_link: x forward, z up -> +x reading = nose up
        if len(self.samples) >= 400:
            s = sorted(self.samples)
            self.pitch = s[len(s) // 2]                # median: robust to a bump while measuring
            self.destroy_subscription(self.imu_sub)
            self.imu_sub = None
            self.get_logger().info('measured camera pitch %.1f deg (nose %s) from the IMU; holding it'
                                   % (abs(math.degrees(self.pitch)), 'up' if self.pitch > 0 else 'down'))

    def _on_info(self, m):
        if self.pitch is None:
            return                         # no IMU yet: publish nothing rather than a wrong row
        p = max(-self.max_pitch, min(self.max_pitch, self.pitch))
        fy = m.k[4]
        shift = fy * math.tan(p)
        cy = min(max(m.k[5] + shift, 10.0), m.height - 11.0)
        k = list(m.k); k[5] = cy; m.k = k
        pp = list(m.p); pp[6] = cy; m.p = pp
        self.pub.publish(m)
        now = self.get_clock().now().nanoseconds * 1e-9
        if self.last_log is None or now - self.last_log > 30.0:
            self.last_log = now
            self.get_logger().info('camera pitch %.1f deg (nose %s): scan uses image row %.0f instead of %.0f'
                                   % (abs(math.degrees(p)), 'up' if p > 0 else 'down', cy, cy - shift))


def main(args=None):
    rclpy.init(args=args)
    node = ScanLevel()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
