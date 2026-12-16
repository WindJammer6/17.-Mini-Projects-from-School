"""Laser scan of obstacles only, from the ZED depth image: keeps points between min_height_m and max_height_m
above the FLOOR and drops the floor itself and anything higher (ceiling, lights, the upper walls).

Why: depthimage_to_laserscan uses one image row at camera height (~14 cm). The course obstacles are about that
tall, so that row skims their tops, and a 1 deg error in the measured camera pitch puts the row on the floor a
few metres out (2026-12-04: the floor showed up as scan points).

Floor geometry: camera_height_m (measured 0.14 m, 2026-12-02) and the camera pitch from the ZED IMU, measured once
at start (median of ~2 s at rest, like scan_level; keep the car still at start) or fixed with pitch_deg.
It is NOT fitted from the depth image: the court floor is glossy, and stereo depth on it is mostly reflections of
the walls and lights, which appear as points far BELOW the floor (2026-12-04: a plane fit found 9% inliers).
Those reflections have negative height here, so the min_height_m cut drops them too
(min_height_m is 6 cm because far mirror points near the horizon land at 0-4 cm).

Every frame: 3D point per pixel (image decimated by `step`), height above the floor, keep the band, project onto
the floor, and per angle bin keep the nearest range -> sensor_msgs/LaserScan. Walls are kept on purpose: AMCL
matches them against the map.

  in : /zed/zed_node/depth/depth_registered (32FC1, metres), /zed/zed_node/depth/camera_info,
       /zed/zed_node/imu/data (only at start, when pitch_deg is NaN)
  out: /scan  (frame `output_frame`, x forward / y left, angle + = left)
"""
import math
import os

# One thread for numpy: its default BLAS threads busy-wait on every core and starved the ZED (2026-12-04: 276% CPU).
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import CameraInfo, Image, Imu, LaserScan  # noqa: E402


class ObstacleScan(Node):
    def __init__(self):
        super().__init__('obstacle_scan')
        p = self.declare_parameter
        self.min_h = float(p('min_height_m', 0.06).value)      # above floor noise; mirror images near the horizon
        # sit at 0-4 cm far away (2026-12-04), obstacles are ~14 cm+
        self.max_h = float(p('max_height_m', 0.40).value)      # below ceiling / upper walls
        self.rmin = float(p('range_min', 0.3).value)
        self.rmax = float(p('range_max', 8.0).value)
        self.step = int(p('step', 4).value)                     # pixel decimation
        self.res = math.radians(float(p('angle_increment_deg', 0.5).value))
        self.frame = str(p('output_frame', 'zed_left_camera_frame').value)
        self.min_period = 1.0 / float(p('max_rate_hz', 8.0).value)   # skip frames above this rate (CPU)
        self.height = float(p('camera_height_m', 0.14).value)
        fixed = float(p('pitch_deg', float('nan')).value)       # nose up +; NaN = measure with the IMU
        self.K = None
        self.rays = None
        self.last_t = None
        self.plane = None            # (n, d): height(p) = n.p + d, n = unit "up" in the optical frame
        self.samples = []
        self.imu_sub = None
        self.pub = self.create_publisher(LaserScan, '/scan', qos_profile_sensor_data)
        self.create_subscription(CameraInfo, '/zed/zed_node/depth/camera_info', self._on_info, qos_profile_sensor_data)
        self.create_subscription(Image, '/zed/zed_node/depth/depth_registered', self._on_depth, qos_profile_sensor_data)
        if math.isnan(fixed):
            self.imu_sub = self.create_subscription(Imu, '/zed/zed_node/imu/data', self._on_imu,
                                                    qos_profile_sensor_data)
        else:
            self._set_pitch(math.radians(fixed), 'fixed')

    def _set_pitch(self, pitch, how):
        # optical frame: x right, y down, z forward. Nose up by `pitch`: world up = (0, -cos p, sin p).
        n = np.array([0.0, -math.cos(pitch), math.sin(pitch)])
        self.plane = (n, self.height)
        self.get_logger().info('camera pitch %.1f deg nose %s (%s), height %.2f m: scan keeps %.2f-%.2f m above '
                               'the floor' % (abs(math.degrees(pitch)), 'up' if pitch > 0 else 'down', how,
                                              self.height, self.min_h, self.max_h))

    def _on_imu(self, m):
        if self.imu_sub is None:
            return
        a = m.linear_acceleration
        g = math.sqrt(a.x * a.x + a.y * a.y + a.z * a.z)
        if abs(g - 9.81) > 0.4:          # moving or bumped: not a clean gravity reading
            return
        self.samples.append(math.atan2(a.x, a.z))   # zed_imu_link: x forward, z up -> +x reading = nose up
        if len(self.samples) >= 400:
            s = sorted(self.samples)
            self.destroy_subscription(self.imu_sub)
            self.imu_sub = None
            self._set_pitch(s[len(s) // 2], 'IMU, car at rest')

    def _on_info(self, m):
        if self.K is None or m.width != self.K[4]:
            self.K = (m.k[0], m.k[4], m.k[2], m.k[5], m.width, m.height)
            self.rays = None

    def _points(self, depth):
        fx, fy, cx, cy, w, h = self.K
        s = self.step
        z = depth[::s, ::s]
        if self.rays is None or self.rays[0].shape != z.shape:
            v, u = np.mgrid[0:depth.shape[0]:s, 0:depth.shape[1]:s]
            self.rays = ((u - cx) / fx, (v - cy) / fy)
        rx, ry = self.rays
        ok = np.isfinite(z) & (z > self.rmin) & (z < self.rmax)
        z = z[ok]
        return np.stack([rx[ok] * z, ry[ok] * z, z], 1)

    def scan_from_depth(self, depth):
        """(angle_min, ranges) for one depth image; ranges are inf where no obstacle."""
        n, d = self.plane
        pts = self._points(depth)
        hgt = pts @ n + d
        P = pts[(hgt > self.min_h) & (hgt < self.max_h)]
        # floor-aligned axes: forward = optical z projected on the floor, left = up x forward
        fwd = np.array([0.0, 0.0, 1.0]) - n * n[2]
        fwd /= np.linalg.norm(fwd)
        left = np.cross(n, fwd)
        f = P @ fwd
        l = P @ left
        r = np.hypot(f, l)
        a = np.arctan2(l, f)
        fx, _, cx, _, w, _ = self.K
        amin = -math.atan2(w - cx, fx)
        amax = math.atan2(cx, fx)
        nb = int((amax - amin) / self.res) + 1
        ranges = np.full(nb, np.inf, dtype=np.float32)
        b = ((a - amin) / self.res).astype(int)
        ok = (b >= 0) & (b < nb) & (r >= self.rmin) & (r <= self.rmax) & (f > 0)
        np.minimum.at(ranges, b[ok], r[ok].astype(np.float32))
        return amin, ranges

    def _on_depth(self, m):
        if self.K is None or self.plane is None or m.encoding != '32FC1':
            return
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if self.last_t is not None and 0.0 <= t - self.last_t < self.min_period:
            return
        self.last_t = t
        depth = np.frombuffer(m.data, dtype=np.float32).reshape(m.height, m.width)
        amin, ranges = self.scan_from_depth(depth)
        s = LaserScan()
        s.header.stamp = m.header.stamp
        s.header.frame_id = self.frame
        s.angle_min = amin
        s.angle_max = amin + (len(ranges) - 1) * self.res
        s.angle_increment = self.res
        s.scan_time = 0.066
        s.range_min = self.rmin
        s.range_max = self.rmax
        s.ranges = ranges.tolist()
        self.pub.publish(s)


def main(args=None):
    rclpy.init(args=args)
    node = ObstacleScan()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
