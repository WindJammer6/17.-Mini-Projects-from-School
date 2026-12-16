"""/scan with the court walls removed: only obstacles (and anything not on the map) are left.

/scan keeps the walls on purpose (AMCL matches them against the map). This node is for looking at / reacting to
the obstacles only: it puts each scan point on the map with the current map -> scan-frame TF (AMCL's pose) and
drops it if it lands within wall_margin_m of a WALL cell or outside the court.

Walls = occupied map cells within wall_band_m of the court's outer edge (the bounding box of the occupied cells).
So obstacles joined to a wall (the hook on the left wall) keep everything but their base.
If localization is off, points near the walls may be kept or dropped wrongly: this is only as good as AMCL.

  in : /scan, /map (transient local), TF map -> scan frame
  out: /scan_obstacles (same frame and beams as /scan; removed beams are inf)
"""
import math

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from rclpy.time import Time
from scipy import ndimage
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformListener


class ScanObstacles(Node):
    def __init__(self):
        super().__init__('scan_obstacles')
        p = self.declare_parameter
        self.band = float(p('wall_band_m', 0.45).value)
        self.margin = float(p('wall_margin_m', 0.20).value)
        self.map_frame = str(p('map_frame', 'map').value)
        # ZED depth reads far things short and noisy (2026-12-04: < 2 m 87% on the map, > 3.5 m 8%), so far points
        # show up as phantom obstacles mid-court: keep only what is close enough to trust.
        self.max_range = float(p('max_range_m', 3.5).value)
        self.ok_mask = None          # True where a point counts as an obstacle
        self.info = None
        self.tf = Buffer()
        self.tfl = TransformListener(self.tf, self)
        self.pub = self.create_publisher(LaserScan, '/scan_obstacles', qos_profile_sensor_data)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self._on_map, latched)
        self.create_subscription(LaserScan, '/scan', self._on_scan, qos_profile_sensor_data)
        self.warned = False

    def _on_map(self, m):
        g = np.array(m.data, dtype=np.int16).reshape(m.info.height, m.info.width)
        occ = g > 50
        res = m.info.resolution
        ys, xs = np.nonzero(occ)
        if len(xs) == 0:
            return
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        b = int(round(self.band / res))
        yy, xx = np.mgrid[0:g.shape[0], 0:g.shape[1]]
        inside = (xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
        near_edge = ~((xx >= x0 + b) & (xx <= x1 - b) & (yy >= y0 + b) & (yy <= y1 - b))
        wall = occ & inside & near_edge
        dist = ndimage.distance_transform_edt(~wall) * res
        mgn = int(round(self.margin / res))
        court = (xx >= x0 + mgn) & (xx <= x1 - mgn) & (yy >= y0 + mgn) & (yy <= y1 - mgn)
        self.ok_mask = court & (dist > self.margin)
        self.info = m.info
        self.get_logger().info('map %dx%d: walls = occupied cells within %.2f m of the court edge (%d cells); '
                               'points within %.2f m of them or outside the court are removed'
                               % (m.info.width, m.info.height, self.band, int(wall.sum()), self.margin))

    def _on_scan(self, s):
        if self.ok_mask is None:
            return
        try:
            t = self.tf.lookup_transform(self.map_frame, s.header.frame_id, Time.from_msg(s.header.stamp),
                                         timeout=Duration(seconds=0.05))
        except Exception as e:  # noqa: BLE001
            if not self.warned:
                self.get_logger().warn('no %s -> %s transform yet (%s): waiting for localization'
                                       % (self.map_frame, s.header.frame_id, type(e).__name__))
                self.warned = True
            return
        tr = t.transform.translation
        q = t.transform.rotation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        r = np.array(s.ranges, dtype=np.float32)
        a = s.angle_min + np.arange(len(r)) * s.angle_increment
        fin = np.isfinite(r) & (r <= self.max_range)
        X = tr.x + r * np.cos(a + yaw)
        Y = tr.y + r * np.sin(a + yaw)
        info = self.info
        ix = np.floor((X - info.origin.position.x) / info.resolution).astype(np.int64, copy=False)
        iy = np.floor((Y - info.origin.position.y) / info.resolution).astype(np.int64, copy=False)
        inb = fin & (ix >= 0) & (iy >= 0) & (ix < info.width) & (iy < info.height)
        keep = np.zeros(len(r), dtype=bool)
        keep[inb] = self.ok_mask[iy[inb], ix[inb]]
        out = LaserScan()
        out.header = s.header
        out.angle_min, out.angle_max, out.angle_increment = s.angle_min, s.angle_max, s.angle_increment
        out.time_increment, out.scan_time = s.time_increment, s.scan_time
        out.range_min, out.range_max = s.range_min, s.range_max
        out.ranges = np.where(keep, r, np.inf).astype(np.float32).tolist()
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = ScanObstacles()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
