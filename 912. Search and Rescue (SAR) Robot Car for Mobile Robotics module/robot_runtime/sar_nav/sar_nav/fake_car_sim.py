"""Kinematic stand-in for the real car, for testing on a PC.

Subscribes /cmd_vel and decodes it exactly like car_control_test (steering units, 3-step
throttle, stale throttle, ~0.9 s watchdog). Moves a bicycle model on the map, publishes
odom -> base TF (with drift), /odom, a ZED-like forward /scan ray-cast against the map, and
optionally fake perception messages for targets placed in the world.

Params of note:
  start_color / start_yaw / waypoints_file   same as the mission node
  speed_slow, speed_fast, speed_rev          m/s the car really does at throttle 104 / 105 / 96
  targets   list of "LABEL:x:y" strings (fake perception fires when one is in view within 3 m)
  exit_sign "color:x:y" (fake exit-sign detection)
"""
import json
import os
import math
import random
import time

import rclpy
import rclpy.time
from rclpy.node import Node
import yaml
from geometry_msgs.msg import Twist, TransformStamped, PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String, Int32
import tf2_ros

from sar_nav import car_model
from sar_nav.grid import load_map_yaml


def q_yaw(yaw):
    return 0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)


class FakeCar(Node):
    def __init__(self):
        super().__init__('fake_car_sim')
        p = self.declare_parameter
        p('map_yaml', '')
        p('waypoints_file', '')
        p('start_color', 'red')
        p('start_yaw', 'auto')
        p('start_offset', [0.0, 0.0, 0.0])   # true pose error vs. the waypoint (dx, dy, dyaw) to exercise AMCL
        p('base_frame', 'zed_camera_link')
        p('scan_frame', 'zed_left_camera_frame')
        p('publish_map_to_odom', False)       # True when running without AMCL
        p('wheelbase_m', 0.33)
        p('min_turn_radius_m', 1.0)
        p('speed_slow', 0.6)
        p('speed_fast', 1.0)
        p('speed_rev', 0.5)
        p('odom_scale_error', 0.03)
        p('odom_yaw_drift_deg_per_m', 1.0)
        p('scan_fov_deg', 100.0)
        p('scan_beams', 100)
        p('scan_range', [0.3, 8.0])
        # the simulated car's true body (slightly smaller than the mission's planning model, as it should be)
        p('body_front_m', 0.45)
        p('body_rear_m', 0.12)
        p('body_half_width_m', 0.14)
        p('targets', [''])
        p('exit_sign', '')
        p('perception_range_m', 3.0)
        p('perception_fov_deg', 70.0)
        p('fake_snapshot_dir', '')        # testing the report: <dir>/<LABEL>.jpg is sent as the board's snapshot
        p('rate_hz', 30.0)
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.gp = gp

        self.grid = load_map_yaml(gp('map_yaml'))
        with open(gp('waypoints_file')) as f:
            wps = {k.lower(): (float(v['x']), float(v['y'])) for k, v in yaml.safe_load(f)['waypoints'].items()}
        sx, sy = wps[gp('start_color').lower()]
        s = str(gp('start_yaw')).lower()
        if s == 'auto':
            cx = sum(v[0] for v in wps.values()) / len(wps)
            cy = sum(v[1] for v in wps.values()) / len(wps)
            yaw = math.atan2(cy - sy, cx - sx)
        elif s == 'wall':  # same rule as the mission node
            sc = gp('start_color').lower()
            others = sorted((math.hypot(v[0] - sx, v[1] - sy), v) for k, v in wps.items() if k != sc)
            tx, ty = others[len(others) // 2][1]
            yaw = math.atan2(ty - sy, tx - sx)
        else:
            yaw = float(s)
        off = gp('start_offset')
        self.x, self.y, self.th = sx + off[0], sy + off[1], yaw + off[2]
        # odom frame starts at the robot (like the ZED's odom)
        self.ox, self.oy, self.oth = 0.0, 0.0, 0.0
        self.geom = car_model.SteeringGeometry(gp('wheelbase_m'), gp('min_turn_radius_m'))

        self.throttle = 100
        self.units = 0
        self.since_cmd = 1e9
        self.bumps = 0
        self.in_contact = False
        self.hit_point = (0.0, 0.0)
        self.distance = 0.0
        self.targets = []
        for t in gp('targets'):
            if t:
                lab, x, y = t.split(':')
                self.targets.append((lab.upper(), float(x), float(y)))
        self.exit_sign = None
        if gp('exit_sign') and gp('exit_sign').lower() != 'none':
            c, x, y = gp('exit_sign').split(':')
            self.exit_sign = (c.lower(), float(x), float(y))
        self.reported = set()

        self.create_subscription(Twist, '/cmd_vel', self._on_cmd, 10)
        self.odom_pub = self.create_publisher(Odometry, '/odom', 10)
        self.scan_pub = self.create_publisher(LaserScan, '/scan', 10)
        self.truth_pub = self.create_publisher(PoseStamped, '/sim/ground_truth', 10)
        self.bump_pub = self.create_publisher(Int32, '/sim/bumps', 10)
        self.target_pub = self.create_publisher(String, '/perception/target', 10)
        self.exit_pub = self.create_publisher(String, '/perception/exit_color', 10)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.loc_errs = []
        self.tfb = tf2_ros.TransformBroadcaster(self)
        self.stfb = tf2_ros.StaticTransformBroadcaster(self)
        st = TransformStamped()
        st.header.stamp = self.get_clock().now().to_msg()
        st.header.frame_id = gp('base_frame')
        st.child_frame_id = gp('scan_frame')
        st.transform.rotation.w = 1.0
        self.stfb.sendTransform(st)

        self.dt = 1.0 / gp('rate_hz')
        self.last = time.time()
        self.k = 0
        self.create_timer(self.dt, self._step)
        self.get_logger().info('fake car at (%.2f, %.2f) yaw %.0f deg' % (self.x, self.y, math.degrees(self.th)))

    def _on_cmd(self, msg):
        self.throttle = car_model.throttle_from_linear(msg.linear.x, self.throttle)
        self.units = car_model.units_from_angular(msg.angular.z)
        self.since_cmd = 0.0

    def _blocked(self, x, y, th):
        """The car's body as a rectangle around the base frame (rear axle): body_rear_m behind it,
        body_front_m ahead, +-body_half_width_m sideways. True if any point of the body area (a 4 cm grid
        over the whole rectangle, so thin obstacles under the car count too) is on an occupied cell."""
        front, rear, half = self.gp('body_front_m'), self.gp('body_rear_m'), self.gp('body_half_width_m')
        c, s = math.cos(th), math.sin(th)
        n = max(int((front + rear) / 0.04), 1)
        m = max(int(2 * half / 0.04), 1)
        pts = [(-rear + (front + rear) * i / float(n), -half + 2 * half * j / float(m))
               for i in range(n + 1) for j in range(m + 1)]
        for bx, by in pts:
            ix, iy = self.grid.world_to_cell(x + bx * c - by * s, y + bx * s + by * c)
            if not self.grid.inside(ix, iy) or self.grid.occ[iy, ix] == 100:
                self.hit_point = (bx, by)
                return True
        return False

    def _step(self):
        now = time.time()
        dt = min(now - self.last, 0.1)
        self.last = now
        self.since_cmd += dt
        thr = 100 if self.since_cmd > 0.9 else self.throttle
        v = {104: self.gp('speed_slow'), 105: self.gp('speed_fast')}.get(thr, 0.0)
        if 85 <= thr <= 97:
            v = -self.gp('speed_rev')
        if self.units > car_model.STEER_UNITS_MAX or self.units < -car_model.STEER_UNITS_MAX:
            self.get_logger().warn('servo commanded past its end stop: %d units' % self.units, throttle_duration_sec=2.0)
        delta = self.geom.delta_for_units(self.units)
        w = v * math.tan(delta) / self.gp('wheelbase_m')
        nx = self.x + v * math.cos(self.th) * dt
        ny = self.y + v * math.sin(self.th) * dt
        if v != 0.0 and self._blocked(nx, ny, self.th + w * dt):
            if not self.in_contact:
                self.bumps += 1
                hx, hy = self.hit_point
                part = ('front' if hx > 0.3 else 'rear' if hx < 0.0 else 'middle') + (
                    ' left' if hy > 0.1 else ' right' if hy < -0.1 else '')
                self.get_logger().warn('BUMP #%d at (%.2f, %.2f) heading %.0f deg, %s, steering %d units, hit with the %s' % (
                    self.bumps, self.x, self.y, math.degrees(self.th), 'forward' if v > 0 else 'reversing', self.units, part))
            self.in_contact = True
            v = w = 0.0
        else:
            if v != 0.0:
                self.in_contact = False
            self.x, self.y = nx, ny
            self.th += w * dt
            self.distance += abs(v) * dt
        # odometry with scale error + yaw drift
        vo = v * (1.0 + self.gp('odom_scale_error'))
        wo = w + math.radians(self.gp('odom_yaw_drift_deg_per_m')) * abs(v)
        self.ox += vo * math.cos(self.oth) * dt
        self.oy += vo * math.sin(self.oth) * dt
        self.oth += wo * dt
        self._publish(now, v, w)

    def _publish(self, now, v, w):
        stamp = self.get_clock().now().to_msg()
        gp = self.gp
        t = TransformStamped()
        t.header.stamp = stamp
        t.header.frame_id = 'odom'
        t.child_frame_id = gp('base_frame')
        t.transform.translation.x, t.transform.translation.y = self.ox, self.oy
        t.transform.rotation.x, t.transform.rotation.y, t.transform.rotation.z, t.transform.rotation.w = q_yaw(self.oth)
        tfs = [t]
        if gp('publish_map_to_odom'):
            # map->odom so that map->base equals the true pose
            c, s = math.cos(self.th - self.oth), math.sin(self.th - self.oth)
            m = TransformStamped()
            m.header.stamp = stamp
            m.header.frame_id = 'map'
            m.child_frame_id = 'odom'
            m.transform.translation.x = self.x - (c * self.ox - s * self.oy)
            m.transform.translation.y = self.y - (s * self.ox + c * self.oy)
            m.transform.rotation.x, m.transform.rotation.y, m.transform.rotation.z, m.transform.rotation.w = q_yaw(self.th - self.oth)
            tfs.append(m)
        self.tfb.sendTransform(tfs)

        o = Odometry()
        o.header.stamp = stamp
        o.header.frame_id = 'odom'
        o.child_frame_id = gp('base_frame')
        o.pose.pose.position.x, o.pose.pose.position.y = self.ox, self.oy
        o.pose.pose.orientation.x, o.pose.pose.orientation.y, o.pose.pose.orientation.z, o.pose.pose.orientation.w = q_yaw(self.oth)
        o.twist.twist.linear.x, o.twist.twist.angular.z = v, w
        self.odom_pub.publish(o)

        self.k += 1
        if self.k % 3 == 0:
            self._publish_scan(stamp)
            ps = PoseStamped()
            ps.header.stamp = stamp
            ps.header.frame_id = 'map'
            ps.pose.position.x, ps.pose.position.y = self.x, self.y
            ps.pose.orientation.x, ps.pose.orientation.y, ps.pose.orientation.z, ps.pose.orientation.w = q_yaw(self.th)
            self.truth_pub.publish(ps)
            self.bump_pub.publish(Int32(data=self.bumps))
        if self.k % 10 == 0:
            self._fake_perception()
        if self.k % 60 == 0:
            self._check_localization()

    def _check_localization(self):
        try:
            t = self.tf_buffer.lookup_transform('map', self.gp('base_frame'), rclpy.time.Time())
        except Exception:  # noqa: BLE001
            return
        tr = t.transform
        e = math.hypot(tr.translation.x - self.x, tr.translation.y - self.y)
        yaw = math.atan2(2 * (tr.rotation.w * tr.rotation.z), 1 - 2 * tr.rotation.z ** 2)
        ey = abs(math.degrees(math.atan2(math.sin(yaw - self.th), math.cos(yaw - self.th))))
        self.loc_errs.append(e)
        self.get_logger().info('loc_err %.2f m %.1f deg (truth %.2f, %.2f)' % (e, ey, self.x, self.y))

    def _ray(self, ang, rmin, rmax):
        step = self.grid.res * 0.5
        r = rmin
        c, s = math.cos(ang), math.sin(ang)
        while r < rmax:
            ix, iy = self.grid.world_to_cell(self.x + r * c, self.y + r * s)
            if not self.grid.inside(ix, iy) or self.grid.occ[iy, ix] == -1:
                return float('inf')   # unscanned space: treat as open (no return)
            if self.grid.occ[iy, ix] == 100:
                return r
            r += step
        return float('inf')

    def _publish_scan(self, stamp):
        fov = math.radians(self.gp('scan_fov_deg'))
        n = int(self.gp('scan_beams'))
        rmin, rmax = self.gp('scan_range')
        msg = LaserScan()
        msg.header.stamp = stamp
        msg.header.frame_id = self.gp('scan_frame')
        msg.angle_min = -fov / 2
        msg.angle_max = fov / 2
        msg.angle_increment = fov / (n - 1)
        msg.range_min, msg.range_max = float(rmin), float(rmax)
        msg.scan_time = 0.1
        rng = []
        for i in range(n):
            r = self._ray(self.th + msg.angle_min + i * msg.angle_increment, rmin, rmax)
            rng.append(r + random.gauss(0, 0.015) if r != float('inf') else r)
        msg.ranges = rng
        self.scan_pub.publish(msg)

    def _visible(self, x, y):
        d = math.hypot(x - self.x, y - self.y)
        b = math.atan2(y - self.y, x - self.x) - self.th
        b = math.atan2(math.sin(b), math.cos(b))
        if d > self.gp('perception_range_m') or abs(b) > math.radians(self.gp('perception_fov_deg')) / 2:
            return None
        # line of sight: stop 0.35 m short (targets lean against obstacles)
        r = self._ray(math.atan2(y - self.y, x - self.x), 0.2, d)
        if r < d - 0.35:
            return None
        return d, b

    def _fake_perception(self):
        for lab, x, y in self.targets:
            vis = self._visible(x, y)
            if vis:
                d, b = vis
                m = {'label': lab, 'confidence': round(0.7 + random.random() * 0.25, 2),
                     'range_m': round(d + random.gauss(0, 0.1), 2), 'bearing_rad': round(b, 3)}
                snap = os.path.join(self.gp('fake_snapshot_dir'), lab + '.jpg') if self.gp('fake_snapshot_dir') else ''
                if snap and os.path.exists(snap):
                    m['snapshot'], m['box_h'] = snap, round(0.5 / max(d, 0.3), 3)
                self.target_pub.publish(String(data=json.dumps(m)))
                if lab not in self.reported:
                    self.reported.add(lab)
                    self.get_logger().info('fake perception sees %s' % lab)
        if self.exit_sign:
            c, x, y = self.exit_sign
            if self._visible(x, y):
                self.exit_pub.publish(String(data=c))


def main(args=None):
    rclpy.init(args=args)
    n = FakeCar()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    finally:
        le = n.loc_errs
        n.get_logger().info('sim end: bumps=%d distance=%.1f m loc_err mean=%.2f max=%.2f m' % (
            n.bumps, n.distance, sum(le) / len(le) if le else -1, max(le) if le else -1))
        n.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
