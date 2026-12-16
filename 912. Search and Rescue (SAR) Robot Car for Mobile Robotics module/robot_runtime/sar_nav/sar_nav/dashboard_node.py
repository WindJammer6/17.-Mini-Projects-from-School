"""Live mission dashboard: a small web server on the car. Open http://<car-ip>:8080 in a laptop browser.

Shows the map with the car (localisation + uncertainty), the laser scan, driven trail, planned path, viewpoints,
exit squares and found boards; the mission clock and the 9-min exit switch; the star / exit colour; the list of
boards found (with their snapshots); the camera (perception's annotated frames); the mission log; and health
(AMCL uncertainty, topic rates, CPU load and temperature).

Read only: it subscribes and serves, it never commands the car. Light on purpose (pure Python + one PNG of the
map); the browser polls /state.json twice a second.
"""
import json
import math
import os
import re
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import rclpy
import tf2_ros
import yaml
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from nav_msgs.msg import OccupancyGrid, Path
from rcl_interfaces.msg import Log
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, LaserScan
from std_msgs.msg import String

HERE = os.path.dirname(os.path.abspath(__file__))
try:
    from ament_index_python.packages import get_package_share_directory
    _w = os.path.join(get_package_share_directory('sar_nav'), 'web')
    if os.path.exists(os.path.join(_w, 'dashboard.html')):
        HERE = _w
except Exception:  # noqa: BLE001
    pass


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Rate:
    """Messages per second over the last few seconds."""

    def __init__(self, window=5.0):
        self.t = deque()
        self.window = window

    def tick(self):
        now = time.time()
        self.t.append(now)
        while self.t and now - self.t[0] > self.window:
            self.t.popleft()

    def hz(self):
        now = time.time()
        while self.t and now - self.t[0] > self.window:
            self.t.popleft()
        return round(len(self.t) / self.window, 1)


class Dashboard(Node):
    def __init__(self):
        super().__init__('sar_dashboard')
        p = self.declare_parameter
        p('port', 8080)
        p('map_frame', 'map')
        p('base_frame', 'zed_camera_link')
        p('axle_offset_m', 0.32)          # rear axle is this far behind base_frame (mission control_point_offset_m)
        p('waypoints_file', '')
        p('viewpoints_file', '')
        p('cmd_vel_topic', '/cmd_vel')
        p('scan_topic', '/scan')
        p('report_dir', os.path.expanduser('~/sar_reports'))
        p('log_nodes', ['sar_mission', 'sar_perception', 'amcl'])
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.gp = gp
        self.map_frame, self.base_frame = gp('map_frame'), gp('base_frame')
        self.report_root = os.path.realpath(gp('report_dir'))
        self.lock = threading.Lock()

        self.map_png = None
        self.map_meta = None
        self.pose = None                  # x, y, yaw of the rear axle in map
        self.cov = None
        self.amcl_t = None
        self.trail = deque(maxlen=4000)
        self.scan = None
        self.scan_xy = []
        self.path = []
        self.report = {}
        self.state = ''
        self.star = None                  # (colour, wall time)
        self.star_count = {}
        self.tracks = []
        self.tracks_t = 0.0
        self.cam = None
        self.cam_t = 0.0
        self.cmd = (0.0, 0.0, 0.0)        # linear, angular, time
        self.log = deque(maxlen=150)
        self.log_seq = 0
        self.rates = {k: Rate() for k in ('scan', 'amcl', 'camera', 'tracks', 'cmd_vel')}
        self.speed = 0.0
        self._last_pose_t = None
        self.static = self._load_static()

        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                             reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(OccupancyGrid, '/map', self._on_map, latched)
        self.create_subscription(PoseWithCovarianceStamped, '/amcl_pose', self._on_amcl, 10)
        self.create_subscription(LaserScan, gp('scan_topic'), self._on_scan, qos_profile_sensor_data)
        self.create_subscription(Path, '/mission/path', self._on_path, latched)
        self.create_subscription(String, '/mission/report', self._on_report, latched)
        self.create_subscription(String, '/mission/state', self._on_state, 10)
        self.create_subscription(String, '/perception/exit_color', self._on_star, 10)
        self.create_subscription(String, '/perception/tracks', self._on_tracks, 10)
        self.create_subscription(CompressedImage, '/perception/preview', self._on_cam, qos_profile_sensor_data)
        self.create_subscription(Twist, gp('cmd_vel_topic'), self._on_cmd, 10)
        self.create_subscription(Log, '/rosout', self._on_log, QoSProfile(depth=200))

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.create_timer(0.2, self._update_pose)

        port = int(gp('port'))
        handler = make_handler(self)
        self.httpd = ThreadingHTTPServer(('0.0.0.0', port), handler)
        self.httpd.daemon_threads = True
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.get_logger().info('dashboard on http://<this computer>:%d  (addresses: %s)' % (port, ', '.join(local_ips())))

    # ------------------------------------------------------------------ static files
    def _load_static(self):
        out = {'waypoints': {}, 'viewpoints': [], 'obstacles': []}
        try:
            d = yaml.safe_load(open(self.gp('waypoints_file'))) or {}
            for k, v in (d.get('waypoints') or {}).items():
                out['waypoints'][k] = {'x': v['x'], 'y': v['y'], 'size': v.get('square_size_m', [0.9, 0.9])}
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn('no waypoints: %r' % (e,))
        try:
            d = yaml.safe_load(open(self.gp('viewpoints_file'))) or {}
            out['viewpoints'] = [{'id': v['id'], 'x': v['x'], 'y': v['y'], 'yaw': v.get('yaw', 0.0)}
                                 for v in d.get('viewpoints') or []]
            out['obstacles'] = d.get('obstacles') or []
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn('no viewpoints: %r' % (e,))
        return out

    # ------------------------------------------------------------------ callbacks
    def _on_map(self, msg):
        import cv2
        w, h = msg.info.width, msg.info.height
        g = np.array(msg.data, dtype=np.int16).reshape(h, w)
        img = np.full((h, w, 3), (25, 21, 18), np.uint8)           # unknown (BGR, dark theme)
        img[(g >= 0) & (g < 50)] = (52, 44, 38)                    # free
        img[g >= 50] = (225, 220, 214)                             # occupied: walls / obstacles
        img = np.ascontiguousarray(img[::-1])                      # image row 0 = top = max y
        ok, buf = cv2.imencode('.png', img)
        o = msg.info.origin
        with self.lock:
            self.map_png = buf.tobytes() if ok else None
            self.map_meta = {'w': w, 'h': h, 'res': msg.info.resolution, 'ox': o.position.x, 'oy': o.position.y,
                             'stamp': time.time()}

    def _on_amcl(self, msg):
        c = msg.pose.covariance
        self.rates['amcl'].tick()
        with self.lock:
            self.cov = (c[0], c[1], c[7], c[35])
            self.amcl_t = time.time()

    def _on_scan(self, msg):
        self.rates['scan'].tick()
        self.scan = msg

    def _on_path(self, msg):
        pts = [(round(ps.pose.position.x, 2), round(ps.pose.position.y, 2)) for ps in msg.poses]
        if len(pts) > 200:
            pts = pts[::len(pts) // 200 + 1] + [pts[-1]]
        with self.lock:
            self.path = pts

    def _on_report(self, msg):
        try:
            r = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            self.report = r

    def _on_state(self, msg):
        self.state = msg.data

    def _on_star(self, msg):
        c = msg.data.strip().lower()
        with self.lock:
            self.star = (c, time.time())
            self.star_count[c] = self.star_count.get(c, 0) + 1

    def _on_tracks(self, msg):
        self.rates['tracks'].tick()
        try:
            d = json.loads(msg.data)
        except ValueError:
            return
        tr = []
        for t in d.get('tracks', []):
            tr.append({'id': t.get('id'), 'label': t.get('label'), 'share': round(float(t.get('share') or 0), 2),
                       'votes': t.get('votes'), 'star': t.get('star'), 'gated': t.get('gated'),
                       'range': round(float(t['range_m']), 2) if t.get('range_m') is not None else None})
        with self.lock:
            self.tracks = tr
            self.tracks_t = time.time()

    def _on_cam(self, msg):
        self.rates['camera'].tick()
        with self.lock:
            self.cam = bytes(msg.data)
            self.cam_t = time.time()

    def _on_cmd(self, msg):
        self.rates['cmd_vel'].tick()
        self.cmd = (msg.linear.x, msg.angular.z, time.time())

    def _on_log(self, msg):
        if msg.name not in self.gp('log_nodes') or msg.level < 20:
            return
        lvl = {20: 'INFO', 30: 'WARN', 40: 'ERROR', 50: 'FATAL'}.get(msg.level, str(msg.level))
        with self.lock:
            self.log_seq += 1
            self.log.append({'n': self.log_seq, 't': time.strftime('%H:%M:%S', time.localtime(msg.stamp.sec)),
                             'node': msg.name, 'level': lvl, 'msg': msg.msg[:300]})

    def _update_pose(self):
        try:
            t = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, rclpy.time.Time())
        except Exception:  # noqa: BLE001 - not localised yet
            return
        tr, yaw = t.transform.translation, yaw_of(t.transform.rotation)
        off = float(self.gp('axle_offset_m'))
        x, y = tr.x - off * math.cos(yaw), tr.y - off * math.sin(yaw)
        now = time.time()
        with self.lock:
            if self.pose is not None and self._last_pose_t is not None:
                dt = now - self._last_pose_t
                if dt > 0:
                    v = math.hypot(x - self.pose[0], y - self.pose[1]) / dt
                    self.speed = 0.7 * self.speed + 0.3 * v
            self.pose = (x, y, yaw)
            self._last_pose_t = now
            if not self.trail or math.hypot(x - self.trail[-1][0], y - self.trail[-1][1]) > 0.05:
                self.trail.append((round(x, 2), round(y, 2)))
        scan = self.scan
        if scan is not None:
            try:
                st = self.tf_buffer.lookup_transform(self.map_frame, scan.header.frame_id, rclpy.time.Time())
                sx, sy, syaw = st.transform.translation.x, st.transform.translation.y, yaw_of(st.transform.rotation)
                r = np.asarray(scan.ranges, dtype=np.float32)
                a = scan.angle_min + np.arange(len(r)) * scan.angle_increment + syaw
                ok = np.isfinite(r) & (r > scan.range_min) & (r < min(scan.range_max, 6.0))
                step = max(1, int(ok.sum() // 240))
                px = (sx + r[ok] * np.cos(a[ok]))[::step]
                py = (sy + r[ok] * np.sin(a[ok]))[::step]
                pts = np.round(np.stack([px, py], 1), 2).tolist()
                with self.lock:
                    self.scan_xy = pts
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------------ state for the browser
    def state_json(self, since=0, full_trail=False):
        now = time.time()
        with self.lock:
            log = [e for e in self.log if e['n'] > since]
            d = {
                'now': now,
                'pose': self.pose,
                'speed': round(self.speed, 2),
                'cov': self.cov,
                'amcl_age': None if self.amcl_t is None else round(now - self.amcl_t, 1),
                'trail': list(self.trail) if full_trail else list(self.trail)[-60:],
                'trail_len': len(self.trail),
                'scan': self.scan_xy,
                'path': self.path,
                'report': self.report,
                'state': self.state,
                'star': None if self.star is None else {'color': self.star[0], 'age': round(now - self.star[1], 1)},
                'star_count': self.star_count,
                'tracks': self.tracks if now - self.tracks_t < 3.0 else [],
                'cam_age': None if self.cam is None else round(now - self.cam_t, 1),
                'cmd': {'lin': round(self.cmd[0], 2), 'ang': round(self.cmd[1], 2),
                        'age': round(now - self.cmd[2], 1) if self.cmd[2] else None},
                'rates': {k: r.hz() for k, r in self.rates.items()},
                'log': log,
                'map': self.map_meta,
                'sys': sys_stats(),
            }
        return json.dumps(d)


# ---------------------------------------------------------------------- helpers
def local_ips():
    try:
        out = os.popen('hostname -I 2>/dev/null').read().split()
        return [ip for ip in out if not ip.startswith(('172.17.', '127.'))] or ['?']
    except Exception:  # noqa: BLE001
        return ['?']


_cpu_prev = [None]


def sys_stats():
    s = {}
    try:
        with open('/proc/stat') as f:
            v = [int(x) for x in f.readline().split()[1:]]
        idle, total = v[3] + v[4], sum(v)
        if _cpu_prev[0] is not None:
            di, dt = idle - _cpu_prev[0][0], total - _cpu_prev[0][1]
            s['cpu'] = round(100.0 * (1 - di / dt), 0) if dt > 0 else None
        _cpu_prev[0] = (idle, total)
        s['load'] = open('/proc/loadavg').read().split()[0]
        m = {}
        for line in open('/proc/meminfo'):
            k, val = line.split(':')
            m[k] = int(val.split()[0])
        s['mem'] = round(100.0 * (1 - m['MemAvailable'] / m['MemTotal']), 0)
        temps = []
        base = '/sys/devices/virtual/thermal'
        for z in os.listdir(base):
            if z.startswith('thermal_zone'):
                try:
                    temps.append(int(open(os.path.join(base, z, 'temp')).read()) / 1000.0)
                except (OSError, ValueError):
                    pass
        s['temp'] = round(max(t for t in temps if t < 150), 1) if temps else None
    except Exception:  # noqa: BLE001
        pass
    return s


def make_handler(node):
    page = open(os.path.join(HERE, 'dashboard.html'), 'rb').read() if os.path.exists(
        os.path.join(HERE, 'dashboard.html')) else None

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype, extra=None):
            self.send_response(code)
            self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

        def do_GET(self):  # noqa: N802
            u = urlparse(self.path)
            q = parse_qs(u.query)
            if u.path in ('/', '/index.html'):
                body = page or open(os.path.join(HERE, 'dashboard.html'), 'rb').read()
                return self._send(200, body, 'text/html; charset=utf-8')
            if u.path == '/state.json':
                since = int(q.get('since', ['0'])[0] or 0)
                full = q.get('trail', [''])[0] == 'full'
                return self._send(200, node.state_json(since, full).encode(), 'application/json')
            if u.path == '/static.json':
                return self._send(200, json.dumps(node.static).encode(), 'application/json')
            if u.path == '/map.png':
                with node.lock:
                    png = node.map_png
                if png is None:
                    return self._send(404, b'no map yet', 'text/plain')
                return self._send(200, png, 'image/png')
            if u.path == '/cam.jpg':
                with node.lock:
                    jpg = node.cam
                if jpg is None:
                    return self._send(404, b'no camera frames yet', 'text/plain')
                return self._send(200, jpg, 'image/jpeg')
            if u.path == '/file':
                # any file under report_dir (snapshots, reports); nothing outside it
                p = os.path.realpath(q.get('p', [''])[0])
                if not (p.startswith(node.report_root + os.sep) and os.path.isfile(p)):
                    return self._send(404, b'not found', 'text/plain')
                ext = os.path.splitext(p)[1].lower()
                ctype = {'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png', '.pdf': 'application/pdf',
                         '.csv': 'text/csv', '.txt': 'text/plain', '.json': 'application/json'}.get(
                             ext, 'application/octet-stream')
                extra = {}
                if q.get('dl'):
                    extra['Content-Disposition'] = 'attachment; filename="%s"' % re.sub(r'[^\w.-]', '_',
                                                                                      os.path.basename(p))
                return self._send(200, open(p, 'rb').read(), ctype, extra)
            if u.path == '/reports.json':
                latest = os.path.join(node.report_root, 'LATEST')
                files = []
                if os.path.isdir(latest):
                    d = os.path.realpath(latest)
                    for f in sorted(os.listdir(d)):
                        if os.path.isfile(os.path.join(d, f)):
                            files.append({'name': f, 'path': os.path.join(d, f)})
                    return self._send(200, json.dumps({'run': os.path.basename(d), 'files': files}).encode(),
                                      'application/json')
                return self._send(200, b'{"run": null, "files": []}', 'application/json')
            return self._send(404, b'not found', 'text/plain')

    return H


def main(args=None):
    rclpy.init(args=args)
    node = Dashboard()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.httpd.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
