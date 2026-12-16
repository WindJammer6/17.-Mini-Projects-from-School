"""Draw the coverage plan in RViz, to check localization against it (drive or push the car along the route and
compare the AMCL pose with the plan).

Everything is drawn for the CAMERA (zed_camera_link, the frame AMCL tracks and RViz shows as the car):
the planner's poses are its reference point with the camera camera_forward_offset ahead, so each is moved
forward by that offset.

Topics (republished every 2 s, so RViz picks them up whenever it is opened):
  /plan/path     nav_msgs/Path          the route the camera should follow
  /plan/markers  visualization_msgs/MarkerArray   numbered viewpoint arrows, start pose, exit legs

Params: plan_file ('auto' = config/plans/plan_start_<start_color>.json, 'auto_real' = config/plans_real/..., or a path), start_color, map_frame.
"""
import json
import math
import os

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Point, PoseStamped
from nav_msgs.msg import Path
from visualization_msgs.msg import Marker, MarkerArray

EXIT_RGB = {'red': (1.0, 0.2, 0.2), 'green': (0.2, 0.8, 0.2), 'blue': (0.2, 0.4, 1.0), 'yellow': (1.0, 0.85, 0.0)}


def q_yaw(yaw):
    return 0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)


class PlanViz(Node):
    def __init__(self):
        super().__init__('plan_viz')
        self.declare_parameter('plan_file', 'auto')
        self.declare_parameter('start_color', 'red')
        self.declare_parameter('map_frame', 'map')
        path = self.get_parameter('plan_file').value
        colour = str(self.get_parameter('start_color').value).lower()
        self.frame = self.get_parameter('map_frame').value
        if str(path).strip().lower() in ('auto', 'auto_real'):
            from ament_index_python.packages import get_package_share_directory
            folder = 'plans_real' if str(path).strip().lower() == 'auto_real' else 'plans'
            path = os.path.join(get_package_share_directory('sar_nav'), 'config', folder,
                                'plan_start_%s.json' % colour)
        self.path_pub = self.create_publisher(Path, '/plan/path', 1)
        self.mk_pub = self.create_publisher(MarkerArray, '/plan/markers', 1)
        self.msgs = None
        if not path or not os.path.exists(path):
            self.get_logger().warn('no plan file %s: nothing to draw' % path)
            return
        with open(path) as f:
            d = json.load(f)
        cam = float(d.get('assumptions', {}).get('camera_forward_offset', 0.0))

        def camera(q):
            return (q[0] + cam * math.cos(q[2]), q[1] + cam * math.sin(q[2]), q[2])

        self.route = [camera(q) for q in d.get('exploration_path', [])]
        self.vps = [camera((v['x'], v['y'], v['yaw'])) for v in sorted(d['viewpoints'], key=lambda v: v['order'])]
        self.exits = {c: [camera(q) for q in pts] for c, pts in d.get('exit_paths', {}).items()}
        self.get_logger().info('drawing %s: %d viewpoints, route %d pts, exits %s (camera frame, +%.2f m)' % (
            os.path.basename(path), len(self.vps), len(self.route), sorted(self.exits), cam))
        self.create_timer(2.0, self._publish)
        self._publish()

    def _marker(self, ns, mid, mtype, rgba, scale):
        m = Marker()
        m.header.frame_id = self.frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = scale
        m.color.r, m.color.g, m.color.b, m.color.a = rgba
        return m

    def _publish(self):
        now = self.get_clock().now().to_msg()
        p = Path()
        p.header.frame_id, p.header.stamp = self.frame, now
        for x, y, th in self.route:
            ps = PoseStamped()
            ps.header = p.header
            ps.pose.position.x, ps.pose.position.y = float(x), float(y)
            (ps.pose.orientation.x, ps.pose.orientation.y,
             ps.pose.orientation.z, ps.pose.orientation.w) = q_yaw(th)
            p.poses.append(ps)
        self.path_pub.publish(p)

        arr = MarkerArray()
        for i, (x, y, th) in enumerate(self.vps):
            start = i == 0
            a = self._marker('plan_viewpoints', i, Marker.ARROW,
                             (1.0, 1.0, 1.0, 1.0) if start else (1.0, 0.5, 0.0, 1.0), (0.35, 0.07, 0.07))
            a.pose.position.x, a.pose.position.y, a.pose.position.z = float(x), float(y), 0.05
            a.pose.orientation.x, a.pose.orientation.y, a.pose.orientation.z, a.pose.orientation.w = q_yaw(th)
            arr.markers.append(a)
            t = self._marker('plan_numbers', i, Marker.TEXT_VIEW_FACING, (1.0, 1.0, 1.0, 1.0), (0.2, 0.2, 0.2))
            t.pose.position.x, t.pose.position.y, t.pose.position.z = float(x), float(y), 0.35
            t.text = 'START' if start else str(i)
            arr.markers.append(t)
        for k, (c, pts) in enumerate(sorted(self.exits.items())):
            r, g, b = EXIT_RGB.get(c, (0.7, 0.7, 0.7))
            ln = self._marker('plan_exits', k, Marker.LINE_STRIP, (r, g, b, 0.5), (0.03, 0.0, 0.0))
            for x, y, _ in pts:
                ln.points.append(Point(x=float(x), y=float(y), z=0.02))
            arr.markers.append(ln)
        self.mk_pub.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    n = PlanViz()
    try:
        rclpy.spin(n)
    except KeyboardInterrupt:
        pass
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
