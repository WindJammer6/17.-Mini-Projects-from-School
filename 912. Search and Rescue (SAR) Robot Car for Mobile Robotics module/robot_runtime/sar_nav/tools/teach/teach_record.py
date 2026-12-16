#!/usr/bin/env python3
"""Teach-and-repeat, step 1: record a route driven by hand, as a plan file the mission can follow.

  ros2 launch sar_nav robot.launch.py start_color:=green mission:=false perception:=false   # localization only
  python3 teach_record.py green ~/taught_green.json
  (press O so the controller drives, drive the route (reversing is recorded too), stop ~2 s at each place to
   look from, finish on the exit square, then Ctrl+C here)

  ros2 launch sar_nav robot.launch.py start_color:=green plan:=$HOME/taught_green.json      # replay

Records the camera's map pose (map -> zed_camera_link). Sudden AMCL corrections are spread out (at most
0.15 m/s, 10 deg/s) exactly as the mission does, so one jump doesn't put a step into the recorded track.
Each stop of >= stop_s after >= 0.3 m of driving becomes a viewpoint (the mission stops and looks there).
The stretch after the last viewpoint is saved as the exit path to the nearest colour square.
"""
import json
import math
import os
import sys
import time

import rclpy
import yaml
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

STOP_S = 1.5          # standing still this long = a viewpoint
STEP_M = 0.03         # record a point every 3 cm
SMOOTH_MPS, SMOOTH_DPS = 0.15, 10.0
REAR_AXLE = 0.32      # camera ahead of the rear axle (mission's control_point_offset_m)


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def yaw_q(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(1)
    color = sys.argv[1].lower()
    out_path = os.path.expanduser(sys.argv[2])
    share = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'config', 'waypoints.yaml')
    squares = {k.lower(): (float(v['x']), float(v['y'])) for k, v in yaml.safe_load(open(share))['waypoints'].items()}
    if color not in squares:
        print('unknown colour %s (have %s)' % (color, sorted(squares)))
        sys.exit(1)

    rclpy.init()
    n = rclpy.create_node('teach_record')
    buf = Buffer()
    TransformListener(buf, n)

    def look(a, b):
        try:
            t = buf.lookup_transform(a, b, Time())
            return t.transform.translation.x, t.transform.translation.y, yaw_q(t.transform.rotation)
        except Exception:  # noqa: BLE001
            return None

    path = []             # [x, y, yaw] camera pose in map
    stops = []            # indices into path
    mo = None
    mo_t = None
    still_since = None
    moved_since_stop = 0.0
    reversed_warn = 0
    print('waiting for localization (map -> zed_camera_link) ...')
    try:
        while rclpy.ok():
            rclpy.spin_once(n, timeout_sec=0.05)
            raw = look('map', 'odom')
            oc = look('odom', 'zed_camera_link')
            if raw is None or oc is None:
                continue
            now = time.time()
            if mo is None:
                mo, mo_t = raw, now
                print('recording. Stop %.1f s where the car should look; Ctrl+C at the end.' % STOP_S)
            else:
                dt = min(now - mo_t, 0.5)
                mo_t = now
                dx, dy = raw[0] - mo[0], raw[1] - mo[1]
                d = math.hypot(dx, dy)
                lim = SMOOTH_MPS * dt
                if d > lim:
                    dx, dy = dx * lim / d, dy * lim / d
                dth = max(-math.radians(SMOOTH_DPS) * dt, min(math.radians(SMOOTH_DPS) * dt, wrap(raw[2] - mo[2])))
                mo = (mo[0] + dx, mo[1] + dy, wrap(mo[2] + dth))
            c, s = math.cos(mo[2]), math.sin(mo[2])
            x = mo[0] + c * oc[0] - s * oc[1]
            y = mo[1] + s * oc[0] + c * oc[1]
            th = wrap(mo[2] + oc[2])
            if not path:
                path.append([x, y, th, 1])
                stops.append(0)
                still_since = now
                continue
            px, py = path[-1][0], path[-1][1]
            step = math.hypot(x - px, y - py)
            if step >= STEP_M:
                dirn = 1 if (x - px) * math.cos(th) + (y - py) * math.sin(th) >= 0 else -1
                if dirn < 0:
                    reversed_warn += 1
                    if reversed_warn == 1 or (len(path) and path[-1][3] > 0):
                        print('  reversing at (%.2f, %.2f)' % (x, y))
                path.append([x, y, th, dirn])
                moved_since_stop += step
                still_since = now
            elif now - still_since > STOP_S and moved_since_stop > 0.3:
                stops.append(len(path) - 1)
                moved_since_stop = 0.0
                print('  viewpoint %d at (%.2f, %.2f) heading %.0f deg' % (len(stops) - 1, x, y, math.degrees(th)))
    except KeyboardInterrupt:
        pass

    if len(path) < 10:
        print('nothing recorded')
        return
    # a tiny roll back while stopping is not a manoeuvre: reverse runs under 8 cm count as forward
    i = 0
    while i < len(path):
        if path[i][3] < 0:
            j = i
            while j < len(path) and path[j][3] < 0:
                j += 1
            L = sum(math.hypot(path[k][0] - path[k - 1][0], path[k][1] - path[k - 1][1]) for k in range(max(i, 1), j))
            if L < 0.08:
                for k in range(i, j):
                    path[k][3] = 1
            i = j
        else:
            i += 1
    n_rev = sum(1 for k in range(1, len(path)) if path[k][3] < 0 and path[k - 1][3] > 0)
    if stops[-1] != len(path) - 1:
        stops.append(len(path) - 1)
    # the end: exit square (nearest colour to the rear axle at the end)
    ex, ey, eth = path[-1][:3]
    rx, ry = ex - REAR_AXLE * math.cos(eth), ey - REAR_AXLE * math.sin(eth)
    exit_col = min(squares, key=lambda k: math.hypot(squares[k][0] - rx, squares[k][1] - ry))
    d_exit = math.hypot(squares[exit_col][0] - rx, squares[exit_col][1] - ry)
    exit_paths = {}
    if d_exit < 0.8 and len(stops) >= 3:
        exit_paths[exit_col] = path[stops[-2]:]
        stops = stops[:-1]                       # the last stop is the exit, not a viewpoint
    vps = [{'order': k, 'x': path[i][0], 'y': path[i][1], 'yaw': path[i][2]} for k, i in enumerate(stops)]
    d = {'frame_id': 'map', 'start_colour': color, 'taught': True,
         'assumptions': {'camera_forward_offset': 0.0},   # poses are the camera's; the mission shifts them back
         'viewpoints': vps, 'exploration_path': path[:stops[-1] + 1], 'exit_paths': exit_paths,
         'recorded': time.strftime('%Y-%m-%d %H:%M:%S')}
    with open(out_path, 'w') as f:
        json.dump(d, f)
    L = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]))
    print('saved %s: %.1f m, %d viewpoints, %d reverse stretches, exit %s (%.2f m from its square%s)' % (
        out_path, L, len(vps) - 1, n_rev, exit_col, d_exit, '' if exit_paths else ': NOT used as exit, too far'))
    n.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
