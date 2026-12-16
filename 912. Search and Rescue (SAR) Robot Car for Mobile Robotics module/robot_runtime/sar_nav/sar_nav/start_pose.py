"""Start pose on a coloured square, shared by the launch files (AMCL initial pose).

Same rule as mission_node / fake_car_sim for start_yaw: radians, 'auto' (face the arena centre) or
'wall' (parallel to the long wall, facing the next square on it).
"""
import math

import yaml


def start_pose(waypoints_file, start_color, start_yaw='wall', forward_m=0.0):
    """(x, y, yaw) of the square's centre, moved forward_m along yaw (camera ahead of the car's middle)."""
    with open(waypoints_file) as f:
        wps = {k.lower(): (float(v['x']), float(v['y'])) for k, v in yaml.safe_load(f)['waypoints'].items()}
    c = start_color.lower()
    if c not in wps:
        raise ValueError('start_color %s not in %s (have %s)' % (c, waypoints_file, ', '.join(wps)))
    x, y = wps[c]
    s = str(start_yaw).strip().lower()
    if s == 'auto':
        cx = sum(v[0] for v in wps.values()) / len(wps)
        cy = sum(v[1] for v in wps.values()) / len(wps)
        yaw = math.atan2(cy - y, cx - x)
    elif s == 'wall':
        others = sorted((math.hypot(v[0] - x, v[1] - y), v) for k, v in wps.items() if k != c)
        tx, ty = others[len(others) // 2][1]
        yaw = math.atan2(ty - y, tx - x)
    else:
        yaw = float(s)
    return x + forward_m * math.cos(yaw), y + forward_m * math.sin(yaw), yaw


def camera_ahead_of_centre(mission_yaml):
    """How far the camera (AMCL's base frame) is in front of the middle of the car body, from mission.yaml:
    control_point_offset_m - (body_front_m - body_rear_m) / 2. With the car centred on a square, AMCL must
    start this far ahead of the square's centre."""
    with open(mission_yaml) as f:
        d = yaml.safe_load(f) or {}
    for sec in d.values():
        q = sec.get('ros__parameters', {}) if isinstance(sec, dict) else {}
        if 'control_point_offset_m' in q:
            return float(q['control_point_offset_m']) - (float(q['body_front_m']) - float(q['body_rear_m'])) / 2.0
    return 0.0


def mission_start_yaw(mission_yaml):
    """start_yaw from config/mission.yaml (whatever its top-level node key is)."""
    with open(mission_yaml) as f:
        d = yaml.safe_load(f) or {}
    for sec in d.values():
        if isinstance(sec, dict) and 'start_yaw' in sec.get('ros__parameters', {}):
            return sec['ros__parameters']['start_yaw']
    return 'wall'
