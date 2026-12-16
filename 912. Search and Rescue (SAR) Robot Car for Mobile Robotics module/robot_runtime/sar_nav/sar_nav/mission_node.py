"""Search-and-rescue mission node.

Localization is AMCL's job (map -> odom TF). This node:
  1. sets AMCL's initial pose from the start-zone waypoint,
  2. drives a route of camera viewpoints around the known obstacles (A* on the static map +
     pure pursuit, sending only /cmd_vel values car_control maps cleanly),
  3. stops briefly at each viewpoint so perception gets steady frames,
  4. records targets reported on /perception/target and the exit colour on /perception/exit_color,
  5. drives to the exit square once all targets + exit colour are known (or the time budget runs out).

Perception interface (teammate's node -> this node), both std_msgs/String:
  /perception/target      JSON, e.g. {"label": "INJURED", "confidence": 0.82,
                                       "range_m": 1.9, "bearing_rad": 0.15}
                          label: SAFE | INJURED | HOSTAGE | THREAT.
                          Position (optional, best first): "x","y" in the map frame, or
                          "range_m" + "bearing_rad" from the camera (left positive),
                          otherwise the obstacle the current viewpoint looks at is used.
  /perception/exit_color  "red" | "green" | "blue" | "yellow"

Outputs: /cmd_vel, /initialpose, /mission/state, /mission/report (JSON), /mission/markers, /mission/path
"""
import json
import math
import os
import time

import rclpy
from rclpy.node import Node
from rclpy.time import Time
from rclpy.qos import QoSProfile, qos_profile_sensor_data
try:
    from rclpy.qos import QoSDurabilityPolicy as Durability, QoSReliabilityPolicy as Reliability
except ImportError:  # pragma: no cover
    from rclpy.qos import DurabilityPolicy as Durability, ReliabilityPolicy as Reliability

import numpy as np
import yaml
from scipy.spatial import cKDTree
from geometry_msgs.msg import Twist, PoseWithCovarianceStamped, PoseStamped
from nav_msgs.msg import OccupancyGrid, Path
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray
import tf2_ros

from sar_nav import car_model
from sar_nav.grid import Planner, grid_from_msg, path_length
from sar_nav.fwd_planner import ForwardPlanner

LABELS = ('SAFE', 'INJURED', 'HOSTAGE', 'THREAT')
COLORS = {'red': (1.0, 0.1, 0.1), 'green': (0.1, 0.8, 0.2), 'blue': (0.1, 0.3, 1.0), 'yellow': (1.0, 0.85, 0.0)}


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def quat_from_yaw(yaw):
    return (0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class Mission(Node):
    # states
    WAIT_MAP, LOCALIZE, NEXT, DRIVE, TURN, DWELL, RECOVER, DONE, RFOLLOW = (
        'WAIT_MAP', 'LOCALIZE', 'NEXT', 'DRIVE', 'TURN', 'DWELL', 'RECOVER', 'DONE', 'RFOLLOW')

    def __init__(self):
        super().__init__('sar_mission')
        p = self.declare_parameter
        p('waypoints_file', '')
        p('viewpoints_file', '')
        # Offline coverage plan (tools/planning/planner.py output, e.g. config/plans/plan_start_red.json).
        # If set (and it exists), its viewpoints replace viewpoints_file, are driven in the plan's order, and
        # the plan's precomputed Dubins / hybrid-A* legs are followed; A* is the fallback off the leg.
        p('plan_file', '')
        p('plan_camera_forward_m', float('nan'))  # planner's camera offset; NaN = from the plan's assumptions
        p('plan_lookahead_m', 0.5)        # pure pursuit lookahead on a planner leg (tight arcs: shorter)
        p('plan_join_m', 0.5)             # use a leg only if the car is this close to it ...
        p('plan_join_deg', 60.0)          # ... and heading this close to the leg's heading there
        p('plan_min_body_clearance_m', 0.02)
        # Forward-only driving (2026-12-08): paths made only of forward arcs the car can follow, ending at each
        # viewpoint already facing the right way, so no K-turns. Reversing is only the last resort when no forward
        # move is possible at all; a viewpoint that can't be reached driving forward is skipped.
        p('forward_only', True)
        p('start_check_m', 1.0)
        p('pose_smooth_mps', 0.25)        # AMCL corrections applied at most this fast (0 = off; 0.15 -> 0.25 2026-12-09: the lag caused bumps) ...
        p('pose_smooth_dps', 15.0)        # ... and this many degrees per second
        p('brake_s', 0.35)                # stopping from forward motion: brake pulse this long ...
        p('brake_linear_x', -3.0)         # ... with throttle 85 (= brake while rolling forward, not reverse)
        p('fwd_turn_radius_m', 0.65)      # planned turns (car's tightest is 0.49 m; margin for path following)
        p('fwd_clear_m', 0.20)            # body keeps at least this from the map / seen obstacles on the plan
        # false = drive to each viewpoint by the shortest smooth path, whatever heading that gives (no loops; the
        # camera sees every target while driving past, offline check 2026-12-08: 33/33, ~1 loop instead of ~11)
        p('fwd_arrive_heading', False)
        p('fwd_yaw_tol_deg', 12.0)        # arrive facing the viewpoint direction within this
        p('fwd_goal_tolerance_m', 0.15)
        p('taught_reverse_stop_early_m', 0.12)   # end a taught reverse stretch this early (the car coasts)
        p('max_speed_mps', 0.25)          # forward speed limit (throttle 104 / neutral by measured speed); 0 = off
        p('drive_pulse_on_s', 0.5)        # forward driving: throttle on this long ...
        p('drive_pulse_off_s', 0.0)       # ... then neutral (coasting) this long; 0 = continuous
        p('reverse_check_behind', True)  # check map/remembered obstacles behind before/while reversing
        p('reverse_jerk_s', 0.25)         # forward jerk before every reverse from standstill, even with little room
        p('fwd_standoff_tries', 3)        # spots tried per viewpoint (the viewpoint itself + stand-offs)
        p('fwd_lookahead_m', 0.40)        # pure pursuit lookahead on forward-planned paths
        p('start_color', 'red')
        p('start_yaw', 'auto')            # radians as string, 'auto' = face arena centre, 'wall' = along long wall
        p('publish_initial_pose', True)
        p('start_forward_m', 0.0)         # car sits this far forward of the start square centre (0 = centred)
        p('start_camera_ahead_m', float('nan'))  # base frame ahead of the car middle; NaN = from body geometry
        p('auto_start', True)
        p('map_frame', 'map')
        p('base_frame', 'zed_camera_link')
        p('cmd_vel_topic', '/cmd_vel')
        p('scan_topic', '/scan')
        # car
        p('wheelbase_m', 0.33)
        p('min_turn_radius_m', 1.0)
        p('control_point_offset_m', 0.0)  # how far the base_frame is IN FRONT of the rear axle
        p('fast_on_straights', False)
        # pure pursuit / goals
        p('lookahead_m', 0.7)
        p('goal_tolerance_m', 0.35)
        p('approach_distance_m', 1.0)     # straight run-in before each viewpoint so the camera faces the obstacle
        p('final_lookahead_m', 0.4)       # lookahead on that run-in
        p('reverse_heading_threshold_deg', 80.0)   # start a K-turn above this heading error
        p('turn_done_deg', 40.0)                   # K-turn finished below this
        p('turn_fwd_s', 2.0)
        p('turn_rev_s', 1.5)
        p('turn_timeout_s', 25.0)
        p('escape_time_s', 0.6)                     # boxed in: length of one escape manoeuvre
        p('aim_tolerance_deg', 25.0)               # re-aim at a viewpoint if heading is further off than this
        p('aim_timeout_s', 12.0)
        # planner
        p('lethal_radius_m', 0.22)
        p('inflation_radius_m', 0.38)
        p('soft_radius_m', 0.8)
        # safety
        p('stop_distance_m', 0.45)
        p('stop_cone_deg', 30.0)          # only used if the obstacle memory is empty (no odom TF yet)
        # Obstacle memory: recent scan points kept in the odom frame, so obstacles that drop below the camera's
        # 0.3 m minimum range or leave its field of view at the side are still avoided. Every body check
        # (_arc_clear, _front_blocked) tests the whole car outline against these as well as the map, since the
        # map check alone is only as good as localization (~0.4 m off in tests, 2026-12-04).
        p('odom_frame', 'odom')
        p('obstacle_memory_s', 3.0)
        # ... but points are only forgotten once the car has also moved this far from where it saw them: when the
        # car stands still in front of an obstacle (closer than the camera's ~0.3 m minimum range) it stays known
        p('obstacle_memory_moved_m', 0.3)
        p('obstacle_memory_max_s', 60.0)  # hard limit
        p('obstacle_memory_range_m', 2.0)
        # obstacles seen by the camera are kept for the whole run (the course does not change), so the car also
        # knows about things BEHIND it that it saw on the way in. 5 cm cells, used once seen in this many scans:
        p('obstacle_persist', False)
        p('obstacle_persist_range_m', 1.5)   # only points this close (accurate)
        p('obstacle_persist_hits', 3)
        p('use_scan_body_check', True)
        p('reverse_time_s', 1.2)
        # car body relative to the control point (rear axle), used to check manoeuvres against the map
        p('body_front_m', 0.48)
        p('body_rear_m', 0.15)
        p('body_half_width_m', 0.15)
        p('body_margin_m', 0.06)
        # Reverse sequence = bench test 3 (2026-12-04), the one that reversed
        # every time right after driving: forward blip 104 0.15 s -> neutral 0.5 s -> 90 for 0.3 s -> neutral 0.25 s
        # -> reverse 90. Without the forward blip the ESC often ignores reverse (tests 4-6, 8, 10 failed), which
        # matches the driver's experience with the controller ("move forward a little first").
        p('reverse_neutral_s', 0.5)       # neutral after the blip, before the brake tap
        p('reverse_tap_s', 0.3)           # brake tap (reverse input while the ESC still thinks it's going forward)
        p('reverse_tap_linear_x', -2.0)   # brake tap strength: -2.0 = throttle 90
        p('reverse_wait_s', 0.25)         # neutral after the tap, before the real reverse
        p('reverse_linear_x', car_model.CMD_REV)  # -1..-3 -> throttle 95..85 (needs car_control's strong-reverse band)
        # Before every reverse attempt the car first creeps forward a tiny bit (what the driver does on the
        # controller: "move forward a little, then reverse"). Measured with the pose, not timed: a short timed blip
        # often didn't move the car at all on the floor (2026-12-04 runs: 17 of 17 reverses failed).
        # The ESC only reverses after braking a car that is ROLLING forward (floor test 2026-12-07: forward 105 for
        # 1 s, then 85 / neutral / 85 reversed 0.62-0.75 m; the same without the forward roll never moved it).
        p('reverse_nudge_m', 0.08)        # forward roll before reversing (0 = none); short, so it fits ~0.3 m from a wall
        p('reverse_nudge_linear_x', 1.0)  # its command (1.0 -> throttle 105)
        p('reverse_nudge_max_s', 1.0)     # give the roll at most this long
        # Throttle 85 is strong (up to 0.74 m/s on the floor), so each reverse stops by DISTANCE, not time:
        p('reverse_max_speed_mps', 0.25)  # reverse governor: above this, ease off to reverse_hold_linear_x
        p('reverse_hold_linear_x', -2.0)  # throttle 90: too weak to START reversing, used only while already rolling
        p('wedge_moved_m', 0.06)          # recoveries closer than this to the previous one count as 'wedged'
        p('wedge_relaxed_m', 0.12)        # wedged and nothing passes the checks: back up this far anyway, slowly
        p('max_attempts_per_viewpoint', 2)
        p('reverse_max_m', 0.35)          # neutral once the car has backed up this far (it coasts ~0.1-0.15 m more)
        p('reverse_look_m', 0.15)         # ... or as soon as the body would not stay clear this far behind
        p('reverse_rolling_s', 0.4)       # a reverse this soon after a forward command starts braking at once
        p('reverse_nudge_check_m', 0.15)  # roll only if the body can go this far forward (roll + coasting) ...
        p('reverse_nudge_clear_m', 0.05)  # ... staying this far from the map AND remembered scan points
        p('reverse_min_move_m', 0.04)     # a reverse that moved less than this counts as failed
        p('reverse_max_fail', 3)          # K-turn: after this many failed reverses (each with a nudge) skip the goal
        p('stuck_time_s', 4.0)
        p('goal_timeout_s', 45.0)
        p('max_recoveries_per_goal', 3)
        # mission
        p('dwell_s', 2.0)
        p('time_limit_s', 1080.0)         # leave for the exit at 18 min (hard cap 20)
        p('fallback_exit_color', '')      # used if the exit sign was never read; '' = nearest non-start square
        p('expected_labels', list(LABELS))
        p('loc_wait_s', 6.0)
        p('mission_deadline_s', 600.0)    # the car must be AT the exit by then (user, 2026-12-10: 10 min for everything)
        p('exit_speed_mps', 0.10)         # for the time-to-exit estimate: real car's net progress along a path
                                          # (16:05 run: median 0.064, p75 0.094 m/s incl. turns and stops)
        p('exit_margin_s', 35.0)          # extra time kept in hand for the drive to the exit
        p('loc_guard', True)              # ignore AMCL corrections that put the car inside a wall / outside the arena
        p('arena_box_margin_m', 0.75)     # arena = free space within the corner-square centres + this
        p('loc_guard_tol_m', 0.15)        # ... more than this far from the arena's free space
        p('loc_jump_check_m', 0.5)        # AMCL corrections bigger than this must fit the scan better to be accepted
        p('loc_fit_margin_m', 0.06)       # AMCL's jump must fit the scan this much better (mean metres) to be accepted
        p('loc_jump_scans', 4)            # scans to score before accepting a big AMCL jump
        p('loc_reseed_s', 4.0)            # AMCL implausible this long: re-seed it at our own (odometry-carried) pose
        p('max_escapes_per_turn', 6)      # boxed-in escapes in one K-turn before the goal is skipped
        p('turn_cost_next_m', 1.5)        # route order: a 180 deg heading change on the NEXT leg (from the car's real
                                          # heading) costs like this many metres (2026-12-10: nearest-first sent the car
                                          # to viewpoints behind it -> K-turns)
        p('ahead_deg', 100.0)             # next viewpoint 'behind' the car if its bearing is further off the heading
        p('ahead_extra_m', 1.5)           # prefer one ahead if it is at most this much (or 1.5x) further away
        p('turn_cost_m', 0.3)             # ... on the later legs (offline: 24 -> 14 turn-arounds over 4 starts, +3 m)
        p('viewpoint_done_margin_m', 0.15) # touching the circle's edge counts too (localisation error)
        p('viewpoint_done_radius_m', 1.5) # a viewpoint counts as done once the car passes within this distance of it
                                          # (user, 2026-12-10: too many viewpoints); 0 = only when reached and dwelt at
        p('flip_after', 2)                # escapes to the same side at one spot before trying the other side
        p('flip_radius_m', 0.8)           # ... 'one spot' = within this distance
        p('flip_memory_s', 90.0)          # ... in this time (2026-12-10: 5 right arcs in a row into the bottom wall)
        p('viewpoint_travel_mps', 0.2)    # + route length / this, so driving to a far viewpoint is not counted as stuck
        p('exit_inside_margin_m', 0.03)   # finish when the whole body is this far inside the exit square
        p('exit_approach_m', 1.5)         # within this of the exit square centre ...
        p('exit_stop_distance_m', 0.25)   # ... look only this far ahead for the obstacle stop (narrow mouths)
        p('pass_pause_s', 1.0)            # lane route: stop this long at each route point (sharp camera frames)
        p('exit_after_route', True)       # viewpoint plan: route done + star read -> go to the exit (not more passes)
        p('pass_radius_m', 0.5)           # lane route (pass_through plan): a point is done within this distance
        p('viewpoint_budget_s', 15.0)     # total time for one viewpoint from its first attempt (replans/recoveries
                                          # included); then it is dropped for good (2026-12-09: back and forth)
        p('area_stuck_s', 45.0)           # car stayed within area_stuck_m this long: drop the goal and the
        p('area_stuck_m', 1.0)            # viewpoints near here, move on              # pose inside an obstacle: wait at most this long before planning anyway
        p('exit_when_all_found', False)   # True = leave once one board of every type + the star are found
        p('target_merge_radius_m', 0.6)   # reports closer than this are the same board
        p('report_dir', os.path.expanduser('~/sar_reports'))
        p('map_yaml', '')                 # only for the map page of the end-of-run PDF
        p('trail_period_s', 0.5)          # driven path sampled for the report
        p('control_rate_hz', 15.0)
        p('exit_when_done', False)

        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.gp = gp
        self.map_frame = gp('map_frame')
        self.base_frame = gp('base_frame')
        self.geom = car_model.SteeringGeometry(gp('wheelbase_m'), gp('min_turn_radius_m'))
        self.expected = [s.upper() for s in gp('expected_labels')]

        self.waypoints = self._load_waypoints(gp('waypoints_file'))
        self.start_color = gp('start_color').lower()
        if self.start_color not in self.waypoints:
            raise RuntimeError('start_color %s not in waypoints' % self.start_color)
        self.plan_exits = {}       # colour -> [(x, y, yaw)] precomputed exit leg (control-point frame)
        self.plan_ordered = False  # True: drive viewpoints in the file's order (no re-ordering)
        self.pass_through = False  # lane route: drive through its points without stopping or aiming
        self.taught = False        # plan recorded by driving by hand (tools/teach/teach_record.py)
        plan = self._load_plan(gp('plan_file'))
        self.viewpoints = plan if plan is not None else self._load_viewpoints(gp('viewpoints_file'))

        # ROS I/O
        latched = QoSProfile(depth=1)
        latched.durability = Durability.TRANSIENT_LOCAL
        latched.reliability = Reliability.RELIABLE
        self.create_subscription(OccupancyGrid, '/map', self._on_map, latched)
        self.create_subscription(LaserScan, gp('scan_topic'), self._on_scan, qos_profile_sensor_data)
        self.create_subscription(String, '/perception/target', self._on_target, 10)
        self.create_subscription(String, '/perception/exit_color', self._on_exit_color, 10)
        self.create_subscription(String, '/mission/command', self._on_command, 10)
        self.cmd_pub = self.create_publisher(Twist, gp('cmd_vel_topic'), 10)
        self.init_pub = self.create_publisher(PoseWithCovarianceStamped, '/initialpose', 10)
        self.state_pub = self.create_publisher(String, '/mission/state', 10)
        self.report_pub = self.create_publisher(String, '/mission/report', latched)
        self.marker_pub = self.create_publisher(MarkerArray, '/mission/markers', latched)
        self.path_pub = self.create_publisher(Path, '/mission/path', latched)

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # state
        self.state = self.WAIT_MAP
        self.running = bool(gp('auto_start'))
        self.planner = None
        self.scan = None
        self.mem = []              # [(time, Nx2 points in the odom frame, (x, y) of the sensor then)]
        self.fwd = None
        self._boxed_tries = 0      # back-outs in a row before a goal could be started
        self._wedge = None         # {'pose', 'n'}: recoveries in a row at the same spot
        self._esc_hist = []        # (t, x, y, steering sign) of recent escape manoeuvres, to flip side when stuck
        self._exit_fails = 0       # exit could not be planned / reached (never ends the mission)
        self.visited_ids = set()   # viewpoints dwelt at (at least once)
        self._loc_wait_t = None
        self._area = None              # (x, y, t) anchor for the area-stuck check
        self.dropped_ids = set()
        self._pass_ok = False      # a viewpoint goal was started since the route was last rebuilt
        self._passes = 1
        self._fallback = None      # exit chosen without a star (most reachable square)
        self._fallback_bad = set() # fallback squares given up on
        self._rev_gov_on = True
        self._mo = None            # smoothed map -> odom (see _map_odom)
        self._arena_out = None     # metres from each map cell to the arena's free space (localisation guard)
        self._bad_raw_t = None
        self._scan_odom = None
        self._jump_ep = None
        self._reseed_t = -1e9
        self._guard_warn = -1e9
        self._exit_est_t = -1e9
        self._pulse_t = -1e9       # start of the current throttle pulse cycle (drive_pulse_*)
        self._pulse_last = -1e9    # last forward driving step
        self._odom_hist = []       # [(t, x, y)] odometry, for _speed
        self._gov_on = True        # speed limiter: throttle on (True) or coasting (False)
        self._last_rev_t = -1e9
        self._braked = True        # already braked since the last forward command
        self._mo_t = 0.0
        self._mo_warn = -1e9
        self._last_fwd_t = -1e9    # time of the latest forward command (the car is still rolling shortly after)
        self._brake_until = -1e9   # _stop() brakes until then
        self.persist = {}          # (i, j) 5 cm cell in the odom frame -> number of scans that hit it
        self._persist_pts = None   # cached Nx2 array of cells seen often enough
        self._mem_cache = None     # (time, cKDTree of memory points in the map frame or None)
        self.t0 = None
        self.t0_wall = None
        self.state_t = self._now()
        self.route = []            # remaining viewpoint dicts
        self.goal = None           # dict: kind, x, y, yaw, vp
        self.path = []
        self.path_idx = 0
        self.goal_t = 0.0
        self.recoveries = 0
        self.progress_ref = None
        self.recover_plan = None
        self.targets = []          # one dict per physical board (reports grouped by position)
        self.exit_color = None
        self.visited = 0
        self.going_to_exit = False
        self.finished_reason = ''
        self.last_report_write = 0.0
        self.trail = []            # [[x, y], ...] driven path for the end-of-run report
        self.trail_t = 0.0
        self.final_report_dir = None
        self._init_resent = False
        self.turn = None
        self.last_motion = None     # (direction, steering units) of the latest moving command

        self.timer = self.create_timer(1.0 / gp('control_rate_hz'), self._tick)
        self.get_logger().info('sar_mission ready: %d viewpoints, start=%s' % (len(self.viewpoints), self.start_color))

    # ------------------------------------------------------------------ loading
    def _load_waypoints(self, path):
        with open(path) as f:
            d = yaml.safe_load(f)
        self.square_size = {k.lower(): tuple(float(a) for a in v.get('square_size_m', [0.9, 0.9]))
                            for k, v in d['waypoints'].items()}
        return {k.lower(): (float(v['x']), float(v['y'])) for k, v in d['waypoints'].items()}

    def _load_viewpoints(self, path):
        if not path or not os.path.exists(path):
            self.get_logger().warn('no viewpoints file (%s): mission will go straight to the exit' % path)
            return []
        with open(path) as f:
            d = yaml.safe_load(f) or {}
        out = []
        for v in d.get('viewpoints', []):
            out.append({'id': v.get('id', len(out)), 'x': float(v['x']), 'y': float(v['y']), 'yaw': float(v['yaw']),
                        'looks_at': [tuple(o) for o in v.get('looks_at', [])]})
        return out

    def _load_plan(self, path):
        """Read the coverage planner's JSON. Returns the viewpoint list (with 'leg' = the precomputed path from
        the previous viewpoint) or None if there is no usable plan.

        The planner's pose is a reference point with the camera `camera_forward_offset` ahead of it; this node's
        pose is the rear axle with the camera control_point_offset_m ahead. Every planner pose is moved back
        along its heading by the difference, so the camera stands where the planner put it."""
        if not path or path.strip().lower() in ('none', 'viewpoints', 'old'):
            return None          # the viewpoints file + A* (ROS 2 Foxy rejects an empty plan:= on the command line)
        if path.strip().lower() in ('auto', 'auto_real', 'lanes'):
            # auto = config/plans (original planner settings), auto_real = config/plans_real (measured car),
            # lanes = config/plans_lanes (lawnmower lane route, tools/lane_route.py)
            from ament_index_python.packages import get_package_share_directory
            folder = {'auto': 'plans', 'auto_real': 'plans_real', 'lanes': 'plans_lanes'}[path.strip().lower()]
            path = os.path.join(get_package_share_directory('sar_nav'), 'config', folder,
                                'plan_start_%s.json' % self.start_color)
        if not os.path.exists(path):
            self.get_logger().warn('plan_file %s not found, using viewpoints_file' % path)
            return None
        with open(path) as f:
            d = json.load(f)
        if d.get('frame_id', 'map') != self.map_frame:
            self.get_logger().warn('plan frame %s != %s, ignoring plan' % (d.get('frame_id'), self.map_frame))
            return None
        self.taught = bool(d.get('taught'))
        self.pass_through = bool(d.get('pass_through'))
        if self.pass_through:
            self.get_logger().info('LANE ROUTE (%s m): driving through its points, no stops; obstacle avoidance and '
                                   're-planning stay on' % d.get('checks', {}).get('path_length_m'))
        if self.taught:
            self.get_logger().info('TAUGHT route (recorded %s by hand): following it as driven' % d.get('recorded'))
        cam = float(self.gp('plan_camera_forward_m'))
        if math.isnan(cam) or self.taught:
            cam = float(d.get('assumptions', {}).get('camera_forward_offset', 0.0))
        sh = cam - float(self.gp('control_point_offset_m'))
        if d.get('assumptions', {}).get('pose') == 'rear_axle':
            sh = 0.0             # poses are already this node's pose (rear axle), e.g. the lane route

        def shift(q):
            x, y, th = float(q[0]), float(q[1]), float(q[2])
            # a taught point carries its direction (+1 forward, -1 reverse) as a 4th value
            return (x + sh * math.cos(th), y + sh * math.sin(th), th) + tuple(int(v) for v in q[3:4])

        vps_raw = sorted(d.get('viewpoints', []), key=lambda v: v.get('order', 0))
        same_start = str(d.get('start_colour', d.get('start_color', ''))).lower() == self.start_color
        path_pts = [shift(q) for q in d.get('exploration_path', [])]
        # split the exploration path at the viewpoints (they lie on it, in order)
        legs, idx = [], 0
        if same_start and path_pts:
            P = np.array([(q[0], q[1]) for q in path_pts])
            prev = 0
            for v in vps_raw:
                q = shift((v['x'], v['y'], v['yaw']))
                dd = np.hypot(P[idx:, 0] - q[0], P[idx:, 1] - q[1])
                j = idx + int(np.argmin(dd))
                legs.append(path_pts[prev:j + 1] if dd.min() < 0.15 and j > prev else None)
                idx = prev = j
        out = []
        sx, sy = self.waypoints[self.start_color]
        for k, v in enumerate(vps_raw):
            x, y, yaw = shift((v['x'], v['y'], v['yaw']))
            if k == 0 and same_start and math.hypot(v['x'] - sx, v['y'] - sy) < 0.6:
                continue          # the plan's first pose is the start pose on the start square
            # looks_at (target position fallback): 0.9 m in front of the camera, inside the planner's range
            cx = x + (self.gp('control_point_offset_m') + 0.9) * math.cos(yaw)
            cy = y + (self.gp('control_point_offset_m') + 0.9) * math.sin(yaw)
            out.append({'id': v.get('order', k), 'x': x, 'y': y, 'yaw': yaw, 'looks_at': [(cx, cy)],
                        'leg': legs[k] if k < len(legs) else None})
        if same_start:
            self.plan_exits = {c.lower(): [shift(q) for q in pts] for c, pts in d.get('exit_paths', {}).items()}
            self.plan_ordered = True
        else:
            self.get_logger().warn('plan is for start %s, not %s: using its viewpoints with A* and re-ordering'
                                   % (d.get('start_colour'), self.start_color))
        self.get_logger().info('plan %s: %d viewpoints, %d legs, exits %s, pose shift %+.3f m' % (
            os.path.basename(path), len(out), sum(1 for v in out if v['leg']), sorted(self.plan_exits), sh))
        return out

    def _leg_body_clearance(self, leg):
        """Smallest map clearance of the car outline along a leg (static map + current dynamic obstacles)."""
        outline = self._body_outline()[::3]
        worst = float('inf')
        for x, y, th in leg[::2]:
            c, s = math.cos(th), math.sin(th)
            for bx, by in outline:
                worst = min(worst, self.planner.clearance_m(x + bx * c - by * s, y + bx * s + by * c))
        return worst

    def _check_plan_legs(self):
        """Drop precomputed legs that bring the real car body into this node's map (the planner used a circle
        footprint and its own map)."""
        if self.taught:
            return              # driven by hand: it fits, whatever the map says
        lim = self.gp('plan_min_body_clearance_m')
        for v in self.viewpoints:
            if v.get('leg'):
                c = self._leg_body_clearance(v['leg'])
                if c < lim:
                    self.get_logger().warn('plan leg to viewpoint %s: body clearance %.2f m < %.2f, will use A*'
                                           % (v['id'], c, lim))
                    v['leg'] = None
        for col in list(self.plan_exits):
            c = self._leg_body_clearance(self.plan_exits[col])
            if c < lim:
                self.get_logger().warn('plan exit leg %s: body clearance %.2f m < %.2f, will use A*' % (col, c, lim))
                del self.plan_exits[col]

    # ------------------------------------------------------------------ callbacks
    def _on_map(self, msg):
        g = grid_from_msg(msg)
        t = time.time()
        self.planner = Planner(g, self.gp('lethal_radius_m'), self.gp('inflation_radius_m'), self.gp('soft_radius_m'))
        self.fwd = ForwardPlanner(self.planner, self.gp('body_front_m'), self.gp('body_rear_m'),
                                  self.gp('body_half_width_m'), clear_m=self.gp('fwd_clear_m'),
                                  turn_radius=self.gp('fwd_turn_radius_m'))
        self.get_logger().info('map %dx%d @ %.3f m, distance field in %.2f s' % (g.w, g.h, g.res, time.time() - t))
        self._make_arena(g)
        self._check_plan_legs()

    def _make_arena(self, g):
        """Arena = the free-space region that contains the corner squares. _arena_out[iy, ix] = metres from that
        cell to the arena (0 inside). Used to reject AMCL poses inside walls or outside the walls."""
        try:
            from scipy import ndimage
            free = g.occ == 0
            lab, n = ndimage.label(free)
            ids = {}
            for k, (x, y) in self.waypoints.items():
                ix, iy = g.world_to_cell(x, y)
                if g.inside(ix, iy) and lab[iy, ix] > 0:
                    ids[lab[iy, ix]] = ids.get(lab[iy, ix], 0) + 1
            if not ids:
                self.get_logger().warn('localisation guard off: corner squares not in free space')
                return
            arena = lab == max(ids, key=ids.get)
            # the free strip outside the walls can connect to the inside through gaps: also keep to the box around
            # the corner squares (centres + arena_box_margin_m)
            xs = [v[0] for v in self.waypoints.values()]
            ys = [v[1] for v in self.waypoints.values()]
            mg = self.gp('arena_box_margin_m')
            ix0, iy0 = g.world_to_cell(min(xs) - mg, min(ys) - mg)
            ix1, iy1 = g.world_to_cell(max(xs) + mg, max(ys) + mg)
            box = np.zeros_like(arena)
            box[max(iy0, 0):max(iy1 + 1, 0), max(ix0, 0):max(ix1 + 1, 0)] = True
            arena &= box
            self._arena_out = ndimage.distance_transform_edt(~arena) * g.res
            self._arena_grid = g
            self.get_logger().info('localisation guard: arena = %d free cells' % int(arena.sum()))
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn('localisation guard off: %r' % (e,))

    def _in_obstacle(self, x, y):
        """Rear axle inside a static map obstacle (or outside the map)."""
        if self.planner is None:
            return False
        g = self.planner.grid
        ix, iy = g.world_to_cell(x, y)
        if not g.inside(ix, iy):
            return True
        return self.planner.static_dist[iy, ix] <= 0

    def _plausible(self, x, y):
        if self._arena_out is None:
            return True
        g = self._arena_grid
        ix, iy = g.world_to_cell(x, y)
        if not g.inside(ix, iy):
            return False
        return self._arena_out[iy, ix] <= self.gp('loc_guard_tol_m')

    def _scan_fit(self, mo, P):
        """Mean distance (m, capped at 0.4) from the scan points (odom frame) to the map's obstacles when placed with
        map -> odom = mo. Lower = the pose explains the scan better."""
        g = self.planner.grid
        c, s_ = math.cos(mo[2]), math.sin(mo[2])
        X = mo[0] + c * P[:, 0] - s_ * P[:, 1]
        Y = mo[1] + s_ * P[:, 0] + c * P[:, 1]
        ix = np.floor((X - g.ox) / g.res).astype(np.int64)
        iy = np.floor((Y - g.oy) / g.res).astype(np.int64)
        ok = (ix >= 0) & (ix < g.w) & (iy >= 0) & (iy < g.h)
        d = np.full(len(X), 0.4)
        d[ok] = np.minimum(self.planner.static_dist[iy[ok], ix[ok]] * g.res, 0.4)
        return float(d.mean())

    def _reseed_amcl(self, mo, now):
        """Tell AMCL where we think the camera is (smoothed map -> odom + odometry), with a tight covariance."""
        try:
            t = self.tf_buffer.lookup_transform(self.gp('odom_frame'), self.base_frame, Time())
        except Exception:  # noqa: BLE001
            return
        tr = t.transform
        c, s_ = math.cos(mo[2]), math.sin(mo[2])
        x = mo[0] + c * tr.translation.x - s_ * tr.translation.y
        y = mo[1] + s_ * tr.translation.x + c * tr.translation.y
        yaw = wrap(mo[2] + yaw_from_quat(tr.rotation))
        m = PoseWithCovarianceStamped()
        m.header.frame_id = self.map_frame
        m.header.stamp = t.header.stamp
        m.pose.pose.position.x, m.pose.pose.position.y = x, y
        q = quat_from_yaw(yaw)
        m.pose.pose.orientation.x, m.pose.pose.orientation.y, m.pose.pose.orientation.z, m.pose.pose.orientation.w = q
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.15 ** 2
        cov[35] = math.radians(8) ** 2
        m.pose.covariance = cov
        self.init_pub.publish(m)
        self._reseed_t = now
        self.get_logger().warn('localisation guard: AMCL disagreed for %.0f s: re-seeded AMCL at our pose (%.2f, %.2f) '
                               '%.0f deg' % (self.gp('loc_reseed_s'), x, y, math.degrees(yaw)))

    def _on_scan(self, msg):
        self.scan = msg
        now = self._now()
        try:
            t = self.tf_buffer.lookup_transform(self.gp('odom_frame'), msg.header.frame_id, Time())
        except Exception:  # noqa: BLE001
            t = None
        if t is not None:
            r = np.asarray(msg.ranges, dtype=np.float64)
            a = msg.angle_min + np.arange(len(r)) * msg.angle_increment
            ok = np.isfinite(r) & (r > msg.range_min) & (r < self.gp('obstacle_memory_range_m'))
            if ok.any():
                yaw = yaw_from_quat(t.transform.rotation)
                c, s = math.cos(yaw), math.sin(yaw)
                lx, ly = r[ok] * np.cos(a[ok]), r[ok] * np.sin(a[ok])
                tx, ty = t.transform.translation.x, t.transform.translation.y
                P = np.stack([tx + lx * c - ly * s, ty + lx * s + ly * c], 1)
                self.mem.append((now, P, (tx, ty)))
                self._scan_odom = (now, P)
                if self.gp('obstacle_persist'):
                    near = r[ok] < self.gp('obstacle_persist_range_m')
                    for cell in set(map(tuple, np.round(P[near] / 0.05).astype(np.int64).tolist())):
                        self.persist[cell] = self.persist.get(cell, 0) + 1
                    self._persist_pts = None
        keep, far, cap = self.gp('obstacle_memory_s'), self.gp('obstacle_memory_moved_m'), self.gp('obstacle_memory_max_s')
        if t is not None:
            sx, sy = t.transform.translation.x, t.transform.translation.y
            self.mem = [m for m in self.mem if now - m[0] <= keep or
                        (now - m[0] <= cap and math.hypot(sx - m[2][0], sy - m[2][1]) < far)]
        else:
            self.mem = [m for m in self.mem if now - m[0] <= keep]

    def _mem_tree(self):
        """KD-tree of the remembered scan points in the map frame (cached for 50 ms), or None."""
        now = self._now()
        if self._mem_cache is not None and now - self._mem_cache[0] < 0.05:
            return self._mem_cache[1]
        tree = None
        if self._persist_pts is None:
            need = self.gp('obstacle_persist_hits')
            cells = [k for k, v in self.persist.items() if v >= need]
            self._persist_pts = np.asarray(cells, dtype=np.float64).reshape(-1, 2) * 0.05
        if self.gp('use_scan_body_check') and (self.mem or len(self._persist_pts)):
            mo = self._map_odom()
            if mo is not None:
                P = np.concatenate([m[1] for m in self.mem] + [self._persist_pts])
                P = np.unique(np.round(P / 0.03).astype(np.int64), axis=0) * 0.03   # thin to a 3 cm grid
                yaw = mo[2]
                c, s = math.cos(yaw), math.sin(yaw)
                tx, ty = mo[0], mo[1]
                tree = cKDTree(np.stack([tx + P[:, 0] * c - P[:, 1] * s, ty + P[:, 0] * s + P[:, 1] * c], 1))
        self._mem_cache = (now, tree)
        return tree

    def _on_command(self, msg):
        c = msg.data.strip().lower()
        if c == 'start':
            self.running = True
        elif c in ('stop', 'pause'):
            self.running = False
            self._stop()
        elif c == 'exit':
            self._head_for_exit('commanded')
        self.get_logger().info('command: %s' % c)

    def _on_exit_color(self, msg):
        c = msg.data.strip().lower()
        if c not in self.waypoints:
            return
        # perception re-sends the colour about once a second while it sees the star; tally the readings and keep the
        # current exit unless another colour clearly outvotes it (2026-12-09: blue -> red -> yellow -> blue flips)
        v = self._exit_votes = getattr(self, '_exit_votes', {})
        v[c] = v.get(c, 0) + 1
        lead = max(v, key=v.get)
        cur = self.exit_color
        if cur is not None and (lead == cur or v[lead] < 2 * v.get(cur, 0) or v[lead] - v.get(cur, 0) < 3):
            return
        if lead != self.exit_color:
            self.exit_color = lead
            c = lead
            self.get_logger().info('EXIT colour: %s (star readings %s)' % (c, v))
            self._publish_report()
            if self.going_to_exit and self.goal and self.goal.get('kind') == 'exit' and self.goal.get('color') != c \
                    and self.state not in (self.DONE, self.RECOVER):
                self.get_logger().info('star read on the way: switching exit %s -> %s' % (self.goal.get('color'), c))
                self._exit_fails = 0
                self._set_state(self.NEXT)

    def _on_target(self, msg):
        try:
            d = json.loads(msg.data)
        except ValueError:
            self.get_logger().warn('bad /perception/target JSON: %s' % msg.data)
            return
        label = str(d.get('label', '')).upper()
        if label not in LABELS:
            return
        conf = float(d.get('confidence', 1.0))
        pose = self._pose()
        x = y = None
        if 'x' in d and 'y' in d:
            x, y = float(d['x']), float(d['y'])
        elif pose is not None and 'range_m' in d and 'bearing_rad' in d:
            r, b = float(d['range_m']), float(d['bearing_rad'])
            x, y = pose[0] + r * math.cos(pose[2] + b), pose[1] + r * math.sin(pose[2] + b)
        elif self.goal is not None and self.goal.get('vp') and self.goal['vp']['looks_at']:
            x, y = self.goal['vp']['looks_at'][0]
        elif pose is not None:
            x, y = pose[0] + 1.5 * math.cos(pose[2]), pose[1] + 1.5 * math.sin(pose[2])
        if x is None:
            return
        # Reports are grouped by position, not by label: one physical board can be reported by several
        # tracks (ByteTrack ids change) and its label can flip (threat/hostage are often confused), and
        # two boards may share a label. Each board's label is the one with the most accumulated confidence.
        R = self.gp('target_merge_radius_m')
        near = [e for e in self.targets if math.hypot(e['x'] - x, e['y'] - y) < R]
        if near:
            e = min(near, key=lambda e: math.hypot(e['x'] - x, e['y'] - y))
            old_label = e['label']
            e['x'] = (e['x'] * e['wsum'] + x * conf) / (e['wsum'] + conf)
            e['y'] = (e['y'] * e['wsum'] + y * conf) / (e['wsum'] + conf)
            e['wsum'] += conf
            e['scores'][label] = e['scores'].get(label, 0.0) + conf
            e['reports'] += 1
            self._keep_snapshot(e, label, d)
            e['label'] = max(e['scores'], key=e['scores'].get)
            if e['label'] != old_label:
                self.get_logger().info('TARGET #%d relabelled %s -> %s (scores %s)' % (
                    e['id'], old_label, e['label'], {k: round(v, 2) for k, v in e['scores'].items()}))
                self._publish_report(write=True)
        else:
            e = {'id': len(self.targets), 'label': label, 'x': x, 'y': y, 'wsum': conf, 'scores': {label: conf},
                 'reports': 1, 'time_s': round(self._elapsed(), 1), 'snaps': {}}
            self._keep_snapshot(e, label, d)
            self.targets.append(e)
            self.get_logger().info('TARGET #%d %s at (%.2f, %.2f) conf %.2f' % (e['id'], label, x, y, conf))
            self._publish_report(write=True)

    @staticmethod
    def _keep_snapshot(e, label, d):
        """Per board and label, remember the perception snapshot of the closest view (largest box)."""
        snap = d.get('snapshot')
        if not snap:
            return
        h = float(d.get('box_h', 0.0))
        old = e['snaps'].get(label)
        if old is None or h >= old[0]:
            e['snaps'][label] = (h, snap)

    def _target_list(self):
        """Boards found so far. label_share = fraction of the accumulated confidence that went to the chosen label."""
        out = []
        for e in self.targets:
            out.append({'id': e['id'], 'label': e['label'], 'x': round(e['x'], 2), 'y': round(e['y'], 2),
                        'label_share': round(e['scores'][e['label']] / sum(e['scores'].values()), 3),
                        'reports': e['reports'], 'first_seen_s': e['time_s']})
            snaps = e.get('snaps', {})
            s = snaps.get(e['label']) or (max(snaps.values()) if snaps else None)
            if s:
                out[-1]['snapshot'] = s[1]
        return out

    # ------------------------------------------------------------------ helpers
    def _now(self):
        """Mission time in seconds from the ROS clock: wall time on the car, simulated time under use_sim_time."""
        return self.get_clock().now().nanoseconds * 1e-9

    def _elapsed(self):
        return 0.0 if self.t0 is None else self._now() - self.t0

    def _map_odom(self):
        """map -> odom (x, y, yaw), with AMCL's corrections applied GRADUALLY (pose_smooth_mps / _dps): a sudden
        AMCL jump is spread over a few seconds instead of throwing the car off its path in one control step.
        Odometry (odom -> car) is used as is, so the car's own motion is never delayed."""
        try:
            t = self.tf_buffer.lookup_transform(self.map_frame, self.gp('odom_frame'), Time())
        except Exception:  # noqa: BLE001
            return self._mo
        raw = (t.transform.translation.x, t.transform.translation.y, yaw_from_quat(t.transform.rotation))
        now = self._now()
        if self._mo is None or self.state in (self.WAIT_MAP, self.LOCALIZE) or self.gp('pose_smooth_mps') <= 0:
            self._mo, self._mo_t = raw, now
            return raw
        if self.gp('loc_guard') and self._arena_out is not None:
            op = self._odom_pose()
            if op is not None:
                def car(mo):
                    c, s_ = math.cos(mo[2]), math.sin(mo[2])
                    return mo[0] + c * op[0] - s_ * op[1], mo[1] + s_ * op[0] + c * op[1]
                if not self._plausible(*car(raw)) and self._plausible(*car(self._mo)):
                    # AMCL says the car is inside a wall / outside the arena, our estimate says it is in free space
                    # (2026-12-09 16:05 run: AMCL jumped 2-4.6 m, put the car outside the left wall, and the car
                    # spent minutes 'boxed in' / 'unreachable'). Keep our estimate (odometry carries it) and,
                    # if this lasts, pull AMCL back to it.
                    self._mo_t = now
                    if self._bad_raw_t is None:
                        self._bad_raw_t = now
                    if now - self._guard_warn > 3.0:
                        self._guard_warn = now
                        rx, ry = car(raw)
                        self.get_logger().warn('localisation guard: ignoring AMCL pose (%.2f, %.2f): inside a wall / '
                                               'outside the arena' % (rx, ry))
                    if now - self._bad_raw_t > self.gp('loc_reseed_s') and now - self._reseed_t > 8.0:
                        self._reseed_amcl(self._mo, now)
                    return self._mo
                # A big jump to a plausible place (2026-12-10 sim: AMCL thrown 5-9 m off stayed inside the arena and
                # was followed). The car never really teleports, so trust odometry unless the scan clearly says
                # otherwise: freeze our estimate, score both poses over several scans, then decide once.
                jump = math.hypot(raw[0] - self._mo[0], raw[1] - self._mo[1])
                ep = self._jump_ep
                if jump > self.gp('loc_jump_check_m') and self._in_obstacle(*car(self._mo)) and \
                        not self._in_obstacle(*car(raw)):
                    # our estimate has the car INSIDE an obstacle and AMCL's doesn't: ours is the wrong one
                    # (2026-12-10 14:42 run: the guard kept ours, stuck inside obstacle 1 for 2+ minutes)
                    if ep is None or not ep.get('accepted'):
                        self.get_logger().warn('localisation guard: our pose is inside an obstacle, accepting AMCL\'s '
                                               '(jump %.2f m)' % jump)
                    ep = self._jump_ep = {'accepted': True}
                if ep is not None and ep.get('accepted'):
                    if jump < self.gp('loc_jump_check_m'):
                        self._jump_ep = None
                elif jump > self.gp('loc_jump_check_m'):
                    if ep is None:
                        ep = self._jump_ep = {'t': now, 'n': 0, 'fr': 0.0, 'fm': 0.0, 'scan_t': None}
                    sc = self._scan_odom
                    if sc is not None and sc[0] != ep['scan_t'] and len(sc[1]) >= 8 and self.planner is not None:
                        ep['scan_t'] = sc[0]
                        ep['n'] += 1
                        ep['fr'] += self._scan_fit(raw, sc[1])
                        ep['fm'] += self._scan_fit(self._mo, sc[1])
                    n = ep['n']
                    fr, fm = (ep['fr'] / n, ep['fm'] / n) if n else (None, None)
                    # accept when AMCL explains the scan clearly better (real scans fit ~0.1-0.4 m, so a relative test;
                    # 14:42 run: AMCL 0.13 vs ours 0.32 m was rejected by the old absolute 0.08 m bar)
                    if n >= self.gp('loc_jump_scans') and fr < fm - self.gp('loc_fit_margin_m'):
                        ep['accepted'] = True
                        self.get_logger().warn('localisation guard: accepting AMCL jump of %.2f m: it fits the scan '
                                               '(%.2f m) and our pose does not (%.2f m) over %d scans' % (jump, fr, fm, n))
                    else:
                        self._mo_t = now
                        if now - self._guard_warn > 3.0:
                            self._guard_warn = now
                            self.get_logger().warn('localisation guard: holding against an AMCL jump of %.2f m (scan fit '
                                                   'AMCL %s / ours %s m over %d scans)' % (
                                                       jump, '-' if fr is None else '%.2f' % fr,
                                                       '-' if fm is None else '%.2f' % fm, n))
                        # pull AMCL back only when it does NOT fit the scan better than our pose
                        if now - ep['t'] > self.gp('loc_reseed_s') and now - self._reseed_t > 8.0 and \
                                (n == 0 or fr >= fm - 0.02):
                            self._reseed_amcl(self._mo, now)
                            self._jump_ep = None
                        return self._mo
                else:
                    self._jump_ep = None
                self._bad_raw_t = None
        dt = min(max(now - self._mo_t, 0.0), 0.5)
        self._mo_t = now
        dx, dy = raw[0] - self._mo[0], raw[1] - self._mo[1]
        d = math.hypot(dx, dy)
        lim = self.gp('pose_smooth_mps') * dt
        if d > lim:
            dx, dy = dx * lim / d, dy * lim / d
        dth = wrap(raw[2] - self._mo[2])
        lth = math.radians(self.gp('pose_smooth_dps')) * dt
        dth = max(-lth, min(lth, dth))
        self._mo = (self._mo[0] + dx, self._mo[1] + dy, wrap(self._mo[2] + dth))
        if d > 0.3 and now - self._mo_warn > 2.0:
            self._mo_warn = now
            self.get_logger().warn('localisation correction of %.2f m: applying it gradually' % d)
            if d > 2.0:
                self.get_logger().error('map -> odom is %.1f m away from where it was: is a second ZED node or a '
                                        'second localisation running (it would publish its own map -> odom)? '
                                        'Check: ps aux | grep zed_wrapper' % d)
        return self._mo

    def _speed(self):
        """Ground speed (m/s, no sign) from odometry over the last ~0.4 s."""
        h = self._odom_hist
        if len(h) < 2 or h[-1][0] - h[0][0] < 0.15:
            return 0.0
        return math.hypot(h[-1][1] - h[0][1], h[-1][2] - h[0][2]) / (h[-1][0] - h[0][0])

    def _pose(self):
        try:
            t = self.tf_buffer.lookup_transform(self.gp('odom_frame'), self.base_frame, Time())
        except Exception:  # noqa: BLE001 - tf2 raises several types
            return None
        nw = self._now()
        if not self._odom_hist or nw - self._odom_hist[-1][0] > 0.02:
            self._odom_hist.append((nw, t.transform.translation.x, t.transform.translation.y))
            while len(self._odom_hist) > 2 and nw - self._odom_hist[0][0] > 0.4:
                self._odom_hist.pop(0)
        mo = self._map_odom()
        if mo is None:
            return None
        tr = t.transform
        c, s = math.cos(mo[2]), math.sin(mo[2])
        ox, oy = tr.translation.x, tr.translation.y
        yaw = wrap(mo[2] + yaw_from_quat(tr.rotation))
        bx, by = mo[0] + c * ox - s * oy, mo[1] + s * ox + c * oy
        off = self.gp('control_point_offset_m')
        return (bx - off * math.cos(yaw), by - off * math.sin(yaw), yaw)

    def _odom_pose(self):
        """Control point in the ODOM frame (odometry only, no AMCL): for measuring short distances (nudge, reverse),
        which must not be disturbed by map corrections."""
        try:
            t = self.tf_buffer.lookup_transform(self.gp('odom_frame'), self.base_frame, Time())
        except Exception:  # noqa: BLE001
            return None
        tr = t.transform
        yaw = yaw_from_quat(tr.rotation)
        off = self.gp('control_point_offset_m')
        return (tr.translation.x - off * math.cos(yaw), tr.translation.y - off * math.sin(yaw), yaw)

    def _pose_unused(self):
        try:
            t = self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, Time())
        except Exception:  # noqa: BLE001 - tf2 raises several types
            return None
        tr = t.transform
        yaw = yaw_from_quat(tr.rotation)
        off = self.gp('control_point_offset_m')
        # use the rear-axle point for pure pursuit geometry
        return (tr.translation.x - off * math.cos(yaw), tr.translation.y - off * math.sin(yaw), yaw)

    def _set_state(self, s):
        if s != self.state:
            self.get_logger().info('state %s -> %s' % (self.state, s))
            self.state = s
            self.state_t = self._now()
            self.state_pub.publish(String(data=s))

    def _send(self, lin, units):
        t = Twist()
        t.linear.x = float(lin)
        t.angular.z = float(car_model.angular_from_units(units))
        self.cmd_pub.publish(t)
        if lin > 0.0:
            self._last_fwd_t = self._now()
            self._braked = False
        elif lin < 0.0:
            self._last_rev_t = self._now()
        if lin != 0.0:
            # remember the latest moving command: driving the opposite way with the same steering retraces it
            self.last_motion = (1 if lin > 0 else -1, units)

    def _limit(self, lin):
        """Speed limit for forward driving. 104 keeps accelerating (0.08 -> 0.56 m/s in 3 s on the floor,
        2026-12-08) and nothing below 104 moves the car: hold 104 until the car does max_speed_mps, coast in neutral
        until it drops 0.05 m/s below that."""
        vmax = self.gp('max_speed_mps')
        if vmax <= 0 or lin <= 0:
            return lin
        v = self._speed()
        if self._gov_on and v > vmax:
            self._gov_on = False
        elif not self._gov_on and v < vmax - 0.05:
            self._gov_on = True
        return lin if self._gov_on else 0.0

    def _stop(self):
        """Stop. Right after driving forward this brakes actively: the ESC treats the first reverse command after
        forward motion as a BRAKE (it only reverses after neutral + a second pull), and without it the car coasts
        ~0.3 m after a stop (2026-12-08: it rolled into the corner of an obstacle that way)."""
        now = self._now()
        # brake right after a forward command, or (once) while still coasting forward after one (speed limiter)
        coasting = (not self._braked and self._last_fwd_t > self._last_rev_t and now - self._last_fwd_t < 3.0
                    and self._speed() > 0.1)
        if (now - self._last_fwd_t < 0.2 or coasting) and now >= self._brake_until:
            self._brake_until = now + self.gp('brake_s')
            self._braked = True
        if now < self._brake_until and self.gp('brake_s') > 0:
            t = Twist()
            t.linear.x = float(self.gp('brake_linear_x'))
            self.cmd_pub.publish(t)
            return
        self.cmd_pub.publish(Twist())

    def _all_found(self):
        # off by default (2026-12-09): there can be several boards of each type, so finding one of each is no
        # reason to stop exploring; the mission covers every viewpoint (or until time_limit_s), then exits
        if not self.gp('exit_when_all_found'):
            return False
        found = set(e['label'] for e in self.targets)
        return all(l in found for l in self.expected) and self.exit_color is not None

    # ------------------------------------------------------------------ route
    def _leg_cost(self, x, y, yaw, v, first=False):
        """Cost of driving from (x, y) facing yaw to viewpoint v and facing its yaw there: distance + turn_cost_m per
        180 deg of turning to set off towards it and to face v's direction on arrival."""
        d = math.hypot(v['x'] - x, v['y'] - y)
        k = self.gp('turn_cost_next_m' if first else 'turn_cost_m') / math.pi
        if d < 0.3:
            return d + k * abs(wrap(v['yaw'] - yaw))
        b = math.atan2(v['y'] - y, v['x'] - x)
        return d + k * (abs(wrap(b - yaw)) + abs(wrap(v['yaw'] - b)))

    def _order_by_heading(self, pose, pts):
        """Order viewpoints from pose (x, y, yaw): greedy on _leg_cost, then 2-opt on the total. After a viewpoint
        the car faces that viewpoint's yaw."""
        pts = list(pts)
        if len(pts) < 2:
            return pts

        def total(r):
            x, y, yaw = pose
            c = 0.0
            for i, v in enumerate(r):
                c += self._leg_cost(x, y, yaw, v, first=(i == 0))
                x, y, yaw = v['x'], v['y'], v['yaw']
            return c
        route, cur = [], tuple(pose)
        while pts:
            j = min(range(len(pts)), key=lambda k: self._leg_cost(cur[0], cur[1], cur[2], pts[k], first=not route))
            v = pts.pop(j)
            route.append(v)
            cur = (v['x'], v['y'], v['yaw'])
        best = total(route)
        improved, t_end = True, time.time() + 0.3
        while improved and time.time() < t_end:
            improved = False
            for i in range(0, len(route) - 1):
                for k in range(i + 1, len(route)):
                    new = route[:i] + route[i:k + 1][::-1] + route[k + 1:]
                    c = total(new)
                    if c + 1e-6 < best:
                        route, best, improved = new, c, True
        # keep going the way the car faces (user, 2026-12-10): if the first viewpoint is behind the car and one ahead
        # is not much further away, take that one first (sim: after viewpoint 5 the tour picked 15, behind the car,
        # and the K-turn timed out)
        x, y, yaw = pose
        ahead = math.radians(self.gp('ahead_deg'))

        def behind(v):
            d = math.hypot(v['x'] - x, v['y'] - y)
            return d > 0.3 and abs(wrap(math.atan2(v['y'] - y, v['x'] - x) - yaw)) > ahead
        if behind(route[0]):
            d0 = math.hypot(route[0]['x'] - x, route[0]['y'] - y)
            lim = max(self.gp('ahead_extra_m') + d0, 1.5 * d0)
            fronts = [v for v in route if not behind(v) and math.hypot(v['x'] - x, v['y'] - y) <= lim]
            if fronts:
                v = min(fronts, key=lambda v: self._leg_cost(x, y, yaw, v, first=True))
                route.remove(v)
                route.insert(0, v)
        return route

    def _order_route(self, start_xy):
        pts = list(self.viewpoints)
        route = []
        cur = start_xy
        while pts:
            j = min(range(len(pts)), key=lambda k: math.hypot(pts[k]['x'] - cur[0], pts[k]['y'] - cur[1]))
            route.append(pts.pop(j))
            cur = (route[-1]['x'], route[-1]['y'])

        def tour_len(r):
            p = [start_xy] + [(v['x'], v['y']) for v in r]
            return path_length(p)

        improved = True
        while improved and len(route) > 3:
            improved = False
            for i in range(0, len(route) - 1):
                for k in range(i + 1, len(route)):
                    new = route[:i] + route[i:k + 1][::-1] + route[k + 1:]
                    if tour_len(new) + 1e-6 < tour_len(route):
                        route, improved = new, True
        return route

    def _start_goal(self, goal, pose):
        """goal: dict(kind, x, y, yaw or None, vp). Plans and enters DRIVE; returns False if unreachable."""
        self.goal = goal
        goal['on_leg'] = False
        if goal.get('leg') and self._start_on_leg(goal, pose):
            return True
        if self.gp('forward_only'):
            if self._plan_forward(goal, pose):
                return True
            if goal['kind'] != 'exit':
                return False
            self.get_logger().warn('no forward-only path to the exit: using A* (may need to reverse)')
        target = (goal['x'], goal['y'])
        waypoints_seq = [target]
        if goal.get('yaw') is not None:
            # straight run-in so the car arrives facing `yaw`; shorten it if the full one isn't clear
            amax = self.gp('approach_distance_m')
            need = self.gp('lethal_radius_m') + 0.1
            for a in (amax, amax * 0.7, amax * 0.5):
                c, s = math.cos(goal['yaw']), math.sin(goal['yaw'])
                pre = (goal['x'] - a * c, goal['y'] - a * s)
                if all(self.planner.clearance_m(goal['x'] - k * a * c, goal['y'] - k * a * s) >= need
                       for k in (0.33, 0.66, 1.0)):
                    waypoints_seq = [pre, target]
                    break
        path = []
        cur = (pose[0], pose[1])
        for wp in waypoints_seq:
            seg = self.planner.plan(cur, wp)
            if seg is None:
                if wp is target:
                    return False
                continue
            path += seg if not path else seg[1:]
            cur = wp
        if not path:
            return False
        self.path = path
        self.path_idx = 0
        self.goal_t = self._now()
        self.progress_ref = (self._now(), pose[0], pose[1])
        self._publish_path()
        self._set_state(self.DRIVE)
        return True

    def _seen_obstacles_map(self):
        """Obstacles the camera has seen this run (persistent cells, seen in several scans) in the map frame."""
        if self._persist_pts is None:
            self._mem_tree()            # refreshes _persist_pts
        P = self._persist_pts
        if P is None or not len(P):
            return []
        mo = self._map_odom()
        if mo is None:
            return []
        c, s = math.cos(mo[2]), math.sin(mo[2])
        tx, ty = mo[0], mo[1]
        return np.stack([tx + P[:, 0] * c - P[:, 1] * s, ty + P[:, 0] * s + P[:, 1] * c], 1).tolist()

    def _requeue(self, vp, why):
        """Give a viewpoint that failed one more try at the end of the route (from wherever the car is then)."""
        if vp is None or vp.get('retried') or vp['id'] in self.dropped_ids:
            return False
        vp['retried'] = True
        self.route.append(vp)
        self.get_logger().warn('viewpoint %s: %s -- will try it again at the end' % (vp['id'], why))
        return True

    def _plan_forward(self, goal, pose):
        """Forward-only path to the goal (facing its yaw if it has one). Enters DRIVE and returns True if found."""
        t = time.time()
        # plan around what the camera has really seen too, not only the map: the map can be off by ~0.3 m
        # (2026-12-08: the car clipped the middle obstacle, which the camera saw 0.3 m closer than the map has it)
        seen = self._seen_obstacles_map()
        if seen:
            res = self.planner.grid.res
            cells = {(int(math.floor(x / res)), int(math.floor(y / res))) for x, y in seen}
            self.planner.add_obstacles_world([((i + 0.5) * res, (j + 0.5) * res) for i, j in cells])
        name = goal['vp']['id'] if goal.get('vp') else goal.get('color')
        # where the car may stop: the viewpoint (moved back from obstacles if needed), else nearby stand-off spots
        # that look at the same target from about the same side -- so a viewpoint is not dropped for being tight
        if goal['kind'] == 'viewpoint' and not goal.get('adjusted'):
            tg = [tuple(q) for q in goal['vp'].get('looks_at', [])]
            cands = []
            a = self.fwd.adjust_goal(goal['x'], goal['y'], goal['yaw'], tg)
            if a is not None:
                cands.append((a[0], a[1], 'viewpoint' if a[2] < 0.01 else 'viewpoint moved %.2f m from obstacles' % a[2]))
            for sx, sy, _ in self.fwd.standoffs(goal['x'], goal['y'], goal['yaw'], tg, n=self.gp('fwd_standoff_tries')):
                if all(math.hypot(sx - cx, sy - cy) > 0.25 for cx, cy, _ in cands):
                    cands.append((sx, sy, 'stand-off %.2f m from the viewpoint' % math.hypot(sx - goal['x'], sy - goal['y'])))
            cands = cands[:self.gp('fwd_standoff_tries')]
        else:
            cands = [(goal['x'], goal['y'], 'goal')]
        if not cands:
            self.get_logger().warn('viewpoint %s: no spot near it where the car fits' % name)
            return False
        want_yaw = goal.get('yaw') if self.gp('fwd_arrive_heading') else None
        r, how = None, ''
        for plain in ((False, True) if seen else (False,)):
            if plain:
                # remembered camera obstacles (smeared by small pose errors) can close every gap: try the plain map;
                # the live camera check while driving still stops the car before anything really there
                near = min(math.hypot(x - pose[0], y - pose[1]) for x, y in seen)
                self.get_logger().warn('no forward path to %s around %d remembered obstacle points (nearest %.2f m): '
                                       'trying the plain map' % (name, len(seen), near))
                self.planner.reset_dynamic()
            for cx, cy, what in cands:
                r = self.fwd.plan(pose, (cx, cy), want_yaw, yaw_tol_deg=self.gp('fwd_yaw_tol_deg'))
                if r is None and want_yaw is not None:
                    r = self.fwd.plan(pose, (cx, cy), None)
                if r is not None:
                    goal['x'], goal['y'], goal['adjusted'] = cx, cy, True
                    how = what + (', plain map' if plain else '')
                    break
            if r is not None:
                break
        if r is None:
            self.get_logger().warn('no forward-only path to %s (%d spots tried, %.1f s)' % (name, len(cands),
                                                                                         time.time() - t))
            return False
        pts, th = r
        goal['fwd'] = True
        self.path = pts
        self.path_idx = 0
        self.goal_t = self._now()
        self.progress_ref = (self._now(), pose[0], pose[1])
        self._publish_path()
        self._set_state(self.DRIVE)
        self.get_logger().info('forward path to %s: %.1f m, %s (planned in %.1f s)' % (
            name, path_length(pts), how, time.time() - t))
        return True

    def _forward_recover(self, pose, why):
        """Forward-only reaction to an obstacle / lost path: replan forward from here. If there is no forward way
        to the goal but the car can still drive forward somewhere, skip the goal. Returns False only if the car
        cannot move forward at all (then the caller may reverse, as the last resort)."""
        if self.goal is not None and self.goal.get('fwd') and self._plan_forward(self.goal, pose):
            self.get_logger().info('re-planned forward (%s)' % why)
            return True
        h = int(round(pose[2] / self.fwd.dth)) % self.fwd.n
        if self.fwd.has_exit(pose[0], pose[1], h, dist=0.8):
            self.get_logger().warn('no forward way to this goal (%s): skipping it, no reversing' % why)
            if self.goal is not None:
                self._requeue(self.goal.get('vp'), 'no forward way now')
            self._set_state(self.NEXT)
            return True
        self.get_logger().warn('cannot drive forward anywhere from here (%s): reversing as the last resort' % why)
        return False

    def _start_on_leg(self, goal, pose):
        """Follow the planner's precomputed leg from the point nearest the car, if the car is on it (position and
        heading) and the rest of the leg is still clear (dynamic obstacles are added during recoveries)."""
        leg = goal['leg']
        jd, jh = self.gp('plan_join_m'), math.radians(self.gp('plan_join_deg'))
        best, best_d = None, jd
        along = 0.0
        for i, q in enumerate(leg[:-1]):
            x, y, th = q[0], q[1], q[2]
            if i and self.taught:
                along += math.hypot(x - leg[i - 1][0], y - leg[i - 1][1])
                if along > 1.0:
                    break        # join near the start of a taught leg only (it may pass the same spot again)
            d = math.hypot(x - pose[0], y - pose[1])
            if d < best_d and abs(wrap(th - pose[2])) < jh:
                best, best_d = i, d
        if best is None:
            self.get_logger().info('not on the plan leg to %s (%s): using A*' % (
                goal['vp']['id'] if goal.get('vp') else goal.get('color'), goal['kind']))
            return False
        rest = leg[best:]
        if not self.taught and self._leg_body_clearance(rest) < self.gp('plan_min_body_clearance_m'):
            self.get_logger().info('plan leg blocked (obstacle seen): using A*')
            return False
        self.path = [(q[0], q[1]) for q in rest]
        if goal['kind'] == 'viewpoint':
            # the leg ends exactly on the (shifted) viewpoint
            goal['x'], goal['y'] = rest[-1][0], rest[-1][1]
        goal['on_leg'] = True
        if self.taught:
            # follow it as driven: forward stretches like a forward-planned path, reverse stretches backwards;
            # checks against the live camera, not the map
            goal['fwd'] = goal['taught'] = goal['adjusted'] = True
            segs = []
            for q in rest:
                dq = q[3] if len(q) > 3 else 1
                if not segs or segs[-1][0] != dq:
                    segs.append((dq, [] if not segs else [segs[-1][1][-1]]))
                segs[-1][1].append((q[0], q[1]))
            segs = [sg for sg in segs if len(sg[1]) >= 2]
            goal['end'] = (goal['x'], goal['y'])
            goal['segs'] = segs[1:]
            self.goal_t = self._now()
            if self._taught_segment(segs[0], pose):
                self.get_logger().info('following taught leg (%.1f m, %d reverse stretches) to %s' % (
                    path_length([(q[0], q[1]) for q in rest]), sum(1 for d, _ in segs if d < 0),
                    goal['vp']['id'] if goal.get('vp') else goal.get('color')))
                return True
        self.path_idx = 0
        self.goal_t = self._now()
        self.progress_ref = (self._now(), pose[0], pose[1])
        self._publish_path()
        self._set_state(self.DRIVE)
        self.get_logger().info('following plan leg (%d pts, %.1f m) to %s' % (
            len(self.path), path_length(self.path), goal['vp']['id'] if goal.get('vp') else goal.get('color')))
        return True

    def _taught_segment(self, seg, pose):
        """Start one stretch of a taught leg: forward -> DRIVE, reverse -> RFOLLOW. Its end is the goal point."""
        d, pts = seg
        self.path = list(pts)
        self.path_idx = 0
        self.goal['x'], self.goal['y'] = pts[-1]
        self.progress_ref = (self._now(), pose[0], pose[1])
        self._publish_path()
        if d < 0:
            self.rev_follow = {'t0': self._now(), 'blocked_t': None}
            self._set_state(self.RFOLLOW)
        else:
            self._set_state(self.DRIVE)
        return True

    def _taught_next(self, pose):
        """End of a stretch: start the next one, if any. Returns True if one was started."""
        g = self.goal
        if g is None or not g.get('segs'):
            return False
        seg = g['segs'].pop(0)
        self.get_logger().info('taught leg: now %s %.1f m' % ('REVERSING' if seg[0] < 0 else 'forward',
                                                             path_length(seg[1])))
        return self._taught_segment(seg, pose)

    def _taught_arrived(self, pose):
        g = self.goal
        dgoal = math.hypot(g['x'] - pose[0], g['y'] - pose[1])
        if g['kind'] == 'exit':
            self._finish('reached exit %s' % g.get('color'))
        else:
            self.get_logger().info('at viewpoint %s: %.2f m off' % (g['vp']['id'], dgoal))
            self._set_state(self.DWELL)

    def _run_rfollow(self, pose, now):
        """Drive a taught reverse stretch backwards along the recorded track (pure pursuit on the rear axle with
        the car's heading flipped; the steering is the mirror image). Uses the ESC's brake-then-reverse sequence."""
        R = self.rev_follow
        x, y, yaw = pose
        end = self.path[-1]
        # remaining length along the stretch from the nearest point
        alpha_v, kappa_v = self._pure_pursuit((x, y, wrap(yaw + math.pi)))
        rem = path_length([(x, y)] + self.path[self.path_idx + 1:]) if self.path_idx < len(self.path) - 1 else \
            math.hypot(end[0] - x, end[1] - y)
        # passed the end (projected along the last bit) or close enough, allowing for the coast after neutral
        passed = False
        if len(self.path) >= 2:
            ax, ay = self.path[-2]
            vx, vy = end[0] - ax, end[1] - ay
            passed = (x - end[0]) * vx + (y - end[1]) * vy > 0
        if rem < self.gp('taught_reverse_stop_early_m') or passed:
            self.cmd_pub.publish(Twist())
            self.get_logger().info('reverse stretch done (%.2f m from its end)' % math.hypot(end[0] - x, end[1] - y))
            if not self._taught_next(pose):
                self._taught_arrived(pose)
            return
        units = self.geom.units_for_curvature(-kappa_v)
        units = max(-car_model.STEER_UNITS_MAX, min(car_model.STEER_UNITS_MAX, units))
        # nothing seen behind (no rear camera: only obstacles remembered from the front camera)
        if self.gp('reverse_check_behind') and not self._arc_clear(pose, -1, units, dist=0.3, use_map=False):
            self.cmd_pub.publish(Twist())
            if R['blocked_t'] is None:
                R['blocked_t'] = now
                self.get_logger().warn('reverse stretch: something remembered behind, waiting')
            elif now - R['blocked_t'] > 4.0:
                self.get_logger().warn('reverse stretch blocked: skipping the rest of this leg')
                self.goal['segs'] = []
                self._set_state(self.NEXT)
            return
        if R['blocked_t'] is not None:
            R['blocked_t'] = None
            R['t0'] = now           # restart the ESC sequence
        # not moving after the sequence had time to work: restart it (the ESC may have missed the reverse)
        t_ref, x_ref, y_ref = self.progress_ref
        if math.hypot(x - x_ref, y - y_ref) > 0.05:
            self.progress_ref = (now, x, y)
        elif now - t_ref > 5.0:
            self.get_logger().warn('reverse stretch: car not moving, restarting the reverse sequence')
            R['t0'] = now
            self.progress_ref = (now, x, y)
        if now - self.goal_t > self.gp('goal_timeout_s'):
            self.get_logger().warn('goal timeout (reversing)')
            self._set_state(self.NEXT)
            return
        self._reverse_cmd(now - R['t0'], units, max_m=1e9)

    def _next_goal(self, pose):
        # The pose says the car is inside an obstacle / outside the court: localisation is off (2026-12-09: pose
        # x = -4.8, inside the left wall; 28 viewpoints marked unreachable and the exit 'not plannable' from there).
        # Planning from there is meaningless: stand still and let AMCL / the smoothing settle first (bounded).
        now = self._now()
        if self.planner is not None and self.planner.clearance_m(pose[0], pose[1]) <= 0.0:
            if self._loc_wait_t is None:
                self._loc_wait_t = now
                self.get_logger().warn('pose (%.2f, %.2f) is inside an obstacle / outside the map: waiting for '
                                       'localisation before planning' % (pose[0], pose[1]))
            if now - self._loc_wait_t < self.gp('loc_wait_s'):
                return                      # stays in NEXT (stopped); tried again next tick
        self._loc_wait_t = None
        if self.planner is not None:
            self.planner.reset_dynamic()
        self.recoveries = 0
        if not self.going_to_exit:
            if self.pass_through and self._passes > 1 and self.exit_color:
                self._head_for_exit('star read on the repeat lane pass')
            if self._all_found():
                self._head_for_exit('all targets and exit found')
            elif self._elapsed() > self.gp('time_limit_s'):
                self._head_for_exit('time limit')
        if self.going_to_exit:
            c = self.exit_color or self._fallback_exit(pose)
            x, y = self.waypoints[c]
            # drive straight into the square from the arena side (a 1 m run-in, approach_distance_m): the green
            # square is a pocket between the wall and a post, entered side-on it bumped 13 times (sim, 2026-12-11)
            yaw_in = -math.pi / 2 if y < 0 else math.pi / 2
            if self._start_goal({'kind': 'exit', 'x': x, 'y': y, 'yaw': yaw_in, 'vp': None, 'color': c,
                                 'leg': self.plan_exits.get(c)}, pose):
                return
            # never give up on the exit (2026-12-09: the mission ended with 'exit unreachable' and the car sat still):
            # back out a little and plan again; without a star, move on to the next most reachable square
            self._exit_fails += 1
            self.get_logger().error('cannot plan to exit %s (%d): backing out and trying again' % (c, self._exit_fails))
            if not self.exit_color and self._exit_fails % 3 == 0:
                self._fallback_bad.add(c)
                self._fallback = None
                self.get_logger().warn('fallback exit %s given up: choosing another square' % c)
            self.goal = None
            self.recoveries = 0
            self._begin_recover(pose, 'exit not plannable from here')
            return
        if self.route and not self.plan_ordered:
            # re-order what is left from where the car actually is and the way it actually faces
            self.route = self._order_by_heading(pose, self.route)
        first = True
        later = []          # failed here: tried again after the next viewpoint that works
        fails = 0
        while self.route:
            vp = self.route.pop(0)
            if self._start_goal({'kind': 'viewpoint', 'x': vp['x'], 'y': vp['y'], 'yaw': vp['yaw'], 'vp': vp,
                                 'leg': vp.get('leg')}, pose):
                self._boxed_tries = 0
                self._pass_ok = True
                self.route.extend(later)
                return
            if first and self.gp('forward_only') and self.fwd is not None and self._boxed_tries < 2:
                h = int(round(pose[2] / self.fwd.dth)) % self.fwd.n
                if not self.fwd.has_exit(pose[0], pose[1], h, dist=0.8):
                    # boxed in (stopped facing something): back out, then try this viewpoint again, instead of
                    # skipping every remaining viewpoint from a spot the car can't drive out of
                    self._boxed_tries += 1
                    self.route.insert(0, vp)
                    self.get_logger().warn('no forward way out of here: backing out, then trying again')
                    self.goal = None
                    self.recover_plan = {'units': 0.0, 'rear_ok': self._rear_clear(pose, 0.0)}
                    self._set_state(self.RECOVER)
                    return
            first = False
            fails += 1
            if not vp.get('retried'):
                vp['retried'] = True
                later.append(vp)
                self.get_logger().warn('viewpoint %s unreachable from here: will try it again later' % vp['id'])
            else:
                self.get_logger().warn('viewpoint %s unreachable again, skipping' % vp['id'])
            if fails >= 5 and self._boxed_tries < 2:
                # nothing works from this spot: move (back out a little) and try again rather than drop the route
                self._boxed_tries += 1
                for v in later:      # one more chance after backing out, but never more than max_attempts in all
                    v['attempts'] = v.get('attempts', 0) + 1
                    v['retried'] = v['attempts'] >= self.gp('max_attempts_per_viewpoint')
                self.route = later + self.route
                self.get_logger().warn('%d viewpoints in a row unreachable from here: backing out, then trying again'
                                       % fails)
                self.goal = None
                self.recover_plan = {'units': 0.0, 'rear_ok': self._rear_clear(pose, 0.0)}
                self._set_state(self.RECOVER)
                return
        if later:
            self.get_logger().warn('viewpoints %s could not be reached: skipping them' % [v['id'] for v in later])
        # Lane route (user, 2026-12-11): the sweep is the search -- when it is done, the exit takes over (an exit
        # by 5 min scores full time points). Only if the star has not been read yet is the route driven again
        # (the time-based exit still forces the car out in time).
        if self.pass_through and (self.exit_color or self._elapsed() >= self.gp('time_limit_s')):
            self._head_for_exit('lane route finished')
            self._next_goal(pose)
            return
        # User 2026-12-11 (the 11:39 run did 3 passes and took too long): once every viewpoint was reached or given
        # up on and the star has been read, the exit takes over. No star yet -> search again (time limit still applies).
        missing = [v for v in self.viewpoints if v['id'] not in self.visited_ids and v['id'] not in self.dropped_ids]
        if self.gp('exit_after_route') and self.exit_color and not missing:
            self._head_for_exit('all viewpoints done and the star was read')
            self._next_goal(pose)
            return
        # Leave only at the time limit (user, 2026-12-09): route done early -> go again. First the viewpoints never
        # reached, then (all reached) another full pass, each ordered nearest-first from where the car is.
        if self._elapsed() < self.gp('time_limit_s'):
            if not self._pass_ok:
                # nothing could even be started in the last pass: move a little before planning everything again
                self._pass_ok = True
                self.get_logger().warn('no viewpoint reachable from here: backing out, then trying the route again')
                self.goal = None
                self.recoveries = 0
                self._begin_recover(pose, 'no viewpoint reachable')
                self.route = []
                self._rebuild_route(pose)
                return
            self._rebuild_route(pose)
            self._next_goal(pose)
            return
        self._head_for_exit('route finished')
        self._next_goal(pose)

    def _mark_passed(self, pose):
        """Viewpoints the car comes within viewpoint_done_radius_m of are done: dropped from the route; if it is the
        current goal, the car moves on to the next one straight away."""
        r = self.gp('pass_radius_m') if self.pass_through else self.gp('viewpoint_done_radius_m')
        if r <= 0 or self.going_to_exit or self.t0_wall is None:
            return
        if not self.pass_through:
            r += self.gp('viewpoint_done_margin_m')
        x, y = pose[0], pose[1]
        # lane route: only the next points in driving order (the neighbouring lane passes close by)
        cands = self.route[:2] if self.pass_through else self.route
        near = [v for v in cands if math.hypot(v['x'] - x, v['y'] - y) <= r]
        for v in near:
            self.route.remove(v)
        g = self.goal
        cur = g['vp'] if g is not None and g.get('kind') == 'viewpoint' and g.get('vp') is not None else None
        goal_done = cur is not None and self.state in (self.DRIVE, self.TURN, self.RECOVER) and \
            math.hypot(cur['x'] - x, cur['y'] - y) <= r
        if goal_done and self.pass_through and self.gp('pass_pause_s') > 0 and self.state != self.RECOVER:
            # pausing lane route: stop ON the point (arrival check, goal_tolerance_m), where the next leg starts --
            # stopping 0.5 m short left the car off the next leg (A* instead of the planned curve)
            goal_done = False
        if goal_done:
            near.append(cur)
        new = [v for v in near if v['id'] not in self.visited_ids]
        for v in new:
            self.visited_ids.add(v['id'])
            self.visited += 1
        if new:
            self.get_logger().info('within %.1f m of %s %s: counted as done' % (
                r, 'route point(s)' if self.pass_through else 'viewpoint(s)', [v['id'] for v in new]))
        if goal_done:
            g['passed'] = True            # a recovery in progress ends in _replan, which then moves on
        if goal_done and self.state != self.RECOVER:
            if self.pass_through and self.gp('pass_pause_s') > 0:
                self._stop()              # lane route: short stop so the camera gets sharp frames
                self._set_state(self.DWELL)
                return
            self.goal = None
            if not self.pass_through:     # lane route without pause: keep rolling into the next leg
                self._stop()
            self._set_state(self.NEXT)

    def _exit_inside(self, pose):
        """Scoring rule: the run ends when the WHOLE car is inside the exit zone. Finish as soon as the body outline
        is inside the (measured, smaller than the taped 1.5 m) square, wherever the car is in it -- no need to reach
        the centre through a narrow mouth."""
        g = self.goal
        if not self.going_to_exit or g is None or g.get('kind') != 'exit' or self.state == self.DONE:
            return False
        c = g.get('color')
        if c not in self.waypoints:
            return False
        cx, cy = self.waypoints[c]
        sw, sh = getattr(self, 'square_size', {}).get(c, (0.9, 0.9))
        m = self.gp('exit_inside_margin_m')
        co, si = math.cos(pose[2]), math.sin(pose[2])
        for bx, by in self._body_outline():
            x, y = pose[0] + bx * co - by * si, pose[1] + bx * si + by * co
            if abs(x - cx) > sw / 2 - m or abs(y - cy) > sh / 2 - m:
                return False
        self._finish('reached exit %s (whole car inside the square)' % c)
        return True

    def _check_progress(self, pose, now):
        """Stop wasting time on one viewpoint / one area. Returns True if it changed the state."""
        g = self.goal
        if g is None or g.get('kind') != 'viewpoint' or self.going_to_exit or self.state == self.DWELL:
            self._area = None
            return False
        if 'first_t' not in g:
            g['first_t'] = now
            L = path_length(self.path) if self.path else math.hypot(g['x'] - pose[0], g['y'] - pose[1])
            g['budget'] = self.gp('viewpoint_budget_s') + L / max(self.gp('viewpoint_travel_mps'), 0.05)
        vp = g.get('vp')
        why = None
        if now - g['first_t'] > g['budget']:
            why = 'not reached in %.0f s (%.0f s + travel)' % (g['budget'], self.gp('viewpoint_budget_s'))
        a = self._area
        if a is None or math.hypot(pose[0] - a[0], pose[1] - a[1]) > self.gp('area_stuck_m'):
            self._area = (pose[0], pose[1], now)
        elif now - a[2] > self.gp('area_stuck_s'):
            why = 'stayed within %.1f m for %.0f s' % (self.gp('area_stuck_m'), now - a[2])
            # also drop the other viewpoints right here: they would keep the car in the same spot
            near = [v for v in self.route if math.hypot(v['x'] - pose[0], v['y'] - pose[1]) < 1.2]
            for v in near:
                self.route.remove(v)
                self.dropped_ids.add(v['id'])
            if near:
                self.get_logger().warn('also dropping nearby viewpoints %s' % [v['id'] for v in near])
            self._area = None
        if why is None:
            return False
        if vp is not None:
            vp['retried'] = True
            self.dropped_ids.add(vp['id'])
            if vp in self.route:
                self.route.remove(vp)
        self.get_logger().warn('viewpoint %s: %s -- dropping it, moving on' % (vp['id'] if vp else '?', why))
        self.goal = None
        self._stop()
        self._set_state(self.NEXT)
        return True

    def _rebuild_route(self, pose):
        if self.pass_through:
            # lane route again (star not read yet): in its own order, from the point nearest ahead of the car
            self._passes += 1
            vs = list(self.viewpoints)
            for v in vs:
                v['retried'] = False
                v['attempts'] = 0

            def ahead_cost(v):
                d = math.hypot(v['x'] - pose[0], v['y'] - pose[1])
                b = abs(wrap(math.atan2(v['y'] - pose[1], v['x'] - pose[0]) - pose[2]))
                return d + (3.0 if b > math.pi / 2 else 0.0) + (5.0 if d < self.gp('pass_radius_m') else 0.0)
            k = min(range(len(vs)), key=lambda i: ahead_cost(vs[i]))
            self.route = vs[k:] + vs[:k]
            self._pass_ok = False
            self.get_logger().warn('lane route done, star not read yet (%.0f s left): driving it again from point %s'
                                   % (self.gp('time_limit_s') - self._elapsed(), vs[k]['id']))
            return
        missing = [v for v in self.viewpoints if v['id'] not in self.visited_ids and v['id'] not in self.dropped_ids]
        pts = missing if missing else list(self.viewpoints)
        if not missing:
            self._passes += 1
        for v in pts:
            v['retried'] = False
            v['attempts'] = 0
        route = self._order_by_heading(pose, pts)
        self.route = route
        self._pass_ok = False
        self.get_logger().warn('route done before the time limit (%.0f s left): %s %s' % (
            self.gp('time_limit_s') - self._elapsed(),
            'retrying never-reached viewpoints' if missing else 'starting pass %d over all viewpoints' % self._passes,
            [v['id'] for v in route]))

    def _check_exit_time(self, pose):
        """Leave for the exit early enough to be there by mission_deadline_s: estimated drive time = A* path length
        to the exit (the star colour, or the nearest other square while no star is known) / exit_speed_mps."""
        if self.planner is None or not self.waypoints:
            return
        el = self._elapsed()
        left = self.gp('mission_deadline_s') - el
        if left > 300.0:                      # no need to plan yet
            return
        cands = [self.exit_color] if self.exit_color in self.waypoints else \
            [k for k in self.waypoints if k != self.start_color]
        best = None
        for k in cands:
            try:
                path = self.planner.plan((pose[0], pose[1]), tuple(self.waypoints[k]))
            except Exception:  # noqa: BLE001
                path = None
            L = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:])) if path else \
                1.4 * math.hypot(self.waypoints[k][0] - pose[0], self.waypoints[k][1] - pose[1])
            best = L if best is None else min(best, L)
        need = best / max(self.gp('exit_speed_mps'), 0.02) + self.gp('exit_margin_s')
        if need >= left:
            self._head_for_exit('%.0f s left, ~%.1f m to the exit needs ~%.0f s' % (left, best, need))

    def _fallback_exit(self, pose):
        """Only when no star was read: the square that is easiest to reach from here = shortest A* path (straight-line
        distance if none can be planned). The start square is never chosen. The choice is kept until it fails."""
        c = self.gp('fallback_exit_color').lower()
        if c in self.waypoints:
            return c
        if self._fallback is not None:
            return self._fallback
        cands = [k for k in self.waypoints if k != self.start_color and k not in self._fallback_bad]
        if not cands:
            self._fallback_bad = set()
            cands = [k for k in self.waypoints if k != self.start_color]
        lengths = {}
        for k in cands:
            try:
                path = self.planner.plan((pose[0], pose[1]), tuple(self.waypoints[k]))
            except Exception:  # noqa: BLE001
                path = None
            if path:
                lengths[k] = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]))
        if lengths:
            best = min(lengths, key=lengths.get)
        else:
            best = min(cands, key=lambda k: math.hypot(self.waypoints[k][0] - pose[0], self.waypoints[k][1] - pose[1]))
        self.get_logger().warn('no star read: exit = %s, the easiest square to reach (path lengths %s)' % (
            best, {k: round(v, 1) for k, v in lengths.items()}))
        self._fallback = best
        return best

    def _head_for_exit(self, why):
        if not self.going_to_exit:
            self.get_logger().info('heading for exit (%s), exit colour = %s' % (why, self.exit_color))
            self.going_to_exit = True
            self.route = []
            if self.state in (self.DRIVE, self.TURN, self.DWELL) and self.goal and self.goal['kind'] != 'exit':
                self._stop()
                self._set_state(self.NEXT)

    def _finish(self, why):
        self._stop()
        self.finished_reason = why
        self.get_logger().info('MISSION DONE (%s) in %.1f s, targets: %s' % (
            why, self._elapsed(), sorted(e['label'] for e in self.targets)))
        self._set_state(self.DONE)
        self._publish_report(write=True)
        self._write_final_report()

    def _write_final_report(self):
        """CSV + TXT + PDF (+ photos) in report_dir/run_<start>/ -- see report_writer.py."""
        try:
            from sar_nav import report_writer
            rep = self._report_dict(full=True)
            wps = {k: [float(v[0]), float(v[1])] for k, v in self.waypoints.items()} if self.waypoints else None
            out = report_writer.write_all(rep, self.gp('report_dir'), self.gp('map_yaml') or None, wps,
                                          log=self.get_logger().warn)
            self.final_report_dir = out
            self.get_logger().info('REPORT WRITTEN: %s (report.csv, report.txt, report.pdf, photos/)' % out)
        except Exception as e:  # noqa: BLE001
            self.get_logger().error('final report failed: %r' % (e,))

    # ------------------------------------------------------------------ control
    def _front_blocked(self, lim=None, pose=None, units=0):
        """True if driving `lim` metres forward with `units` steering brings any part of the car body within
        body_margin_m of a remembered scan point. Without a pose or obstacle memory: the old narrow cone."""
        if lim is None:
            lim = self.gp('stop_distance_m')
        if pose is not None and self._mem_tree() is not None:
            return not self._arc_clear(pose, +1, units, dist=lim, use_map=False)
        s = self.scan
        if s is None:
            return False
        cone = math.radians(self.gp('stop_cone_deg'))
        a = s.angle_min
        for r in s.ranges:
            if -cone <= a <= cone and s.range_min < r < lim:
                return True
            a += s.angle_increment
        return False

    def _scan_points_map(self):
        s = self.scan
        if s is None:
            return []
        try:
            t = self.tf_buffer.lookup_transform(self.map_frame, s.header.frame_id, Time())
        except Exception:  # noqa: BLE001
            return []
        yaw = yaw_from_quat(t.transform.rotation)
        tx, ty = t.transform.translation.x, t.transform.translation.y
        pts = []
        a = s.angle_min
        for r in s.ranges:
            if s.range_min < r < min(s.range_max, 2.5):
                lx, ly = r * math.cos(a), r * math.sin(a)
                pts.append((tx + lx * math.cos(yaw) - ly * math.sin(yaw), ty + lx * math.sin(yaw) + ly * math.cos(yaw)))
            a += s.angle_increment
        return pts

    def _body_outline(self):
        """Points on the car's outline in the control-point frame (x forward, y left), every ~4 cm."""
        key = (self.gp('body_front_m'), self.gp('body_rear_m'), self.gp('body_half_width_m'))
        if getattr(self, '_outline_key', None) != key:
            front, rear, half = key
            pts = []
            n = max(int((front + rear) / 0.04), 1)
            for i in range(n + 1):
                bx = -rear + (front + rear) * i / float(n)
                pts += [(bx, -half), (bx, half)]
            m = max(int(2 * half / 0.04), 1)
            for j in range(1, m):
                by = -half + 2 * half * j / float(m)
                pts += [(-rear, by), (front, by)]
            self._outline_key, self._outline = key, pts
        return self._outline

    def _arc_clear(self, pose, direction, units, dist=0.35, use_map=True):
        """Simulate driving `dist` metres forward (direction=+1) or backward (-1) with the given steering
        units and check that the WHOLE body outline stays clear of the map's obstacles at every step.
        (Checking only the leading edge misses the inner side of the body on a tight turn and the tail
        swinging out when reversing.)"""
        margin = self.gp('body_margin_m')
        outline = self._body_outline()
        delta = self.geom.delta_for_units(units)
        curv = math.tan(delta) / self.geom.L
        x, y, th = pose
        step = 0.05
        n = max(int(dist / step), 1)
        c, s = math.cos(th), math.sin(th)
        # a point already closer than the margin (e.g. the car stopped near a cone) may move, but not closer
        need = [min(margin, self.planner.clearance_m(x + bx * c - by * s, y + bx * s + by * c)) for bx, by in outline]
        # the same rule against the remembered scan points (real obstacles where the camera saw them)
        tree = self._mem_tree()
        O = np.asarray(outline)

        def body(x, y, c, s):
            return np.stack([x + O[:, 0] * c - O[:, 1] * s, y + O[:, 0] * s + O[:, 1] * c], 1)
        if tree is not None:
            need_scan = np.minimum(margin, tree.query(body(x, y, c, s))[0])
        for k in range(1, n + 1):
            x += direction * step * c
            y += direction * step * s
            th += direction * step * curv
            c, s = math.cos(th), math.sin(th)
            if use_map:
                for (bx, by), nd in zip(outline, need):
                    clr = self.planner.clearance_m(x + bx * c - by * s, y + bx * s + by * c)
                    if clr < nd - 1e-6 or clr <= 0.0:
                        return False
            if tree is not None and np.any(tree.query(body(x, y, c, s))[0] < need_scan - 1e-6):
                return False
        return True

    def _path_clear(self, pose, dist, use_map=True):
        """Like _arc_clear forward, but along the PLANNED path (what the car will really drive), not along the
        current steering arc: on a curving path the arc points into walls the path never goes near."""
        margin = self.gp('body_margin_m')
        O = np.asarray(self._body_outline())
        x, y, th = pose
        poses = []
        px, py, acc = x, y, 0.0
        for i in range(self.path_idx, len(self.path)):
            qx, qy = self.path[i]
            d = math.hypot(qx - px, qy - py)
            if d < 0.04:
                continue
            acc += d
            poses.append((qx, qy, math.atan2(qy - py, qx - px)))
            px, py = qx, qy
            if acc >= dist:
                break

        def body(x, y, th):
            c, s = math.cos(th), math.sin(th)
            return np.stack([x + O[:, 0] * c - O[:, 1] * s, y + O[:, 0] * s + O[:, 1] * c], 1)
        B0 = body(x, y, th)
        tree = self._mem_tree()
        if tree is not None:
            need_scan = np.minimum(margin, tree.query(B0)[0])
        need_map = [min(margin, self.planner.clearance_m(bx, by)) for bx, by in B0]
        for q in poses:
            B = body(*q)
            if use_map:
                for (bx, by), nd in zip(B, need_map):
                    clr = self.planner.clearance_m(bx, by)
                    if clr < nd - 1e-6 or clr <= 0.0:
                        return False
            if tree is not None and np.any(tree.query(B)[0] < need_scan - 1e-6):
                return False
        return True

    def _rear_clear(self, pose, units=0):
        # no rear camera: this only knows the map and what the front camera saw earlier, and it kept stopping
        # reverses that were needed (2026-12-08) -> off unless reverse_check_behind is set
        if not self.gp('reverse_check_behind'):
            return True
        return self._arc_clear(pose, -1, units, dist=self.gp('reverse_look_m'))

    def _scan_min(self):
        s = self.scan
        if s is None:
            return float('nan'), 0.0
        best, ba = float('inf'), 0.0
        a = s.angle_min
        for r in s.ranges:
            if s.range_min < r < best:
                best, ba = r, a
            a += s.angle_increment
        return best, ba

    def _log_blockers(self, pose):
        """Diagnostics (2026-12-11 real runs stopped at the start with the live scan clear): the remembered obstacle
        points nearest the car, in the car frame (forward, left of the rear axle), and how many are within 0.5 m of
        the body."""
        try:
            tree = self._mem_tree()
            if tree is None or tree.n == 0:
                self.get_logger().warn('  obstacle memory: empty')
                return
            fx = pose[0] + 0.5 * self.gp('body_front_m') * math.cos(pose[2])
            fy = pose[1] + 0.5 * self.gp('body_front_m') * math.sin(pose[2])
            d, idx = tree.query([fx, fy], k=min(5, tree.n))
            c, s_ = math.cos(pose[2]), math.sin(pose[2])
            out = []
            for di, i in zip(np.atleast_1d(d), np.atleast_1d(idx)):
                px, py = tree.data[i]
                dx, dy = px - pose[0], py - pose[1]
                out.append('(%+.2f fwd, %+.2f left)' % (dx * c + dy * s_, -dx * s_ + dy * c))
            near = len(tree.query_ball_point([fx, fy], 0.5 + 0.5 * self.gp('body_front_m')))
            self.get_logger().warn('  obstacle memory: %d points, %d within ~0.5 m of the body; nearest: %s; '
                                   'map clearance at those: %s' % (
                                       tree.n, near, ' '.join(out),
                                       ' '.join('%.2f' % self.planner.clearance_m(*tree.data[i])
                                                for i in np.atleast_1d(idx))))
        except Exception as e:  # noqa: BLE001 - diagnostics only
            self.get_logger().warn('  obstacle memory: (%r)' % (e,))

    def _begin_recover(self, pose, why, turn_sign=0.0):
        self.recoveries += 1
        mr, ma = self._scan_min()
        self.get_logger().warn('recovery %d (%s) pose (%.2f, %.2f, %.0f deg) nearest scan %.2f m at %.0f deg, '
                               'map clearance here %.2f m, rear clear %s' % (
                                   self.recoveries, why, pose[0], pose[1], math.degrees(pose[2]), mr, math.degrees(ma),
                                   self.planner.clearance_m(pose[0], pose[1]), self._rear_clear(pose)))
        self._log_blockers(pose)
        self.planner.add_obstacles_world(self._scan_points_map())
        if self.recoveries > self.gp('max_recoveries_per_goal'):
            self.get_logger().warn('too many recoveries, skipping goal' if not (self.goal and self.goal['kind'] == 'exit')
                                   else 'too many recoveries on the way to the exit: keep trying')
            if self.goal and self.goal['kind'] == 'exit':
                self.recoveries = 0  # never give up on the exit; keep trying
            else:
                self._requeue(self.goal.get('vp') if self.goal else None, 'too many recoveries')
                self._set_state(self.NEXT)
                return
        if self.gp('forward_only') and self.goal is not None and self.goal.get('fwd') and \
                self._forward_recover(pose, why):
            return
        units = -turn_sign * car_model.STEER_UNITS_MAX if turn_sign else 0.0
        if units:
            # reverse steering `units` turns the nose towards -units; flip it if that hasn't worked here
            nose = self._side_here(pose, -1.0 if units > 0 else 1.0)
            units = -nose * car_model.STEER_UNITS_MAX
            self._note_escape(pose, -units)
        plan = {'units': units, 'rear_ok': self._rear_clear(pose, units)}
        w = self._wedge
        if w is not None and math.hypot(pose[0] - w['pose'][0], pose[1] - w['pose'][1]) < self.gp('wedge_moved_m') \
                and abs(wrap(pose[2] - w['pose'][2])) < math.radians(10):
            w['n'] += 1
        else:
            self._wedge = w = {'pose': pose, 'n': 1}
        if not plan['rear_ok'] and w['n'] >= 2:
            plan = self._wedge_plan(pose, w['n']) or plan
        self.recover_plan = plan
        self._set_state(self.RECOVER)

    def _side_here(self, pose, default):
        """Steering side (+1 left / -1 right) for an escape here. If the last flip_after escapes at this spot all
        went the same way (and the car is still here), use the other side."""
        now = self._now()
        r, keep = self.gp('flip_radius_m'), self.gp('flip_memory_s')
        self._esc_hist = [e for e in self._esc_hist if now - e[0] < keep]
        here = [e[3] for e in self._esc_hist if math.hypot(e[1] - pose[0], e[2] - pose[1]) < r]
        k = int(self.gp('flip_after'))
        if len(here) >= k and all(sg == here[-1] for sg in here[-k:]):
            if default == here[-1]:
                self.get_logger().warn('stuck here after %d escapes steering %s: trying the other side' % (
                    k, 'left' if here[-1] > 0 else 'right'))
            return -here[-1]
        return default

    def _note_escape(self, pose, units):
        if units:
            self._esc_hist.append((self._now(), pose[0], pose[1], 1.0 if units > 0 else -1.0))

    def _wedge_plan(self, pose, n):
        """Recovering again and again at the same spot with the rear 'not clear' (2026-12-09 blue: 5 min stuck at
        the exit approach, obstacle 0.3 m ahead). Try, in order: reverse with full steering either way, a short
        forward arc either way, and finally (3rd time wedged) a short slow reverse that ignores the rear margin."""
        M = car_model.STEER_UNITS_MAX
        side = self._side_here(pose, 1.0 if n % 2 else -1.0)   # alternate; flip if stuck going one way here
        # reversing with steering u turns the nose towards -u; a forward arc with u turns it towards u. Track the
        # side the NOSE turns to, so 'other side' really means turning the other way.
        for u in (-side * M, side * M):
            if self._rear_clear(pose, u):
                self.get_logger().warn('wedged (%d): reversing with steering %+.0f' % (n, u))
                self._note_escape(pose, -u)
                return {'units': u, 'rear_ok': True}
        for u in (side * M, -side * M):
            if not self._front_blocked(0.15, pose, u):
                self.get_logger().warn('wedged (%d): short forward arc with steering %+.0f' % (n, u))
                self._note_escape(pose, u)
                return {'units': u, 'rear_ok': True, 'fwd_m': 0.15}
        if n >= 3:
            self.get_logger().warn('wedged (%d): nothing passes the checks, backing up %.2f m slowly anyway' % (
                n, self.gp('wedge_relaxed_m')))
            return {'units': side * M, 'rear_ok': True, 'relaxed': True}
        return None

    def _pure_pursuit(self, pose):
        x, y, yaw = pose
        # advance along the path to the closest point
        best_i, best_d = self.path_idx, float('inf')
        # forward paths can pass close to themselves: only look a little ahead so the follower never jumps to a
        # later part of the path (2026-12-08: 'path is behind the car' over and over)
        window = 12 if self.goal is not None and self.goal.get('fwd') else 40
        for i in range(self.path_idx, min(self.path_idx + window, len(self.path))):
            d = math.hypot(self.path[i][0] - x, self.path[i][1] - y)
            if d < best_d:
                best_i, best_d = i, d
        self.path_idx = best_i
        g = self.goal
        Ld = self.gp('plan_lookahead_m') if g is not None and g.get('on_leg') else self.gp('lookahead_m')
        if g is not None and g.get('fwd'):
            Ld = self.gp('fwd_lookahead_m')
        elif g is not None and g.get('yaw') is not None and \
                math.hypot(g['x'] - x, g['y'] - y) < self.gp('approach_distance_m') + 0.3:
            Ld = self.gp('final_lookahead_m')   # track the straight run-in tightly so the camera ends up aimed
        tgt = self.path[-1]
        for i in range(best_i, len(self.path)):
            if math.hypot(self.path[i][0] - x, self.path[i][1] - y) >= Ld:
                tgt = self.path[i]
                break
        dx, dy = tgt[0] - x, tgt[1] - y
        alpha = wrap(math.atan2(dy, dx) - yaw)
        dist = max(math.hypot(dx, dy), 1e-3)
        kappa = 2.0 * math.sin(alpha) / dist
        return alpha, kappa

    def _tick(self):
        now = self._now()
        if self.state == self.DONE:
            self._stop()
            if self.gp('exit_when_done') and now - self.state_t > 2.0:
                raise SystemExit(0)
            return
        if self.state == self.WAIT_MAP:
            self._stop()          # overwrite any command left in car_control from a previous run
            if self.planner is not None and self.running:
                self._publish_static_markers()
                self._send_initial_pose()
                self._set_state(self.LOCALIZE)
            return
        if not self.running:
            self._stop()
            return
        pose = self._pose()
        if self.state == self.LOCALIZE:
            self._stop()
            if not self._init_resent and now - self.state_t > 1.0:
                self._init_resent = True
                self._send_initial_pose()  # again, in case AMCL wasn't up or odom TF wasn't there yet
            # never start from a position that isn't on the start square (2026-12-08: the map -> odom correction
            # was missing for several seconds, the pose was the arena centre and the route was planned from there)
            on_start = False
            if pose is not None and self.start_color in self.waypoints:
                sx, sy = self.waypoints[self.start_color]
                off = math.hypot(pose[0] - sx, pose[1] - sy)
                on_start = off < self.gp('start_check_m')
                if not on_start and now - self.state_t > 3.0 and \
                        int((now - self.state_t) * 15) % 30 == 0:
                    self.get_logger().warn('position (%.2f, %.2f) is %.1f m from the %s square: localisation not '
                                           'started yet, re-sending the start pose and waiting' % (
                                               pose[0], pose[1], off, self.start_color))
                    self._send_initial_pose()
            elif pose is not None:
                on_start = True
            if on_start and now - self.state_t > 3.0:
                self.t0 = self._now()
                self.t0_wall = time.time()
                self.route = list(self.viewpoints) if self.plan_ordered else self._order_by_heading(pose, self.viewpoints)
                self.get_logger().info('route: %s' % [v['id'] for v in self.route])
                self._set_state(self.NEXT)
            elif now - self.state_t > 1.0 and int((now - self.state_t) * 2) % 10 == 0 and pose is None:
                self.get_logger().info('waiting for TF %s -> %s ...' % (self.map_frame, self.base_frame))
            return
        if pose is None:
            self._stop()
            return
        if int(now * 2) != int((now - 1.0 / self.gp('control_rate_hz')) * 2):
            self._publish_report()
        self._mark_passed(pose)
        if self._exit_inside(pose):
            return
        if self._check_progress(pose, now):
            return
        if self.t0_wall is not None and not self.going_to_exit and self._elapsed() > self.gp('time_limit_s'):
            self._head_for_exit('time limit %.0f s' % self.gp('time_limit_s'))
        if self.t0_wall is not None and not self.going_to_exit and now - self._exit_est_t > 3.0:
            self._exit_est_t = now
            self._check_exit_time(pose)
        if self.t0_wall is not None and now - self.trail_t >= self.gp('trail_period_s'):
            self.trail_t = now
            self.trail.append([round(pose[0], 2), round(pose[1], 2)])

        if self.state == self.NEXT:
            self._stop()
            self._next_goal(pose)
            return

        if self.state == self.DWELL:
            self._stop()
            if self._all_found() and not self.going_to_exit:
                self._set_state(self.NEXT)
            elif now - self.state_t > (self.gp('pass_pause_s') if self.pass_through else self.gp('dwell_s')):
                vid = self.goal['vp']['id'] if self.goal and self.goal.get('vp') else None
                if vid is None or vid not in self.visited_ids:
                    self.visited += 1
                if vid is not None:
                    self.visited_ids.add(vid)
                self.goal = None
                self._set_state(self.NEXT)
            return

        if self.state == self.RECOVER:
            self._run_recover(pose, now)
            return

        if self.state == self.TURN:
            self._run_turn(pose, now)
            return

        if self.state == self.DRIVE:
            self._run_drive(pose, now)
            return

        if self.state == self.RFOLLOW:
            self._run_rfollow(pose, now)

    def _front_clear_map(self, pose, dist=0.45):
        for k in (0.2, dist):
            x, y = pose[0] + k * math.cos(pose[2]), pose[1] + k * math.sin(pose[2])
            if self.planner.clearance_m(x, y) < self.gp('lethal_radius_m'):
                return False
        return True

    def _nudge_safe(self, pose, units):
        """True only if the WHOLE body can drive reverse_nudge_check_m forward with these steering units while
        staying at least reverse_nudge_clear_m from the map (walls, the glass wall, mapped obstacles) AND from the
        remembered scan points. Stricter than _arc_clear: no 'may stay as close as now' allowance. No pose or no
        obstacle memory -> not safe."""
        tree = self._mem_tree()
        if pose is None or tree is None or self.planner is None:
            return False
        need = self.gp('reverse_nudge_clear_m')
        O = np.asarray(self._body_outline())
        curv = math.tan(self.geom.delta_for_units(units)) / self.geom.L
        x, y, th = pose
        dist, step = self.gp('reverse_nudge_check_m'), 0.03
        for k in range(int(math.ceil(dist / step)) + 1):
            c, s = math.cos(th), math.sin(th)
            B = np.stack([x + O[:, 0] * c - O[:, 1] * s, y + O[:, 0] * s + O[:, 1] * c], 1)
            if np.any(tree.query(B)[0] < need):
                return False
            if any(self.planner.clearance_m(bx, by) < need for bx, by in B):
                return False
            x += step * c
            y += step * s
            th += step * curv
        return True

    def _rev_lead(self):
        """Seconds of _reverse_cmd before the car actually reverses (nudge at most, neutrals, brake tap)."""
        nudge = self.gp('reverse_nudge_max_s') if self.gp('reverse_nudge_m') > 0 else 0.0
        return nudge + self.gp('reverse_neutral_s') + self.gp('reverse_tap_s') + self.gp('reverse_wait_s')

    def _reverse_cmd(self, t, units, max_m=None):
        """Reverse with the ESC sequence: forward nudge (a few cm, measured), neutral, brake tap, neutral, reverse.
        `t` = seconds since this reverse manoeuvre started; a new manoeuvre starts when t goes back towards 0."""
        n, tap, rev = self.gp('reverse_neutral_s'), self.gp('reverse_tap_s'), self.gp('reverse_linear_x')
        brake, wait = self.gp('reverse_tap_linear_x'), self.gp('reverse_wait_s')
        seq = getattr(self, '_rev_seq', None)
        now = self._now()
        if seq is None or t < seq['last_t'] - 1e-6 or t < 1e-3 or now - seq['wall'] > 0.25:
            seq = self._rev_seq = {'from': self._odom_pose(), 'nudge_end': None, 'last_t': t, 'wall': now}
            self._rev_gov_on = True
        seq['last_t'], seq['wall'] = t, now
        if seq['nudge_end'] is None:
            nudge_m = self.gp('reverse_nudge_m')
            pose = self._pose()
            op = self._odom_pose()
            moved = (math.hypot(op[0] - seq['from'][0], op[1] - seq['from'][1])
                     if op is not None and seq['from'] is not None else 0.0)
            if 'safe' not in seq and now - self._last_fwd_t < self.gp('reverse_rolling_s'):
                # driven forward a moment ago (K-turn forward leg, escape): the car is still rolling, so brake into
                # reverse right away, as the driver does; no extra roll needed (and often no room for one)
                seq['safe'] = True
                seq['nudge_end'] = t
                self.get_logger().info('reverse straight from forward motion (no roll needed)')
            elif 'safe' not in seq:
                # decided once, at the start: never begin a nudge towards anything
                seq['safe'] = nudge_m > 0 and self._nudge_safe(pose, units)
            jerk = self.gp('reverse_jerk_s')
            if seq['nudge_end'] is not None:
                pass
            elif t >= jerk and (not seq['safe'] or moved >= nudge_m or t >= self.gp('reverse_nudge_max_s')
                                or pose is None or self._front_blocked(nudge_m, pose, units)):
                # always at least a brief forward jerk (reverse_jerk_s): the ESC only reverses after forward + brake
                seq['nudge_end'] = t
                seq['nudged'] = True
                self.get_logger().info('nudge before reverse: %.2f m forward in %.2f s%s' % (
                    moved, t, '' if seq['safe'] else ' (brief jerk only: little room in front)'))
            else:
                self._send(self.gp('reverse_nudge_linear_x'), units)
                return
        t -= seq['nudge_end']
        if seq['safe'] or seq.get('nudged'):
            n = 0.0      # brake straight out of the roll / jerk, as the driver does
        if t >= n:
            pose = self._pose()
            op = self._odom_pose()          # distance backed up: odometry only (immune to map corrections)
            if seq.get('back_from') is None:
                seq['back_from'] = op
            if seq.get('done'):
                self._send(0.0, units)
                return
            b = seq['back_from']
            if pose is not None and op is not None and b is not None:
                back = -((op[0] - b[0]) * math.cos(b[2]) + (op[1] - b[1]) * math.sin(b[2]))
                why = None
                if back >= (self.gp('reverse_max_m') if max_m is None else max_m):
                    why = 'backed up %.2f m' % back
                elif max_m is None and back > 0.02 and self.gp('reverse_check_behind') and \
                        not self._arc_clear(pose, -1, units, dist=self.gp('reverse_look_m')):
                    why = 'something %.2f m behind' % self.gp('reverse_look_m')
                if why:
                    seq['done'] = True
                    self.get_logger().info('reverse stopped: %s' % why)
                    self._send(0.0, units)
                    return
        if t < n:
            self._send(0.0, units)
        elif t < n + tap:
            self._send(brake, units)
        elif t < n + tap + wait:
            self._send(0.0, units)
        else:
            self._send(self._limit_rev(rev), units)

    def _limit_rev(self, rev):
        """Reverse speed limit: full reverse (85) is needed to get the car moving, but then it backs up fast (up to
        0.74 m/s). Once it is rolling faster than reverse_max_speed_mps, ease off to the weaker reverse_hold_linear_x
        (throttle 90), and pull 85 again when it drops 0.1 m/s below the limit."""
        vmax = self.gp('reverse_max_speed_mps')
        if vmax <= 0:
            return rev
        v = self._speed()
        if self._rev_gov_on and v > vmax:
            self._rev_gov_on = False
        elif not self._rev_gov_on and v < 0.5 * vmax:
            self._rev_gov_on = True
        return rev if self._rev_gov_on else self.gp('reverse_hold_linear_x')

    def _rev_begin(self, T, pose):
        T['rev_from'] = (pose[0], pose[1])

    def _rev_end(self, T, pose):
        """A reverse manoeuvre of this turn ended: count it as failed if the car hardly moved."""
        start = T.pop('rev_from', None)
        if start is None:
            return
        moved = math.hypot(pose[0] - start[0], pose[1] - start[1])
        if moved < self.gp('reverse_min_move_m'):
            T['rev_fail'] = T.get('rev_fail', 0) + 1
            self.get_logger().warn('reverse did not move the car (%.2f m), %d failed in this turn' % (
                moved, T['rev_fail']))

    def _run_turn(self, pose, now):
        T = self.turn
        rev_broken = T.get('rev_fail', 0) >= self.gp('reverse_max_fail')
        aim = T.get('aim_yaw')
        if aim is not None:
            # re-aiming the camera at a viewpoint: turn until the heading matches
            alpha = wrap(aim - pose[2])
            if abs(alpha) < math.radians(self.gp('aim_tolerance_deg')) or now - T['start_t'] > self.gp('aim_timeout_s'):
                self.get_logger().info('re-aimed: heading %+.0f deg off' % math.degrees(alpha))
                self._set_state(self.DWELL)
                return
        else:
            alpha, _ = self._pure_pursuit(pose)
            if abs(alpha) < math.radians(self.gp('turn_done_deg')):
                self.progress_ref = (now, pose[0], pose[1])
                self.goal_t += now - T['start_t']   # time spent turning doesn't count against the goal
                self._set_state(self.DRIVE)
                return
            if now - T['start_t'] > self.gp('turn_timeout_s'):
                self.get_logger().warn('K-turn timed out, skipping goal')
                if self.goal and self.goal['kind'] != 'exit':
                    self._requeue(self.goal.get('vp'), 'K-turn timed out')
                self._set_state(self.NEXT)
                return
        side = 1.0 if alpha >= 0 else -1.0
        t = now - T['phase_t']
        if T['phase'] == 'esc':
            # boxed-in escape: drive the chosen short manoeuvre, then look again
            d, u = T['esc']
            if d > 0:
                if t > self.gp('escape_time_s') or self._front_blocked(0.25, pose, u):
                    T['phase'] = None
                    self._stop()
                    return
                self._send(self._limit(car_model.CMD_FWD_SLOW), u)
            else:
                if t > self.gp('escape_time_s') + self._rev_lead():
                    T['phase'] = None
                    self._rev_end(T, pose)
                    self._stop()
                    return
                self._reverse_cmd(t, u)
            return
        front_ok = (self._arc_clear(pose, +1, side * car_model.STEER_UNITS_MAX)
                    and not self._front_blocked(0.3, pose, side * car_model.STEER_UNITS_MAX))
        rear_ok = (not rev_broken) and self._arc_clear(pose, -1, -side * car_model.STEER_UNITS_MAX)
        if rev_broken and not front_ok:
            # reverse isn't moving the car and forward is blocked: flipping the steering for the rest of the
            # timeout achieves nothing, give this goal up now
            self.get_logger().warn('reverse is not moving the car and forward is blocked: skipping goal')
            self._requeue(self.goal.get('vp') if self.goal else None, 'boxed in')
            self._stop()
            self._set_state(self.NEXT)
            return
        if not front_ok and not rear_ok:
            # Boxed in: neither turning manoeuvre passes the strict body check (e.g. the body model already
            # overlaps a stray map cell). Don't wait for the timeout: take the short manoeuvre that leaves
            # the body with the most clearance.
            opt = self._escape_option(pose, forward_only=rev_broken)
            how = 'checked'
            if opt is None and not rev_broken and (T.get('retrace') or self.last_motion is not None):
                # nothing passes the check (e.g. a stray map cell inside the body model): retrace the last
                # motion, i.e. drive the other way with the same steering, along the arc the car just came in on.
                # Fixed once per turn, so repeated escapes keep backing out instead of undoing each other.
                if not T.get('retrace'):
                    T['retrace'] = (-self.last_motion[0], self.last_motion[1])
                opt = T['retrace']
                how = 'retracing the last motion'
            if opt is None:
                self._stop()
                return
            T['n_esc'] = T.get('n_esc', 0) + 1
            if T['n_esc'] > self.gp('max_escapes_per_turn'):
                # 2026-12-09: 468 escapes in one run, each stopped at once by the front check -> give the goal up
                self.get_logger().warn('boxed in: %d escapes did not free the car, skipping goal' % (T['n_esc'] - 1))
                if self.goal and self.goal['kind'] != 'exit':
                    self._requeue(self.goal.get('vp'), 'boxed in')
                    self._set_state(self.NEXT)
                else:
                    self._begin_recover(pose, 'boxed in on the way to the exit')
                self._stop()
                return
            if T.get('esc') != opt or T['phase'] != 'esc':
                self.get_logger().info('boxed in: escaping %s with steering %+d (%s)' % (
                    'forward' if opt[0] > 0 else 'backward', opt[1], how))
            T['phase'], T['esc'], T['phase_t'] = 'esc', opt, now
            if opt[0] < 0:
                self._rev_begin(T, pose)
            self._stop()
            return
        if T['phase'] is None:
            T['phase'] = 'fwd' if front_ok else 'rev'
            T['phase_t'] = now
            t = 0.0
            if T['phase'] == 'rev':
                self._rev_begin(T, pose)
        if T['phase'] == 'fwd':
            if not front_ok or t > self.gp('turn_fwd_s'):
                if rear_ok:
                    T['phase'], T['phase_t'] = 'rev', now
                    self._rev_begin(T, pose)
                    self._stop()
                    return
                T['phase_t'] = now  # can't reverse; keep going forward
            self._send(self._limit(car_model.CMD_FWD_SLOW), side * car_model.STEER_UNITS_MAX)
        else:
            if not rear_ok or t > self.gp('turn_rev_s') + self._rev_lead():
                self._rev_end(T, pose)
                T['phase'], T['phase_t'] = ('fwd' if front_ok else None), now
                self._stop()
                return
            self._reverse_cmd(t, -side * car_model.STEER_UNITS_MAX)

    def _escape_option(self, pose, dist=0.3, forward_only=False):
        """Best short manoeuvre when boxed in: (direction, steering units) or None.
        Each of forward/backward x left/straight/right is simulated for `dist` metres. A manoeuvre is allowed
        if no outline point that is clear now gets closer than min(its clearance now, margin); points the
        body model already overlaps (clearance 0) are exempt. Among the allowed ones, the one leaving the
        body with the largest minimum clearance (then the largest total clearance) wins, and it must not be
        worse than now."""
        margin = self.gp('body_margin_m')
        outline = self._body_outline()
        x0, y0, th0 = pose
        c, s = math.cos(th0), math.sin(th0)
        c0 = [self.planner.clearance_m(x0 + bx * c - by * s, y0 + bx * s + by * c) for bx, by in outline]
        start_min = min(c0)
        best, best_score = None, None
        U = car_model.STEER_UNITS_MAX
        for d, u in ((-1, 0), (1, 0), (-1, U), (-1, -U), (1, U), (1, -U)):
            if forward_only and d < 0:
                continue
            curv = math.tan(self.geom.delta_for_units(u)) / self.geom.L
            x, y, th = x0, y0, th0
            ok = True
            clr = c0
            for _ in range(max(int(dist / 0.05), 1)):
                x += d * 0.05 * math.cos(th)
                y += d * 0.05 * math.sin(th)
                th += d * 0.05 * curv
                cc, ss = math.cos(th), math.sin(th)
                clr = [self.planner.clearance_m(x + bx * cc - by * ss, y + bx * ss + by * cc) for bx, by in outline]
                if any(ci > 0.0 and (cl < min(ci, margin) - 0.005 or cl <= 0.0) for ci, cl in zip(c0, clr)):
                    ok = False
                    break
            if not ok:
                continue
            score = (min(clr), sum(clr))
            if score[0] >= start_min - 0.005 and (best_score is None or score > best_score):
                best, best_score = (d, u), score
        return best

    def _run_drive(self, pose, now):
        g = self.goal
        dgoal = math.hypot(g['x'] - pose[0], g['y'] - pose[1])
        # forward paths end where the car can drive on forward: stop close to that end, not 0.35 m short of it
        tol = self.gp('fwd_goal_tolerance_m') if g.get('fwd') else self.gp('goal_tolerance_m')
        if dgoal < tol or (self.path_idx >= len(self.path) - 2 and dgoal < 2 * tol):
            if g.get('taught') and self._taught_next(pose):
                return
            if not (self.pass_through and g['kind'] == 'viewpoint'):
                self._stop()
            if g['kind'] == 'exit':
                self._finish('reached exit %s' % g.get('color'))
            elif self.pass_through:
                if self.gp('pass_pause_s') > 0:
                    self._stop()
                    self._set_state(self.DWELL)
                else:
                    if g['vp']['id'] not in self.visited_ids:
                        self.visited += 1
                    self.visited_ids.add(g['vp']['id'])
                    self.goal = None
                    self._set_state(self.NEXT)
            else:
                yaw_err = math.degrees(wrap(pose[2] - g['yaw'])) if g.get('yaw') is not None else 0.0
                self.get_logger().info('at viewpoint %s: %.2f m off, heading %+.0f deg off' % (
                    g['vp']['id'], dgoal, yaw_err))
                if self.gp('forward_only'):
                    if g.get('yaw') is not None and abs(yaw_err) > self.gp('aim_tolerance_deg'):
                        self.get_logger().info('heading off but no K-turn (forward-only): looking from here')
                    self._set_state(self.DWELL)
                elif g.get('yaw') is not None and abs(yaw_err) > self.gp('aim_tolerance_deg'):
                    self.turn = {'phase': None, 'phase_t': now, 'start_t': now, 'aim_yaw': g['yaw']}
                    self._set_state(self.TURN)
                else:
                    self._set_state(self.DWELL)
            return
        if now - self.goal_t > self.gp('goal_timeout_s'):
            self.get_logger().warn('goal timeout')
            if g['kind'] == 'exit':
                self.goal_t = now
                self._set_state(self.NEXT)
                self.going_to_exit = True
            else:
                self._set_state(self.NEXT)
            return
        alpha, kappa = self._pure_pursuit(pose)
        fwd = g.get('fwd') and self.gp('forward_only')
        stop_d = self.gp('stop_distance_m')
        if g['kind'] == 'exit' and g.get('color') in self.waypoints:
            ex, ey = self.waypoints[g['color']]
            if math.hypot(ex - pose[0], ey - pose[1]) < self.gp('exit_approach_m'):
                stop_d = self.gp('exit_stop_distance_m')     # creep into the square's narrow mouth
        if (not self._path_clear(pose, stop_d, use_map=False)) if fwd else \
                self._front_blocked(lim=stop_d, pose=pose, units=self.geom.units_for_curvature(kappa)):
            self._stop()
            self._begin_recover(pose, 'obstacle ahead', turn_sign=1.0 if alpha >= 0 else -1.0)
            return
        # path direction is far off the heading -> K-turn (forward full lock / reverse opposite lock)
        if abs(alpha) > math.radians(self.gp('reverse_heading_threshold_deg')):
            if self.gp('forward_only') and g.get('fwd'):
                self._stop()
                self._begin_recover(pose, 'path is behind the car')   # re-plans forward first
                return
            self.turn = {'phase': None, 'phase_t': now, 'start_t': now}
            self._set_state(self.TURN)
            return
        # stuck detection (commanded forward but not moving)
        t_ref, x_ref, y_ref = self.progress_ref
        if math.hypot(pose[0] - x_ref, pose[1] - y_ref) > 0.15:
            self.progress_ref = (now, pose[0], pose[1])
        elif now - t_ref > self.gp('stuck_time_s'):
            self._begin_recover(pose, 'no progress', turn_sign=1.0 if alpha >= 0 else -1.0)
            return
        units = self.geom.units_for_curvature(kappa)
        # The path keeps the rear axle away from obstacles, but on a tight arc the front corners swing wide
        # and the camera's scan doesn't cover them: check the whole body along the next stretch of this arc.
        if not (self._path_clear(pose, 0.3, use_map=not g.get('taught')) if fwd else self._arc_clear(pose, +1, units, dist=0.3)):
            self._stop()
            self._begin_recover(pose, 'body would come too close to an obstacle', turn_sign=1.0 if alpha >= 0 else -1.0)
            return
        lin = car_model.CMD_FWD_SLOW
        if self.gp('fast_on_straights') and abs(units) < 5 and self.planner.clearance_m(pose[0], pose[1]) > 1.0:
            lin = car_model.CMD_FWD_FAST
        # throttle 104 is the slowest step that moves the car (~0.5 m/s), too fast for localization: pulse it
        # (drive_pulse_on_s on, drive_pulse_off_s coasting in neutral) for a lower average speed
        lin = self._limit(lin)
        on, off = self.gp('drive_pulse_on_s'), self.gp('drive_pulse_off_s')
        if off > 0 and on > 0:
            if now - self._pulse_last > 0.5:
                self._pulse_t = now          # (re)start a cycle with the throttle on after a pause
            self._pulse_last = now
            if (now - self._pulse_t) % (on + off) >= on:
                lin = 0.0
        self._send(lin, units)

    def _run_recover(self, pose, now):
        p = self.recover_plan
        t = now - self.state_t
        neutral = self.gp('reverse_neutral_s')
        rev_t = self.gp('reverse_time_s')
        if not p['rear_ok']:
            # can't back up safely: wait a moment (obstacle may be a person/robot), then replan
            self._stop()
            if t > 1.0:
                self._replan(pose)
            return
        if p.get('fwd_m'):
            op = self._odom_pose()
            if 'from' not in p:
                p['from'] = op
            moved = math.hypot(op[0] - p['from'][0], op[1] - p['from'][1]) if op and p['from'] else 0.0
            if moved >= p['fwd_m'] or t > 2.5 or self._front_blocked(0.05, pose, p['units']):
                self._replan(pose)
                return
            self._send(self._limit(car_model.CMD_FWD_SLOW), p['units'])
            return
        lead = self._rev_lead()
        if t < lead + rev_t:
            if t > lead and not p.get('relaxed') and not self._rear_clear(pose, p['units']):
                self._replan(pose)
                return
            self._reverse_cmd(t, p['units'], max_m=self.gp('wedge_relaxed_m') if p.get('relaxed') else None)
        else:
            self._replan(pose)

    def _replan(self, pose):
        self._stop()
        self.progress_ref = (self._now(), pose[0], pose[1])
        if self.going_to_exit and self.goal is not None and self.goal.get('kind') != 'exit':
            self.goal = None              # time is up: don't resume the viewpoint after a recovery
        if self.goal is not None and self.goal.get('passed'):
            self.goal = None              # passed within viewpoint_done_radius_m during the recovery: done
        if self.goal is None or not self._start_goal(self.goal, pose):
            self._set_state(self.NEXT)

    # ------------------------------------------------------------------ outputs
    def _send_initial_pose(self):
        if not self.gp('publish_initial_pose'):
            return
        x, y = self.waypoints[self.start_color]
        sy = str(self.gp('start_yaw')).strip().lower()
        if sy == 'auto':
            cx = sum(v[0] for v in self.waypoints.values()) / len(self.waypoints)
            cy = sum(v[1] for v in self.waypoints.values()) / len(self.waypoints)
            yaw = math.atan2(cy - y, cx - x)
        elif sy == 'wall':
            # parallel to the long wall, facing the next square on it (of the 3 other corner squares,
            # the middle-distance one: nearest is across the short side, farthest is diagonal)
            others = sorted((math.hypot(v[0] - x, v[1] - y), v) for k, v in self.waypoints.items()
                            if k != self.start_color)
            tx, ty = others[len(others) // 2][1]
            yaw = math.atan2(ty - y, tx - x)
        else:
            yaw = float(sy)
        self.start_pose = (float(x), float(y), float(yaw))   # square centre + start heading: the scoring frame
        # base_frame is the camera, which is ahead of the middle of the car (centred on the square)
        cam = float(self.gp('start_camera_ahead_m'))
        if math.isnan(cam):
            cam = self.gp('control_point_offset_m') - (self.gp('body_front_m') - self.gp('body_rear_m')) / 2.0
        fwd = cam + float(self.gp('start_forward_m'))
        x, y = x + fwd * math.cos(yaw), y + fwd * math.sin(yaw)
        m = PoseWithCovarianceStamped()
        m.header.frame_id = self.map_frame
        # Stamp with the time of the newest odom TF: AMCL looks up odom at this stamp, and both 'now'
        # (TF lags slightly) and 0 (before the TF buffer starts, under sim time) get rejected.
        try:
            t = self.tf_buffer.lookup_transform('odom', self.base_frame, Time())
            m.header.stamp = t.header.stamp
        except Exception:  # noqa: BLE001
            pass
        m.pose.pose.position.x, m.pose.pose.position.y = x, y
        q = quat_from_yaw(yaw)
        m.pose.pose.orientation.x, m.pose.pose.orientation.y, m.pose.pose.orientation.z, m.pose.pose.orientation.w = q
        cov = [0.0] * 36
        cov[0] = cov[7] = 0.15 ** 2
        cov[35] = math.radians(10) ** 2
        m.pose.covariance = cov
        for _ in range(3):
            self.init_pub.publish(m)
        self.get_logger().info('initial pose: %s (%.2f, %.2f) yaw %.0f deg' % (self.start_color, x, y, math.degrees(yaw)))

    def _report_dict(self, full=False):
        rep = {
            'state': self.state,
            'elapsed_s': round(self._elapsed(), 1),
            'targets': self._target_list(),
            'exit_color': self.exit_color,
            'viewpoints_visited': self.visited,
            'viewpoints_left': len(self.route),
            'finished': self.finished_reason,
            'start_color': self.start_color,
            'start_pose': list(getattr(self, 'start_pose', ()) or []),
            # live dashboard extras
            'going_to_exit': bool(self.going_to_exit),
            'time_limit_s': float(self.gp('time_limit_s')),
            'visited_ids': sorted(self.visited_ids),
            'dropped_ids': sorted(getattr(self, 'dropped_ids', ())),
            'route_ids': [v['id'] for v in self.route],
            'star_votes': dict(getattr(self, '_exit_votes', {})),
        }
        g = self.goal
        if g is not None:
            rep['goal'] = {'kind': g.get('kind'), 'x': round(float(g['x']), 2), 'y': round(float(g['y']), 2),
                           'id': g['vp']['id'] if g.get('vp') else None, 'color': g.get('color')}
        t0 = self.t0_wall or time.time()
        rep['start_stamp'] = time.strftime('%Y%m%d_%H%M%S', time.localtime(t0))
        rep['start_time'] = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(t0))
        if full:
            rep['trail'] = self.trail
            if self.waypoints:
                rep['waypoints'] = {k: [float(v[0]), float(v[1])] for k, v in self.waypoints.items()}
        return rep

    def _publish_report(self, write=False):
        rep = self._report_dict()
        s = json.dumps(rep)
        self.report_pub.publish(String(data=s))
        self._publish_target_markers()
        if write:
            try:
                d = self.gp('report_dir')
                if not os.path.isdir(d):
                    os.makedirs(d)
                stamp = time.strftime('%Y%m%d_%H%M%S', time.localtime(self.t0_wall or time.time()))
                with open(os.path.join(d, 'report_%s.json' % stamp), 'w') as f:
                    json.dump(self._report_dict(full=True), f, indent=2)
            except OSError as e:
                self.get_logger().warn('could not write report: %s' % e)

    def _marker(self, ns, mid, mtype, x, y, rgb, scale=0.25, text='', yaw=0.0):
        x, y, scale, yaw = float(x), float(y), float(scale), float(yaw)
        m = Marker()
        m.header.frame_id = self.map_frame
        m.header.stamp = self.get_clock().now().to_msg()
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, 0.2
        q = quat_from_yaw(yaw)
        m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = q
        m.scale.x = m.scale.y = m.scale.z = scale
        if mtype == Marker.ARROW:
            m.scale.x, m.scale.y, m.scale.z = 0.5, 0.08, 0.08
        m.color.r, m.color.g, m.color.b = (float(c) for c in rgb)
        m.color.a = 1.0
        m.text = text
        return m

    def _publish_static_markers(self):
        arr = MarkerArray()
        for i, v in enumerate(self.viewpoints):
            arr.markers.append(self._marker('viewpoints', i, Marker.ARROW, v['x'], v['y'], (0.6, 0.2, 0.9), yaw=v['yaw']))
        for i, (k, (x, y)) in enumerate(sorted(self.waypoints.items())):
            arr.markers.append(self._marker('squares', i, Marker.CUBE, x, y, COLORS.get(k, (1, 1, 1)), scale=0.4))
        self.marker_pub.publish(arr)

    def _publish_target_markers(self):
        arr = MarkerArray()
        for t in self._target_list():
            arr.markers.append(self._marker('targets', t['id'], Marker.SPHERE, t['x'], t['y'], (1.0, 0.5, 0.0), 0.35))
            arr.markers.append(self._marker('target_labels', t['id'], Marker.TEXT_VIEW_FACING, t['x'], t['y'] + 0.4,
                                            (1, 1, 1), 0.3, '%s (%.0f%%)' % (t['label'], 100 * t['label_share'])))
        if arr.markers:
            self.marker_pub.publish(arr)

    def _publish_path(self):
        msg = Path()
        msg.header.frame_id = self.map_frame
        msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in self.path:
            ps = PoseStamped()
            ps.header = msg.header
            ps.pose.position.x, ps.pose.position.y = x, y
            ps.pose.orientation.w = 1.0
            msg.poses.append(ps)
        self.path_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = Mission()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        try:
            node._stop()
        except Exception:  # noqa: BLE001
            pass
        # stopped by hand (Ctrl+C) before the mission finished: still leave the report files
        if node.final_report_dir is None and node.t0_wall is not None:
            if not node.finished_reason:
                node.finished_reason = 'stopped by hand'
            node._write_final_report()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
