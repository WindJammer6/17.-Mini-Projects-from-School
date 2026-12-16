"""Model of the course's car_control_test node (ros2_ws/src/car_control/src/car_control_test.cpp).

That node turns /cmd_vel into one Int32 for the Arduino: steering*1000 + throttle.
  * steering = 97 + int(20 * atan(5 * angular.z) / 30deg)   (its odom input is never connected,
    so linearVelocity stays 0 and radius = 0.1 / angular.z, wheelbase = 0.5)
    The servo's real range is 67..127 (+-30 units) but the code allows +-60, so |angular.z| must be
    kept <= ~0.2 or the servo is driven past its end stop.
  * throttle: 0 -> 100 (stop); 0.1..0.5 -> 104 fwd / 97,96 rev; 0.5..1.0 -> 105 fwd / 95 rev;
    -1.0 > x >= -3.0 -> round(100 + 5 x) = 95..85 rev (strong-reverse band added 2026-12-04, -2.0 -> 90).
    Any other linear.x (0 < |x| < 0.1, x > 1.0, x < -3.0) leaves the previous throttle in place.
  * if no /cmd_vel for ~0.9 s it sends stop (97100).
"""
import math

STEER_CENTER = 97
STEER_UNITS_MAX = 30          # physical servo range used by the manual (67..127)
_RAD30 = math.radians(30.0)

# The only linear.x values we ever send (each maps to exactly one throttle step)
CMD_STOP = 0.0
CMD_FWD_SLOW = 0.3            # throttle 104
CMD_FWD_FAST = 0.7            # throttle 105
CMD_REV = -2.0                # throttle 90 (strong-reverse band). 95 (-0.7, the old maximum) moved the car in only
                              # 51 of 486 tries (2026-12-04): it is inside the ESC's reverse dead band; the joystick
                              # reverses down to 85. mission_node's reverse_linear_x overrides this.


def units_from_angular(angular_z):
    """Exactly what car_control_test does (before adding 97)."""
    if angular_z == 0.0:
        return 0
    radius = 0.1 / angular_z
    steering_angle = math.atan(0.5 / radius)
    ratio = max(-3.0, min(3.0, steering_angle / _RAD30))
    return int(ratio * 20)  # C++ static_cast<int> truncates toward zero


def angular_from_units(units):
    """Inverse: the angular.z to send so car_control produces `units` (clamped to the servo range)."""
    units = max(-STEER_UNITS_MAX, min(STEER_UNITS_MAX, int(round(units))))
    if units == 0:
        return 0.0
    s = 1.0 if units > 0 else -1.0
    # aim at the middle of the integer bucket so truncation lands on `units`
    return s * math.tan((abs(units) + 0.5) * _RAD30 / 20.0) / 5.0


def throttle_from_linear(linear_x, prev_throttle):
    a = abs(linear_x)
    if linear_x == 0.0:
        return 100
    if 0.1 <= a <= 0.25:
        return 104 if linear_x > 0 else 97
    if 0.25 < a <= 0.5:
        return 104 if linear_x > 0 else 96
    if 0.5 < a <= 1.0:
        return 105 if linear_x > 0 else 95
    if -3.0 <= linear_x < -1.0:
        return int(math.floor(100.0 + 5.0 * linear_x + 0.5))   # = C++ std::lround (value is positive)
    return prev_throttle


class SteeringGeometry(object):
    """Maps a desired path curvature to servo units, assuming the steer angle is linear in units.

    wheelbase_m and min_turn_radius_m are physical properties of the car (measure once:
    drive a full-lock circle at slow throttle and halve the diameter of the circle traced by
    the rear axle centre).
    """

    def __init__(self, wheelbase_m, min_turn_radius_m):
        self.L = wheelbase_m
        self.delta_max = math.atan(wheelbase_m / min_turn_radius_m)

    def units_for_curvature(self, kappa):
        delta = math.atan(self.L * kappa)
        u = STEER_UNITS_MAX * delta / self.delta_max
        return max(-STEER_UNITS_MAX, min(STEER_UNITS_MAX, u))

    def delta_for_units(self, units):
        units = max(-STEER_UNITS_MAX, min(STEER_UNITS_MAX, units))
        return self.delta_max * units / float(STEER_UNITS_MAX)

    def angular_for_curvature(self, kappa):
        return angular_from_units(self.units_for_curvature(kappa))
