# sar_nav — localization + search mission for the ZED2 RC car

The arena map is known and the obstacles don't move, so this uses **localization, not SLAM**:

```
ZED2 (VIO odom, depth) ──► depthimage_to_laserscan ──► /scan ─┐
        │ odom → zed_camera_link                              ├─► AMCL ──► map → odom
map.pgm ─► map_server ──► /map ───────────────────────────────┘
                              │
ZED2 rgb + depth ──► sar_perception (team CV model) ──┐       ▼
                     /perception/target, /exit_color   └─►  sar_mission  ──► /cmd_vel ──► car_control_test ──► Arduino
                                                            (A* + pure pursuit + viewpoint route + report)
```

## Packages it needs on the Jetson (ROS 2 Foxy)
```bash
sudo apt install ros-foxy-nav2-map-server ros-foxy-nav2-amcl ros-foxy-nav2-lifecycle-manager \
                 ros-foxy-depthimage-to-laserscan python3-numpy python3-yaml
```
`zed_wrapper` and `car_control` are already in `~/ros2_ws`.

## Install
```bash
cp -r sar_nav ~/ros2_ws/src/
cd ~/ros2_ws && colcon build --packages-select sar_nav && source install/setup.bash
```

## Run on the car
Terminal 1-2, per the course manual: `remote_control`, press the Arduino reset button, then
`ros2 launch car_control car_control.launch.py`.

Terminal 3:
```bash
ros2 launch sar_nav robot.launch.py start_color:=red            # red | green | blue | yellow
```
Put the car in the start square parallel to the long side wall, facing the next square along that wall
(red ↔ green, yellow ↔ blue; that's `start_yaw: wall` in `config/mission.yaml`).
Press **O** on the controller to hand control to `/cmd_vel`. Press O again to take it back.

This also starts the team's CV model (`sar_perception`, installed separately; see its README) and switches
the ZED to full-resolution images (`config/zed_override.yaml`: the car's own config already publishes full HD720;
the override makes sure it stays native resolution).

Useful flags:
* `mission:=false` — localization only. Drive by hand and watch the scan line up with the map in RViz.
* `perception:=false` — without the CV model. `debug_image:=true` — annotated camera image on `/perception/debug_image`.
* `auto_start:=false` — wait, then `ros2 topic pub --once /mission/command std_msgs/String "{data: start}"`.
  Other commands: `stop`, `exit` (go to the exit now).

Results: `/mission/report` (JSON), RViz markers on `/mission/markers`, the path on `/mission/path`,
and a JSON file in `~/sar_reports/`. Each target in the report has its `label`, map `x`, `y`,
`label_share` (how consistently that board got that label) and the number of `reports`.

## Interface with perception
`sar_perception` publishes these; any other perception node can too (`std_msgs/String`):

| Topic | Content |
|---|---|
| `/perception/target` | JSON: `{"label": "INJURED", "confidence": 0.82, "x": 3.1, "y": -2.4}` or with `"range_m"`, `"bearing_rad"` instead of `x`, `y` |
| `/perception/exit_color` | `red`, `green`, `blue` or `yellow` — in the arena, the star on a Normal Survivor print |

* `label` must be `SAFE`, `INJURED`, `HOSTAGE` or `THREAT`.
* Position, in order of preference: `"x"`,`"y"` in the map frame; or `range_m` + `bearing_rad` from the
  camera (bearing positive to the left); or nothing, and the mission uses the obstacle the current
  viewpoint is looking at.
* Reports are grouped **by position** (`target_merge_radius_m`, 0.6 m): repeated reports of one board, even
  from different tracks or with a flipped label (threat/hostage are often confused), become one target,
  whose label is the one with the most accumulated confidence. Two boards with the same label stay two
  targets.
* `/mission/state` says `DWELL` while the car is stopped at a viewpoint — a good moment for a confident read.
* All mission timing (dwell, timeouts, turns) uses the ROS clock, so it also runs correctly in simulation
  with `use_sim_time`.

## Viewpoints
`config/viewpoints.yaml` was generated from the 2_12_2026 map: 10 obstacles × 8 possible board directions,
33 viewpoints that see 72 of those 80 board positions (camera **0.6–2.2 m** from the board, inside a 70° FOV, at
most 45° off the board's face). 2.2 m keeps an A3 board ~100 px tall on the 1280x720 ZED, where the CV model is
reliable (at 3 m, ~65 px, it classified 7/21 right instead of 12/21 on the team's test; see
`sar_perception/README.md`). Of the 8 unseen faces, 3 are obstacle 10's faces into the wall (no board can be there) and 5 (ids 1, 3, 5,
7) point at a wall too close for the car to stand between. On arrival the car re-aims with a K-turn if its heading is >25° off. The mission visits them in a short order from the start square and
**stops early** once all 4 target types and the exit colour are known.
Regenerate (e.g. to drop a blob that isn't a real obstacle, by id):
```bash
ros2 run sar_nav viewpoint_gen --map src/sar_nav/maps/map.yaml --out src/sar_nav/config/viewpoints.yaml \
    --png src/sar_nav/viewpoints_preview.png --exclude 0 --min-range 0.6 --add=-3.19,0.12,-2.70,0.75
```
Check the obstacle list it prints. Id 0 is a 4 cm² speck next to the blue square with nothing in the scan
texture, so it is excluded. Obstacle 10
(the hook-shaped one joined to the left wall at about (-2.87, 0.39)) is not a separate blob in the map, so
`--add` gives it as a rectangle; its occupied cells (excluding the wall) are the obstacle.

## Map (2_12_2026 scan)
`maps/map.pgm`/`map.yaml` are made from the 3D scan `2_12_2026_cleaned.glb` by `tools/glb_to_map.py` (the exact
command is in the header of `maps/map.yaml`). The map frame is the scan's own frame: arena x ≈ -3.4…3.3 m,
y ≈ -5.4…4.7 m. Squares (`config/waypoints.yaml`): yellow top-left, red top-right, blue bottom-left,
green bottom-right (top = +y). The squares are forced free in the map; the scan had a 10–25 cm bump on the
green one. The previous map and its configs are kept in `map_backup_2026_11_26/` (not used).

## Things to check on the real car (in this order)
1. **Map scale** (verified). The court is 9.72 × 6.38 m; the map's inner wall faces are 9.66–9.74 × 6.37–6.43 m,
   i.e. within one 5 cm cell, so no rescaling. If a later scan is off, scale `resolution` in `maps/map.yaml`
   by real/map and `origin` the same way (and regenerate `config/viewpoints.yaml`).
2. **Scan vs map.** `mission:=false`, then `ros2 run rviz2 rviz2 -d ~/ros2_ws/src/sar_nav/rviz/localization.rviz`
   (same file as `~/localization.rviz`): map, `/scan` (red dots), AMCL particles (green arrows), AMCL pose, the
   travelled path (yellow arrows, from the `pose_trail` node; clear with
   `ros2 topic pub --once /amcl_trail/clear std_msgs/msg/Empty`), and the mission path/markers. Drive around:
   the red scan points should sit on the black obstacles. Cones are thin at the top, so the scan row
   may miss them. If so, raise `scan_height` in `config/depth_to_scan.yaml`.
3. **Steering geometry.** `wheelbase_m` and `min_turn_radius_m` in `config/mission.yaml` are not things
   you tune; they're facts about the car the controller needs. Wheelbase: front-to-rear axle distance.
   Turn radius: drive slowly at full lock, measure the circle's diameter, halve it.
   `control_point_offset_m` is how far the ZED is in front of the rear axle. Also measure the body from the
   rear axle: `body_front_m` (to the front bumper), `body_rear_m` (to the rear bumper; default 0.15 is
   deliberately generous because the camera can't see behind) and `body_half_width_m`. Driving, three-point
   turns and backing up all check the whole body outline against the map along the next 0.3 m of the
   commanded arc (the camera's scan doesn't see the corners), so these must not be smaller than the real car.
   If no turn passes the check (boxed in), the car takes the short manoeuvre that gains the most clearance,
   or retraces the arc it came in on.
4. **Reverse.** Recovery backs up. Many RC ESCs need brake → neutral → reverse; the node does that
   (`reverse_neutral_s`). Check the car actually reverses when `/cmd_vel` linear.x = -0.3.
   The camera can't see behind; reversing is only allowed where the map shows free space behind.

## car_control quirks this works around
From `car_control_test.cpp`:
* `|angular.z| > 0.2` drives the servo past its 67–127 range. This node never sends more.
* `0 < |linear.x| < 0.1` or `> 1.0` keeps the previous throttle. This node only sends 0, 0.3, 0.7, -0.3.
* No `/cmd_vel` for ~0.9 s stops the car. This node publishes at 15 Hz.

## PC tests without the car
Quick 2D test (no camera images, fake perception):
```bash
ros2 launch sar_nav sim.launch.py start_color:=red rviz:=true
```
`fake_car_sim` replicates car_control's /cmd_vel decoding, moves a bicycle model on the map with
odometry drift, ray-casts a ZED-like scan, counts bumps, and fakes perception for 4 made-up target
placements and an exit colour (`yellow`). AMCL runs against it exactly as on the car.
Works on Humble (PC) and Foxy. The launch shuts down when the mission finishes.
The sim car speed (0.6 m/s at throttle 104) is a guess; real times will differ.

Full 3D test with the **real CV model** on simulated camera images: see `sar_gazebo/README.md`
(`ros2 launch sar_gazebo gazebo_sim.launch.py perception:=team`).
