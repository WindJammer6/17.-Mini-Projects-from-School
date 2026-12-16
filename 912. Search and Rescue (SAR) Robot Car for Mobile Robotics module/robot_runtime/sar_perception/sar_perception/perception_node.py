"""ROS 2 node: the team's CV pipeline on the ZED2 stream -> /perception/target, /perception/exit_color.

Pipeline (team_pipeline.py, verified against the team's code): YOLO11s + ByteTrack -> per track every 3rd
frame DINOv2-small + SVM class probabilities and the star rule -> votes accumulated per track.

What this node adds for the robot:
  * gating before anything reaches the mission: a track must have >= min_votes classifier votes and a
    vote share >= min_share (the team's locked-test run shows background boxes classified as survivors,
    and single-frame tracks are the usual source);
  * the target's position: median registered depth inside the box -> 3D point in the camera frame ->
    map frame via TF (fallback: range + bearing);
  * exit colour: from a gated normal_survivor track whose voted star (most common, as in
    infer_video.py v2: weighted by box height) is a colour, with >= min_star_votes frames reading it.

Publishes (std_msgs/String):
  /perception/target       JSON {"label": SAFE|INJURED|THREAT|HOSTAGE, "confidence", "x", "y" (map),
                                 "range_m", "bearing_rad", "track_id", "votes", "class"}
  /perception/exit_color   red | green | blue | yellow
  /perception/tracks       JSON list of every track in the current frame (for logging / debugging)
  /perception/debug_image  annotated image (sensor_msgs/Image, only if publish_debug_image)
Python 3.8 / Foxy compatible.
"""
import json
import math
import os
import threading
import time

import numpy as np
import rclpy
import rclpy.time
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, CompressedImage, Image
from std_msgs.msg import String
import tf2_ros

from sar_perception import team_pipeline as TP

LABEL_MAP = {'normal_survivor': 'SAFE', 'injured': 'INJURED', 'threat': 'THREAT', 'hostage': 'HOSTAGE'}
STAR_COLOURS = ('red', 'green', 'blue', 'yellow')


def image_to_bgr(msg):
    """sensor_msgs/Image -> BGR uint8 array (no cv_bridge needed). ZED publishes bgra8."""
    enc = msg.encoding.lower()
    ch = {'bgra8': 4, 'rgba8': 4, 'bgr8': 3, 'rgb8': 3, 'mono8': 1, '8uc3': 3, '8uc4': 4, '8uc1': 1}.get(enc)
    if ch is None:
        raise ValueError('unsupported image encoding %s' % msg.encoding)
    a = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(msg.height, msg.step)[:, :msg.width * ch]
    a = a.reshape(msg.height, msg.width, ch) if ch > 1 else a.reshape(msg.height, msg.width, 1)
    if ch == 1:
        return np.repeat(a, 3, axis=2)
    if enc.startswith('rgb'):
        a = a[:, :, 2::-1] if ch == 4 else a[:, :, ::-1]
    return np.ascontiguousarray(a[:, :, :3])


def depth_to_m(msg):
    """sensor_msgs/Image depth -> float32 metres (32FC1 metres or 16UC1 millimetres)."""
    enc = msg.encoding.upper()
    if enc == '32FC1':
        dt, scale, bpp = np.dtype('>f4' if msg.is_bigendian else '<f4'), 1.0, 4
    elif enc in ('16UC1', 'MONO16'):
        dt, scale, bpp = np.dtype('>u2' if msg.is_bigendian else '<u2'), 0.001, 2
    else:
        raise ValueError('unsupported depth encoding %s' % msg.encoding)
    a = np.frombuffer(bytes(msg.data), dtype=dt).reshape(msg.height, msg.step // bpp)[:, :msg.width]
    return a.astype(np.float32) * scale


def stamp_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class PerceptionNode(Node):
    def __init__(self):
        super().__init__('sar_perception')
        p = self.declare_parameter
        p('detector_weights', '')
        p('svm_path', '')
        p('svm_backend', 'numpy')          # numpy (.npz) | sklearn (.pkl, needs scikit-learn 1.9 / numpy 2)
        p('dino_path', '')                 # local copy of facebook/dinov2-small (no internet needed)
        p('device', 'auto')                # auto = cuda if available, else cpu
        p('conf', TP.CONF)
        p('imgsz', TP.IMGSZ)
        p('classify_every', TP.CLASSIFY_EVERY)
        p('tracker', 'bytetrack.yaml')
        p('image_topic', '/zed/zed_node/rgb/image_rect_color')
        p('depth_topic', '/zed/zed_node/depth/depth_registered')
        p('camera_info_topic', '/zed/zed_node/rgb/camera_info')
        p('map_frame', 'map')
        p('min_votes', 3)
        p('min_share', 0.5)
        p('min_star_votes', 3)
        p('max_depth_age_s', 0.25)
        p('max_range_m', 8.0)
        p('republish_period_s', 1.0)
        p('publish_debug_image', False)
        p('preview_width', 424)              # /perception/preview JPEG width for the dashboard; 0 = off
        p('snapshot_dir', os.path.expanduser('~/sar_reports/snapshots'))   # '' = no snapshots
        p('max_rate_hz', 1.5)              # process at most this many frames/s: leaves GPU/CPU for the ZED's tracking
        p('torch_threads', 2)
        gp = lambda n: self.get_parameter(n).value  # noqa: E731
        self.gp = gp

        for key in ('detector_weights', 'svm_path', 'dino_path'):
            if not gp(key) or not os.path.exists(gp(key)):
                raise RuntimeError('parameter %s: file/folder not found: %r' % (key, gp(key)))
        try:
            import torch
            import cv2
            torch.set_num_threads(int(gp('torch_threads')))
            cv2.setNumThreads(1)
        except Exception:  # noqa: BLE001
            pass
        t0 = time.time()
        self.pipe = TP.TeamPipeline(gp('detector_weights'), gp('svm_path'), gp('dino_path'),
                                    svm_backend=gp('svm_backend'), device=None if gp('device') in ('', 'auto') else gp('device'),
                                    conf=float(gp('conf')), imgsz=int(gp('imgsz')),
                                    classify_every=int(gp('classify_every')), tracker=gp('tracker'))
        self.get_logger().info('models loaded in %.1fs (device %s)' % (time.time() - t0, self.pipe.embedder.device))

        self.lock = threading.Lock()
        self.latest_image = None
        self.new_image = threading.Event()
        self.depth_msg = None
        self.K = None
        self.last_pub = {}          # track id -> (time, label) of last /perception/target publish
        self.last_exit = (0.0, None)
        self.stats = {'frames': 0, 't0': time.time(), 'proc': 0.0}
        # one picture per reported track (the closest view so far), referenced in /perception/target
        self.snap_dir = ''
        if gp('snapshot_dir'):
            self.snap_dir = os.path.join(gp('snapshot_dir'), time.strftime('%Y%m%d_%H%M%S'))
            try:
                os.makedirs(self.snap_dir, exist_ok=True)
            except OSError as e:
                self.get_logger().warn('no snapshots: %s' % e)
                self.snap_dir = ''
        self.snap_h = {}            # track id -> box height (relative) of the saved snapshot
        self.snap_t = {}

        self.create_subscription(Image, gp('image_topic'), self._on_image, qos_profile_sensor_data)
        self.create_subscription(Image, gp('depth_topic'), self._on_depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, gp('camera_info_topic'), self._on_info, qos_profile_sensor_data)
        self.target_pub = self.create_publisher(String, '/perception/target', 10)
        self.exit_pub = self.create_publisher(String, '/perception/exit_color', 10)
        self.tracks_pub = self.create_publisher(String, '/perception/tracks', 10)
        self.debug_pub = self.create_publisher(Image, '/perception/debug_image', 2) if gp('publish_debug_image') else None
        # small annotated JPEG of every processed frame, for the live dashboard (cheap: done at max_rate_hz only)
        self.preview_pub = self.create_publisher(CompressedImage, '/perception/preview', 2) \
            if int(gp('preview_width')) > 0 else None
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
        self.worker = threading.Thread(target=self._work, daemon=True)
        self.worker.start()

    # ------------------------------------------------------------------ callbacks (keep them cheap)
    def _on_image(self, msg):
        with self.lock:
            self.latest_image = msg       # newer frames replace older ones: inference always runs on the latest
        self.new_image.set()

    def _on_depth(self, msg):
        with self.lock:
            self.depth_msg = msg

    def _on_info(self, msg):
        k = msg.k if hasattr(msg, 'k') else msg.K
        self.K = (k[0], k[4], k[2], k[5], msg.width, msg.height)   # fx, fy, cx, cy for an image of width x height

    # ------------------------------------------------------------------ worker
    def _work(self):
        last = 0.0
        while rclpy.ok():
            if not self.new_image.wait(timeout=0.5):
                continue
            period = 1.0 / max(float(self.gp('max_rate_hz')), 0.1)
            wait = last + period - time.time()
            if wait > 0:
                time.sleep(wait)          # newer frames keep replacing latest_image meanwhile
            last = time.time()
            with self.lock:
                msg, self.latest_image = self.latest_image, None
                depth = self.depth_msg
                self.new_image.clear()
            if msg is None:
                continue
            try:
                self._process(msg, depth)
            except Exception as e:  # noqa: BLE001 - keep the node alive, report the problem
                self.get_logger().error('processing failed: %r' % (e,), throttle_duration_sec=5.0)

    def _process(self, msg, depth_msg):
        t0 = time.time()
        frame = image_to_bgr(msg)
        tracks = self.pipe.process(frame)
        self.stats['proc'] += time.time() - t0
        self.stats['frames'] += 1
        depth = None
        if depth_msg is not None and abs(stamp_sec(depth_msg.header.stamp) - stamp_sec(msg.header.stamp)) <= self.gp('max_depth_age_s'):
            depth = depth_to_m(depth_msg)
        now = time.time()
        report = []
        for tr in tracks:
            info = dict(tr)
            info['gated'] = bool(tr['label'] and tr['votes'] >= self.gp('min_votes') and tr['share'] >= self.gp('min_share'))
            if info['gated']:
                pos = self._locate(tr, frame.shape, depth, msg)
                snap = self._snapshot(tr, frame, now)
                if snap:
                    pos['snapshot'] = snap
                pos['box_h'] = round(float(tr['xywhn'][3]), 4)
                info.update(pos)
                self._publish_target(tr, pos, now)
                self._maybe_publish_exit(tr, now)
            report.append(info)
        self.tracks_pub.publish(String(data=json.dumps({'stamp': stamp_sec(msg.header.stamp), 'tracks': report})))
        if self.preview_pub is not None:
            try:
                import cv2
                w = int(self.gp('preview_width'))
                small = cv2.resize(frame, (w, int(frame.shape[0] * w / frame.shape[1])), interpolation=cv2.INTER_AREA)
                ok, buf = cv2.imencode('.jpg', TP.draw(small, tracks), [cv2.IMWRITE_JPEG_QUALITY, 65])
                if ok:
                    cm = CompressedImage()
                    cm.header = msg.header
                    cm.format = 'jpeg'
                    cm.data = buf.tobytes()
                    self.preview_pub.publish(cm)
            except Exception as e:  # noqa: BLE001
                self.get_logger().warn('preview failed: %r' % (e,), throttle_duration_sec=10.0)
        if self.debug_pub is not None:
            out = TP.draw(frame.copy(), tracks)
            im = Image()
            im.header = msg.header
            im.height, im.width, im.encoding, im.step = out.shape[0], out.shape[1], 'bgr8', out.shape[1] * 3
            im.data = out.tobytes()
            self.debug_pub.publish(im)
        el = now - self.stats['t0']
        if el > 10.0:
            self.get_logger().info('%.1f frames/s, %.0f ms per frame, %d tracks in view' % (
                self.stats['frames'] / el, 1000.0 * self.stats['proc'] / max(self.stats['frames'], 1), len(tracks)))
            self.stats = {'frames': 0, 't0': now, 'proc': 0.0}

    def _snapshot(self, tr, frame, now):
        """Save the track's closest view so far (annotated crop with some context). Returns the file path."""
        if not self.snap_dir:
            return None
        t = tr['id']
        path = os.path.join(self.snap_dir, 'track_%03d.jpg' % t)
        h = float(tr['xywhn'][3])
        if t in self.snap_h and (h <= self.snap_h[t] * 1.05 or now - self.snap_t[t] < 0.5):
            return path
        try:
            import cv2
            H, W = frame.shape[:2]
            cx, cy, w, bh = tr['xywhn']
            x1, y1 = int(max(0, (cx - 0.8 * w) * W)), int(max(0, (cy - 0.8 * bh) * H))
            x2, y2 = int(min(W, (cx + 0.8 * w) * W)), int(min(H, (cy + 0.8 * bh) * H))
            img = TP.draw(frame.copy(), [tr])[y1:y2, x1:x2]
            if img.size == 0:
                return None
            cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        except Exception as e:  # noqa: BLE001
            self.get_logger().warn('snapshot failed: %r' % (e,), throttle_duration_sec=10.0)
            return None
        self.snap_h[t], self.snap_t[t] = h, now
        return path

    def _locate(self, tr, shape, depth, msg):
        """Box -> {'range_m', 'bearing_rad'} and, when depth + intrinsics + TF are available, {'x', 'y'} in the map."""
        H, W = shape[:2]
        cx, cy, w, h = tr['xywhn']
        u, v = cx * W, cy * H
        out = {}
        if self.K is None:
            return out
        fx, fy, ppx, ppy, iw, ih = self.K
        # intrinsics belong to the CameraInfo image size; rescale if the frame's size differs
        sx = W / float(iw) if iw else 1.0
        sy = H / float(ih) if ih else 1.0
        fx, ppx, fy, ppy = fx * sx, ppx * sx, fy * sy, ppy * sy
        out['bearing_rad'] = round(-math.atan2(u - ppx, fx), 4)   # left of the optical axis is positive
        if depth is None:
            return out
        dh, dw = depth.shape
        # central part of the box (the flat printed sheet), in depth-image pixels
        x1, x2 = int((cx - 0.2 * w) * dw), int((cx + 0.2 * w) * dw)
        y1, y2 = int((cy - 0.15 * h) * dh), int((cy + 0.15 * h) * dh)
        patch = depth[max(0, y1):max(1, y2), max(0, x1):max(1, x2)]
        vals = patch[np.isfinite(patch) & (patch > 0.2)]
        if vals.size < 5:
            return out
        z = float(np.median(vals))
        if z > self.gp('max_range_m'):
            return out
        X, Y = (u - ppx) / fx * z, (v - ppy) / fy * z       # optical frame: x right, y down, z forward
        out['range_m'] = round(math.sqrt(X * X + z * z), 3)
        try:
            t = self.tf_buffer.lookup_transform(self.gp('map_frame'), msg.header.frame_id,
                                                rclpy.time.Time.from_msg(msg.header.stamp), timeout=Duration(seconds=0.05))
        except Exception:  # noqa: BLE001
            try:
                t = self.tf_buffer.lookup_transform(self.gp('map_frame'), msg.header.frame_id, rclpy.time.Time())
            except Exception:  # noqa: BLE001
                return out
        q, tr_ = t.transform.rotation, t.transform.translation
        px, py = _rotate((q.x, q.y, q.z, q.w), (X, Y, z))[:2]
        out['x'], out['y'] = round(tr_.x + px, 3), round(tr_.y + py, 3)
        return out

    def _publish_target(self, tr, pos, now):
        last = self.last_pub.get(tr['id'])
        if last and last[1] == tr['label'] and now - last[0] < self.gp('republish_period_s'):
            return
        self.last_pub[tr['id']] = (now, tr['label'])
        msg = {'label': LABEL_MAP[tr['label']], 'class': tr['label'], 'confidence': round(tr['share'], 3),
               'track_id': tr['id'], 'votes': tr['votes']}
        msg.update(pos)
        self.target_pub.publish(String(data=json.dumps(msg)))

    def _maybe_publish_exit(self, tr, now):
        if tr['label'] != 'normal_survivor' or not tr['star_votes']:
            return
        star = tr['star']                      # most common star vote, 'none' included (as infer_video.py)
        if star not in STAR_COLOURS or tr['star_votes'].get(star, 0) < self.gp('min_star_votes'):
            return
        if self.last_exit[1] == star and now - self.last_exit[0] < self.gp('republish_period_s'):
            return
        if self.last_exit[1] != star:
            self.get_logger().info('exit colour from survivor track #%d: %s (star votes %s)' % (tr['id'], star, tr['star_votes']))
        self.last_exit = (now, star)
        self.exit_pub.publish(String(data=star))


def _rotate(q, v):
    """Rotate vector v by quaternion q = (x, y, z, w)."""
    x, y, z, w = q
    vx, vy, vz = v
    # t = 2 * cross(q.xyz, v); v' = v + w * t + cross(q.xyz, t)
    tx, ty, tz = 2 * (y * vz - z * vy), 2 * (z * vx - x * vz), 2 * (x * vy - y * vx)
    return (vx + w * tx + (y * tz - z * ty), vy + w * ty + (z * tx - x * tz), vz + w * tz + (x * ty - y * tx))


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
