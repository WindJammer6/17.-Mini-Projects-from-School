#!/usr/bin/env python3
"""ROS2: save ZED frames exactly as the live detector receives them, for training data.

It subscribes to the SAME topic and does the SAME conversion (cv_bridge -> bgr8) as
object_approach_yolo.py, so the saved frames have the live feed's resolution, rectification,
exposure, white balance and colour. Run it while zed_wrapper is running with the config you will
use in the mission.

  python3 record_zed_frames.py --ros-args -p session:=arena_A1 -p save_hz:=4.0

Writes to <out_dir>/<session>/:
  images/<session>_00000.jpg ...  frames for annotation (save_hz per second)
  <session>.mp4                   every frame, for testing sar/infer_video.py (if video:=true)
  manifest.json                   one entry per saved frame, in frames.json format
                                  (camera "zed", group = session); merge after labelling
Stop with Ctrl+C; the video and manifest are closed cleanly.
"""
import json
import time
from pathlib import Path

import cv2
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from cv_bridge import CvBridge


class ZedRecorder(Node):
    def __init__(self):
        super().__init__('zed_frame_recorder')
        self.declare_parameter('image_topic', '/zed/zed_node/rgb/image_rect_color')  # same as the live node
        self.declare_parameter('out_dir', str(Path.home() / 'zed_recordings'))
        self.declare_parameter('session', time.strftime('zed_%Y%m%d_%H%M%S'))
        self.declare_parameter('save_hz', 4.0)        # stills per second (neighbouring frames are near-copies)
        self.declare_parameter('jpg_quality', 95)
        self.declare_parameter('video', True)         # also write every frame to an mp4
        self.declare_parameter('video_fps', 30.0)     # match grab_frame_rate in the ZED config
        self.declare_parameter('split', 'train')
        g = lambda n: self.get_parameter(n).value
        self.session = str(g('session'))
        self.dir = Path(str(g('out_dir'))) / self.session
        (self.dir / 'images').mkdir(parents=True, exist_ok=True)
        self.period = 1.0 / float(g('save_hz')) if float(g('save_hz')) > 0 else float('inf')
        self.quality = int(g('jpg_quality'))
        self.want_video, self.video_fps = bool(g('video')), float(g('video_fps'))
        self.split = str(g('split'))
        self.bridge = CvBridge()
        self.writer = None
        self.t0 = None
        self.last_save = -1e9
        self.n_msgs = 0
        self.manifest = []
        topic = str(g('image_topic'))
        self.create_subscription(Image, topic, self.image_cb, 10)
        self.get_logger().info(f'Recording {topic} -> {self.dir} (stills at {g("save_hz")} Hz)')

    def image_cb(self, msg):
        frame = self.bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')   # identical to the live node
        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        if self.t0 is None:
            self.t0 = t
            h, w = frame.shape[:2]
            self.get_logger().info(f'First frame {w}x{h}, encoding {msg.encoding}')
            if self.want_video:
                self.writer = cv2.VideoWriter(str(self.dir / f'{self.session}.mp4'),
                                              cv2.VideoWriter_fourcc(*'mp4v'), self.video_fps, (w, h))
        rel = t - self.t0
        if self.writer is not None:
            self.writer.write(frame)
        if rel - self.last_save >= self.period:
            self.last_save = rel
            name = f'{self.session}_{len(self.manifest):05d}'
            cv2.imwrite(str(self.dir / 'images' / f'{name}.jpg'), frame, [cv2.IMWRITE_JPEG_QUALITY, self.quality])
            self.manifest.append({'file': name, 'video': f'{self.session}.mp4', 'frame': self.n_msgs,
                                  'time': round(rel, 3), 'group': self.session, 'split': self.split,
                                  'camera': 'zed'})
        self.n_msgs += 1
        if self.n_msgs % 300 == 0:
            rate = self.n_msgs / max(rel, 1e-6)
            self.get_logger().info(f'{self.n_msgs} frames ({rate:.1f} fps received), {len(self.manifest)} stills')

    def close(self):
        if self.writer is not None:
            self.writer.release()
        (self.dir / 'manifest.json').write_text(json.dumps(self.manifest, indent=1))
        self.get_logger().info(f'Saved {len(self.manifest)} stills, {self.n_msgs} video frames -> {self.dir}')


def main():
    rclpy.init()
    node = ZedRecorder()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
