"""
ROS 2 Node xuat ban /usv/env_state theo dung hop dong usv_interfaces trong ~/ros2_ws
=====================================================================================
Chay tren Raspberry Pi 5 (ROS 2 Jazzy + CSICamera IMX708):
  source /opt/ros/jazzy/setup.bash
  source ~/ros2_ws/install/setup.bash
  source ~/robot_trash_2/robot_trash_2/.venv/bin/activate
  python3 ~/robot_trash_2/robot_trash_2/ros2_usv_ai/usv_ai_node.py --source picam
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from usv_env_pipeline import MountState, USVEnvPipeline  # noqa: E402


def run_ros2_node(args) -> None:
    import rclpy
    from rclpy.node import Node
    from geometry_msgs.msg import Point32
    from usv_interfaces.msg import (
        DetectedObject,
        EnvironmentState,
        MountPoseState,
        ShorelineContour,
    )

    cfg_path = (REPO_ROOT / args.config).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    rcfg = cfg.get("ros2", {})

    class USVCameraAINode(Node):
        def __init__(self):
            super().__init__("usv_camera_ai_node")
            self.pipe = USVEnvPipeline(cfg, base_dir=REPO_ROOT)
            self.mount = MountState()

            self.pub_env = self.create_publisher(
                EnvironmentState, str(rcfg.get("env_state_topic", "/usv/env_state")), 10
            )
            self.sub_mount = self.create_subscription(
                MountPoseState,
                str(rcfg.get("mount_state_topic", "/usv/camera_mount_state")),
                self._on_mount,
                10,
            )

            self.cap = None
            self._open_camera()

            period = 1.0 / max(1.0, float(args.rate_hz))
            self.timer = self.create_timer(period, self._on_timer)
            self._publish_ready()
            self.get_logger().info(
                f"USV Camera AI Node started | source={args.source} | "
                f"pub={rcfg.get('env_state_topic', '/usv/env_state')}"
            )

        def _publish_ready(self):
            frame_id = str(rcfg.get("frame_id", "camera_link"))
            msg = EnvironmentState()
            msg.header.stamp = self.get_clock().now().to_msg()
            msg.header.frame_id = frame_id
            msg.frame_id = frame_id
            msg.system_status = EnvironmentState.STATUS_READY
            msg.person_alert = False
            self.pub_env.publish(msg)

        def _open_camera(self):
            cam_w = int(cfg["camera"].get("image_width", 640))
            cam_h = int(cfg["camera"].get("image_height", 480))
            cam_fps = max(1, int(round(float(args.rate_hz))))
            src_str = str(args.source).strip().lower()

            if src_str == "picam" or src_str.isdigit():
                from csi_camera import CSICamera

                cam_idx = 0 if src_str == "picam" else int(src_str)
                self.cap = CSICamera(camera=cam_idx, width=cam_w, height=cam_h, fps=cam_fps)
            else:
                self.cap = cv2.VideoCapture(str(args.source))

        def _on_mount(self, msg: MountPoseState):
            self.mount.roll_rad = float(msg.roll_rad)
            self.mount.pitch_rad = float(msg.pitch_rad)
            self.mount.pan_angle_rad = float(msg.pan_angle_rad)
            self.mount.is_pan_moving = bool(msg.is_pan_moving)
            self.mount.stamp_monotonic = time.monotonic()
            self.mount.synced = True

        def _publish_fault(self, stamp_msg):
            frame_id = str(rcfg.get("frame_id", "camera_link"))
            msg = EnvironmentState()
            msg.header.stamp = stamp_msg
            msg.header.frame_id = frame_id
            msg.frame_id = frame_id
            msg.system_status = EnvironmentState.STATUS_FAULT
            msg.person_alert = False
            self.pub_env.publish(msg)

        def _on_timer(self):
            capture_stamp = self.get_clock().now().to_msg()
            try:
                if self.cap is None or not self.cap.isOpened():
                    self._publish_fault(capture_stamp)
                    return
                ok, frame = self.cap.read()
                if not ok or frame is None:
                    self._publish_fault(capture_stamp)
                    return

                state = self.pipe.process_frame(
                    frame,
                    capture_stamp_ns=int(capture_stamp.sec) * 10**9 + int(capture_stamp.nanosec),
                    mount_state=self.mount,
                    require_mount_sync=bool(args.require_mount_sync),
                )
            except Exception as exc:
                self.get_logger().error(f"Pipeline fault: {exc}")
                self._publish_fault(capture_stamp)
                return

            out = EnvironmentState()
            out.header.stamp = capture_stamp
            out.header.frame_id = str(state.frame_id)
            out.frame_id = str(state.frame_id)
            out.system_status = int(state.system_status)
            out.person_alert = bool(state.person_alert)

            for obj in state.objects:
                m_obj = DetectedObject()
                m_obj.class_id = int(obj.class_id)
                m_obj.confidence = float(obj.confidence)
                m_obj.track_id = int(obj.track_id)
                m_obj.norm_x_error = float(obj.norm_x_error)
                m_obj.x_m = float(obj.x_m)
                m_obj.y_m = float(obj.y_m)
                m_obj.range_valid = bool(obj.range_valid)
                m_obj.invalid_reason = str(obj.invalid_reason)
                m_obj.width_plane_m = float(obj.width_plane_m)
                m_obj.size_valid = bool(obj.size_valid)
                out.objects.append(m_obj)

            if state.boundary_points_m:
                sc = ShorelineContour()
                sc.contour_type = ShorelineContour.CONTOUR_SHORE
                sc.closed = False
                sc.mask_valid = bool(state.mask_valid)
                for xm, ym, zm in state.boundary_points_m:
                    pt = Point32()
                    pt.x = float(xm)
                    pt.y = float(ym)
                    pt.z = float(zm)
                    sc.boundary_points_m.append(pt)
                out.shorelines.append(sc)

            self.pub_env.publish(out)

        def destroy_node(self):
            if self.cap is not None:
                self.cap.release()
            super().destroy_node()

    rclpy.init()
    node = USVCameraAINode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


def main():
    parser = argparse.ArgumentParser(description="ROS 2 USV Camera AI Node (/usv/env_state)")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--source", type=str, default="picam", help="'picam', '0' (CSI), hoac file video")
    parser.add_argument("--rate-hz", type=float, default=15.0)
    parser.add_argument("--require-mount-sync", action="store_true")
    args = parser.parse_args()
    run_ros2_node(args)


if __name__ == "__main__":
    main()
