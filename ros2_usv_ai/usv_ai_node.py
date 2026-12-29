"""ROS 2 perception publisher. The canonical usv_interfaces package belongs to Kiên."""
from __future__ import annotations

import argparse
from collections import deque
import math
from pathlib import Path
import sys
import threading
import time

import cv2
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from csi_camera import open_video_source
from usv_env_pipeline import MountState, USVEnvPipeline

NS = 1_000_000_000
OBJECT_FIELDS = (
    "class_id", "confidence", "track_id", "norm_x_error", "x_m", "y_m",
    "range_valid", "invalid_reason", "width_plane_m", "size_valid",
)


def stamp_ns(stamp):
    return int(stamp.sec) * NS + int(stamp.nanosec)


def field_for(message_type, *choices):
    fields = message_type.get_fields_and_field_types()
    found = [name for name in choices if name in fields]
    if len(found) != 1:
        raise RuntimeError(f"{message_type.__name__}: expected one of {choices}; actual fields={fields}")
    return found[0]


class MessageAdapter:
    """Translate the internal dataclasses, with a startup check of ROS field names.

    The Word document does not contain literal .msg sources. Use the actual
    usv_interfaces from Kiên and verify with --check-interfaces before launch.
    """
    def __init__(self, env_type, obj_type, contour_type, mount_type, point_type, time_type):
        self.env_type, self.obj_type = env_type, obj_type
        self.contour_type, self.point_type, self.time_type = contour_type, point_type, time_type
        for f in ("header", "system_status", "person_alert", "objects", "mask_valid"):
            field_for(env_type, f)
        for f in OBJECT_FIELDS:
            field_for(obj_type, f)
        for f in ("contour_type", "closed"):
            field_for(contour_type, f)
        self.contours_field = field_for(env_type, "shoreline_contours", "contours", "shorelines")
        self.points_field = field_for(contour_type, "points", "points_m", "boundary_points_m")
        for f in ("header", "roll_rad", "pitch_rad", "is_pan_moving"):
            field_for(mount_type, f)
        self.pan_field = field_for(mount_type, "pan_angle_rad", "pan_rad")
        for cls, expected in (
            (env_type, {"STATUS_READY": 0, "STATUS_RUNNING": 1, "STATUS_DEGRADED": 2, "STATUS_FAULT": 3}),
            (obj_type, {"CLASS_TRASH": 0, "CLASS_OBSTACLE": 1, "CLASS_PERSON": 2}),
            (contour_type, {"CONTOUR_SHORE": 0, "CONTOUR_OBSTACLE": 1}),
        ):
            for key, value in expected.items():
                if getattr(cls, key, value) != value:
                    raise RuntimeError(f"Unexpected {cls.__name__}.{key}; check Kiên's interface")

    def make_empty(self, capture_ns, frame_id="camera_link", status=0, person_alert=False):
        out = self.env_type()
        sec, nano = divmod(int(capture_ns), NS)
        out.header.stamp = self.time_type(sec=sec, nanosec=nano)
        out.header.frame_id = frame_id
        out.system_status = int(status)
        out.person_alert = bool(person_alert)
        out.mask_valid = False
        return out

    def from_state(self, state, geometry_allowed=True, force_degraded=False):
        out = self.make_empty(
            state.capture_stamp_ns, state.frame_id,
            max(state.system_status, 2) if force_degraded else state.system_status,
            state.person_alert,
        )
        out.mask_valid = bool(state.mask_valid and geometry_allowed)
        for obj in state.objects:
            # COAST is never sent to GNC, including visual-servo targets.
            if obj.invalid_reason == "COAST":
                continue
            o = self.obj_type()
            for f in OBJECT_FIELDS:
                v = getattr(obj, f)
                if f in ("class_id", "track_id"):
                    v = int(v)
                elif f in ("range_valid", "size_valid"):
                    v = bool(v)
                elif f == "invalid_reason":
                    v = str(v)
                else:
                    v = float(v)
                setattr(o, f, v)
            if not geometry_allowed:
                o.range_valid = o.size_valid = False
                o.x_m = o.y_m = o.width_plane_m = 0.0
                o.invalid_reason = "GEOMETRY_UNVERIFIED"
            out.objects.append(o)
        if out.mask_valid and len(state.boundary_points_m) >= 2:
            contour = self.contour_type()
            contour.contour_type = 0   # CONTOUR_SHORE; binary segmentation
            contour.closed = False
            points = []
            for x, y, z in state.boundary_points_m:
                p = self.point_type()
                p.x, p.y, p.z = float(x), float(y), float(z)
                points.append(p)
            setattr(contour, self.points_field, points)
            setattr(out, self.contours_field, [contour])
        return out


class MountHistory:
    """Snapshot newest mount message at/before capture_stamp (ROS clock)."""
    def __init__(self, timeout_sec):
        self.timeout_ns = int(timeout_sec * NS)
        self.entries = deque(maxlen=120)
        self.lock = threading.Lock()

    def add(self, capture_ns, roll, pitch, pan, moving):
        if capture_ns <= 0 or not all(math.isfinite(x) for x in (roll, pitch, pan)):
            return
        with self.lock:
            self.entries.append((capture_ns, roll, pitch, pan, moving))

    def at(self, capture_ns, received_monotonic):
        with self.lock:
            candidates = [e for e in self.entries if 0 <= capture_ns - e[0] <= self.timeout_ns]
        if not candidates:
            return MountState()
        stamp, roll, pitch, pan, moving = max(candidates, key=lambda e: e[0])
        age = (capture_ns - stamp) / NS
        return MountState(roll_rad=roll, pitch_rad=pitch, pan_angle_rad=pan,
                          is_pan_moving=moving, synced=True,
                          stamp_monotonic=received_monotonic - age)


class LatestFrame:
    """Continuously drain camera; keep one latest frame, not a backlog of old frames."""
    def __init__(self, cap, now_ns, video_file=False):
        self.cap, self.now_ns = cap, now_ns
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.latest = None
        self.failed = False
        self.sequence = 0
        fps = cap.get(cv2.CAP_PROP_FPS) if video_file else 0
        self.period = 1 / fps if fps and fps > 0 else 0
        self.thread = threading.Thread(target=self._capture, daemon=True, name="camera-capture")
        self.thread.start()

    def _capture(self):
        try:
            while not self.stop.is_set():
                start = time.monotonic()
                ok, frame = self.cap.read()
                # ROS clock at frame acquisition (before inference); not sensor hardware timestamp.
                stamp, received = self.now_ns(), time.monotonic()
                if not ok or frame is None:
                    break
                with self.lock:
                    self.sequence += 1
                    self.latest = (self.sequence, stamp, received, frame)
                if self.period:
                    self.stop.wait(max(0, self.period - (time.monotonic() - start)))
        finally:
            with self.lock:
                self.failed = True

    def get(self):
        with self.lock:
            return self.latest, self.failed

    def close(self):
        self.stop.set()
        self.thread.join(timeout=1)
        # Closing the CSI subprocess unblocks read; normally read already returned.
        self.cap.release()
        self.thread.join(timeout=2)


def load_adapter():
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import Point32
    from usv_interfaces.msg import MountPoseState, DetectedObject, ShorelineContour, EnvironmentState
    return (MessageAdapter(EnvironmentState, DetectedObject, ShorelineContour, MountPoseState, Point32, Time),
            MountPoseState, EnvironmentState)


def run_ros2_node(args, ros_argv):
    import rclpy
    from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
    from rclpy.executors import MultiThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import QoSProfile, ReliabilityPolicy

    adapter, MountPoseState, EnvironmentState = load_adapter()
    if args.check_interfaces:
        print("EnvironmentState:", EnvironmentState.get_fields_and_field_types())
        print("MountPoseState:", MountPoseState.get_fields_and_field_types())
        print("DetectedObject:", adapter.obj_type.get_fields_and_field_types())
        print("ShorelineContour:", adapter.contour_type.get_fields_and_field_types())
        print("Field-name contract check passed. Both sides must use the same canonical .msg package.")
        return

    cfg = yaml.safe_load((REPO_ROOT / args.config).resolve().read_text(encoding="utf-8"))
    rcfg = cfg.get("ros2", {})
    if rcfg.get("frame_id", "camera_link") != "camera_link":
        raise ValueError("Integrated perception must publish camera_link")
    cfg["water_seg"]["run_every_n_frames"] = 1  # never stamp a cached shoreline as a new observation
    cfg["water_seg"]["enabled"] = True
    cv2.setNumThreads(1)

    class USVCameraAINode(Node):
        def __init__(self):
            super().__init__("usv_camera_ai_node")
            self.declare_parameter("source", args.source)
            self.declare_parameter("rate_hz", args.rate_hz)
            self.declare_parameter("model", args.model)
            source = str(self.get_parameter("source").value)
            rate = float(self.get_parameter("rate_hz").value)
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError("rate_hz must be positive")
            model = str(self.get_parameter("model").value)
            self.pipe = USVEnvPipeline(cfg, base_dir=REPO_ROOT, model_arg=model)
            self.pitch_calibrated = bool(cfg["camera"].get("pitch_calibrated", False))
            self.person_supported = any(self.pipe._map_class_id(n) == 2 for n in self.pipe.detector.names.values())
            if not self.pitch_calibrated:
                self.get_logger().warning("Camera pitch is not calibrated. Geometry invalid unless bench override.")
            if not self.person_supported:
                self.get_logger().warning("This model has no person class; person_alert cannot be relied on. Status DEGRADED.")
            self.history = MountHistory(float(rcfg.get("mount_timeout_sec", 0.30)))
            self.max_age_ns = int(float(rcfg.get("max_capture_age_sec", 0.35)) * NS)
            self.last_sequence = 0
            self.last_frame_time = time.monotonic()
            self.pub_env = self.create_publisher(
                EnvironmentState, rcfg.get("env_state_topic", "/usv/env_state"), 1
            )
            self.mount_group = MutuallyExclusiveCallbackGroup()
            self.inference_group = MutuallyExclusiveCallbackGroup()
            self.sub_mount = self.create_subscription(
                MountPoseState, rcfg.get("mount_state_topic", "/usv/camera_mount_state"),
                self._on_mount, QoSProfile(depth=20, reliability=ReliabilityPolicy.BEST_EFFORT),
                callback_group=self.mount_group,
            )
            self.pub_env.publish(adapter.make_empty(self.now_ns()))
            cam_cfg = cfg["camera"]
            try:
                cap = open_video_source(source, width=int(cam_cfg["image_width"]),
                                        height=int(cam_cfg["image_height"]), fps=30)
                self.frames = LatestFrame(cap, self.now_ns, video_file=Path(source).is_file())
            except Exception:
                self.pub_env.publish(adapter.make_empty(self.now_ns(), status=3))
                raise
            self.timer = self.create_timer(1.0 / rate, self._on_timer, callback_group=self.inference_group)
            self.get_logger().info(f"Publishing EnvironmentState | source={source} model={model} target={rate:.1f} Hz")

        def now_ns(self):
            return int(self.get_clock().now().nanoseconds)

        def _on_mount(self, msg):
            self.history.add(
                stamp_ns(msg.header.stamp), float(msg.roll_rad), float(msg.pitch_rad),
                float(getattr(msg, adapter.pan_field)), bool(msg.is_pan_moving),
            )

        def _on_timer(self):
            latest, failed = self.frames.get()
            if latest is None or latest[0] == self.last_sequence:
                if failed or time.monotonic() - self.last_frame_time > 0.5:
                    self.pub_env.publish(adapter.make_empty(self.now_ns(), status=3))
                return
            seq, capture_ns, received, frame = latest
            self.last_sequence = seq
            self.last_frame_time = received
            if not 0 <= self.now_ns() - capture_ns <= self.max_age_ns or capture_ns <= 0:
                self.pub_env.publish(adapter.make_empty(capture_ns, status=2))
                return
            mount = self.history.at(capture_ns, received)
            try:
                state = self.pipe.process_frame(
                    frame, capture_stamp_ns=capture_ns, mount_state=mount,
                    require_mount_sync=not args.allow_unsynced_mount,
                )
                if not 0 <= self.now_ns() - capture_ns <= self.max_age_ns:
                    self.pub_env.publish(adapter.make_empty(capture_ns, status=2, person_alert=state.person_alert))
                    return
                geometry_allowed = self.pitch_calibrated or args.allow_uncalibrated
                self.pub_env.publish(adapter.from_state(
                    state, geometry_allowed=geometry_allowed,
                    force_degraded=not self.person_supported or not geometry_allowed,
                ))
            except Exception as exc:
                self.get_logger().error(f"Pipeline fault: {exc}")
                self.pub_env.publish(adapter.make_empty(capture_ns, status=3))

        def destroy_node(self):
            if hasattr(self, "frames"):
                self.frames.close()
            super().destroy_node()

    rclpy.init(args=ros_argv)
    node = None
    executor = MultiThreadedExecutor(num_threads=2)
    try:
        node = USVCameraAINode()
        executor.add_node(node)
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        executor.shutdown()
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def main():
    from rclpy.utilities import remove_ros_args
    parser = argparse.ArgumentParser(description="ROS 2 USV perception (/usv/env_state)")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--source", default="picam", help="picam, csi:0, usb:0, or video file")
    parser.add_argument("--model", default="auto", help="Path to exported NCNN/ONNX model or best.pt")
    parser.add_argument("--rate-hz", type=float, default=20.0)
    parser.add_argument("--check-interfaces", action="store_true")
    parser.add_argument("--allow-unsynced-mount", action="store_true", help="Bench only, motors disconnected")
    parser.add_argument("--allow-uncalibrated", action="store_true", help="Bench only, motors disconnected")
    parser.add_argument("--require-mount-sync", action="store_true", help="Legacy option; now default")
    args = parser.parse_args(remove_ros_args(args=sys.argv)[1:])
    if args.require_mount_sync and args.allow_unsynced_mount:
        parser.error("Conflicting mount-sync options")
    run_ros2_node(args, sys.argv)


if __name__ == "__main__":
    main()
