"""Run: python -m unittest discover -s tests -v
Uses the real pipeline/estimator math, synthetic frames and fake model outputs/ROS messages.
No ROS installation, model inference or camera needed.
"""
import importlib.util
import math
from pathlib import Path
import sys
import time
import types
import unittest

# cv2 may not be installed in a non-Pi test environment. No cv2 image operations in these unit tests.
if importlib.util.find_spec("cv2") is None:
    sys.modules["cv2"] = types.ModuleType("cv2")
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from distance_estimator import Detection, DistanceMeasurement, TrashDistanceEstimator
from usv_env_pipeline import MountState, USVEnvPipeline
from water_segmentation import WaterSegmentationResult
from ros2_usv_ai.usv_ai_node import MessageAdapter, MountHistory


class Detector:
    raw = []
    def detect_with_water_zoom(self, *a, **kw):
        return self.raw


class Seg:
    enabled = True
    valid = True
    in_water = True
    def segment(self, frame, *a, **kw):
        return WaterSegmentationResult(
            water_mask=np.ones(frame.shape[:2], dtype=np.uint8),
            shore_mask=np.zeros(frame.shape[:2], dtype=np.uint8),
            boundary_points_m=[(1., 0.1, 0.), (1., -0.1, 0.)],
            mask_valid=self.valid and not kw["is_pan_moving"],
            invalid_reason="PAN_MOVING" if kw["is_pan_moving"] else "",
        )
    def is_detection_in_water(self, *a):
        return self.in_water


def make_pipe():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    p = USVEnvPipeline.__new__(USVEnvPipeline)
    p.cfg = cfg
    p.frame_id = "camera_link"
    p.mount_timeout_sec = 0.30
    p.degraded_fps_thresh = 10
    p.bbox_clip_margin = 5
    p.person_conf_thresh = 0.45
    p.oversize_width = 0.18
    p.forward_raw_measurements = True
    p.class_mapping = cfg["ros2"]["class_mapping"]
    p.detector, p.segmenter = Detector(), Seg()
    p.estimator = TrashDistanceEstimator(cfg, mode_override="ground_plane")
    p.estimator.camera_offset_z_m = p.estimator.camera_offset_x_m = 0
    p.water_roi_zoom = p.always_water_zoom = p.clahe_boost = False
    p.water_zoom_tiles_per_frame = 1
    p._prev_t = time.monotonic() - .05
    p._fps_smooth = 20.
    return p


def det(x1=300, y1=200, x2=340, y2=310, name="bottle", conf=.9):
    return Detection(x1, y1, x2, y2, conf, 3 if name=="person" else 0, name)


def fake_msg(name, attrs, initial=None):
    def __init__(self, **kwargs):
        for k in attrs:
            setattr(self, k, None)
        for k, v in (initial or {}).items():
            setattr(self, k, v() if callable(v) else v)
        for k, v in kwargs.items():
            setattr(self, k, v)
    return type(name, (), {"__init__": __init__,
                           "get_fields_and_field_types": classmethod(lambda cls: dict.fromkeys(attrs, ""))})


Time = fake_msg("Time", ["sec", "nanosec"])
Header = fake_msg("Header", ["stamp", "frame_id"], {"stamp": Time})
Point = fake_msg("Point32", ["x", "y", "z"])
Obj = fake_msg("DetectedObject", ["class_id", "confidence", "track_id", "norm_x_error", "x_m", "y_m",
                                "range_valid", "invalid_reason", "width_plane_m", "size_valid"])
Contour = fake_msg("ShorelineContour", ["points", "closed", "contour_type"])
Env = fake_msg("EnvironmentState", ["header", "system_status", "person_alert", "objects", "mask_valid",
                                   "shoreline_contours"], {"header": Header, "objects": list,
                                                         "shoreline_contours": list})
Mount = fake_msg("MountPoseState", ["header", "roll_rad", "pitch_rad", "pan_angle_rad", "is_pan_moving"])


class ContractTests(unittest.TestCase):
    def setUp(self):
        self.p = make_pipe()
        self.frame = np.zeros((480, 640, 3), dtype=np.uint8)

    def process(self, dets=(), **kw):
        self.p.detector.raw = list(dets)
        return self.p.process_frame(self.frame, capture_stamp_ns=123_456_789_000, **kw)

    def test_config(self):
        cfg = self.p.cfg
        self.assertEqual(cfg["camera"]["camera_height_m"], .163)
        self.assertEqual(cfg["camera"]["fov_h_deg"], 66)
        self.assertFalse(cfg["camera"]["pitch_calibrated"])
        self.assertEqual(cfg["model"]["conf_threshold"], .45)
        self.assertEqual(cfg["ros2"]["oversize_trash_to_obstacle_m"], .18)
        self.assertFalse(cfg["tracker"]["use_kalman"])
        self.assertEqual(cfg["tracker"]["ema_alpha"], 1.0)
        self.assertEqual(cfg["model"]["num_threads"], 2)
        self.assertEqual(cfg["water_seg"]["num_threads"], 2)

    def test_flu_and_capture(self):
        s = self.process([det(x1=210, x2=250)])
        o = s.objects[0]
        self.assertEqual(s.frame_id, "camera_link")
        self.assertEqual(s.capture_stamp_ns, 123_456_789_000)
        self.assertTrue(o.range_valid)
        self.assertGreater(o.x_m, 0)
        self.assertGreater(o.y_m, 0)
        self.assertGreater(o.norm_x_error, 0)
        self.assertAlmostEqual(o.y_m, self.p.estimator.project_pixel_to_flu_plane(230, 310, 640, 480)[1])
        # Pan angle must not be applied in perception; bridge does that.
        r = self.process([det(x1=210, x2=250)], mount_state=MountState(pan_angle_rad=1.0))
        self.assertAlmostEqual(o.x_m, r.objects[0].x_m)

    def test_coast_and_person(self):
        self.process([det()])
        self.process([det()])
        s = self.process([])
        self.assertEqual(s.objects[0].invalid_reason, "COAST")
        self.assertFalse(s.objects[0].range_valid)
        self.assertFalse(s.objects[0].size_valid)
        a = MessageAdapter(Env, Obj, Contour, Mount, Point, Time)
        self.assertEqual(a.from_state(s).objects, [])

    def test_four_flags(self):
        cases = [
            (det(), MountState(is_pan_moving=True), "PAN_MOVING", True),
            (det(y2=478), MountState(), "BBOX_CLIP", True),
            (det(y1=0, y2=4), MountState(), "ABOVE_HORIZON", True),
            (det(), MountState(), "OUT_OF_WATER", False),
        ]
        for d, m, expect, in_water in cases:
            with self.subTest(reason=expect):
                self.p = make_pipe()
                self.p.segmenter.in_water = in_water
                s = self.process([d], mount_state=m)
                self.assertEqual(s.objects[0].invalid_reason, expect)
                self.assertFalse(s.objects[0].range_valid)
                self.assertFalse(s.objects[0].size_valid)

    def test_stale_mount_rejects_geometry(self):
        s = self.process([det()], require_mount_sync=True)
        self.assertEqual(s.system_status, 2)
        self.assertEqual(s.objects[0].invalid_reason, "MOUNT_STALE")
        self.assertFalse(s.mask_valid)
        self.assertEqual(s.boundary_points_m, [])

    def test_mask_invalid(self):
        self.p.segmenter.valid = False
        s = self.process([det()])
        self.assertFalse(s.objects[0].range_valid)
        self.assertEqual(s.objects[0].invalid_reason, "MASK_INVALID")

    def test_oversize(self):
        s = self.process([det(x1=60, x2=580, y2=280)])
        self.assertTrue(s.objects[0].size_valid)
        self.assertGreater(s.objects[0].width_plane_m, .18)
        self.assertEqual(s.objects[0].class_id, 1)
        self.p = make_pipe()
        s = self.process([det(x1=0, x2=580, y2=280)])
        self.assertFalse(s.objects[0].size_valid)
        self.assertEqual(s.objects[0].class_id, 0)

    def test_person_alert_even_invalid_range(self):
        s = self.process([det(name="person", y2=479)], mount_state=MountState(is_pan_moving=True))
        self.assertTrue(s.person_alert)
        self.assertEqual(s.objects[0].class_id, 2)
        self.assertFalse(s.objects[0].range_valid)
        self.assertFalse(self.process([]).person_alert)

    def test_message_conversion(self):
        s = self.process([det()])
        a = MessageAdapter(Env, Obj, Contour, Mount, Point, Time)
        m = a.from_state(s)
        self.assertEqual((m.header.stamp.sec, m.header.stamp.nanosec), (123, 456789000))
        self.assertEqual(m.header.frame_id, "camera_link")
        self.assertTrue(m.objects[0].range_valid)
        self.assertEqual(m.objects[0].class_id, 0)
        self.assertEqual(len(m.shoreline_contours), 1)
        c = m.shoreline_contours[0]
        self.assertEqual(c.contour_type, 0)
        self.assertFalse(c.closed)
        self.assertEqual(len(c.points), 2)
        blocked = a.from_state(s, geometry_allowed=False, force_degraded=True)
        self.assertEqual(blocked.system_status, 2)
        self.assertFalse(blocked.objects[0].range_valid)
        self.assertFalse(blocked.mask_valid)
        self.assertEqual(blocked.shoreline_contours, [])

    def test_mount_history(self):
        h = MountHistory(.30)
        h.add(1_000_000_000, .1, .2, .3, False)
        h.add(1_300_000_000, .4, .5, .6, True)
        t = time.monotonic()
        m = h.at(1_100_000_000, t)
        self.assertTrue(m.synced)
        self.assertAlmostEqual(m.pitch_rad, .2)
        self.assertAlmostEqual(m.stamp_monotonic, t-.1)
        self.assertFalse(h.at(2_000_000_000, t).synced)
        self.assertFalse(h.at(500_000_000, t).synced)


if __name__ == "__main__":
    unittest.main()
