"""
Module tính khoảng cách & tọa độ 3D tới rác từ camera đơn (Monocular Vision)
===========================================================================
Hỗ trợ 3 phương pháp:
  1. ground_plane : Chiếu tia 3D cắt mặt phẳng mặt nước / mặt đất (Ray-Plane Intersection)
  2. pinhole      : Định lý tam giác đồng dạng qua kích thước vật thể (Pinhole Apparent Size)
  3. hybrid       : Hòa trộn thích ứng theo góc hạ (Depression Angle) + Bộ lọc Kalman 2D

Hệ tọa độ Robot (Robot Frame):
  +X : Sang phải (m)
  +Z : Thẳng về phía trước (m) — đã trừ camera_offset_z_m để tính tới miệng thu rác
  D  : Khoảng cách Euclid trên mặt phẳng = sqrt(X^2 + Z^2) (m)
  psi: Góc lệch phương vị = atan2(X, Z) (rad), > 0 là rác bên phải, < 0 là bên trái
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class Detection:
    """Một đối tượng rác được YOLO phát hiện."""
    x1: float
    y1: float
    x2: float
    y2: float
    conf: float
    class_id: int
    class_name: str

    @property
    def width(self) -> float:
        return max(1.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(1.0, self.y2 - self.y1)

    @property
    def cx(self) -> float:
        return 0.5 * (self.x1 + self.x2)

    @property
    def cy(self) -> float:
        return 0.5 * (self.y1 + self.y2)

    @property
    def bottom_center(self) -> Tuple[float, float]:
        """Điểm đáy giữa bounding box — điểm tiếp xúc mặt nước / mặt đất."""
        return (self.cx, self.y2)


@dataclass
class DistanceMeasurement:
    """Kết quả ước lượng khoảng cách cho 1 đối tượng rác."""
    detection: Detection
    track_id: int = -1
    # Tọa độ trên mặt phẳng robot (đã lọc Kalman/EMA nếu bật tracker)
    x_m: float = 0.0               # Lệch ngang (+ phải, - trái) [m]
    z_m: float = 0.0               # Khoảng cách dọc tới miệng thu rác [m]
    distance_m: float = 0.0        # Khoảng cách Euclid sqrt(x^2 + z^2) [m]
    bearing_rad: float = 0.0       # Góc lệch phương vị atan2(x, z) [rad]
    # Giá trị thô từng phương pháp để debug / hiển thị
    z_plane_m: Optional[float] = None
    z_pinhole_m: Optional[float] = None
    depression_deg: Optional[float] = None
    uncertainty_m: Optional[float] = None
    method_used: str = "unknown"
    valid: bool = False
    is_predicted: bool = False     # True nếu đang dự đoán quán tính (Kalman Coasting) khi hụt frame
    missed_frames: int = 0

    @property
    def bearing_deg(self) -> float:
        return math.degrees(self.bearing_rad)


class Kalman2D:
    """
    Bộ lọc Kalman vận tốc không đổi (Constant-Velocity) trên mặt phẳng (X, Z):
      Trạng thái x = [X, Z, Vx, Vz]^T
      Đo lường   z = [X_meas, Z_meas]^T
    Giúp làm mượt khoảng cách và góc lái khi robot di chuyển hoặc có sóng nước.
    """

    def __init__(
        self,
        x0: float,
        z0: float,
        process_noise: float = 0.08,
        measurement_noise: float = 0.15,
    ):
        self.x = np.array([x0, z0, 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([0.25, 0.25, 0.5, 0.5]).astype(np.float64)
        self.H = np.array(
            [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64
        )
        self.q = float(process_noise)
        self.r = float(measurement_noise)
        self.I4 = np.eye(4, dtype=np.float64)

    def predict(self, dt: float) -> Tuple[float, float]:
        dt = float(np.clip(dt, 1e-3, 0.5))
        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        # Ma trận nhiễu quá trình Q theo mô hình gia tốc trắng rời rạc
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        q2 = self.q * self.q
        Q = q2 * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        return float(self.x[0]), float(self.x[1])

    def update(self, x_meas: float, z_meas: float, r_scale: float = 1.0) -> Tuple[float, float]:
        z = np.array([x_meas, z_meas], dtype=np.float64)
        r_eff = (self.r * max(0.25, r_scale)) ** 2
        R = np.diag([r_eff, r_eff])
        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        # Cập nhật hiệp phương sai dạng Joseph đảm bảo tính đối xứng & xác định dương
        IKH = self.I4 - K @ self.H
        self.P = IKH @ self.P @ IKH.T + K @ R @ K.T
        return float(self.x[0]), float(self.x[1])


@dataclass
class _TrackState:
    track_id: int
    class_id: int
    class_name: str
    last_conf: float
    bbox: Tuple[float, float, float, float]
    vx_px: float                   # Vận tốc dịch chuyển ngang trên ảnh (px/frame) khi robot quay
    vy_px: float                   # Vận tốc dịch chuyển dọc trên ảnh (px/frame)
    kf: Optional[Kalman2D]
    ema_x: float
    ema_z: float
    missed_frames: int = 0
    hits: int = 1

    def predicted_bbox(self, frame_w: int, frame_h: int) -> Tuple[float, float, float, float]:
        """Dự đoán khung bao ở frame kế tiếp dựa trên vận tốc pixel (damping khi mất dấu)."""
        decay = 0.85 ** max(0, self.missed_frames)
        dx = self.vx_px * decay
        dy = self.vy_px * decay
        x1, y1, x2, y2 = self.bbox
        bw, bh = x2 - x1, y2 - y1
        nx1 = float(np.clip(x1 + dx, 0.0, max(0.0, frame_w - bw)))
        ny1 = float(np.clip(y1 + dy, 0.0, max(0.0, frame_h - bh)))
        return (nx1, ny1, min(float(frame_w - 1), nx1 + bw), min(float(frame_h - 1), ny1 + bh))


def _compute_iou(box_a: Tuple[float, float, float, float], box_b: Tuple[float, float, float, float]) -> float:
    xa1, ya1, xa2, ya2 = box_a
    xb1, yb1, xb2, yb2 = box_b
    ix1, iy1 = max(xa1, xb1), max(ya1, yb1)
    ix2, iy2 = min(xa2, xb2), min(ya2, yb2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (xa2 - xa1) * (ya2 - ya1))
    area_b = max(1.0, (xb2 - xb1) * (yb2 - yb1))
    return inter / (area_a + area_b - inter)


class TrashDistanceEstimator:
    """
    Bộ ước lượng khoảng cách 3D và theo dõi đa đối tượng (Multi-Object Tracker)
    tối ưu chạy real-time trên cả PC và Raspberry Pi 5.
    """

    def __init__(self, cfg: dict, mode_override: Optional[str] = None):
        self.cfg = cfg
        cam = cfg.get("camera", {})
        dist = cfg.get("distance", {})
        trk = cfg.get("tracker", {})

        # Thông số camera tham chiếu
        self.ref_w = float(cam.get("image_width", 640))
        self.ref_h = float(cam.get("image_height", 480))
        self.fov_h_deg = float(cam.get("fov_h_deg", 62.2))

        self._cfg_fx = cam.get("fx", None)
        self._cfg_fy = cam.get("fy", None)
        self._cfg_cx = cam.get("cx", None)
        self._cfg_cy = cam.get("cy", None)
        self.dist_coeffs = np.array(
            cam.get("dist_coeffs", [0.0, 0.0, 0.0, 0.0, 0.0]), dtype=np.float64
        )
        self.has_distortion = bool(np.any(np.abs(self.dist_coeffs) > 1e-9))

        # Hình học gắn camera trên robot
        self.camera_height_m = float(cam.get("camera_height_m", 0.45))
        self.camera_pitch_deg = float(cam.get("camera_pitch_deg", 25.0))
        self.camera_roll_deg = float(cam.get("camera_roll_deg", 0.0))
        self.camera_offset_z_m = float(cam.get("camera_offset_z_m", 0.15))
        self.camera_offset_x_m = float(cam.get("camera_offset_x_m", 0.0))

        # Cấu hình ước lượng khoảng cách
        self.mode = (mode_override or dist.get("mode", "hybrid")).lower()
        self.min_valid_dist_m = float(dist.get("min_valid_dist_m", 0.10))
        self.max_valid_dist_m = float(dist.get("max_valid_dist_m", 12.0))
        self.min_depression_deg = float(dist.get("min_depression_deg", 1.5))
        self.w_plane_near = float(dist.get("hybrid_plane_weight_near", 0.85))
        self.w_plane_far = float(dist.get("hybrid_plane_weight_far", 0.35))
        self.transition_deg = float(dist.get("hybrid_transition_deg", 8.0))
        self.objects_cfg: Dict[str, dict] = dist.get("objects", {})
        self.default_obj_cfg: dict = dist.get(
            "default_object",
            {"real_width_m": 0.08, "real_height_m": 0.12, "size_metric": "geom_mean"},
        )

        # Cấu hình Tracker (ByteTrack 2-tầng + Dự đoán quán tính Kalman Coasting + Cứu rác mờ đa khung hình)
        self.tracker_enabled = bool(trk.get("enabled", True))
        self.max_age_frames = int(trk.get("max_age_frames", 15))
        self.max_coast_frames = int(trk.get("max_coast_frames", 10))
        self.min_hits_to_coast = int(trk.get("min_hits_to_coast", 2))
        self.high_conf_thresh = float(cfg.get("model", {}).get("conf_threshold", 0.22))
        self.low_conf_thresh = float(trk.get("track_low_conf", 0.12))
        self.confirm_low_conf_hits = int(trk.get("confirm_low_conf_hits", 3))
        self.min_iou = float(trk.get("min_iou", 0.12))
        self.max_centroid_dist_px = float(trk.get("max_centroid_dist_px", 150.0))
        self.use_kalman = bool(trk.get("use_kalman", True))
        self.process_noise = float(trk.get("process_noise", 0.08))
        self.measurement_noise = float(trk.get("measurement_noise", 0.15))
        self.ema_alpha = float(trk.get("ema_alpha", 0.35))

        self._tracks: Dict[int, _TrackState] = {}
        self._pending_low: List[dict] = []
        self._next_track_id: int = 1

    # ------------------------------------------------------------------
    # 1. Nội tại camera & Chuẩn hóa tia nhìn
    # ------------------------------------------------------------------
    def get_intrinsics(self, frame_w: int, frame_h: int) -> Tuple[float, float, float, float]:
        """
        Trả về (fx, fy, cx, cy) đã tự động scale theo độ phân giải thực tế của khung hình.
        Nếu chưa hiệu chuẩn fx/fy trong config.yaml -> suy từ góc nhìn ngang FOV_h.
        """
        sx = frame_w / self.ref_w
        sy = frame_h / self.ref_h

        if self._cfg_fx is not None:
            fx = float(self._cfg_fx) * sx
        else:
            fx = frame_w / (2.0 * math.tan(math.radians(self.fov_h_deg) * 0.5))

        if self._cfg_fy is not None:
            fy = float(self._cfg_fy) * sy
        else:
            fy = fx if self._cfg_fx is None else float(self._cfg_fx) * sy

        cx = float(self._cfg_cx) * sx if self._cfg_cx is not None else frame_w * 0.5
        cy = float(self._cfg_cy) * sy if self._cfg_cy is not None else frame_h * 0.5
        return fx, fy, cx, cy

    def pixel_to_normalized_ray(
        self, u: float, v: float, fx: float, fy: float, cx: float, cy: float
    ) -> Tuple[float, float]:
        """Chuyển pixel (u, v) -> tọa độ tia chuẩn hóa (x_n, y_n) có khử méo ống kính nếu có."""
        if self.has_distortion:
            K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
            pt = np.array([[[u, v]]], dtype=np.float64)
            undist = cv2.undistortPoints(pt, K, self.dist_coeffs)
            return float(undist[0, 0, 0]), float(undist[0, 0, 1])
        return (u - cx) / fx, (v - cy) / fy

    def _rotate_cam_to_world(
        self, x_n: float, y_n: float, pitch_deg: Optional[float] = None, roll_deg: Optional[float] = None
    ) -> Tuple[float, float, float]:
        """
        Xoay vector tia [x_n, y_n, 1]^T từ Hệ Camera sang Hệ Robot ngang:
          +X_w phải, +Y_w hướng xuống mặt nước/đất, +Z_w thẳng về phía trước.
        """
        pitch = math.radians(self.camera_pitch_deg if pitch_deg is None else pitch_deg)
        roll = math.radians(self.camera_roll_deg if roll_deg is None else roll_deg)

        # Khử góc nghiêng ngang (roll) quanh trục quang Z_c
        if abs(roll) > 1e-6:
            cr, sr = math.cos(roll), math.sin(roll)
            x1 = x_n * cr - y_n * sr
            y1 = x_n * sr + y_n * cr
        else:
            x1, y1 = x_n, y_n

        # Xoay góc chúi xuống (pitch > 0) quanh trục X
        cp, sp = math.cos(pitch), math.sin(pitch)
        r_wx = x1
        r_wy = y1 * cp + sp
        r_wz = -y1 * sp + cp
        return r_wx, r_wy, r_wz

    # ------------------------------------------------------------------
    # 2. Phương pháp 1: Giao tia 3D với Mặt phẳng mặt nước / mặt đất
    # ------------------------------------------------------------------
    def estimate_ground_plane(
        self,
        det: Detection,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        pitch_deg: Optional[float] = None,
        roll_deg: Optional[float] = None,
    ) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
        """
        Tính (X_w, Z_w, depression_deg, sigma_z_1px) bằng giao tuyến tia từ điểm đáy bbox
        với mặt phẳng Y_w = H (mặt nước hoặc mặt sàn).
        """
        if self.camera_height_m <= 1e-4:
            return None, None, None, None

        u_b, v_b = det.bottom_center
        x_n, y_n = self.pixel_to_normalized_ray(u_b, v_b, fx, fy, cx, cy)
        r_wx, r_wy, r_wz = self._rotate_cam_to_world(x_n, y_n, pitch_deg, roll_deg)

        # Góc hạ của tia dưới đường chân trời
        depression_rad = math.atan2(r_wy, max(1e-6, r_wz))
        depression_deg = math.degrees(depression_rad)

        if r_wy <= 1e-5 or r_wz <= 1e-5 or depression_deg < self.min_depression_deg:
            return None, None, depression_deg, None

        t = self.camera_height_m / r_wy
        x_w = t * r_wx - self.camera_offset_x_m
        z_w = t * r_wz - self.camera_offset_z_m

        # Độ nhạy sai số khoảng cách theo 1 pixel sai lệch theo trục đứng: |dZ/dv| = H / (fy * r_wy^2)
        sigma_z_1px = self.camera_height_m / (fy * (r_wy ** 2))

        if z_w < -self.camera_offset_z_m or z_w > self.max_valid_dist_m:
            return None, None, depression_deg, sigma_z_1px

        return x_w, max(0.01, z_w), depression_deg, sigma_z_1px

    # ------------------------------------------------------------------
    # 2B. Chiếu tia chuẩn ROS FLU tại camera_link (+X tiến, +Y TRÁI, z=-h_cam)
    # ------------------------------------------------------------------
    def project_pixel_to_flu_plane(
        self,
        u: float,
        v: float,
        frame_w: int,
        frame_h: int,
        pitch_deg: Optional[float] = None,
        roll_deg: Optional[float] = None,
    ) -> Tuple[Optional[float], Optional[float], Optional[float], str]:
        """
        Chiếu 1 pixel (u, v) xuống mặt phẳng nước z = -h_cam trong hệ tọa độ ROS FLU (camera_link):
          +x_m : Thẳng phía trước ống kính (m)
          +y_m : Sang TRÁI ống kính (m)
        Trả về (x_m, y_m, depression_deg, reason). Nếu không cắt mặt phẳng -> reason = "ABOVE_HORIZON".
        """
        if self.camera_height_m <= 1e-4:
            return None, None, None, "ABOVE_HORIZON"

        fx, fy, cx, cy = self.get_intrinsics(frame_w, frame_h)
        x_n, y_n = self.pixel_to_normalized_ray(u, v, fx, fy, cx, cy)
        r_wx, r_wy, r_wz = self._rotate_cam_to_world(x_n, y_n, pitch_deg, roll_deg)

        depression_rad = math.atan2(r_wy, max(1e-6, r_wz))
        depression_deg = math.degrees(depression_rad)

        if r_wy <= 1e-5 or r_wz <= 1e-5 or depression_deg < self.min_depression_deg:
            return None, None, depression_deg, "ABOVE_HORIZON"

        t = self.camera_height_m / r_wy
        # Đổi từ (X_right, Z_fwd) sang ROS FLU (+X_fwd, +Y_left) tính tại tâm camera_link
        x_flu = t * r_wz
        y_flu = -t * r_wx

        if x_flu <= 0.0 or x_flu > self.max_valid_dist_m:
            return None, None, depression_deg, "ABOVE_HORIZON"
        return x_flu, y_flu, depression_deg, ""

    def compute_width_plane_m(
        self,
        u_min: float,
        u_max: float,
        v_max: float,
        frame_w: int,
        frame_h: int,
        range_valid: bool,
        pitch_deg: Optional[float] = None,
        roll_deg: Optional[float] = None,
        clip_margin_px: int = 5,
    ) -> Tuple[float, bool]:
        """
        Chiếu 2 góc đáy trái (u_min, v_max) và đáy phải (u_max, v_max) xuống mặt nước
        để tính bề rộng thực width_plane_m = ||P_L - P_R||_2 và cờ size_valid.
        """
        if not range_valid:
            return 0.0, False

        x_l, y_l, _, _ = self.project_pixel_to_flu_plane(
            u_min, v_max, frame_w, frame_h, pitch_deg=pitch_deg, roll_deg=roll_deg
        )
        x_r, y_r, _, _ = self.project_pixel_to_flu_plane(
            u_max, v_max, frame_w, frame_h, pitch_deg=pitch_deg, roll_deg=roll_deg
        )
        if x_l is None or y_l is None or x_r is None or y_r is None:
            return 0.0, False

        width_m = math.hypot(x_l - x_r, y_l - y_r)
        not_clipped = (u_min > clip_margin_px) and (u_max < (frame_w - 1 - clip_margin_px))
        return width_m, bool(not_clipped)

    @staticmethod
    def compute_norm_x_error(u_c: float, frame_w: int) -> float:
        """
        Sai số lệch tâm ngang chuẩn hóa theo interfaces.docx:
          norm_x_error = (W/2 - u_c) / (W/2) in [-1.0, +1.0] (> 0 lệch TRÁI, < 0 lệch PHẢI).
        """
        half_w = max(1.0, frame_w * 0.5)
        return float(np.clip((half_w - u_c) / half_w, -1.0, 1.0))

    # ------------------------------------------------------------------
    # 3. Phương pháp 2: Tam giác đồng dạng Pinhole qua kích thước thực
    # ------------------------------------------------------------------
    def estimate_pinhole_size(
        self,
        det: Detection,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        pitch_deg: Optional[float] = None,
        roll_deg: Optional[float] = None,
    ) -> Tuple[Optional[float], Optional[float]]:
        """
        Tính (X_w, Z_w) từ kích thước thực tế đã biết của lớp rác (bottle, bottle_cap, can).
        Dùng geom_mean = sqrt(w * h) để bất biến khi chai/lon nổi ngang hay đứng.
        """
        obj_cfg = self.objects_cfg.get(det.class_name, self.default_obj_cfg)
        real_w = float(obj_cfg.get("real_width_m", 0.08))
        real_h = float(obj_cfg.get("real_height_m", 0.12))
        metric = str(obj_cfg.get("size_metric", "geom_mean")).lower()

        f_eff = math.sqrt(fx * fy)
        w_px = det.width
        h_px = det.height

        if metric == "width":
            z_cam = (fx * real_w) / w_px
        elif metric == "height":
            z_cam = (fy * real_h) / h_px
        elif metric == "short_side":
            z_cam = (f_eff * min(real_w, real_h)) / min(w_px, h_px)
        elif metric == "long_side":
            z_cam = (f_eff * max(real_w, real_h)) / max(w_px, h_px)
        else:  # "geom_mean" (mặc định — ổn định nhất cho vật nổi xoay tự do)
            s_real = math.sqrt(real_w * real_h)
            s_px = math.sqrt(w_px * h_px)
            z_cam = (f_eff * s_real) / max(1.0, s_px)

        if z_cam < self.min_valid_dist_m or z_cam > self.max_valid_dist_m:
            return None, None

        # Chiếu điểm tâm vật thể từ hệ camera sang hệ robot ngang
        x_nc, y_nc = self.pixel_to_normalized_ray(det.cx, det.cy, fx, fy, cx, cy)
        r_wx, _, r_wz = self._rotate_cam_to_world(x_nc, y_nc, pitch_deg, roll_deg)

        x_w = z_cam * r_wx - self.camera_offset_x_m
        # Trong chế độ pinhole thuần (test trên bàn với webcam ngang), không trừ offset âm quá nhỏ
        offset_z = 0.0 if self.mode == "pinhole" else self.camera_offset_z_m
        z_w = max(0.01, z_cam * max(0.1, r_wz) - offset_z)
        return x_w, z_w

    # ------------------------------------------------------------------
    # 4. Ước lượng đơn khung hình + Hòa trộn Hybrid
    # ------------------------------------------------------------------
    def _estimate_single(
        self,
        det: Detection,
        fx: float,
        fy: float,
        cx: float,
        cy: float,
        pitch_deg: Optional[float] = None,
        roll_deg: Optional[float] = None,
    ) -> DistanceMeasurement:
        x_pl, z_pl, dep_deg, sigma_z = self.estimate_ground_plane(
            det, fx, fy, cx, cy, pitch_deg, roll_deg
        )
        x_ph, z_ph = self.estimate_pinhole_size(
            det, fx, fy, cx, cy, pitch_deg, roll_deg
        )

        m = DistanceMeasurement(
            detection=det,
            z_plane_m=z_pl,
            z_pinhole_m=z_ph,
            depression_deg=dep_deg,
            uncertainty_m=sigma_z,
        )

        if self.mode == "ground_plane":
            if x_pl is not None and z_pl is not None:
                m.x_m, m.z_m = x_pl, z_pl
                m.method_used = "ground_plane"
                m.valid = True
        elif self.mode == "pinhole":
            if x_ph is not None and z_ph is not None:
                m.x_m, m.z_m = x_ph, z_ph
                m.method_used = "pinhole"
                m.valid = True
        else:  # "hybrid"
            if x_pl is not None and z_pl is not None and x_ph is not None and z_ph is not None:
                # Tính trọng số thích ứng theo góc hạ phi (càng xa đường chân trời càng tin ground_plane)
                phi = dep_deg if dep_deg is not None else self.min_depression_deg
                span = max(1e-3, self.transition_deg - self.min_depression_deg)
                alpha = float(np.clip((phi - self.min_depression_deg) / span, 0.0, 1.0))
                w_plane = self.w_plane_far + alpha * (self.w_plane_near - self.w_plane_far)

                # Nếu rất gần đường chân trời và 2 phương pháp chênh quá lớn (>2.5x), giảm trọng số mặt phẳng
                ratio = max(z_pl, z_ph) / max(1e-3, min(z_pl, z_ph))
                if phi < self.transition_deg and ratio > 2.5:
                    w_plane *= 0.5

                m.x_m = w_plane * x_pl + (1.0 - w_plane) * x_ph
                m.z_m = w_plane * z_pl + (1.0 - w_plane) * z_ph
                m.method_used = f"hybrid({w_plane:.2f})"
                m.valid = True
            elif x_pl is not None and z_pl is not None:
                m.x_m, m.z_m = x_pl, z_pl
                m.method_used = "ground_plane"
                m.valid = True
            elif x_ph is not None and z_ph is not None:
                m.x_m, m.z_m = x_ph, z_ph
                m.method_used = "pinhole_fb"
                m.valid = True

        if m.valid:
            m.distance_m = math.hypot(m.x_m, m.z_m)
            m.bearing_rad = math.atan2(m.x_m, max(1e-4, m.z_m))
        return m

    # ------------------------------------------------------------------
    # 5. Tracking 2 tầng (ByteTrack-style) + Lọc & Dự đoán quán tính Kalman 2D
    # ------------------------------------------------------------------
    def _associate_stage(
        self,
        candidates: List[DistanceMeasurement],
        avail_tids: List[int],
        pred_boxes: Dict[int, Tuple[float, float, float, float]],
    ) -> List[Tuple[int, int]]:
        """Ghép cặp toàn cục theo điểm kết hợp (IoU + khoảng cách tâm tới bbox đã dự đoán)."""
        pairs: List[Tuple[float, int, int]] = []
        for c_idx, item in enumerate(candidates):
            if not item.valid:
                continue
            det = item.detection
            box = (det.x1, det.y1, det.x2, det.y2)
            for tid in avail_tids:
                trk = self._tracks[tid]
                if trk.class_id != det.class_id:
                    continue
                pbox = pred_boxes[tid]
                iou = _compute_iou(box, pbox)
                pcx = 0.5 * (pbox[0] + pbox[2])
                pcy = 0.5 * (pbox[1] + pbox[3])
                cdist = math.hypot(det.cx - pcx, det.cy - pcy)
                # Mở rộng nhẹ bán kính tìm kiếm nếu track vừa bị hụt vài frame
                max_dist = self.max_centroid_dist_px * (1.0 + 0.15 * min(trk.missed_frames, 5))
                if iou >= self.min_iou or cdist <= max_dist:
                    score = 1.4 * iou + max(0.0, 1.0 - cdist / max_dist)
                    pairs.append((score, c_idx, tid))

        pairs.sort(key=lambda x: x[0], reverse=True)
        used_c, used_t = set(), set()
        matches: List[Tuple[int, int]] = []
        for _, c_idx, tid in pairs:
            if c_idx in used_c or tid in used_t:
                continue
            used_c.add(c_idx)
            used_t.add(tid)
            matches.append((c_idx, tid))
        return matches

    def _update_matched_track(self, tid: int, item: DistanceMeasurement) -> None:
        trk = self._tracks[tid]
        det = item.detection
        new_box = (det.x1, det.y1, det.x2, det.y2)

        # Cập nhật vận tốc pixel trên ảnh (chia cho số frame trôi qua nếu vừa hụt frame)
        steps = max(1, trk.missed_frames)
        old_cx = 0.5 * (trk.bbox[0] + trk.bbox[2])
        old_cy = 0.5 * (trk.bbox[1] + trk.bbox[3])
        inst_vx = (det.cx - old_cx) / steps
        inst_vy = (det.cy - old_cy) / steps
        trk.vx_px = 0.45 * inst_vx + 0.55 * trk.vx_px
        trk.vy_px = 0.45 * inst_vy + 0.55 * trk.vy_px

        trk.bbox = new_box
        trk.last_conf = det.conf
        trk.missed_frames = 0
        trk.hits += 1

        # Độ tin cậy đo lường tỷ lệ nghịch khoảng cách (và giảm nhẹ nếu khớp từ box low-conf)
        conf_penalty = 1.0 if det.conf >= self.high_conf_thresh else 1.5
        r_scale = max(1.0, item.z_m / 1.5) * conf_penalty
        if trk.kf is not None:
            fx_m, fz_m = trk.kf.update(item.x_m, item.z_m, r_scale=r_scale)
        else:
            a = self.ema_alpha
            trk.ema_x = a * item.x_m + (1.0 - a) * trk.ema_x
            trk.ema_z = a * item.z_m + (1.0 - a) * trk.ema_z
            fx_m, fz_m = trk.ema_x, trk.ema_z

        item.track_id = tid
        item.x_m = fx_m
        item.z_m = max(0.01, fz_m)
        item.distance_m = math.hypot(item.x_m, item.z_m)
        item.bearing_rad = math.atan2(item.x_m, item.z_m)
        item.is_predicted = False
        item.missed_frames = 0

    def estimate(
        self,
        detections: List[Detection],
        frame_w: int,
        frame_h: int,
        dt: float = 0.05,
        pitch_deg: Optional[float] = None,
        roll_deg: Optional[float] = None,
    ) -> List[DistanceMeasurement]:
        """
        Ước lượng khoảng cách & góc lệch cho toàn bộ đối tượng rác trong 1 frame,
        tích hợp ByteTrack 2-tầng + Lọc & Dự đoán quán tính Kalman 2D chống mất khung hình.
        """
        fx, fy, cx, cy = self.get_intrinsics(frame_w, frame_h)

        if not self.tracker_enabled:
            high_dets = [d for d in detections if d.conf >= self.high_conf_thresh]
            raw_list = [
                self._estimate_single(det, fx, fy, cx, cy, pitch_deg, roll_deg)
                for det in high_dets
            ]
            for idx, item in enumerate(raw_list):
                item.track_id = idx + 1
            raw_list.sort(key=lambda m: m.distance_m if m.valid else 1e9)
            return raw_list

        # 1. Dự đoán bước tiếp theo (Kalman 2D + Bbox pixel velocity) cho toàn bộ track hiện có
        pred_boxes: Dict[int, Tuple[float, float, float, float]] = {}
        for tid, trk in self._tracks.items():
            if trk.kf is not None:
                trk.kf.predict(dt)
            trk.missed_frames += 1
            pred_boxes[tid] = trk.predicted_bbox(frame_w, frame_h)
            # Dịch nhẹ bbox đã lưu theo quán tính để frame kế tiếp vẫn bám dính
            trk.bbox = pred_boxes[tid]

        # 2. Tách 2 nhóm phát hiện theo chuẩn ByteTrack: High-Conf (>= conf_threshold) & Low-Conf
        high_items = [
            self._estimate_single(d, fx, fy, cx, cy, pitch_deg, roll_deg)
            for d in detections
            if d.conf >= self.high_conf_thresh
        ]
        low_items = [
            self._estimate_single(d, fx, fy, cx, cy, pitch_deg, roll_deg)
            for d in detections
            if self.low_conf_thresh <= d.conf < self.high_conf_thresh
        ]

        output: List[DistanceMeasurement] = []
        matched_tids = set()
        matched_high_idxs = set()

        # Tầng 1: Khớp các track đang có với nhóm High-Conf
        all_tids = list(self._tracks.keys())
        for c_idx, tid in self._associate_stage(high_items, all_tids, pred_boxes):
            self._update_matched_track(tid, high_items[c_idx])
            matched_tids.add(tid)
            matched_high_idxs.add(c_idx)
            output.append(high_items[c_idx])

        # Tầng 2 (ByteTrack): Cứu các track chưa khớp bằng nhóm Low-Conf (nhòe chuyển động / lóa sóng)
        unmatched_tids = [tid for tid in all_tids if tid not in matched_tids]
        matched_low_idxs = set()
        if unmatched_tids and low_items:
            for c_idx, tid in self._associate_stage(low_items, unmatched_tids, pred_boxes):
                self._update_matched_track(tid, low_items[c_idx])
                matched_tids.add(tid)
                matched_low_idxs.add(c_idx)
                output.append(low_items[c_idx])

        # Thăng hạng rác mờ/chìm xuất hiện liên tiếp >= confirm_low_conf_hits khung hình
        if self.confirm_low_conf_hits > 0:
            for cand in self._pending_low:
                cand["missed"] += 1
            still_pending: List[dict] = []
            for l_idx, item in enumerate(low_items):
                if l_idx in matched_low_idxs or not item.valid:
                    continue
                det = item.detection
                box = (det.x1, det.y1, det.x2, det.y2)
                best_cand = None
                best_score = 0.0
                for cand in self._pending_low:
                    if cand["class_id"] != det.class_id or cand["matched"]:
                        continue
                    iou_v = _compute_iou(box, cand["bbox"])
                    ccx = 0.5 * (cand["bbox"][0] + cand["bbox"][2])
                    ccy = 0.5 * (cand["bbox"][1] + cand["bbox"][3])
                    cdist = math.hypot(det.cx - ccx, det.cy - ccy)
                    if iou_v >= 0.20 or cdist <= 55.0:
                        sc = iou_v + max(0.0, 1.0 - cdist / 55.0)
                        if sc > best_score:
                            best_score = sc
                            best_cand = cand
                if best_cand is not None:
                    best_cand["bbox"] = box
                    best_cand["hits"] += 1
                    best_cand["missed"] = 0
                    best_cand["matched"] = True
                    if best_cand["hits"] >= self.confirm_low_conf_hits:
                        tid = self._next_track_id
                        self._next_track_id += 1
                        kf = (
                            Kalman2D(item.x_m, item.z_m, self.process_noise, self.measurement_noise)
                            if self.use_kalman
                            else None
                        )
                        self._tracks[tid] = _TrackState(
                            track_id=tid,
                            class_id=det.class_id,
                            class_name=det.class_name,
                            last_conf=det.conf,
                            bbox=box,
                            vx_px=0.0,
                            vy_px=0.0,
                            kf=kf,
                            ema_x=item.x_m,
                            ema_z=item.z_m,
                            hits=best_cand["hits"],
                        )
                        item.track_id = tid
                        matched_tids.add(tid)
                        output.append(item)
                        best_cand["promoted"] = True
                else:
                    still_pending.append({
                        "class_id": det.class_id,
                        "bbox": box,
                        "hits": 1,
                        "missed": 0,
                        "matched": False,
                        "promoted": False,
                    })
            for cand in self._pending_low:
                if not cand.get("promoted", False) and cand["missed"] <= 1:
                    cand["matched"] = False
                    still_pending.append(cand)
            self._pending_low = still_pending[-30:]

        # Tạo track mới CHỈ từ các phát hiện High-Conf chưa được khớp (tránh tạo báo giả từ Low-Conf)
        for c_idx, item in enumerate(high_items):
            if c_idx in matched_high_idxs:
                continue
            if not item.valid:
                output.append(item)
                continue
            det = item.detection
            tid = self._next_track_id
            self._next_track_id += 1
            kf = (
                Kalman2D(item.x_m, item.z_m, self.process_noise, self.measurement_noise)
                if self.use_kalman
                else None
            )
            self._tracks[tid] = _TrackState(
                track_id=tid,
                class_id=det.class_id,
                class_name=det.class_name,
                last_conf=det.conf,
                bbox=(det.x1, det.y1, det.x2, det.y2),
                vx_px=0.0,
                vy_px=0.0,
                kf=kf,
                ema_x=item.x_m,
                ema_z=item.z_m,
            )
            item.track_id = tid
            matched_tids.add(tid)
            output.append(item)

        # 3. Dự đoán quán tính (Kalman Coasting) cho các track ổn định vừa bị YOLO hụt khung hình
        for tid, trk in list(self._tracks.items()):
            if tid in matched_tids:
                continue
            if trk.missed_frames > self.max_age_frames:
                del self._tracks[tid]
                continue
            if trk.hits >= self.min_hits_to_coast and trk.missed_frames <= self.max_coast_frames:
                px_m = float(trk.kf.x[0]) if trk.kf is not None else trk.ema_x
                pz_m = max(0.05, float(trk.kf.x[1]) if trk.kf is not None else trk.ema_z)
                bx1, by1, bx2, by2 = trk.bbox
                pred_det = Detection(
                    bx1, by1, bx2, by2,
                    conf=trk.last_conf * (0.90 ** trk.missed_frames),
                    class_id=trk.class_id,
                    class_name=trk.class_name,
                )
                output.append(
                    DistanceMeasurement(
                        detection=pred_det,
                        track_id=tid,
                        x_m=px_m,
                        z_m=pz_m,
                        distance_m=math.hypot(px_m, pz_m),
                        bearing_rad=math.atan2(px_m, pz_m),
                        method_used="kalman_coast",
                        valid=True,
                        is_predicted=True,
                        missed_frames=trk.missed_frames,
                    )
                )

        output.sort(key=lambda m: (m.is_predicted, m.distance_m if m.valid else 1e9))
        return output

    def get_horizon_y(
        self, frame_w: int, frame_h: int, pitch_deg: Optional[float] = None
    ) -> float:
        """Tính tọa độ pixel y của đường chân trời (horizon) để vẽ minh họa lên HUD."""
        _, fy, _, cy = self.get_intrinsics(frame_w, frame_h)
        pitch = math.radians(self.camera_pitch_deg if pitch_deg is None else pitch_deg)
        # r_wy = y_n * cos(pitch) + sin(pitch) = 0 => y_n = -tan(pitch)
        return cy - fy * math.tan(pitch)

    def reset_tracker(self) -> None:
        self._tracks.clear()
        self._pending_low.clear()
        self._next_track_id = 1
