"""
Module Phân vùng Mặt nước & Đường chân bờ (Water Segmentation - DDRNet23s ONNX)
===============================================================================
Sử dụng mô hình DDRNet23s (trained on MaSTr1325, mIoU = 0.9042) chạy thuần bằng
ONNX Runtime (~16.6 ms CPU @ 384x256, ~22.8 MB, không cần PyTorch).

Chức năng chính theo đặc tả interfaces.docx:
  1. Tạo mặt nạ nhị phân WATER_MASK (1 = mặt nước đi được, 0 = bờ/vật cản/trời).
  2. Lấy mẫu 10..25 cột trên ảnh, quét từ dưới lên tìm điểm chuyển tiếp Nước -> Bờ
     và chiếu xuống mặt phẳng nước z = -h_cam trong hệ tọa độ ROS FLU (camera_link)
     để xuất boundary_points_m[] + mask_valid cho Costmap / CoverageGrid.
  3. Cung cấp hàm is_pixel_in_water(u, v) để gắn cờ OUT_OF_WATER cho rác/vật nằm trên bờ.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np


@dataclass
class WaterSegmentationResult:
    """Kết quả phân vùng mặt nước và đường bờ cho 1 khung hình."""
    water_mask: np.ndarray
    shore_mask: np.ndarray
    edge_pixels: List[Tuple[int, int]] = field(default_factory=list)
    boundary_points_m: List[Tuple[float, float, float]] = field(default_factory=list)
    mask_valid: bool = False
    invalid_reason: str = ""
    water_ratio: float = 0.0
    horizon_y: int = 0
    inference_ms: float = 0.0


class WaterSegmenter:
    """
    Bộ phân vùng mặt nước siêu nhẹ chạy ONNX Runtime cho cả PC và Raspberry Pi 5.
    Hỗ trợ:
      - 'ddrnet_obstacle' : DDRNet23s MaSTr1325 (output logits > thr là bờ/vật cản).
      - 'water_prob'      : Model seg xuất trực tiếp xác suất mặt nước (> thr là nước).
    """

    def __init__(self, cfg: dict, base_dir: Optional[Path] = None):
        wcfg = cfg.get("water_seg", {})
        self.enabled = bool(wcfg.get("enabled", True))
        self.model_mode = str(wcfg.get("model_mode", "ddrnet_obstacle")).lower()
        self.in_w = int(wcfg.get("input_width", 384))
        self.in_h = int(wcfg.get("input_height", 256))
        self.num_threads = max(1, int(wcfg.get("num_threads", 4)))
        self.obs_thresh = float(wcfg.get("obstacle_threshold", 0.80))
        self.min_obs_area_ratio = float(wcfg.get("min_obstacle_area_ratio", 0.004))
        self.min_water_area_ratio = float(wcfg.get("min_water_area_ratio", 0.05))
        self.num_samples = int(np.clip(int(wcfg.get("num_boundary_samples", 18)), 10, 25))
        self.water_tolerance_px = int(wcfg.get("water_tolerance_px", 8))
        self.run_every_n = max(1, int(wcfg.get("run_every_n_frames", 1)))

        self.session = None
        self.input_name = "rgb"
        self._frame_counter = 0
        self._last_result: Optional[WaterSegmentationResult] = None

        if not self.enabled:
            return

        root = base_dir or Path(__file__).resolve().parent
        mpath = Path(wcfg.get("model_path", "models/ddrnet23s_water_384x256.onnx"))
        if not mpath.is_absolute():
            mpath = (root / mpath).resolve()

        if not mpath.exists():
            raise FileNotFoundError(
                f"Không tìm thấy model phân vùng nước: {mpath}. "
                "Vui lòng kiểm tra thư mục models/ hoặc tắt water_seg.enabled."
            )

        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.num_threads
        opts.inter_op_num_threads = 1
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            str(mpath), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        if len(inp.shape) == 4:
            if isinstance(inp.shape[2], int):
                self.in_h = int(inp.shape[2])
            if isinstance(inp.shape[3], int):
                self.in_w = int(inp.shape[3])

    def _predict_raw_shore_mask(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        """Chạy ONNX suy luận ra mặt nạ nhị phân bờ/vật cản ở độ phân giải mô hình (in_h, in_w) để tăng FPS."""
        t0 = time.perf_counter()

        rgb = cv2.cvtColor(
            cv2.resize(frame_bgr, (self.in_w, self.in_h), interpolation=cv2.INTER_LINEAR),
            cv2.COLOR_BGR2RGB,
        ).astype(np.float32)

        if self.model_mode == "ddrnet_obstacle":
            # Chuẩn hóa min-max đúng theo pipeline huấn luyện DDRNet MaSTr1325
            mn, mx = float(rgb.min()), float(rgb.max())
            rgb = (rgb - mn) / max(1e-6, mx - mn)
        else:
            # ImageNet mean/std cho các model segmentation-models-pytorch chuẩn
            rgb = rgb / 255.0
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            rgb = (rgb - mean) / std

        blob = np.transpose(rgb, (2, 0, 1))[None, ...]
        raw = self.session.run(None, {self.input_name: blob})[0]
        inf_ms = (time.perf_counter() - t0) * 1000.0

        arr = np.squeeze(raw)
        if arr.ndim == 3:
            # Multi-class logits [C, H, W] -> giả sử class 1 là water hoặc class 0 là obstacle
            probs = np.exp(arr - np.max(arr, axis=0, keepdims=True))
            probs = probs / np.sum(probs, axis=0, keepdims=True)
            obs_map = probs[0] if self.model_mode == "ddrnet_obstacle" else (1.0 - probs[1])
        else:
            # Binary logits hoặc probability [H, W]
            if arr.min() < 0.0 or arr.max() > 1.0:
                prob = 1.0 / (1.0 + np.exp(-np.clip(arr, -30.0, 30.0)))
            else:
                prob = arr
            obs_map = prob if self.model_mode == "ddrnet_obstacle" else (1.0 - prob)

        non_water_low = (obs_map > self.obs_thresh).astype(np.uint8)
        return non_water_low, inf_ms

    @staticmethod
    def _clean_masks(
        non_water: np.ndarray,
        horizon_per_col: np.ndarray,
        min_obs_area: int,
        min_water_area: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Lọc nhiễu bóng nước nhỏ trên mặt nước & cắt bỏ vùng trời phía trên đường chân trời."""
        h, w = non_water.shape

        # 1. Loại bỏ các đốm nhiễu phản chiếu nhỏ hoặc đảo bóng nước bị bao bọc giữa mặt nước
        num_lbl, lbls, stats, _ = cv2.connectedComponentsWithStats(non_water, connectivity=8)
        clean_shore = np.zeros_like(non_water)
        upper_band = int(0.42 * h)
        for k in range(1, num_lbl):
            area = int(stats[k, cv2.CC_STAT_AREA])
            if area < min_obs_area:
                continue
            bx = int(stats[k, cv2.CC_STAT_LEFT])
            by = int(stats[k, cv2.CC_STAT_TOP])
            bw = int(stats[k, cv2.CC_STAT_WIDTH])
            bh = int(stats[k, cv2.CC_STAT_HEIGHT])
            # Bờ thật luôn vươn lên vùng nửa trên hoặc chạm mép khung ảnh;
            # nếu nằm lọt thỏm ở nửa dưới & diện tích vừa (< 6% khung) -> nhiều khả năng là bóng phản chiếu trên nước
            touches_upper_or_side = (by <= upper_band) or (bx <= 3) or ((bx + bw) >= w - 4)
            if touches_upper_or_side or area >= int(0.06 * h * w):
                clean_shore[lbls == k] = 1

        # 2. Tạo WATER_MASK và xóa vùng trời phía trên đường chân trời (có bù góc roll)
        water_mask = (1 - clean_shore).astype(np.uint8)
        row_idx = np.arange(h, dtype=np.int32)[:, None]
        sky_mask = row_idx < horizon_per_col[None, :]
        water_mask[sky_mask] = 0

        # 3. Chỉ giữ các vùng nước có diện tích đủ lớn (> 1% khung hình)
        num_w, lbl_w, stats_w, _ = cv2.connectedComponentsWithStats(water_mask, connectivity=8)
        if num_w > 1:
            final_water = np.zeros_like(water_mask)
            keep_thresh = max(min_water_area, int(0.01 * h * w))
            for k in range(1, num_w):
                if int(stats_w[k, cv2.CC_STAT_AREA]) >= keep_thresh:
                    final_water[lbl_w == k] = 1
            water_mask = final_water

        return water_mask, clean_shore

    def segment(
        self,
        frame_bgr: np.ndarray,
        estimator,
        pitch_deg: Optional[float] = None,
        roll_rad: Optional[float] = None,
        is_pan_moving: bool = False,
    ) -> WaterSegmentationResult:
        """
        Phân vùng mặt nước & trích xuất chuỗi điểm đường bờ trong hệ tọa độ ROS FLU (camera_link).
        """
        h, w = frame_bgr.shape[:2]
        if not self.enabled or self.session is None:
            return WaterSegmentationResult(
                water_mask=np.ones((h, w), dtype=np.uint8),
                shore_mask=np.zeros((h, w), dtype=np.uint8),
                mask_valid=False,
                invalid_reason="SEG_DISABLED",
                water_ratio=1.0,
            )

        self._frame_counter += 1
        if (
            self._last_result is not None
            and self._last_result.mask_valid
            and self.run_every_n > 1
            and (self._frame_counter % self.run_every_n) != 1
            and not is_pan_moving
            and self._last_result.water_mask.shape == (h, w)
        ):
            return self._last_result

        raw_non_water_low, inf_ms = self._predict_raw_shore_mask(frame_bgr)
        lh, lw = raw_non_water_low.shape

        # Tính đường chân trời theo từng cột (có bù roll_rad & pitch_deg hiệu dụng)
        fx, fy, cx, cy = estimator.get_intrinsics(w, h)
        eff_pitch_deg = estimator.camera_pitch_deg if pitch_deg is None else float(pitch_deg)
        eff_roll_rad = math.radians(estimator.camera_roll_deg) if roll_rad is None else float(roll_rad)
        tp = math.tan(math.radians(eff_pitch_deg))
        sr, cr = math.sin(eff_roll_rad), math.cos(eff_roll_rad)
        cr = cr if abs(cr) > 1e-4 else 1e-4

        cols_all = np.arange(w, dtype=np.float64)
        x_n_all = (cols_all - cx) / fx
        y_n_hor = (-tp - x_n_all * sr) / cr
        hor_per_col = np.clip(np.round(cy + fy * y_n_hor).astype(np.int32), 0, h - 1)
        horizon_mid = int(hor_per_col[w // 2])

        # Lọc nhiễu liên thông trực tiếp ở độ phân giải thấp (lh x lw) -> nhanh ~6x, sau đó mới scale mask
        col_sample_low = np.clip(np.round(np.linspace(0, w - 1, lw)).astype(np.int32), 0, w - 1)
        hor_per_col_low = np.clip(
            np.round(hor_per_col[col_sample_low] * (lh / max(1.0, float(h)))).astype(np.int32), 0, lh - 1
        )
        min_obs_area_low = max(8, int(self.min_obs_area_ratio * lh * lw))
        min_water_area_low = max(16, int(0.01 * lh * lw))
        water_mask_low, clean_shore_low = self._clean_masks(
            raw_non_water_low, hor_per_col_low, min_obs_area_low, min_water_area_low
        )
        water_mask = cv2.resize(water_mask_low, (w, h), interpolation=cv2.INTER_NEAREST)
        clean_shore = cv2.resize(clean_shore_low, (w, h), interpolation=cv2.INTER_NEAREST)

        # Tỷ lệ diện tích mặt nước dưới đường chân trời
        below_horizon_area = max(1, int(np.sum(h - hor_per_col)))
        water_area = int(np.sum(water_mask))
        water_ratio = float(water_area / below_horizon_area)

        if is_pan_moving:
            res = WaterSegmentationResult(
                water_mask=water_mask,
                shore_mask=clean_shore,
                mask_valid=False,
                invalid_reason="PAN_MOVING",
                water_ratio=water_ratio,
                horizon_y=horizon_mid,
                inference_ms=inf_ms,
            )
            self._last_result = res
            return res

        if water_ratio < self.min_water_area_ratio:
            res = WaterSegmentationResult(
                water_mask=water_mask,
                shore_mask=clean_shore,
                mask_valid=False,
                invalid_reason="LOW_WATER_AREA",
                water_ratio=water_ratio,
                horizon_y=horizon_mid,
                inference_ms=inf_ms,
            )
            self._last_result = res
            return res

        # Quét 10..25 cột đều nhau từ dưới lên tìm điểm chuyển tiếp Nước -> Bờ
        sample_cols = np.linspace(int(0.03 * w), int(0.97 * w), self.num_samples, dtype=int)
        edge_pixels: List[Tuple[int, int]] = []
        boundary_points_m: List[Tuple[float, float, float]] = []

        roll_deg_val = math.degrees(eff_roll_rad)
        bottom_band_start = int(0.55 * h)

        for u in sample_cols:
            col_w = water_mask[:, u]
            hy_u = int(hor_per_col[u])
            bot_water = np.where(col_w[bottom_band_start:] == 1)[0]
            if len(bot_water) == 0:
                # Cột này không có nước ở nửa dưới -> lấy sát đáy nếu là bờ gần sát mũi
                if clean_shore[h - 1, u] == 1:
                    edge_pixels.append((int(u), int(h - 2)))
                    xm, ym, _, reason = estimator.project_pixel_to_flu_plane(
                        float(u), float(h - 2), w, h, pitch_deg=eff_pitch_deg, roll_deg=roll_deg_val
                    )
                    if xm is not None and ym is not None:
                        boundary_points_m.append((xm, ym, 0.0))
                continue

            v_start = bottom_band_start + int(bot_water[-1])
            hit_shore = False
            v_edge = v_start
            for v in range(v_start, hy_u, -1):
                if col_w[v] == 0:
                    # Chỉ ghi nhận nếu thực sự gặp bờ/vật cản (không ghi nếu chỉ chạm bầu trời trống)
                    if clean_shore[max(0, v - 1), u] == 1 or clean_shore[v, u] == 1:
                        hit_shore = True
                        v_edge = v + 1
                    break

            if hit_shore:
                edge_pixels.append((int(u), int(v_edge)))
                xm, ym, _, _ = estimator.project_pixel_to_flu_plane(
                    float(u), float(v_edge), w, h, pitch_deg=eff_pitch_deg, roll_deg=roll_deg_val
                )
                if xm is not None and ym is not None:
                    boundary_points_m.append((xm, ym, 0.0))

        res = WaterSegmentationResult(
            water_mask=water_mask,
            shore_mask=clean_shore,
            edge_pixels=edge_pixels,
            boundary_points_m=boundary_points_m,
            mask_valid=True,
            invalid_reason="",
            water_ratio=water_ratio,
            horizon_y=horizon_mid,
            inference_ms=inf_ms,
        )
        self._last_result = res
        return res

    def is_pixel_in_water(
        self,
        u: float,
        v: float,
        water_mask: np.ndarray,
        tolerance_px: Optional[int] = None,
    ) -> bool:
        """Kiểm tra điểm đáy bbox (u_c, v_max) có nằm trong vùng WATER_MASK hay không."""
        h, w = water_mask.shape
        tol = self.water_tolerance_px if tolerance_px is None else int(tolerance_px)
        ui = int(np.clip(round(u), 0, w - 1))
        vi = int(np.clip(round(v), 0, h - 1))
        if water_mask[vi, ui] == 1:
            return True
        if tol <= 0:
            return False
        x1, x2 = max(0, ui - tol), min(w, ui + tol + 1)
        y1, y2 = max(0, vi - tol), min(h, vi + tol + 1)
        return bool(np.any(water_mask[y1:y2, x1:x2] == 1))

    def is_detection_in_water(
        self,
        x1: float,
        y1: float,
        x2: float,
        y2: float,
        water_mask: Optional[np.ndarray],
        min_water_ratio: float = 0.18,
    ) -> bool:
        """
        Kiểm tra đa điểm xem rác có nằm trên mặt nước không:
        tránh lọc nhầm OUT_OF_WATER khi rác nổi sát bóng râm/bờ tường.
        """
        if water_mask is None:
            return True
        h, w = water_mask.shape
        bw = max(1.0, x2 - x1)
        cx = 0.5 * (x1 + x2)
        cy = 0.5 * (y1 + y2)
        tol = max(6, self.water_tolerance_px)
        for px, py in (
            (cx, y2),
            (x1 + 0.25 * bw, y2),
            (x2 - 0.25 * bw, y2),
            (cx, cy),
        ):
            if self.is_pixel_in_water(px, py, water_mask, tolerance_px=tol):
                return True

        pad = max(8, tol)
        rx1 = max(0, int(round(x1)) - pad)
        rx2 = min(w, int(round(x2)) + pad)
        ry1 = max(0, int(round(cy)))
        ry2 = min(h, int(round(y2)) + pad)
        if rx2 <= rx1 or ry2 <= ry1:
            return False
        return float(np.mean(water_mask[ry1:ry2, rx1:rx2] > 0)) >= min_water_ratio
