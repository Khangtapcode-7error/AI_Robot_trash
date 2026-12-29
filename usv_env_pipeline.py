"""
Pipeline Nhận thức Môi trường USV theo chuẩn interfaces.docx (/usv/env_state)
=============================================================================
Kết hợp 2 mô hình nhẹ chạy song song không cần PyTorch (PC & Raspberry Pi 5):
  1. YOLO26n (Pure NCNN 640x640 / 416 nếu đã export)      -> Nhận diện rác + ByteTrack/Kalman tracking
  2. DDRNet23s (Pure ONNX 384x256)    -> Phân vùng mặt nước WATER_MASK & đường chân bờ

Xuất đầy đủ cấu trúc dữ liệu chuẩn ROS FLU tại camera_link (+X tiến, +Y TRÁI, +Z lên):
  - capture_stamp_ns, frame_id='camera_link', system_status (0..3), person_alert
  - objects[]: class_id (0=TRASH, 1=OBSTACLE, 2=PERSON), confidence, track_id,
               norm_x_error, x_m, y_m, range_valid, invalid_reason, width_plane_m, size_valid
  - boundary_points_m[] (10..25 điểm mét đường bờ) & mask_valid

Chạy thử trực tiếp trên PC/Pi 5 (không cần ROS 2):
  python usv_env_pipeline.py --source 0
  python usv_env_pipeline.py --source image.jpg --save out.jpg
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from distance_estimator import Detection, TrashDistanceEstimator
from run_trash_robot import TrashDetector, resolve_model_path
from water_segmentation import WaterSegmentationResult, WaterSegmenter

CLASS_TRASH = 0
CLASS_OBSTACLE = 1
CLASS_PERSON = 2

USV_CLASS_NAMES = {
    CLASS_TRASH: "TRASH",
    CLASS_OBSTACLE: "OBSTACLE",
    CLASS_PERSON: "PERSON",
}


@dataclass
class MountState:
    """Trạng thái gimbal/IMU từ topic /usv/camera_mount_state."""
    roll_rad: float = 0.0
    pitch_rad: float = 0.0
    is_pan_moving: bool = False
    pan_angle_rad: float = 0.0
    stamp_monotonic: float = 0.0
    synced: bool = False


@dataclass
class USVEnvObject:
    """Một đối tượng theo chuẩn đặc tả /usv/env_state."""
    class_id: int
    raw_class_name: str
    confidence: float
    track_id: int
    norm_x_error: float
    x_m: float
    y_m: float
    range_valid: bool
    invalid_reason: str
    width_plane_m: float
    size_valid: bool
    bbox: Tuple[float, float, float, float]


@dataclass
class USVEnvState:
    """Thông điệp hoàn chỉnh tương ứng /usv/env_state trong interfaces.docx."""
    capture_stamp_ns: int
    frame_id: str
    system_status: int                 # 0: READY, 1: RUNNING, 2: DEGRADED, 3: FAULT
    person_alert: bool
    objects: List[USVEnvObject] = field(default_factory=list)
    boundary_points_m: List[Tuple[float, float, float]] = field(default_factory=list)
    mask_valid: bool = False
    mask_invalid_reason: str = ""
    water_ratio: float = 0.0
    fps: float = 0.0
    det_ms: float = 0.0
    seg_ms: float = 0.0
    seg_result: Optional[WaterSegmentationResult] = None


class USVEnvPipeline:
    """Bộ xử lý AI hợp nhất YOLO26n + DDRNet23s + ROS FLU Projection."""

    def __init__(
        self,
        cfg: dict,
        base_dir: Optional[Path] = None,
        model_arg: str = "auto",
        backend: str = "auto",
        enable_water_seg: Optional[bool] = None,
    ):
        self.cfg = cfg
        self.base_dir = base_dir or Path(__file__).resolve().parent

        mcfg = cfg.get("model", {})
        rcfg = cfg.get("ros2", {})
        trk_cfg = cfg.get("tracker", {})

        self.frame_id = str(rcfg.get("frame_id", "camera_link"))
        self.mount_timeout_sec = float(rcfg.get("mount_timeout_sec", 0.50))
        self.degraded_fps_thresh = float(rcfg.get("degraded_fps_threshold", 5.0))
        self.bbox_clip_margin = int(rcfg.get("bbox_clip_margin_px", 5))
        self.person_conf_thresh = float(rcfg.get("person_conf_threshold", 0.45))
        self.oversize_width = float(rcfg.get("oversize_trash_to_obstacle_m", 0.18))
        self.forward_raw_measurements = not bool(trk_cfg.get("use_kalman", True)) and float(trk_cfg.get("ema_alpha", 0.35)) == 1.0

        raw_map = rcfg.get("class_mapping", {})
        self.class_mapping: Dict[str, int] = {
            str(k).lower(): int(v) for k, v in raw_map.items()
        }

        # 1. Bộ nhận diện YOLO26n (ONNX 640 PC / NCNN 640 Pi 5)
        model_path, self.model_tag = resolve_model_path(model_arg, cfg, self.base_dir)
        conf = float(mcfg.get("conf_threshold", 0.22))
        low_conf = float(trk_cfg.get("track_low_conf", 0.12))
        det_conf = min(conf, low_conf) if trk_cfg.get("enabled", True) else conf
        self.water_roi_zoom = bool(mcfg.get("water_roi_zoom", True))
        self.always_water_zoom = bool(mcfg.get("always_water_zoom", True))
        self.clahe_boost = bool(mcfg.get("clahe_boost", True))
        self.water_zoom_tiles_per_frame = int(mcfg.get("water_zoom_tiles_per_frame", 1))

        self.detector = TrashDetector(
            model_path=model_path,
            imgsz=int(mcfg.get("imgsz", 640)),
            conf=det_conf,
            iou=float(mcfg.get("iou_threshold", 0.45)),
            backend=backend,
            num_threads=int(mcfg.get("num_threads", 4)),
        )

        # 2. Bộ ước lượng tọa độ & Tracking ByteTrack/Kalman 2D tại đúng gốc camera_link (offset = 0)
        self.estimator = TrashDistanceEstimator(cfg, mode_override="ground_plane")
        self.estimator.camera_offset_x_m = 0.0
        self.estimator.camera_offset_z_m = 0.0
        self.estimator.high_conf_thresh = conf

        # 3. Bộ phân vùng mặt nước DDRNet23s
        if enable_water_seg is not None:
            cfg_copy = dict(cfg)
            w_copy = dict(cfg.get("water_seg", {}))
            w_copy["enabled"] = bool(enable_water_seg)
            cfg_copy["water_seg"] = w_copy
            self.segmenter = WaterSegmenter(cfg_copy, base_dir=self.base_dir)
        else:
            self.segmenter = WaterSegmenter(cfg, base_dir=self.base_dir)

        self._prev_t = time.monotonic()
        self._fps_smooth = 0.0

    def _map_class_id(self, raw_name: str) -> int:
        key = raw_name.strip().lower()
        if key in self.class_mapping:
            return self.class_mapping[key]
        if "person" in key or "human" in key:
            return CLASS_PERSON
        if any(k in key for k in ("boat", "buoy", "obstacle", "pillar", "ship", "log")):
            return CLASS_OBSTACLE
        return CLASS_TRASH

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        capture_stamp_ns: Optional[int] = None,
        mount_state: Optional[MountState] = None,
        require_mount_sync: bool = False,
    ) -> USVEnvState:
        """
        Chạy trọn vẹn pipeline cho 1 khung hình:
          capture_stamp_ns PHẢI lấy ngay tại dòng đọc frame trước khi gọi hàm này!
        """
        if capture_stamp_ns is None:
            capture_stamp_ns = time.time_ns()

        now = time.monotonic()
        dt = max(1e-3, now - self._prev_t)
        self._prev_t = now
        inst_fps = 1.0 / dt
        self._fps_smooth = inst_fps if self._fps_smooth == 0.0 else 0.25 * inst_fps + 0.75 * self._fps_smooth

        h, w = frame_bgr.shape[:2]
        ms = mount_state or MountState()
        pitch_eff_deg = self.estimator.camera_pitch_deg + math.degrees(ms.pitch_rad)
        roll_rad = math.radians(self.estimator.camera_roll_deg) + ms.roll_rad
        roll_deg = math.degrees(roll_rad)
        is_pan_moving = bool(ms.is_pan_moving)
        mount_stale = require_mount_sync and (
            not ms.synced or not (0 <= now - ms.stamp_monotonic <= self.mount_timeout_sec)
        )

        # 1. Chạy phân vùng mặt nước (Water Mask + Shoreline boundary_points_m[])
        seg_res = self.segmenter.segment(
            frame_bgr,
            self.estimator,
            pitch_deg=pitch_eff_deg,
            roll_rad=roll_rad,
            is_pan_moving=is_pan_moving,
        )

        # 2. Chạy YOLO26n + Water-Zoom luân phiên + CLAHE chống sót rác
        t_det = time.perf_counter()
        raw_dets = self.detector.detect_with_water_zoom(
            frame_bgr,
            enable_zoom=self.water_roi_zoom,
            always_zoom=self.always_water_zoom,
            clahe_boost=self.clahe_boost,
            water_mask=(seg_res.water_mask if (self.segmenter.enabled and seg_res.mask_valid) else None),
            tiles_per_frame=self.water_zoom_tiles_per_frame,
        )
        det_ms = (time.perf_counter() - t_det) * 1000.0

        tracked = self.estimator.estimate(
            raw_dets, w, h, dt=dt, pitch_deg=pitch_eff_deg, roll_deg=roll_deg
        )

        # 3. Chiếu từng đối tượng sang ROS FLU (camera_link) & kiểm tra 4 cờ range_valid
        env_objects: List[USVEnvObject] = []
        # Safety alert từ phát hiện thực, không phụ thuộc track/range/mask.
        person_alert = any(
            self._map_class_id(d.class_name) == CLASS_PERSON and d.conf >= self.person_conf_thresh
            for d in raw_dets
        )

        for item in tracked:
            det = item.detection
            cid = self._map_class_id(det.class_name)
            u_c = det.cx
            v_max = det.y2
            norm_x_err = self.estimator.compute_norm_x_error(u_c, w)

            # Kiểm tra 4 điều kiện range_valid theo đúng thứ tự trong interfaces.docx
            x_m, y_m = 0.0, 0.0
            range_valid = False
            invalid_reason = ""

            if item.is_predicted:
                invalid_reason = "COAST"
            elif mount_stale:
                invalid_reason = "MOUNT_STALE"
            elif is_pan_moving:
                invalid_reason = "PAN_MOVING"
            elif v_max >= (h - self.bbox_clip_margin):
                invalid_reason = "BBOX_CLIP"
            else:
                xm, ym, _, reason = self.estimator.project_pixel_to_flu_plane(
                    u_c, v_max, w, h, pitch_deg=pitch_eff_deg, roll_deg=roll_deg
                )
                if xm is None or ym is None:
                    invalid_reason = reason or "ABOVE_HORIZON"
                else:
                    # Nếu đã bật phân vùng nước, kiểm tra đa điểm xem rác có trên mặt nước không
                    if self.segmenter.enabled and not seg_res.mask_valid:
                        invalid_reason = "MASK_INVALID"
                    elif self.segmenter.enabled and not self.segmenter.is_detection_in_water(
                        det.x1, det.y1, det.x2, det.y2, seg_res.water_mask
                    ):
                        invalid_reason = "OUT_OF_WATER"
                        x_m, y_m = xm, ym
                    else:
                        range_valid = True
                        # Ưu tiên tọa độ FLU đã lọc Kalman 2D (chính xác tại gốc camera_link)
                        if self.estimator.tracker_enabled and item.valid and not self.forward_raw_measurements:
                            x_m = item.z_m
                            y_m = -item.x_m
                        else:
                            x_m, y_m = xm, ym

            width_plane_m, size_valid = self.estimator.compute_width_plane_m(
                det.x1,
                det.x2,
                v_max,
                w,
                h,
                range_valid=range_valid,
                pitch_deg=pitch_eff_deg,
                roll_deg=roll_deg,
                clip_margin_px=self.bbox_clip_margin,
            )

            if cid == CLASS_TRASH and range_valid and size_valid and width_plane_m > self.oversize_width:
                cid = CLASS_OBSTACLE

            env_objects.append(
                USVEnvObject(
                    class_id=cid,
                    raw_class_name=det.class_name,
                    confidence=float(det.conf),
                    track_id=int(item.track_id if item.track_id >= 0 else -1),
                    norm_x_error=norm_x_err,
                    x_m=float(x_m),
                    y_m=float(y_m),
                    range_valid=range_valid,
                    invalid_reason=invalid_reason,
                    width_plane_m=float(width_plane_m),
                    size_valid=size_valid,
                    bbox=(det.x1, det.y1, det.x2, det.y2),
                )
            )

        # 4. Xác định system_status (0: READY, 1: RUNNING, 2: DEGRADED, 3: FAULT)
        system_status = 1
        if mount_stale or (not seg_res.mask_valid and not is_pan_moving) or (self._fps_smooth < self.degraded_fps_thresh and self._fps_smooth > 0.1):
            system_status = 2

        return USVEnvState(
            capture_stamp_ns=capture_stamp_ns,
            frame_id=self.frame_id,
            system_status=system_status,
            person_alert=person_alert,
            objects=env_objects,
            boundary_points_m=seg_res.boundary_points_m if seg_res.mask_valid and not mount_stale and not is_pan_moving else [],
            mask_valid=seg_res.mask_valid and not mount_stale and not is_pan_moving,
            mask_invalid_reason="MOUNT_STALE" if mount_stale else seg_res.invalid_reason,
            water_ratio=seg_res.water_ratio,
            fps=self._fps_smooth,
            det_ms=det_ms,
            seg_ms=seg_res.inference_ms,
            seg_result=seg_res,
        )


def draw_usv_overlay(frame_bgr: np.ndarray, state: USVEnvState) -> np.ndarray:
    """Vẽ trực quan WATER_MASK, đường bờ boundary_points_m[], vật thể ROS FLU & Radar FLU."""
    vis = frame_bgr.copy()
    h, w = vis.shape[:2]

    # 1. Phủ mặt nạ nước (xanh lam) & bờ/vật cản (đỏ)
    if state.seg_result is not None:
        tint = np.zeros_like(vis)
        tint[state.seg_result.water_mask == 1] = (200, 140, 0)
        tint[state.seg_result.shore_mask == 1] = (40, 40, 220)
        vis = cv2.addWeighted(vis, 0.72, tint, 0.28, 0.0)

        # Đường chuyển tiếp Nước -> Bờ
        pts = state.seg_result.edge_pixels
        for i, (u, v) in enumerate(pts):
            cv2.circle(vis, (u, v), 4, (0, 255, 255), -1)
            if i > 0 and abs(pts[i - 1][0] - u) < int(0.15 * w):
                cv2.line(vis, pts[i - 1], (u, v), (0, 255, 0), 2)

    # 2. Vẽ từng đối tượng với đầy đủ thông số interfaces.docx
    for obj in state.objects:
        x1, y1, x2, y2 = [int(v) for v in obj.bbox]
        if obj.class_id == CLASS_PERSON:
            col = (0, 0, 255)
        elif obj.class_id == CLASS_OBSTACLE:
            col = (0, 140, 255)
        else:
            col = (40, 225, 90) if obj.range_valid else (140, 140, 140)

        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        cls_lbl = USV_CLASS_NAMES.get(obj.class_id, "TRASH")
        if obj.range_valid:
            t1 = f"#{obj.track_id} {cls_lbl}({obj.raw_class_name}) {obj.confidence:.2f}"
            t2 = f"FLU x={obj.x_m:.2f} y={obj.y_m:+.2f}m | w={obj.width_plane_m:.2f}m | ex={obj.norm_x_error:+.2f}"
        else:
            t1 = f"#{obj.track_id} {cls_lbl} [{obj.invalid_reason}]"
            t2 = f"ex={obj.norm_x_error:+.2f} | range_valid=False"

        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw1, th1), _ = cv2.getTextSize(t1, font, 0.44, 1)
        (tw2, th2), _ = cv2.getTextSize(t2, font, 0.40, 1)
        bw = max(tw1, tw2) + 8
        bh = th1 + th2 + 10
        ty = max(bh + 2, y1)
        cv2.rectangle(vis, (x1, ty - bh), (min(w - 1, x1 + bw), ty), col, -1)
        cv2.putText(vis, t1, (x1 + 4, ty - th2 - 6), font, 0.44, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, t2, (x1 + 4, ty - 3), font, 0.40, (255, 255, 220), 1, cv2.LINE_AA)

    # 3. Bảng trạng thái /usv/env_state góc trên trái
    st_names = {0: "READY", 1: "RUNNING", 2: "DEGRADED", 3: "FAULT"}
    ov = vis.copy()
    cv2.rectangle(ov, (10, 10), (min(420, w - 10), 110), (18, 22, 28), -1)
    cv2.addWeighted(ov, 0.74, vis, 0.26, 0.0, vis)
    cv2.putText(
        vis,
        f"/usv/env_state [{state.frame_id}] | status={st_names.get(state.system_status, '?')} | {state.fps:.1f} FPS",
        (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (0, 230, 255), 1, cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Det={state.det_ms:.1f}ms | Seg={state.seg_ms:.1f}ms | Water={state.water_ratio*100:.0f}% (mask={state.mask_valid})",
        (18, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (220, 235, 245), 1, cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        f"Objects={len(state.objects)} | BoundaryPts={len(state.boundary_points_m)} | PersonAlert={state.person_alert}",
        (18, 78), cv2.FONT_HERSHEY_SIMPLEX, 0.43,
        (0, 80, 255) if state.person_alert else (190, 240, 200), 1, cv2.LINE_AA,
    )

    # 4. Bản đồ Radar ROS FLU (+X tiến lên trên, +Y TRÁI sang trái)
    size = min(195, max(135, int(min(h, w) * 0.34)))
    x0, y0 = w - size - 10, h - size - 10
    if x0 > 0 and y0 > 0:
        ov2 = vis.copy()
        cv2.rectangle(ov2, (x0, y0), (x0 + size, y0 + size), (18, 22, 28), -1)
        cv2.addWeighted(ov2, 0.74, vis, 0.26, 0.0, vis)
        cv2.rectangle(vis, (x0, y0), (x0 + size, y0 + size), (90, 110, 130), 1)
        ox, oy = x0 + size // 2, y0 + size - 16
        ppm = (size - 32) / 5.0  # tầm 5 m

        # Vẽ tường bờ boundary_points_m[]
        b_px = []
        for xm, ym, _ in state.boundary_points_m:
            # FLU: +x lên trên (oy - x*ppm), +y sang TRÁI (ox - y*ppm)
            px = int(ox - ym * ppm)
            py = int(oy - xm * ppm)
            if x0 + 3 <= px <= x0 + size - 3 and y0 + 14 <= py <= oy:
                b_px.append((px, py))
                cv2.circle(vis, (px, py), 3, (0, 220, 255), -1)
        for i in range(1, len(b_px)):
            cv2.line(vis, b_px[i - 1], b_px[i], (0, 160, 255), 2)

        # Vẽ vật thể
        for obj in state.objects:
            if not obj.range_valid:
                continue
            px = int(ox - obj.y_m * ppm)
            py = int(oy - obj.x_m * ppm)
            if x0 + 3 <= px <= x0 + size - 3 and y0 + 14 <= py <= oy:
                cv2.circle(vis, (px, py), 4, (0, 255, 90), -1)

        cv2.circle(vis, (ox, oy), 5, (255, 255, 0), -1)
        cv2.putText(vis, "FLU (+X fwd, +Y left)", (x0 + 6, y0 + 13), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (200, 220, 235), 1)
    return vis


def main():
    parser = argparse.ArgumentParser(description="USV Dual-Model Perception (YOLO26n + DDRNet23s Water Seg)")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--source", type=str, default="0", help="'0', 'picam', file ảnh hoặc video")
    parser.add_argument("--save", type=str, default=None)
    parser.add_argument("--no-display", action="store_true")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    cfg = yaml.safe_load((base_dir / args.config).resolve().read_text(encoding="utf-8"))
    pipe = USVEnvPipeline(cfg, base_dir=base_dir)

    src_p = Path(args.source)
    if src_p.is_file() and src_p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".webp"}:
        frame = cv2.imread(str(src_p))
        state = pipe.process_frame(frame, capture_stamp_ns=time.time_ns())
        print(
            f"{src_p.name}: status={state.system_status} | det={state.det_ms:.1f}ms | seg={state.seg_ms:.1f}ms | "
            f"water={state.water_ratio*100:.1f}% (mask_valid={state.mask_valid}) | "
            f"boundary_pts={len(state.boundary_points_m)} | objs={len(state.objects)}"
        )
        for o in state.objects:
            print(
                f"  - id={o.track_id} cls={o.class_id}({o.raw_class_name}) conf={o.confidence:.2f} | "
                f"FLU=({o.x_m:.2f}, {o.y_m:+.2f})m w={o.width_plane_m:.2f}m | "
                f"range_valid={o.range_valid} ({o.invalid_reason or 'OK'})"
            )
        vis = draw_usv_overlay(frame, state)
        if args.save:
            cv2.imwrite(args.save, vis)
            print("Saved:", args.save)
        if not args.no_display:
            cv2.imshow("USV Perception (interfaces.docx)", vis)
            cv2.waitKey(0)
            cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    writer = None
    try:
        while True:
            stamp_ns = time.time_ns()
            ok, frame = cap.read()
            if not ok:
                break
            state = pipe.process_frame(frame, capture_stamp_ns=stamp_ns)
            vis = draw_usv_overlay(frame, state)
            if args.save:
                if writer is None:
                    writer = cv2.VideoWriter(args.save, cv2.VideoWriter_fourcc(*"mp4v"), 20.0, (frame.shape[1], frame.shape[0]))
                writer.write(vis)
            if not args.no_display:
                cv2.imshow("USV Perception (interfaces.docx)", vis)
                if (cv2.waitKey(1) & 0xFF) in (ord("q"), 27):
                    break
    finally:
        if writer is not None:
            writer.release()
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
