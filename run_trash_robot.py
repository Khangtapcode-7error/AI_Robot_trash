"""Robot Trash 2: nhận diện rác, tracking, đo khoảng cách, phân vùng mặt nước.
Không gửi lệnh điều khiển hoặc kết nối actuator. Nguồn Pi CSI dùng rpicam-vid.
Chạy: python run_trash_robot.py [--source picam | usb:0 | video.mp4 | image.jpg] [--no-display].
Phím q/ESC: thoát; m: đổi chế độ đo; r: reset tracker; p: tạm dừng.
"""

from __future__ import annotations

import argparse
import ast
import math
import platform
import time
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
import yaml

from distance_estimator import Detection, DistanceMeasurement, TrashDistanceEstimator
from csi_camera import open_video_source
from water_segmentation import WaterSegmentationResult, WaterSegmenter

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
CLASS_COLORS = {
    0: (0, 210, 120),   # bottle - xanh lá
    1: (0, 180, 255),   # bottle_cap - cam vàng
    2: (255, 160, 40),  # can - xanh dương sáng
}


# =============================================================================
# 1. Bộ nạp Model thống nhất (Ưu tiên Pure NCNN -> Pure ONNX -> PyTorch)
# =============================================================================
def _detect_format_tag(path: Path) -> str:
    if path.is_dir() and "ncnn" in path.name.lower():
        return "NCNN"
    if path.suffix.lower() == ".onnx":
        return "ONNX"
    return "PyTorch"


def resolve_model_path(model_arg: str, cfg: dict, base_dir: Path) -> Tuple[Path, str]:
    """Chọn model 640x640 tối ưu theo nền tảng: ONNX 640 trên PC x86, NCNN 640 trên ARM Pi 5."""
    mcfg = cfg.get("model", {})
    if model_arg.lower() != "auto":
        p = Path(model_arg)
        if not p.is_absolute():
            p = (base_dir / p).resolve()
        if not p.exists():
            raise FileNotFoundError(f"Không tìm thấy model: {p}")
        return p, _detect_format_tag(p)

    candidates = []
    cfg_default = str(mcfg.get("default_path", "auto")).strip()
    if cfg_default and cfg_default.lower() != "auto":
        candidates.append(base_dir / cfg_default)

    arch = platform.machine().lower()
    is_arm = ("arm" in arch) or ("aarch64" in arch)
    if is_arm:
        # Raspberry Pi 5: NCNN 640 tối ưu ARM NEON -> fallback ONNX 640 -> NCNN 416 -> .pt
        candidates.extend([
            base_dir / mcfg.get("ncnn_640_path", "models/yolo26n_640_ncnn_model"),
            base_dir / mcfg.get("onnx_640_path", "models/yolo26n_640.onnx"),
            base_dir / mcfg.get("ncnn_416_path", "models/yolo26n_416_ncnn_model"),
            base_dir / mcfg.get("pt_path", "best.pt"),
        ])
    else:
        # PC (x86_64/AMD64): ONNX 640 nhanh ~2x NCNN trên CPU Intel/AMD -> fallback NCNN 640 -> NCNN 416 -> .pt
        candidates.extend([
            base_dir / mcfg.get("onnx_640_path", "models/yolo26n_640.onnx"),
            base_dir / mcfg.get("ncnn_640_path", "models/yolo26n_640_ncnn_model"),
            base_dir / mcfg.get("ncnn_416_path", "models/yolo26n_416_ncnn_model"),
            base_dir / mcfg.get("pt_path", "best.pt"),
        ])

    for cand in candidates:
        if cand.exists():
            return cand.resolve(), _detect_format_tag(cand)
    raise FileNotFoundError(
        "Không tìm thấy model trong thư mục dự án. Hãy chạy 'python export_pi5.py' trước."
    )


class TrashDetector:
    """
    Bộ suy luận YOLO26n thống nhất siêu nhẹ:
      - backend='ncnn'        : Pure NCNN (không cần PyTorch)
      - backend='onnxruntime' : Pure ONNX Runtime (KHÔNG cần PyTorch)
      - backend='ultralytics' : Ultralytics PyTorch (dùng cho file .pt gốc)
      - backend='auto'        : Tự chọn engine tối ưu nhất theo định dạng model
    """

    def __init__(
        self,
        model_path: Path,
        imgsz: int = 416,
        conf: float = 0.30,
        iou: float = 0.45,
        backend: str = "auto",
        num_threads: int = 4,
        class_names: Optional[dict] = None,
    ):
        self.model_path = model_path
        self.imgsz = int(imgsz)
        self.conf = float(conf)
        self.iou = float(iou)
        self.num_threads = max(1, int(num_threads))
        self.names = class_names or {0: "bottle", 1: "bottle_cap", 2: "can"}
        self._clahe = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        self._zoom_rr = 0

        # Tự nhận diện kích thước & tên lớp từ metadata.yaml của thư mục NCNN
        if model_path.is_dir() and (model_path / "metadata.yaml").exists():
            meta = yaml.safe_load((model_path / "metadata.yaml").read_text(encoding="utf-8"))
            if isinstance(meta.get("imgsz"), list) and len(meta["imgsz"]) >= 1:
                self.imgsz = int(meta["imgsz"][0])
            if isinstance(meta.get("names"), dict):
                self.names = {int(k): str(v) for k, v in meta["names"].items()}

        # Chọn backend tối ưu
        b = backend.lower()
        if b == "auto":
            if model_path.is_dir() and (model_path / "model.ncnn.param").exists():
                b = "ncnn"
            elif model_path.suffix.lower() == ".onnx":
                b = "onnxruntime"
            else:
                b = "ultralytics"
        self.backend = b

        self.ncnn_net = None
        self.ncnn_in_name = "in0"
        self.ncnn_out_name = "out0"
        self.ort_session = None
        self.ort_input_name = "images"
        self.yolo = None

        if self.backend == "ncnn":
            import ncnn

            param_file = model_path / "model.ncnn.param"
            bin_file = model_path / "model.ncnn.bin"
            if not (param_file.exists() and bin_file.exists()):
                raise FileNotFoundError(f"Thiếu file model.ncnn.param/bin trong {model_path}")
            self._ncnn = ncnn
            self.ncnn_net = ncnn.Net()
            self.ncnn_net.opt.use_vulkan_compute = False
            self.ncnn_net.opt.num_threads = self.num_threads
            self.ncnn_net.load_param(str(param_file))
            self.ncnn_net.load_model(str(bin_file))
            in_names = self.ncnn_net.input_names()
            out_names = self.ncnn_net.output_names()
            if in_names:
                self.ncnn_in_name = in_names[0]
            if out_names:
                self.ncnn_out_name = out_names[0]

        elif self.backend == "onnxruntime":
            if model_path.suffix.lower() != ".onnx":
                raise ValueError("backend='onnxruntime' chỉ hỗ trợ file .onnx")
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = self.num_threads
            opts.inter_op_num_threads = 1
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self.ort_session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            # Ultralytics ONNX embeds class names; do not assume v3 when loading v4.
            raw_names = self.ort_session.get_modelmeta().custom_metadata_map.get("names")
            if raw_names:
                parsed = ast.literal_eval(raw_names)
                if isinstance(parsed, dict):
                    self.names = {int(k): str(v) for k, v in parsed.items()}
                elif isinstance(parsed, (list, tuple)):
                    self.names = dict(enumerate(map(str, parsed)))
            inp = self.ort_session.get_inputs()[0]
            self.ort_input_name = inp.name
            if len(inp.shape) == 4 and isinstance(inp.shape[2], int):
                self.imgsz = int(inp.shape[2])

        else:
            from ultralytics import YOLO

            self.yolo = YOLO(str(model_path), task="detect")
            if getattr(self.yolo, "names", None):
                self.names = {int(k): str(v) for k, v in self.yolo.names.items()}

    @staticmethod
    def _letterbox(img: np.ndarray, new_size: int) -> Tuple[np.ndarray, float, int, int]:
        h, w = img.shape[:2]
        r = min(new_size / h, new_size / w)
        nw, nh = int(round(w * r)), int(round(h * r))
        dw, dh = (new_size - nw) / 2.0, (new_size - nh) / 2.0
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        padded = cv2.copyMakeBorder(
            resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=(114, 114, 114)
        )
        return padded, r, left, top

    def _decode_raw_output(
        self,
        preds: np.ndarray,
        ratio: float,
        pad_left: int,
        pad_top: int,
        w_orig: int,
        h_orig: int,
    ) -> List[Detection]:
        """Giải mã tensor đầu ra YOLO26 (hỗ trợ cả dạng [4+C, A] lẫn End-to-End [N, 6])."""
        if preds.ndim == 3:
            preds = np.squeeze(preds, axis=0)

        dets: List[Detection] = []
        if preds.ndim == 2 and preds.shape[1] == 6:
            for row in preds:
                conf = float(row[4])
                if conf < self.conf:
                    continue
                x1 = float(np.clip((row[0] - pad_left) / ratio, 0, w_orig - 1))
                y1 = float(np.clip((row[1] - pad_top) / ratio, 0, h_orig - 1))
                x2 = float(np.clip((row[2] - pad_left) / ratio, 0, w_orig - 1))
                y2 = float(np.clip((row[3] - pad_top) / ratio, 0, h_orig - 1))
                cid = int(round(float(row[5])))
                dets.append(
                    Detection(x1, y1, x2, y2, conf, cid, self.names.get(cid, str(cid)))
                )
            return dets

        if preds.ndim == 2 and preds.shape[0] < preds.shape[1]:
            preds = preds.T  # -> [num_anchors, 4 + nc]

        boxes_xywh = preds[:, :4]
        scores_mat = preds[:, 4:]
        cls_ids = np.argmax(scores_mat, axis=1)
        confs = scores_mat[np.arange(len(scores_mat)), cls_ids]
        keep = confs >= self.conf
        if not np.any(keep):
            return []

        boxes_xywh = boxes_xywh[keep]
        confs = confs[keep]
        cls_ids = cls_ids[keep]

        xywh_cv = np.empty_like(boxes_xywh)
        xywh_cv[:, 0] = boxes_xywh[:, 0] - boxes_xywh[:, 2] * 0.5
        xywh_cv[:, 1] = boxes_xywh[:, 1] - boxes_xywh[:, 3] * 0.5
        xywh_cv[:, 2] = boxes_xywh[:, 2]
        xywh_cv[:, 3] = boxes_xywh[:, 3]

        idxs = cv2.dnn.NMSBoxes(xywh_cv.tolist(), confs.tolist(), self.conf, self.iou)
        if len(idxs) == 0:
            return []
        for idx in np.array(idxs).ravel():
            x, y, bw, bh = xywh_cv[idx]
            x1 = float(np.clip((x - pad_left) / ratio, 0, w_orig - 1))
            y1 = float(np.clip((y - pad_top) / ratio, 0, h_orig - 1))
            x2 = float(np.clip((x + bw - pad_left) / ratio, 0, w_orig - 1))
            y2 = float(np.clip((y + bh - pad_top) / ratio, 0, h_orig - 1))
            cid = int(cls_ids[idx])
            dets.append(
                Detection(x1, y1, x2, y2, float(confs[idx]), cid, self.names.get(cid, str(cid)))
            )
        return dets

    def _predict_ncnn(self, frame_bgr: np.ndarray) -> List[Detection]:
        h_orig, w_orig = frame_bgr.shape[:2]
        padded, ratio, pad_left, pad_top = self._letterbox(frame_bgr, self.imgsz)
        mat_in = self._ncnn.Mat.from_pixels(
            padded, self._ncnn.Mat.PixelType.PIXEL_BGR2RGB, self.imgsz, self.imgsz
        )
        mat_in.substract_mean_normalize([], [1.0 / 255.0, 1.0 / 255.0, 1.0 / 255.0])
        ex = self.ncnn_net.create_extractor()
        ex.input(self.ncnn_in_name, mat_in)
        _, mat_out = ex.extract(self.ncnn_out_name)
        preds = np.array(mat_out, dtype=np.float32)
        return self._decode_raw_output(preds, ratio, pad_left, pad_top, w_orig, h_orig)

    def _predict_onnxruntime(self, frame_bgr: np.ndarray) -> List[Detection]:
        h_orig, w_orig = frame_bgr.shape[:2]
        padded, ratio, pad_left, pad_top = self._letterbox(frame_bgr, self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]
        raw = self.ort_session.run(None, {self.ort_input_name: blob})[0]
        return self._decode_raw_output(raw, ratio, pad_left, pad_top, w_orig, h_orig)

    def detect(self, frame_bgr: np.ndarray) -> List[Detection]:
        if self.backend == "ncnn":
            return self._predict_ncnn(frame_bgr)
        if self.backend == "onnxruntime":
            return self._predict_onnxruntime(frame_bgr)

        res = self.yolo.predict(
            frame_bgr,
            imgsz=self.imgsz,
            conf=self.conf,
            iou=self.iou,
            verbose=False,
        )[0]
        dets: List[Detection] = []
        if res.boxes is not None and len(res.boxes) > 0:
            xyxy = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)
            for (x1, y1, x2, y2), sc, cid in zip(xyxy, confs, clss):
                dets.append(
                    Detection(
                        float(x1),
                        float(y1),
                        float(x2),
                        float(y2),
                        float(sc),
                        int(cid),
                        self.names.get(int(cid), str(cid)),
                    )
                )
        return dets

    def _enhance_contrast_ycrcb(self, frame_bgr: np.ndarray) -> np.ndarray:
        """Tăng tương phản kênh sáng Y (~5ms) giúp lộ rõ chai/nắp chai trong suốt trên mặt nước."""
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        y_ch, cr_ch, cb_ch = cv2.split(ycrcb)
        y_eq = self._clahe.apply(y_ch)
        return cv2.cvtColor(cv2.merge([y_eq, cr_ch, cb_ch]), cv2.COLOR_YCrCb2BGR)

    def detect_with_water_zoom(
        self,
        frame_bgr: np.ndarray,
        enable_zoom: bool = True,
        always_zoom: bool = True,
        clahe_boost: bool = True,
        water_mask: Optional[np.ndarray] = None,
        tiles_per_frame: int = 0,
    ) -> List[Detection]:
        """
        Nhận diện đa tỷ lệ + tăng tương phản nhằm KHÔNG bỏ sót rác khó:
          - Lượt 1: Toàn khung hình (rác gần/vừa).
          - Lượt 2 (khi enable_zoom=True và always_zoom=True hoặc Lượt 1 chưa thấy rác):
            * tiles_per_frame = 0 (ảnh tĩnh): quét toàn bộ 4 vùng mặt nước (giữa, xa, trái, phải) + CLAHE.
            * tiles_per_frame >= 1 (video/camera real-time): mỗi frame quét luân phiên tiles_per_frame vùng zoom
              (quét hết 4 vùng trong ~0.6s, Tracker/Kalman giữ bám mục tiêu) giúp tăng FPS ~5x.
          - Gộp trùng lặp bằng NMS kết hợp IoMin (>=0.58), ưu tiên box không bị cắt mép.
        """
        full_dets = self.detect(frame_bgr)
        if not enable_zoom or (full_dets and not always_zoom):
            return full_dets

        h, w = frame_bgr.shape[:2]
        if w < 480 or h < 360:
            return full_dets

        # (rx1, ry1, rx2, ry2, prefer_clahe)
        roi_specs = [
            (int(0.18 * w), int(0.12 * h), int(0.78 * w), int(0.90 * h), True),   # Trung tâm vừa/gần
            (int(0.30 * w), int(0.05 * h), int(0.76 * w), int(0.50 * h), False),  # Giữa xa (rác rất nhỏ)
            (0, int(0.06 * h), int(0.56 * w), int(0.68 * h), True),               # Mép nước bên trái
            (int(0.44 * w), int(0.06 * h), w, int(0.68 * h), True),               # Mép nước bên phải
        ]

        valid_rois = []
        for rx1, ry1, rx2, ry2, pref_clahe in roi_specs:
            if (rx2 - rx1) < 120 or (ry2 - ry1) < 120:
                continue
            if water_mask is not None and water_mask.shape == (h, w):
                if float(np.mean(water_mask[ry1:ry2, rx1:rx2] > 0)) < 0.12:
                    continue
            valid_rois.append((rx1, ry1, rx2, ry2, pref_clahe))

        if not valid_rois:
            return full_dets

        run_all_tiles = (tiles_per_frame <= 0)
        if run_all_tiles:
            selected_rois = valid_rois
        else:
            k_sel = min(len(valid_rois), int(tiles_per_frame))
            start = self._zoom_rr % len(valid_rois)
            selected_rois = [valid_rois[(start + i) % len(valid_rois)] for i in range(k_sel)]
            self._zoom_rr = (start + k_sel) % len(valid_rois)

        need_enh = clahe_boost and any(r[4] for r in selected_rois)
        img_enh = self._enhance_contrast_ycrcb(frame_bgr) if need_enh else None

        # Danh sách (Detection, clipped_inner)
        all_cands: List[Tuple[Detection, bool]] = [(d, False) for d in full_dets]
        for rx1, ry1, rx2, ry2, pref_clahe in selected_rois:
            cw, ch = rx2 - rx1, ry2 - ry1
            if run_all_tiles:
                sources = [frame_bgr[ry1:ry2, rx1:rx2]]
                if pref_clahe and img_enh is not None:
                    sources.append(img_enh[ry1:ry2, rx1:rx2])
            else:
                # Ở chế độ real-time: ưu tiên bản CLAHE cho vùng giữa/trái/phải để bắt cả chai trong suốt lẫn thường
                if pref_clahe and img_enh is not None:
                    sources = [img_enh[ry1:ry2, rx1:rx2]]
                else:
                    sources = [frame_bgr[ry1:ry2, rx1:rx2]]

            for crop in sources:
                for d in self.detect(crop):
                    clipped_inner = (
                        (rx1 > 0 and d.x1 <= 3.0)
                        or (rx2 < w and d.x2 >= cw - 4.0)
                        or (ry1 > 0 and d.y1 <= 3.0)
                        or (ry2 < h and d.y2 >= ch - 4.0)
                    )
                    all_cands.append((
                        Detection(
                            x1=d.x1 + rx1,
                            y1=d.y1 + ry1,
                            x2=d.x2 + rx1,
                            y2=d.y2 + ry1,
                            conf=d.conf,
                            class_id=d.class_id,
                            class_name=d.class_name,
                        ),
                        clipped_inner,
                    ))

        if len(all_cands) <= 1:
            return [c[0] for c in all_cands]

        # Gộp trùng lặp theo từng class bằng IoU hoặc IoMin (>=0.58), ưu tiên box nguyên vẹn
        merged: List[Detection] = []
        by_cls: Dict[int, List[Tuple[Detection, bool]]] = {}
        for item in all_cands:
            by_cls.setdefault(item[0].class_id, []).append(item)

        def _area(det: Detection) -> float:
            return max(1.0, (det.x2 - det.x1) * (det.y2 - det.y1))

        for _, group in by_cls.items():
            group.sort(key=lambda it: it[0].conf + (0.0 if it[1] else 0.08), reverse=True)
            kept_group: List[Detection] = []
            for gd, _ in group:
                suppressed = False
                ag = _area(gd)
                for kd in kept_group:
                    ix1 = max(kd.x1, gd.x1)
                    iy1 = max(kd.y1, gd.y1)
                    ix2 = min(kd.x2, gd.x2)
                    iy2 = min(kd.y2, gd.y2)
                    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
                    if inter <= 0.0:
                        continue
                    ak = _area(kd)
                    iou_val = inter / (ak + ag - inter)
                    iomin_val = inter / min(ak, ag)
                    if iou_val >= self.iou or iomin_val >= 0.58:
                        suppressed = True
                        break
                if not suppressed:
                    kept_group.append(gd)
            merged.extend(kept_group)

        merged.sort(key=lambda d: d.conf, reverse=True)
        return merged


# =============================================================================
# 2. Vẽ giao diện HUD trực quan + Bản đồ Radar Top-Down (Bird's-Eye View)
# =============================================================================
def draw_bev_radar(
    frame: np.ndarray,
    measurements: List[DistanceMeasurement],
    fov_h_deg: float,
    max_range_m: float = 3.5,
    boundary_points_m: Optional[List[Tuple[float, float, float]]] = None,
) -> None:
    """Vẽ bản đồ Radar góc nhìn từ trên xuống (X, Z) ở góc dưới bên phải khung hình."""
    h, w = frame.shape[:2]
    size = min(195, max(135, int(min(h, w) * 0.34)))
    pad = 10
    x0, y0 = w - size - pad, h - size - pad
    if x0 < 0 or y0 < 0:
        return

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0 + size, y0 + size), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0.0, frame)
    cv2.rectangle(frame, (x0, y0), (x0 + size, y0 + size), (90, 110, 130), 1)

    origin_x = x0 + size // 2
    origin_y = y0 + size - 18
    px_per_m = (size - 36) / max_range_m

    for r_m in (0.5, 1.0, 2.0, 3.0):
        if r_m > max_range_m:
            continue
        r_px = int(round(r_m * px_per_m))
        cv2.ellipse(frame, (origin_x, origin_y), (r_px, r_px), 0, 180, 360, (55, 70, 82), 1)
        cv2.putText(
            frame,
            f"{r_m:.1f}m",
            (origin_x + 3, origin_y - r_px + 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.33,
            (130, 150, 165),
            1,
            cv2.LINE_AA,
        )

    half_fov = math.radians(fov_h_deg * 0.5)
    ray_len = int(max_range_m * px_per_m)
    for sign in (-1, 1):
        ex = int(origin_x + sign * ray_len * math.sin(half_fov))
        ey = int(origin_y - ray_len * math.cos(half_fov))
        cv2.line(frame, (origin_x, origin_y), (ex, ey), (70, 95, 110), 1)
    cv2.line(frame, (origin_x, origin_y), (origin_x, y0 + 16), (60, 80, 90), 1)

    # Vẽ đường bờ từ Water Segmentation lên Radar (đổi FLU (x_fwd, y_left) -> Radar (X=-y, Z=x))
    if boundary_points_m:
        shore_px = []
        for xm_flu, ym_flu, _ in boundary_points_m:
            spx = int(origin_x - ym_flu * px_per_m)
            spy = int(origin_y - xm_flu * px_per_m)
            if x0 + 3 <= spx <= x0 + size - 3 and y0 + 14 <= spy <= origin_y:
                shore_px.append((spx, spy))
                cv2.circle(frame, (spx, spy), 2, (0, 140, 255), -1)
        for i in range(1, len(shore_px)):
            cv2.line(frame, shore_px[i - 1], shore_px[i], (0, 110, 240), 2, cv2.LINE_AA)

    for m in measurements:
        if not m.valid:
            continue
        px = int(origin_x + m.x_m * px_per_m)
        py = int(origin_y - m.z_m * px_per_m)
        if not (x0 + 4 <= px <= x0 + size - 4 and y0 + 14 <= py <= origin_y):
            continue
        col = CLASS_COLORS.get(m.detection.class_id, (0, 255, 0))
        if m.is_predicted:
            cv2.circle(frame, (px, py), 5, (0, 210, 255), 1, cv2.LINE_AA)
        else:
            cv2.circle(frame, (px, py), 4, col, -1, cv2.LINE_AA)
        cv2.putText(frame, str(m.track_id), (px + 5, py - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1, cv2.LINE_AA)

    tri = np.array(
        [[origin_x, origin_y - 8], [origin_x - 6, origin_y + 5], [origin_x + 6, origin_y + 5]],
        dtype=np.int32,
    )
    cv2.fillPoly(frame, [tri], (0, 230, 230))
    cv2.putText(
        frame,
        "RADAR TOP-DOWN",
        (x0 + 6, y0 + 13),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.37,
        (200, 220, 235),
        1,
        cv2.LINE_AA,
    )


def _draw_dashed_rect(img: np.ndarray, pt1: Tuple[int, int], pt2: Tuple[int, int], color: Tuple[int, int, int], thickness: int = 2, gap: int = 8) -> None:
    x1, y1 = pt1
    x2, y2 = pt2
    for x in range(x1, x2, gap * 2):
        cv2.line(img, (x, y1), (min(x2, x + gap), y1), color, thickness)
        cv2.line(img, (x, y2), (min(x2, x + gap), y2), color, thickness)
    for y in range(y1, y2, gap * 2):
        cv2.line(img, (x1, y), (x1, min(y2, y + gap)), color, thickness)
        cv2.line(img, (x2, y), (x2, min(y2, y + gap)), color, thickness)


def draw_hud(
    frame: np.ndarray,
    measurements: List[DistanceMeasurement],
    estimator: TrashDistanceEstimator,
    fps: float,
    format_tag: str,
    seg_res: Optional[WaterSegmentationResult] = None,
) -> np.ndarray:
    """Vẽ đầy đủ bounding box, mặt nạ nước/bờ, khoảng cách, góc lệch, radar lên ảnh."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    if seg_res is not None and seg_res.water_mask is not None:
        tint = np.zeros_like(vis)
        tint[seg_res.water_mask == 1] = (200, 130, 0)
        tint[seg_res.shore_mask == 1] = (40, 40, 220)
        vis = cv2.addWeighted(vis, 0.75, tint, 0.25, 0.0)
        pts = seg_res.edge_pixels
        for i, (eu, ev) in enumerate(pts):
            cv2.circle(vis, (eu, ev), 4, (0, 255, 255), -1)
            if i > 0 and abs(pts[i - 1][0] - eu) < int(0.15 * w):
                cv2.line(vis, pts[i - 1], (eu, ev), (0, 255, 0), 2)

    cv2.line(vis, (w // 2, 0), (w // 2, h), (75, 85, 95), 1)

    if estimator.mode in ("hybrid", "ground_plane"):
        hy = int(round(estimator.get_horizon_y(w, h)))
        if 0 <= hy < h:
            for x in range(0, w, 16):
                cv2.line(vis, (x, hy), (min(w - 1, x + 8), hy), (90, 130, 180), 1)
            cv2.putText(
                vis,
                "horizon",
                (w - 64, max(14, hy - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (110, 160, 210),
                1,
                cv2.LINE_AA,
            )

    for m in measurements:
        det = m.detection
        x1, y1, x2, y2 = int(det.x1), int(det.y1), int(det.x2), int(det.y2)
        if m.is_predicted:
            col = (0, 210, 255)  # Vàng sáng cho box dự đoán quán tính (Kalman Coasting)
            _draw_dashed_rect(vis, (x1, y1), (x2, y2), col, 2)
        else:
            col = CLASS_COLORS.get(det.class_id, (0, 220, 100))
            thick = 2
            cv2.rectangle(vis, (x1, y1), (x2, y2), col, thick)
        bx, by = int(det.cx), int(det.y2)
        cv2.circle(vis, (bx, by), 4, (0, 255, 255), -1)

        if m.valid:
            suffix = f" [COAST {m.missed_frames}f]" if m.is_predicted else f" {det.conf:.2f}"
            tag1 = f"#{m.track_id} {det.class_name}{suffix}"
            tag2 = f"D={m.distance_m:.2f}m | Z={m.z_m:.2f} X={m.x_m:+.2f} | {m.bearing_deg:+.1f}deg"
        else:
            tag1 = f"{det.class_name} {det.conf:.2f}"
            tag2 = f"D=N/A ({m.method_used})"

        font = cv2.FONT_HERSHEY_SIMPLEX
        (tw1, th1), _ = cv2.getTextSize(tag1, font, 0.48, 1)
        (tw2, th2), _ = cv2.getTextSize(tag2, font, 0.44, 1)
        box_w = max(tw1, tw2) + 10
        box_h = th1 + th2 + 12
        ty = max(box_h + 2, y1)
        cv2.rectangle(vis, (x1, ty - box_h), (min(w - 1, x1 + box_w), ty), col, -1)
        cv2.putText(vis, tag1, (x1 + 5, ty - th2 - 7), font, 0.48, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(vis, tag2, (x1 + 5, ty - 3), font, 0.44, (255, 255, 220), 1, cv2.LINE_AA)

    panel_w, panel_h = min(375, w - 20), 100
    overlay = vis.copy()
    cv2.rectangle(overlay, (10, 10), (10 + panel_w, 10 + panel_h), (18, 22, 28), -1)
    cv2.addWeighted(overlay, 0.74, vis, 0.26, 0.0, vis)
    cv2.rectangle(vis, (10, 10), (10 + panel_w, 10 + panel_h), (0, 210, 180), 1)
    visible = sum(not m.is_predicted for m in measurements)
    coast = sum(m.is_predicted for m in measurements)
    valid = sum(m.valid for m in measurements)
    water = ("OFF" if seg_res is None else
             f"{seg_res.water_ratio*100:.0f}% / {'valid' if seg_res.mask_valid else 'invalid'}")
    lines = [
        f"ROBOT TRASH 2 | {format_tag} {fps:.1f} FPS",
        f"Mode: {estimator.mode}",
        f"Detected: {visible} | Predicted: {coast} | Range: {valid}",
        f"Water mask: {water}",
    ]
    for i, label in enumerate(lines):
        cv2.putText(vis, label, (18, 31 + i * 21), cv2.FONT_HERSHEY_SIMPLEX,
                    0.47 if i == 0 else 0.43, (0, 230, 220) if i == 0 else (225, 235, 245),
                    1, cv2.LINE_AA)
    draw_bev_radar(
        vis, measurements, fov_h_deg=estimator.fov_h_deg,
        boundary_points_m=(seg_res.boundary_points_m if (seg_res is not None and seg_res.mask_valid) else None),
    )
    return vis


# =============================================================================
# 3. Xử lý nguồn đầu vào (Ảnh / Thư mục ảnh / Video / Webcam / Pi Camera)
# =============================================================================
def _filter_out_of_water(
    meas: List[DistanceMeasurement],
    seg_res: Optional[WaterSegmentationResult],
    segmenter: Optional[WaterSegmenter],
) -> List[DistanceMeasurement]:
    if seg_res is None or segmenter is None or not segmenter.enabled or not seg_res.mask_valid:
        return meas
    for m in meas:
        d = m.detection
        if m.valid and not segmenter.is_detection_in_water(d.x1, d.y1, d.x2, d.y2, seg_res.water_mask):
            m.valid = False
            m.method_used = "OUT_OF_WATER"
    return meas


def run_on_images(
    image_paths: List[Path],
    detector: TrashDetector,
    estimator: TrashDistanceEstimator,
    format_tag: str,
    save_path: Optional[str],
    show: bool,
    segmenter: Optional[WaterSegmenter] = None,
    use_water_zoom: bool = True,
    always_water_zoom: bool = True,
    clahe_boost: bool = True,
) -> None:
    out_dir = Path(save_path) if save_path else None
    if out_dir and len(image_paths) > 1:
        out_dir.mkdir(parents=True, exist_ok=True)

    for idx, img_p in enumerate(image_paths):
        frame = cv2.imread(str(img_p))
        if frame is None:
            print(f"[WARN] Không đọc được ảnh: {img_p}")
            continue
        estimator.reset_tracker()
        t0 = time.perf_counter()
        seg_res = (
            segmenter.segment(frame, estimator)
            if (segmenter is not None and segmenter.enabled and estimator.mode != "pinhole")
            else None
        )
        dets = detector.detect_with_water_zoom(
            frame,
            enable_zoom=use_water_zoom,
            always_zoom=always_water_zoom,
            clahe_boost=clahe_boost,
            water_mask=(seg_res.water_mask if (seg_res is not None and seg_res.mask_valid) else None),
        )
        meas = estimator.estimate(dets, frame.shape[1], frame.shape[0], dt=0.05)
        meas = _filter_out_of_water(meas, seg_res, segmenter if estimator.mode != "pinhole" else None)
        ms = (time.perf_counter() - t0) * 1000.0
        fps = 1000.0 / max(ms, 1e-3)

        print(
            f"[{idx+1}/{len(image_paths)}] {img_p.name}: {len(meas)} rác | "
            f"{ms:.1f} ms | range_valid={sum(m.valid for m in meas)}"
        )
        for m in meas:
            if m.valid:
                print(
                    f"    -> #{m.track_id} {m.detection.class_name:<10} conf={m.detection.conf:.2f} | "
                    f"D={m.distance_m:.2f}m (X={m.x_m:+.2f}m, Z={m.z_m:.2f}m) | "
                    f"psi={m.bearing_deg:+.1f} deg | via={m.method_used}"
                )

        vis = draw_hud(frame, meas, estimator, fps, format_tag, seg_res=seg_res)
        if out_dir:
            dst = (
                out_dir
                if len(image_paths) == 1 and out_dir.suffix.lower() in IMG_EXTS
                else out_dir / img_p.name
            )
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(dst), vis):
                raise RuntimeError(f"Không lưu được ảnh kết quả: {dst}")
            print(f"    -> Đã lưu ảnh kết quả: {dst}")
        if show:
            cv2.imshow("Robot Trash 2 - Vision", vis)
            if (cv2.waitKey(0) & 0xFF) in (ord("q"), 27):
                break
    if show:
        cv2.destroyAllWindows()


def run_stream(
    source: str,
    detector: TrashDetector,
    estimator: TrashDistanceEstimator,
    format_tag: str,
    save_path: Optional[str],
    show: bool,
    cam_w: int,
    cam_h: int,
    segmenter: Optional[WaterSegmenter] = None,
    use_water_zoom: bool = True,
    always_water_zoom: bool = True,
    clahe_boost: bool = True,
    zoom_tiles_per_frame: int = 1,
) -> None:
    cap = open_video_source(source, width=cam_w, height=cam_h)
    print(f"[INFO] Đã mở nguồn video/camera: {source}")

    writer = None
    modes_cycle = ["hybrid", "ground_plane", "pinhole"]
    prev_t = time.monotonic()
    fps_smooth = 0.0
    paused = False
    last_vis = None

    frames_read = 0
    try:
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    if frames_read == 0:
                        raise RuntimeError(f"Không đọc được khung hình từ nguồn: {source}")
                    print("[INFO] Kết thúc luồng video.")
                    break
                frames_read += 1

                now = time.monotonic()
                dt = max(1e-3, now - prev_t)
                prev_t = now
                inst_fps = 1.0 / dt
                fps_smooth = inst_fps if fps_smooth == 0.0 else 0.2 * inst_fps + 0.8 * fps_smooth

                seg_res = (
                    segmenter.segment(frame, estimator)
                    if (segmenter is not None and segmenter.enabled and estimator.mode != "pinhole")
                    else None
                )
                dets = detector.detect_with_water_zoom(
                    frame,
                    enable_zoom=use_water_zoom,
                    always_zoom=always_water_zoom,
                    clahe_boost=clahe_boost,
                    water_mask=(seg_res.water_mask if (seg_res is not None and seg_res.mask_valid) else None),
                    tiles_per_frame=zoom_tiles_per_frame,
                )
                meas = estimator.estimate(dets, frame.shape[1], frame.shape[0], dt=dt)
                meas = _filter_out_of_water(meas, seg_res, segmenter if estimator.mode != "pinhole" else None)

                if show or save_path:
                    last_vis = draw_hud(
                        frame, meas, estimator, fps_smooth, format_tag, seg_res=seg_res
                    )
                    if save_path:
                        if writer is None:
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            out_fps = cap.get(cv2.CAP_PROP_FPS) or 20.0
                            if not math.isfinite(out_fps) or out_fps <= 0:
                                out_fps = 20.0
                            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
                            writer = cv2.VideoWriter(
                                save_path, fourcc, out_fps, (frame.shape[1], frame.shape[0])
                            )
                            if not writer.isOpened():
                                raise RuntimeError(f"Không mở được file video đầu ra: {save_path}")
                        writer.write(last_vis)
                else:
                    print(
                        f"\r[{format_tag} {fps_smooth:4.1f} FPS] {estimator.mode} | "
                        f"Detected={sum(not m.is_predicted for m in meas)} | "
                        f"Predicted={sum(m.is_predicted for m in meas)} | "
                        f"Range valid={sum(m.valid for m in meas)}   ",
                        end="", flush=True,
                    )

            if show and last_vis is not None:
                cv2.imshow("Robot Trash 2 - Vision", last_vis)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord("m"):
                    cur_i = modes_cycle.index(estimator.mode) if estimator.mode in modes_cycle else 0
                    estimator.mode = modes_cycle[(cur_i + 1) % len(modes_cycle)]
                    print(f"\n[MODE] Chuyển sang chế độ đo khoảng cách: {estimator.mode}")
                elif key == ord("r"):
                    estimator.reset_tracker()
                    print("\n[RESET] Đã reset Tracker.")
                elif key == ord("p"):
                    paused = not paused
    except KeyboardInterrupt:
        print("\n[INFO] Người dùng nhấn Ctrl+C -> dừng an toàn...")
    finally:
        if writer is not None:
            writer.release()
            print(f"\n[OK] Đã lưu video kết quả tại: {save_path}")
        if cap is not None:
            cap.release()
        if show:
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(
        description="Robot Trash 2 - AI nhận thức, không điều khiển phần cứng"
    )
    parser.add_argument("--config", type=str, default="config.yaml", help="File cấu hình YAML")
    parser.add_argument(
        "--model",
        type=str,
        default="auto",
        help="Mặc định 'auto' (PC -> yolo26n_640.onnx; Pi 5 -> yolo26n_640_ncnn_model)",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "ncnn", "onnxruntime", "ultralytics"],
        default="auto",
        help="Engine suy luận (mặc định 'auto' -> Pure ONNX Runtime / Pure NCNN, không cần PyTorch)",
    )
    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Nguồn: 0 (CSI trên Pi, webcam trên PC), picam, csi:N, usb:N, video/ảnh/thư mục ảnh",
    )
    parser.add_argument(
        "--mode",
        choices=["hybrid", "ground_plane", "pinhole"],
        default=None,
        help="Chế độ đo khoảng cách (mặc định đọc từ config.yaml)",
    )
    parser.add_argument("--imgsz", type=int, default=None, help="Kích thước ảnh đầu vào")
    parser.add_argument("--conf", type=float, default=None, help="Ngưỡng confidence")
    parser.add_argument("--no-display", action="store_true", help="Chạy không cần màn hình (headless SSH Pi 5)")
    parser.add_argument("--no-water-seg", action="store_true", help="Tắt phân vùng mặt nước DDRNet23s")
    parser.add_argument("--no-water-zoom", action="store_true", help="Tắt tự động zoom mặt nước (tăng FPS tối đa)")
    parser.add_argument("--always-water-zoom", action="store_true", help="Luôn chạy thêm zoom mặt nước mỗi frame")
    parser.add_argument("--no-clahe", action="store_true", help="Tắt tăng tương phản YCrCb-CLAHE")
    parser.add_argument("--save", type=str, default=None, help="Lưu video hoặc ảnh kết quả")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent
    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = (base_dir / cfg_path).resolve()
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))

    model_path, format_tag = resolve_model_path(args.model, cfg, base_dir)
    imgsz = args.imgsz or int(cfg["model"].get("imgsz", 640))
    num_threads = int(cfg["model"].get("num_threads", 4))
    conf = args.conf if args.conf is not None else float(cfg["model"].get("conf_threshold", 0.22))
    iou = float(cfg["model"].get("iou_threshold", 0.45))
    use_water_zoom = (not args.no_water_zoom) and bool(cfg["model"].get("water_roi_zoom", True))
    always_water_zoom = args.always_water_zoom or bool(cfg["model"].get("always_water_zoom", True))
    clahe_boost = (not args.no_clahe) and bool(cfg["model"].get("clahe_boost", True))
    zoom_tiles_per_frame = int(cfg["model"].get("water_zoom_tiles_per_frame", 1))

    trk_cfg = cfg.get("tracker", {})
    low_conf = float(trk_cfg.get("track_low_conf", 0.12))
    det_conf = min(conf, low_conf) if trk_cfg.get("enabled", True) else conf

    detector = TrashDetector(
        model_path=model_path,
        imgsz=imgsz,
        conf=det_conf,
        iou=iou,
        backend=args.backend,
        num_threads=num_threads,
    )
    estimator = TrashDistanceEstimator(cfg, mode_override=args.mode)
    estimator.high_conf_thresh = conf
    segmenter = None
    if not args.no_water_seg and cfg.get("water_seg", {}).get("enabled", True):
        try:
            segmenter = WaterSegmenter(cfg, base_dir=base_dir)
        except FileNotFoundError as exc:
            print(f"[WARN] {exc}")

    print("=" * 72)
    print(f"  ROBOT TRASH 2 - VISION  |  Nền tảng: {platform.system()} ({platform.machine()})")
    print(f"  Model   : {model_path.name} [{format_tag} / engine={detector.backend} / {detector.imgsz}px]")
    seg_lbl = f"DDRNet23s ({segmenter.in_w}x{segmenter.in_h} ONNX)" if (segmenter and segmenter.enabled) else "OFF"
    print(f"  WaterSeg: {seg_lbl} | Source: {args.source} | Mode: {estimator.mode}")
    print("=" * 72)

    src_path = Path(args.source)
    if src_path.is_file() and src_path.suffix.lower() in IMG_EXTS:
        run_on_images(
            [src_path],
            detector,
            estimator,
            format_tag,
            args.save,
            not args.no_display,
            segmenter=segmenter,
            use_water_zoom=use_water_zoom,
            always_water_zoom=always_water_zoom,
            clahe_boost=clahe_boost,
        )
        return
    if src_path.is_dir():
        imgs = sorted(p for p in src_path.iterdir() if p.suffix.lower() in IMG_EXTS)
        if not imgs:
            raise FileNotFoundError(f"Không có ảnh hợp lệ trong thư mục: {src_path}")
        run_on_images(
            imgs,
            detector,
            estimator,
            format_tag,
            args.save,
            not args.no_display,
            segmenter=segmenter,
            use_water_zoom=use_water_zoom,
            always_water_zoom=always_water_zoom,
            clahe_boost=clahe_boost,
        )
        return

    cam_w = int(cfg["camera"].get("image_width", 640))
    cam_h = int(cfg["camera"].get("image_height", 480))
    run_stream(
        source=args.source,
        detector=detector,
        estimator=estimator,
        format_tag=format_tag,
        save_path=args.save,
        show=not args.no_display,
        cam_w=cam_w,
        cam_h=cam_h,
        segmenter=segmenter,
        use_water_zoom=use_water_zoom,
        always_water_zoom=always_water_zoom,
        clahe_boost=clahe_boost,
        zoom_tiles_per_frame=zoom_tiles_per_frame,
    )


if __name__ == "__main__":
    main()
