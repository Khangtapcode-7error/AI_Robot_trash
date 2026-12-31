"""
Công cụ Hiệu chuẩn Camera & Góc Lắp đặt (Calibration Tool)
==========================================================
Hỗ trợ 3 chế độ hiệu chuẩn và tự động ghi kết quả vào config.yaml:
  1. quick      : Đặt 1 chai/lon ở khoảng cách biết trước (VD: 1.0m) -> đo nhanh tiêu cự fx, fy.
  2. pitch      : Đặt rác trên mặt nước/đất ở khoảng cách biết trước + biết chiều cao camera H
                  -> tính chính xác góc chúi camera theta (camera_pitch_deg).
  3. chessboard : Hiệu chuẩn đầy đủ ma trận nội tại K (fx, fy, cx, cy) và hệ số méo ống kính
                  (dist_coeffs) bằng bàn cờ Caro chuẩn OpenCV.

Ví dụ:
  python calibrate_camera.py --mode quick --source 0 --dist 1.0 --real-size 0.065
  python calibrate_camera.py --mode pitch --source 0 --dist 1.5 --height 0.45
  python calibrate_camera.py --mode chessboard --source 0 --board 9x6 --square-m 0.025
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import yaml


def load_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def save_yaml(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"[OK] Đã cập nhật thông số hiệu chuẩn vào: {path}")


def open_source(src: str):
    if src.lower() == "picam":
        from picamera2 import Picamera2

        picam = Picamera2()
        cfg = picam.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"})
        picam.configure(cfg)
        picam.start()
        return ("picam", picam)
    cap = cv2.VideoCapture(int(src) if src.isdigit() else src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise RuntimeError(f"Không mở được nguồn camera: {src}")
    return ("cv2", cap)


def read_frame(handle):
    kind, dev = handle
    if kind == "picam":
        rgb = dev.capture_array()
        return True, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    return dev.read()


def close_source(handle):
    kind, dev = handle
    if kind == "picam":
        dev.stop()
    else:
        dev.release()


# =============================================================================
# 1. Hiệu chuẩn nhanh tiêu cự F = (P * D) / W bằng 1 vật mẫu biết khoảng cách
# =============================================================================
def calibrate_quick_focal(
    src: str, known_dist_m: float, real_size_m: float, cfg_path: Path, weights: Optional[str]
):
    print("\n=== HIỆU CHUẨN NHANH TIÊU CỰ CAMERA (F = P * D / W) ===")
    print(f"Đặt vật mẫu (kích thước {real_size_m*100:.1f} cm) thẳng trước camera cách đúng {known_dist_m:.2f} m.")
    print("Nhấn [SPACE] để chụp & chọn vùng vật thể (hoặc tự động bắt bằng YOLO), [q] để thoát.")

    model = None
    if weights and Path(weights).exists():
        from ultralytics import YOLO

        model = YOLO(weights, task="detect")
        print(f"Đang dùng model {weights} hỗ trợ nhận diện tự động (có thể vẽ tay nếu muốn).")

    cam = open_source(src)
    captured_frame = None
    auto_box = None

    try:
        while True:
            ok, frame = read_frame(cam)
            if not ok:
                break
            vis = frame.copy()
            h, w = vis.shape[:2]
            cv2.line(vis, (w // 2, 0), (w // 2, h), (0, 255, 255), 1)
            cv2.line(vis, (0, h // 2), (w, h // 2), (0, 255, 255), 1)

            auto_box = None
            if model is not None:
                res = model.predict(frame, imgsz=640, conf=0.35, verbose=False)[0]
                if res.boxes is not None and len(res.boxes) > 0:
                    # Lấy box có độ tin cậy cao nhất
                    idx = int(res.boxes.conf.argmax())
                    x1, y1, x2, y2 = res.boxes.xyxy[idx].cpu().numpy()
                    auto_box = (x1, y1, x2, y2)
                    cv2.rectangle(vis, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    cv2.putText(
                        vis,
                        f"AUTO: w={x2-x1:.1f}px h={y2-y1:.1f}px",
                        (int(x1), max(20, int(y1) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 0),
                        2,
                    )

            cv2.putText(
                vis,
                f"D={known_dist_m:.2f}m | Size={real_size_m*100:.1f}cm | [SPACE]=Chup, [m]=Keo tay, [q]=Thoat",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Quick Focal Calibration", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return
            if key == ord(" ") and auto_box is not None:
                captured_frame = frame.copy()
                break
            if key in (ord(" "), ord("m")):
                captured_frame = frame.copy()
                auto_box = None
                break
    finally:
        close_source(cam)
        cv2.destroyAllWindows()

    if captured_frame is None:
        return

    h, w = captured_frame.shape[:2]
    if auto_box is None:
        roi = cv2.selectROI("Keo khung bao quanh chieu RONG vat mau roi nhan ENTER", captured_frame)
        cv2.destroyAllWindows()
        rx, ry, rw, rh = roi
        if rw <= 2:
            print("Đã hủy hiệu chuẩn.")
            return
        px_size = float(rw)
    else:
        x1, y1, x2, y2 = auto_box
        # Dùng cạnh ngắn nếu đo đường kính chai/lon
        px_size = float(min(x2 - x1, y2 - y1))

    focal_px = (px_size * known_dist_m) / real_size_m
    fov_h_deg = math.degrees(2.0 * math.atan(w / (2.0 * focal_px)))

    print(f"\nKết quả đo nhanh (khung hình {w}x{h}):")
    print(f"  - Kích thước pixel đo được : {px_size:.2f} px")
    print(f"  - Tiêu cự hiệu chuẩn fx=fy : {focal_px:.2f} px")
    print(f"  - Góc nhìn ngang FOV_h     : {fov_h_deg:.2f} độ")

    cfg = load_yaml(cfg_path)
    cfg["camera"]["image_width"] = int(w)
    cfg["camera"]["image_height"] = int(h)
    cfg["camera"]["fx"] = round(focal_px, 2)
    cfg["camera"]["fy"] = round(focal_px, 2)
    cfg["camera"]["cx"] = round(w / 2.0, 2)
    cfg["camera"]["cy"] = round(h / 2.0, 2)
    cfg["camera"]["fov_h_deg"] = round(fov_h_deg, 2)
    save_yaml(cfg_path, cfg)


# =============================================================================
# 2. Hiệu chuẩn góc chúi camera theta (camera_pitch_deg) từ 1 điểm biết trước trên mặt nước/đất
# =============================================================================
def calibrate_pitch(src: str, known_z_m: float, cam_height_m: float, cfg_path: Path):
    """
    Công thức nghịch:
      Biết Z_ground (khoảng cách ngang từ chân hình chiếu camera tới điểm đáy vật trên mặt nước/đất)
      và độ cao camera H -> góc hạ thực tế phi = atan2(H, Z_ground).
      Từ tọa độ pixel v_b của điểm chạm đất: alpha_y = atan((v_b - cy) / fy).
      Suy ra góc chúi camera: theta = phi - alpha_y!
    """
    cfg = load_yaml(cfg_path)
    cam_cfg = cfg["camera"]

    print("\n=== HIỆU CHUẨN GÓC CHÚI CAMERA (PITCH ANGLE) ===")
    print(f"Đặt vật mẫu trên mặt đất/nước cách chân hình chiếu camera đúng Z = {known_z_m:.2f} m (H = {cam_height_m:.2f} m).")
    print("Click chuột trái vào ĐÚNG ĐIỂM ĐÁY chạm đất/nước của vật, sau đó nhấn [ENTER] để lưu hoặc [q] để hủy.")

    cam = open_source(src)
    clicked = []

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked.clear()
            clicked.append((x, y))

    cv2.namedWindow("Pitch Calibration")
    cv2.setMouseCallback("Pitch Calibration", on_mouse)

    frame_shape = None
    try:
        while True:
            ok, frame = read_frame(cam)
            if not ok:
                break
            frame_shape = frame.shape[:2]
            vis = frame.copy()
            h, w = frame_shape
            cv2.line(vis, (w // 2, 0), (w // 2, h), (180, 180, 180), 1)
            cv2.line(vis, (0, h // 2), (w, h // 2), (180, 180, 180), 1)

            if clicked:
                cx_pt, cy_pt = clicked[0]
                cv2.drawMarker(vis, (cx_pt, cy_pt), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
                cv2.putText(
                    vis,
                    f"Point=({cx_pt}, {cy_pt}) | Nhan ENTER de luu",
                    (10, 56),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.58,
                    (0, 255, 0),
                    2,
                )

            cv2.putText(
                vis,
                f"Click diem day vat o Z={known_z_m:.2f}m, H={cam_height_m:.2f}m | [ENTER]=Luu, [q]=Thoat",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (255, 255, 255),
                2,
            )
            cv2.imshow("Pitch Calibration", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return
            if key in (13, 10, ord(" ")) and clicked:
                break
    finally:
        close_source(cam)
        cv2.destroyAllWindows()

    if not clicked or frame_shape is None:
        return

    h, w = frame_shape
    ref_h = float(cam_cfg.get("image_height", h))
    if cam_cfg.get("fy") is not None:
        fy = float(cam_cfg["fy"]) * (h / ref_h)
    else:
        fov_h = float(cam_cfg.get("fov_h_deg", 62.2))
        fy = w / (2.0 * math.tan(math.radians(fov_h) * 0.5))
    cy = float(cam_cfg["cy"]) * (h / ref_h) if cam_cfg.get("cy") is not None else h * 0.5

    _, v_b = clicked[0]
    phi_rad = math.atan2(cam_height_m, known_z_m)
    alpha_y_rad = math.atan((v_b - cy) / fy)
    pitch_deg = math.degrees(phi_rad - alpha_y_rad)

    print("\nKết quả hiệu chuẩn góc chúi:")
    print(f"  - Điểm chạm mặt phẳng v_b  : {v_b} px (cy={cy:.1f}, fy={fy:.1f})")
    print(f"  - Góc hạ toàn phần phi     : {math.degrees(phi_rad):.2f} độ")
    print(f"  - Góc chúi camera theta    : {pitch_deg:.2f} độ")

    cfg["camera"]["camera_height_m"] = round(cam_height_m, 4)
    cfg["camera"]["camera_pitch_deg"] = round(pitch_deg, 2)
    save_yaml(cfg_path, cfg)


# =============================================================================
# 3. Hiệu chuẩn nội tại đầy đủ bằng bàn cờ Caro (Chessboard)
# =============================================================================
def calibrate_chessboard(src: str, cols: int, rows: int, square_m: float, cfg_path: Path):
    print(f"\n=== HIỆU CHUẨN BÀN CỜ CARO ({cols}x{rows} góc trong, ô {square_m*100:.1f} cm) ===")
    print("Đưa bàn cờ ở nhiều góc nghiêng khác nhau, nhấn [SPACE] để lấy mẫu (tối thiểu 12 ảnh), [c] để tính, [q] thoát.")

    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m

    objpoints, imgpoints = [], []
    cam = open_source(src)
    img_size = None

    try:
        while True:
            ok, frame = read_frame(cam)
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            img_size = (gray.shape[1], gray.shape[0])
            found, corners = cv2.findChessboardCorners(gray, (cols, rows), None)

            vis = frame.copy()
            if found:
                cv2.drawChessboardCorners(vis, (cols, rows), corners, found)

            cv2.putText(
                vis,
                f"Mau da chup: {len(objpoints)} | [SPACE]=Chup, [c]=Tinh toan, [q]=Thoat",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 255, 0) if found else (0, 165, 255),
                2,
            )
            cv2.imshow("Chessboard Calibration", vis)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                return
            if key == ord(" ") and found:
                criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
                corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria)
                objpoints.append(objp)
                imgpoints.append(corners2)
                print(f"  + Đã lưu mẫu #{len(objpoints)}")
            elif key == ord("c") and len(objpoints) >= 8:
                break
    finally:
        close_source(cam)
        cv2.destroyAllWindows()

    if len(objpoints) < 8 or img_size is None:
        print("Cần ít nhất 8 ảnh bàn cờ hợp lệ để hiệu chuẩn.")
        return

    rms, K, dist, _, _ = cv2.calibrateCamera(objpoints, imgpoints, img_size, None, None)
    fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])
    fov_h = math.degrees(2.0 * math.atan(img_size[0] / (2.0 * fx)))
    dist_list = [round(float(v), 6) for v in dist.ravel()[:5]]

    print(f"\nHiệu chuẩn thành công! RMS Reprojection Error = {rms:.4f} px")
    print(f"  fx={fx:.2f}, fy={fy:.2f}, cx={cx:.2f}, cy={cy:.2f}, FOV_h={fov_h:.2f} deg")
    print(f"  dist_coeffs={dist_list}")

    cfg = load_yaml(cfg_path)
    cfg["camera"]["image_width"] = int(img_size[0])
    cfg["camera"]["image_height"] = int(img_size[1])
    cfg["camera"]["fx"] = round(fx, 2)
    cfg["camera"]["fy"] = round(fy, 2)
    cfg["camera"]["cx"] = round(cx, 2)
    cfg["camera"]["cy"] = round(cy, 2)
    cfg["camera"]["fov_h_deg"] = round(fov_h, 2)
    cfg["camera"]["dist_coeffs"] = dist_list
    save_yaml(cfg_path, cfg)


def main():
    parser = argparse.ArgumentParser(description="Hiệu chuẩn Camera & Góc lắp đặt cho Robot Rác")
    parser.add_argument(
        "--mode",
        choices=["quick", "pitch", "chessboard"],
        default="quick",
        help="Chế độ hiệu chuẩn",
    )
    parser.add_argument("--source", type=str, default="0", help="Camera ID (0), 'picam', hoặc video")
    parser.add_argument("--config", type=str, default="config.yaml", help="Đường dẫn file config.yaml")
    parser.add_argument("--dist", type=float, default=1.0, help="Khoảng cách biết trước tới vật mẫu (m)")
    parser.add_argument("--real-size", type=float, default=0.065, help="Kích thước thực vật mẫu (m)")
    parser.add_argument("--height", type=float, default=0.45, help="Độ cao camera H so với mặt nước/đất (m)")
    parser.add_argument("--weights", type=str, default="best.pt", help="Model hỗ trợ chế độ quick")
    parser.add_argument("--board", type=str, default="9x6", help="Số góc trong bàn cờ (VD: 9x6)")
    parser.add_argument("--square-m", type=float, default=0.025, help="Cạnh ô bàn cờ (m)")
    args = parser.parse_args()

    cfg_path = Path(args.config).resolve()
    if args.mode == "quick":
        calibrate_quick_focal(args.source, args.dist, args.real_size, cfg_path, args.weights)
    elif args.mode == "pitch":
        calibrate_pitch(args.source, args.dist, args.height, cfg_path)
    else:
        cols, rows = [int(x) for x in args.board.lower().split("x")]
        calibrate_chessboard(args.source, cols, rows, args.square_m, cfg_path)


if __name__ == "__main__":
    main()
