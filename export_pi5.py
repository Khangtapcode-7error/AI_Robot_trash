"""
Script chuyển đổi best.pt (YOLO26n) sang các định dạng tối ưu cho Raspberry Pi 5
================================================================================
Xuất đồng thời:
  1. NCNN 640x640 (models/yolo26n_640_ncnn_model/) -> Chính xác cao, ~15 FPS trên CPU Pi 5
  2. NCNN 416x416 (models/yolo26n_416_ncnn_model/) -> Siêu mượt, ~25-30 FPS trên CPU Pi 5
  3. ONNX 640x640 (models/yolo26n_640.onnx)        -> Đa nền tảng (ONNX Runtime / OpenVINO / Hailo AI HAT+)

Cách chạy:
  python export_pi5.py
  python export_pi5.py --weights best.pt --sizes 640 416 --benchmark
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import numpy as np
from ultralytics import YOLO


def export_ncnn(weights: Path, out_dir: Path, imgsz: int) -> Path:
    print(f"\n[1] Đang xuất NCNN ({imgsz}x{imgsz}) từ {weights.name}...")
    model = YOLO(str(weights))
    # Lưu ý: Ultralytics yêu cầu thư mục NCNN kết thúc bằng '_ncnn_model'
    exported_path = Path(model.export(format="ncnn", imgsz=imgsz)).resolve()
    target_dir = (out_dir / f"yolo26n_{imgsz}_ncnn_model").resolve()

    if target_dir.exists():
        shutil.rmtree(target_dir)
    if exported_path != target_dir:
        shutil.move(str(exported_path), str(target_dir))

    print(f"    -> Đã lưu NCNN: {target_dir}")
    return target_dir


def export_onnx(weights: Path, out_dir: Path, imgsz: int) -> Path:
    print(f"\n[2] Đang xuất ONNX ({imgsz}x{imgsz}) từ {weights.name}...")
    model = YOLO(str(weights))
    exported_path = Path(
        model.export(
            format="onnx",
            imgsz=imgsz,
            simplify=True,
            dynamic=False,
            opset=17,
        )
    ).resolve()
    target_file = (out_dir / f"yolo26n_{imgsz}.onnx").resolve()
    if target_file.exists():
        target_file.unlink()
    if exported_path != target_file:
        shutil.move(str(exported_path), str(target_file))

    print(f"    -> Đã lưu ONNX: {target_file}")
    return target_file


def inspect_onnx_io(onnx_path: Path) -> dict:
    """Kiểm tra input/output tensor của file ONNX để đảm bảo tương thích ONNX Runtime."""
    try:
        import onnxruntime as ort

        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        outs = [{"name": o.name, "shape": list(o.shape), "type": o.type} for o in sess.get_outputs()]
        info = {
            "input_name": inp.name,
            "input_shape": list(inp.shape),
            "outputs": outs,
        }
        print(f"    -> ONNX I/O: in={info['input_name']}{info['input_shape']} | out={outs}")
        return info
    except Exception as e:
        print(f"    -> Bỏ qua kiểm tra ONNX Runtime: {e}")
        return {}


def benchmark_model(model_path: Path, imgsz: int, runs: int = 8) -> dict:
    """Đo nhanh tốc độ suy luận thực tế và xác minh model chạy không lỗi."""
    dummy = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    m = YOLO(str(model_path), task="detect")
    # Warm-up
    for _ in range(2):
        _ = m.predict(dummy, imgsz=imgsz, conf=0.25, device="cpu", verbose=False)

    t0 = time.perf_counter()
    for _ in range(runs):
        res = m.predict(dummy, imgsz=imgsz, conf=0.25, device="cpu", verbose=False)[0]
    avg_ms = (time.perf_counter() - t0) * 1000.0 / runs
    fps = 1000.0 / max(avg_ms, 1e-3)

    if model_path.is_dir():
        size_mb = sum(p.stat().st_size for p in model_path.rglob("*") if p.is_file()) / (1024 ** 2)
    else:
        size_mb = model_path.stat().st_size / (1024 ** 2)

    return {
        "model": model_path.name,
        "imgsz": imgsz,
        "size_mb": round(size_mb, 2),
        "cpu_ms": round(avg_ms, 2),
        "cpu_fps": round(fps, 1),
        "names": dict(m.names),
        "last_boxes": len(res.boxes) if res.boxes is not None else 0,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Chuyển đổi best.pt (YOLO26n) sang NCNN & ONNX cho Raspberry Pi 5"
    )
    parser.add_argument("--weights", type=str, default="best.pt", help="Đường dẫn file .pt gốc")
    parser.add_argument("--out-dir", type=str, default="models", help="Thư mục lưu model đã xuất")
    parser.add_argument(
        "--sizes", type=int, nargs="+", default=[640, 416], help="Các kích thước ảnh xuất NCNN"
    )
    parser.add_argument("--onnx-size", type=int, default=640, help="Kích thước ảnh xuất ONNX")
    parser.add_argument("--skip-onnx", action="store_true", help="Bỏ qua bước xuất ONNX")
    parser.add_argument("--skip-ncnn", action="store_true", help="Bỏ qua bước xuất NCNN")
    parser.add_argument("--benchmark", action="store_true", help="Chạy benchmark so sánh tốc độ CPU")
    args = parser.parse_args()

    weights = Path(args.weights).resolve()
    if not weights.exists():
        raise FileNotFoundError(f"Không tìm thấy trọng số: {weights}")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    exported: list[tuple[Path, int]] = []
    onnx_io = {}

    if not args.skip_ncnn:
        for sz in args.sizes:
            ncnn_dir = export_ncnn(weights, out_dir, sz)
            exported.append((ncnn_dir, sz))

    if not args.skip_onnx:
        onnx_file = export_onnx(weights, out_dir, args.onnx_size)
        onnx_io = inspect_onnx_io(onnx_file)
        exported.append((onnx_file, args.onnx_size))

    # Kiểm chứng và benchmark tất cả định dạng
    report = []
    if args.benchmark:
        print("\n[3] Đang xác minh & benchmark tốc độ CPU các định dạng đã xuất...")
        all_targets = [(weights, 640)] + exported
        for path, sz in all_targets:
            stat = benchmark_model(path, sz, runs=6)
            report.append(stat)
            print(
                f"    - {stat['model']:<28} | imgsz={stat['imgsz']} | "
                f"{stat['size_mb']:5.2f} MB | {stat['cpu_ms']:6.1f} ms | {stat['cpu_fps']:5.1f} FPS"
            )
    else:
        print("\n[3] Đang chạy kiểm chứng suy luận nhanh cho các model vừa xuất...")
        for path, sz in exported:
            stat = benchmark_model(path, sz, runs=2)
            report.append(stat)
            print(f"    OK: {stat['model']} ({stat['size_mb']} MB | {stat['cpu_ms']} ms/frame)")

    meta_out = out_dir / "export_manifest.json"
    meta_out.write_text(
        json.dumps(
            {
                "source_weights": str(weights.name),
                "onnx_io": onnx_io,
                "benchmarks": report,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    print("\n" + "=" * 72)
    print("HOÀN TẤT CHUYỂN ĐỔI MODEL CHO RASPBERRY PI 5!")
    print(f"Thư mục đầu ra : {out_dir}")
    print(f"File báo cáo   : {meta_out}")
    print("Lệnh chạy thử trên Pi 5:")
    print("  python run_trash_robot.py --model models/yolo26n_640_ncnn_model --source picam")
    print("  python run_trash_robot.py --model models/yolo26n_416_ncnn_model --imgsz 416 --source 0")
    print("=" * 72)


if __name__ == "__main__":
    main()
