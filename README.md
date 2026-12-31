# AI Robot Trash trên Raspberry Pi 5

Khối Camera AI cho tàu tự hành thu gom rác nổi. Camera đơn cung cấp ảnh để YOLO26n phát hiện rác, DDRNet23s phân vùng mặt nước và bộ ước lượng chiếu các điểm quan sát xuống mặt phẳng nước. Khi chạy cùng ROS 2 Jazzy, node Camera AI gửi vật thể và đường bờ đến workspace điều hướng của tàu.

## Chạy thử nhanh

Từ thư mục gốc, cài các gói Python rồi chạy thử với ảnh hoặc video của bạn.

```bash
python -m pip install -r requirements_pi5.txt
python run_trash_robot.py --source video.mp4 --no-display --save ket_qua.mp4
```

Trên Pi 5 có camera CSI, kiểm tra `rpicam-vid --list-cameras` rồi thử `python3 run_trash_robot.py --source picam --no-display`. Để chạy node ROS 2 với camera thật, làm theo [hướng dẫn Raspberry Pi 5](Huong_dan_Robot_Trash_Pi5.txt).

## Hai cách sử dụng

| Điểm vào | Mục đích |
| --- | --- |
| `run_trash_robot.py` | Xem kết quả nhận diện, khoảng cách và radar cục bộ từ ảnh, thư mục ảnh, video hoặc camera. |
| `ros2_usv_ai/usv_ai_node.py` | Đọc camera CSI hoặc video, nhận tư thế giá camera và phát trạng thái môi trường ROS 2 cho bộ điều hướng. |

Model YOLO đi kèm có ba lớp `bottle`, `bottle_cap` và `can`. Cả ba được ánh xạ thành `CLASS_TRASH` trong ROS 2. Với cấu hình `auto`, bản Pi ưu tiên NCNN 640 và máy x86 ưu tiên ONNX 640. Hai backend này chạy trên CPU. `best.pt` dùng khi cần chạy Ultralytics hoặc xuất lại model.

## Giao tiếp ROS 2

| Hướng theo node AI | Topic mặc định | Kiểu bản tin |
| --- | --- | --- |
| Phát | `/usv/env_state` | `usv_interfaces/msg/EnvironmentState` |
| Nhận | `/usv/camera_mount_state` | `usv_interfaces/msg/MountPoseState` |

Tọa độ vật thể theo `camera_link`, đơn vị mét, trục X hướng về trước và Y hướng sang trái. Cùng một bản `usv_interfaces` cần được dùng ở cả node AI và node nhận. Các node trong workspace ROS 2 của tàu phụ trách lập tuyến, điều phối thu gom và điều khiển động cơ.

## Cấu trúc thư mục

| Đường dẫn | Nội dung |
| --- | --- |
| `config.yaml` | Model, nội tại và góc lắp camera, ngưỡng nhận diện, tracking, phân vùng nước và topic ROS 2. |
| `usv_env_pipeline.py` | Ghép detector, bộ đo khoảng cách và phân vùng nước thành trạng thái môi trường. |
| `distance_estimator.py`, `water_segmentation.py` | Chiếu hình học, tracking và trích xuất đường bờ. |
| `csi_camera.py`, `calibrate_camera.py` | Đọc camera CSI và hiệu chuẩn. |
| `best.pt`, `models/`, `export_pi5.py` | Trọng số gốc, model triển khai 640 và DDRNet, script xuất model YOLO. |
| `ros2_usv_ai/usv_interfaces/` | Định nghĩa message dùng với workspace ROS 2 trên Pi. |

Xem công thức, quy ước tọa độ và điều kiện hợp lệ trong [ALGORITHMS_AND_CONTROL.md](ALGORITHMS_AND_CONTROL.md).

## Giấy phép

Giấy phép gốc của dự án là GNU Affero General Public License v3.0, chép nguyên văn từ [repo GitHub](https://github.com/Khangtapcode-7error/AI_Robot_trash/blob/1d73a102c6ba95c3a394f88498bd044e1d326768/LICENSE). [LICENSE](LICENSE)

Package `usv_interfaces` khai báo Apache-2.0 trong `package.xml`. [Giấy phép của package](ros2_usv_ai/usv_interfaces/LICENSE)
