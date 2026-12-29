# Tích hợp phần Camera AI (Khang) với ROS 2 GNC (Kiên)

## Quan trọng trước khi chạy tàu thật

- Dùng **chính xác gói `usv_interfaces` cuối của Kiên** trong ROS workspace chung. File Word đối chiếu không chứa mã nguồn của 4 message; gói `ros2_usv_ai/usv_interfaces` đi kèm chỉ là **bản dự thảo** để thử độc lập, không chép đè gói chuẩn của Kiên. ROS 2 đòi hỏi schema, kiểu dữ liệu, thứ tự trường và dependency khớp giữa hai bên.
- Node dùng 4 message mới: `MountPoseState`, `DetectedObject`, `ShorelineContour`, `EnvironmentState`. Kiểm tra tên trường bằng `--check-interfaces`; adapter hỗ trợ một số tên trường mảng có thể khác nhau (contours/shoreline_contours/shorelines; points/points_m/boundary_points_m). Kiểm tra này **không thay thế** việc build cùng gói chuẩn và thử giao tiếp thật.
- Cấu hình cao camera 0,163 m, HFOV 66° theo tài liệu. Góc pitch 25° chỉ là giá trị tạm. Đo thật góc pitch và chiều cao trước khi đưa tọa độ vào GNC. Node đánh DEGRADED và vô hiệu tọa độ chưa hiệu chuẩn.
- Các trọng số trong gói này là v3 (bottle, bottle_cap, can); chưa có person. Khi dùng v3, node cảnh báo và báo DEGRADED vì chưa có cơ chế phát hiện người thực tế. Không dùng v3 làm hệ thống an toàn người. Cần xuất và thử trọng số v4 mới.
- Chỉ chạy tích hợp lần đầu khi ngắt động cơ/actuator; chưa bật mission tự hành.

## 1. Môi trường Ubuntu 24.04 / ROS 2 Jazzy trên Pi 5

Giữ nguyên môi trường Python đang chạy tốt trên Pi nếu dùng cùng Python 3.12 với ROS Jazzy. Nếu cần tạo môi trường mới:

```bash
source /opt/ros/jazzy/setup.bash
cd ~/robot_trash_2
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements_pi5.txt
python -c 'import rclpy, cv2, onnxruntime, ncnn; print("dependencies OK")'
```

Không mang nguyên .venv từ máy khác. Camera CSI cần driver và lệnh `rpicam-vid` hoạt động (backend đã có trong dự án gốc), ví dụ `rpicam-vid --list-cameras` (tùy driver); webcam USB dùng `usb:0`.

## 2. Hiệu chuẩn góc lắp (camera đang đứng yên, pan ở zero)

```bash
cd ~/robot_trash_2
cp config.yaml config.before_calibration.yaml
python calibrate_camera.py --mode pitch --source picam --height 0.163 --dist 1.0
```

Đo lại H thực tế từ tâm quang học tới mặt nước, D từ hình chiếu thẳng đứng của tâm quang học tới điểm mẫu trên mặt nước; dùng giá trị thật thay cho 0,163 m và 1,0 m. Giữ camera ở vị trí lắp chuẩn; chọn đúng điểm chân vật ở giữa ảnh rồi ENTER để ghi `camera_pitch_deg`, `camera_height_m`, `pitch_calibrated: true`. Cần phiên đồ họa/Remote Desktop để click. Nếu đã hiệu chuẩn nội tại, dùng đúng độ phân giải và chế độ sensor. HFOV thực tế có thể khác do crop.

## 3. Build gói message của Kiên

Trong workspace của Kiên (ví dụ ~/ros2_ws):

```bash
cd ~/ros2_ws
source /opt/ros/jazzy/setup.bash
colcon build --packages-select usv_interfaces
source install/setup.bash
ros2 interface show usv_interfaces/msg/MountPoseState
ros2 interface show usv_interfaces/msg/DetectedObject
ros2 interface show usv_interfaces/msg/ShorelineContour
ros2 interface show usv_interfaces/msg/EnvironmentState
cd ~/robot_trash_2
python ros2_usv_ai/usv_ai_node.py --check-interfaces
```

Nếu còn các bản cũ EnvState/EnvObject/CameraMountState ở overlay, hãy đảm bảo shell đang source đúng workspace mới. Không build hai gói trùng tên từ hai nơi.

## 4. Chạy

```bash
cd ~/robot_trash_2
python ros2_usv_ai/usv_ai_node.py --source picam --rate-hz 20
# Webcam USB:
# python ros2_usv_ai/usv_ai_node.py --source usb:0
```

Node hỗ trợ ROS arguments (ví dụ `--ros-args -p source:=picam -p rate_hz:=20.0`). Tham số ROS: source, rate_hz, model. Nếu thử camera riêng, chỉ trên bàn thử đã ngắt động cơ, có thể thêm `--allow-unsynced-mount --allow-uncalibrated`; không dùng các tùy chọn này khi chạy thật.

Terminal khác, sau khi source ROS workspace:

```bash
ros2 topic info /usv/env_state -v
ros2 topic info /usv/camera_mount_state -v
ros2 topic echo /usv/env_state --once
ros2 topic hz /usv/env_state
```

Kiểm tra đúng kiểu EnvironmentState/MountPoseState ở cả hai đầu, cùng clock ROS (wall clock cho tàu thật), mount có header.stamp khác zero và không cũ quá 0,30 s. Node dùng thời điểm nhận frame trong camera thread trước inference, không sử dụng timestamp sau inference. Đây là timestamp phần mềm, không phải hardware exposure timestamp; cần đo trễ thực tế.

## 5. Hợp đồng dữ liệu

- `header.frame_id = camera_link`; tọa độ X tiến, Y trái. Đã bù góc pitch tĩnh + động, roll tĩnh + động; chưa quay pan, chưa cộng cam_x. Kiên chịu trách nhiệm quay pan, cộng offset cam_x=0,14 m, chuyển odom/map. Không bù pitch/roll lần nữa.
- `objects`: class_id 0=TRASH, 1=OBSTACLE, 2=PERSON. Ngưỡng rác 0,45 đồng bộ với min_confidence=0,45 của Kiên. Giữ low-conf 0,12 cho tracker; consumer vẫn phải lọc confidence thật, không nâng confidence giả.
- COAST: pipeline đánh invalid_reason=COAST, range_valid=false, size_valid=false; node không đưa track dự đoán vào mảng objects.
- PAN_MOVING, BBOX_CLIP, ABOVE_HORIZON, OUT_OF_WATER; ngoài ra MOUNT_STALE, MASK_INVALID, GEOMETRY_UNVERIFIED là lý do phòng vệ bổ sung. Consumer phải tôn trọng range_valid/size_valid thay vì giả định mọi lý do chỉ gồm bốn chuỗi.
- Với TRASH có range_valid, size_valid và width_plane_m > 0,18 m: chuyển class_id sang OBSTACLE; không kết luận quá khổ khi size_valid=false.
- Một contour mở CONTOUR_SHORE=0 từ điểm biên mặt nước. Mặt nạ nhị phân hiện chưa phân tách bờ và vật cản nổi. Không phát contour khi mask_valid=false; không suy diễn loại CONTOUR_OBSTACLE từ mask. Các điểm z=0 giữ quy ước dữ liệu 2D của tài liệu giao tiếp; Kiên không dùng z để bù cao camera lần nữa.
- Không lọc trùng: use_kalman=false, ema_alpha=1.0; giữ tracker ID và xuất phép chiếu trực tiếp. Kiên giữ EMA 0,35 ở ActiveTrashRegistry.
- Node giữ frame mới nhất, callback mount chạy riêng, lấy mount gần nhất tại/trước thời điểm capture; không dùng mẫu tương lai hoặc mẫu quá hạn. Frame quá 0,35 s không gửi tọa độ; status DEGRADED. Không lặp frame.
- Cấu hình 2 thread cho mỗi model, OpenCV 1 thread trong ROS node, tắt water zoom. ROS buộc DDRNet chạy mỗi frame để tránh tái gắn stamp mới vào contour cũ. 10 Hz là mục tiêu cần đo, không phải tốc độ đã xác thực.

## 6. Model v4 có person và NCNN 416

Nếu đã có best.pt v4 từ Colab, trên máy có Ultralytics export sang thư mục riêng (không ghi đè nhầm v3):

```bash
python export_pi5.py --weights /path/to/best_v4.pt --out-dir models/v4 --sizes 640 416
```

Copy thư mục models/v4 lên Pi và chạy:
```bash
python ros2_usv_ai/usv_ai_node.py --source picam --model models/v4/yolo26n_416_ncnn_model
```

Kiểm tra metadata.yaml chứa person; code đọc class names từ metadata NCNN/ONNX thay vì đoán ID. Đo lại precision/recall (đặc biệt person ở môi trường nước) và FPS trước khi chọn 416 hay 640.

## 7. Thử tích hợp với Kiên

1. So khớp bốn file .msg chuẩn và chạy `--check-interfaces`.
2. Kiểm tra cùng ROS_DOMAIN_ID, cùng nguồn clock và stamp.
3. Camera nhìn thẳng: vật giữa khung cho y≈0; vật lệch trái cho y>0; xoay pan trái 90° rồi kiểm tra map cùng Kiên.
4. Kiểm tra mất dấu rác: không có COAST trong /usv/env_state; kiểm tra từng cờ range_valid.
5. Đo vật bề ngang >0,18 m: OBSTACLE chỉ khi range_valid và size_valid đều true.
6. Mất mount / quá hạn frame / lỗi camera: không có tọa độ hợp lệ; DEGRADED hoặc FAULT theo tình huống.
7. Với v4 kiểm tra person_alert độc lập với range_valid; đánh giá tình huống người thực trên nước dưới điều kiện thử an toàn, không dùng người thật để thử va chạm.
8. Đo ros2 topic hz trong khi toàn bộ ROS/Nav2/GNC chạy. Mục tiêu >=10 Hz; kiểm tra tuổi header.stamp <0,35 s và CPU. Nếu thấp: thử NCNN 416 có sẵn sau export, đo độ chính xác và FPS.
9. Kiên xác nhận camera_pan_bridge_node.py chỉ xoay pan + cam_x + odom/map, không bù pitch/roll hai lần.

## Kiểm thử logic có sẵn

```bash
python -m unittest discover -s tests -v
```

10 bài kiểm tra logic với detector/segmentation và ROS message giả lập; không yêu cầu model chạy hoặc thiết bị. Chưa test rclpy/colcon, camera CSI, model suy luận, clock ROS thực, thông lượng trên Pi 5 hay node GNC của Kiên.
