# AI Robot Trash — Nhận thức môi trường cho USV thu gom rác

Hệ thống nhận thức môi trường sử dụng camera đơn, được phát triển trong đồ án tốt nghiệp về tàu mặt nước không người lái (USV) thu gom rác. Hệ thống nhận diện rác nổi, ước lượng tọa độ đối tượng và phân vùng mặt nước, sau đó cung cấp dữ liệu cho hệ thống điều hướng và điều khiển USV qua ROS 2.

**Phạm vi repository:** phần nhận thức bằng AI (Robot Trash 2), không trực tiếp điều khiển động cơ, servo hay thực hiện dẫn đường tự hành.

## 1. Chức năng chính

- Nhận diện chai nhựa, nắp chai và lon bằng YOLO26n.
- Theo dõi đối tượng qua các khung hình bằng cơ chế tracking hai ngưỡng confidence.
- Ước lượng khoảng cách, tọa độ trên mặt phẳng nước và bề rộng đối tượng.
- Phân vùng mặt nước và trích xuất đường biên bằng DDRNet23s.
- Hiệu chuẩn thông số nội tại và góc lắp camera.
- Chạy độc lập trên máy tính hoặc Raspberry Pi 5; hỗ trợ kết nối ROS 2.
- Xuất dữ liệu nhận thức trong hệ tọa độ FLU tại `camera_link`: +X tiến, +Y trái, +Z lên.

### Kiến trúc xử lý

```mermaid
flowchart TD
    A["Camera CSI / USB / ảnh / video"] --> B["YOLO26n: nhận diện và tracking"]
    A --> C["DDRNet23s: phân vùng nước"]
    D["config.yaml: thông số hiệu chuẩn"] --> E["Ước lượng tọa độ trên mặt nước"]
    B --> E
    C --> F["USV Environment Pipeline"]
    E --> F
    G["MountPoseState: pitch, roll, pan"] --> F
    F --> H["ROS 2: /usv/env_state"]
    H --> I["Hệ thống điều hướng và điều khiển USV"]
```

## 2. Cấu trúc repository

```text
AI_Robot_trash/
├── run_trash_robot.py            # Chương trình chạy AI độc lập
├── usv_env_pipeline.py           # Pipeline nhận thức theo FLU
├── distance_estimator.py         # Tính khoảng cách và tracking
├── water_segmentation.py         # Phân vùng mặt nước
├── csi_camera.py                 # Camera CSI trên Raspberry Pi 5
├── calibrate_camera.py           # Công cụ hiệu chuẩn camera
├── export_pi5.py                 # Export model cho Pi 5
├── config.yaml                   # Tham số camera, model và ROS 2
├── requirements_pi5.txt         # Thư viện Python
├── train.ipynb                   # Huấn luyện YOLO trên Google Colab
├── best.pt                       # Trọng số YOLO26n dự án
├── models/
│   ├── ddrnet23s_water_384x256.onnx
│   ├── yolo26n_640.onnx
│   └── yolo26n_640_ncnn_model/
│       ├── model.ncnn.bin
│       ├── model.ncnn.param
│       ├── metadata.yaml
│       └── model_ncnn.py
├── ros2_usv_ai/
│   ├── usv_ai_node.py
│   ├── README_ROS2.md
│   └── usv_interfaces/           # Interface dự thảo dùng để đối chiếu
│       ├── CMakeLists.txt
│       ├── package.xml
│       └── msg/
│           ├── MountPoseState.msg
│           ├── DetectedObject.msg
│           ├── ShorelineContour.msg
│           └── EnvironmentState.msg
├── tests/
│   └── test_integration_contract.py
├── ALGORITHMS_AND_CONTROL.md
├── HUONG_DAN.txt
├── Huong_dan_Robot_Trash_Pi5.txt
├── README.md
└── LICENSE
```

Các model YOLO có sẵn hỗ trợ suy luận không cần PyTorch trong luồng chạy mặc định: NCNN trên ARM64 và ONNX Runtime trên x86-64. Model vòng chạy hiện tại có **ba lớp**: `bottle`, `bottle_cap`, `can`. DDRNet23s dùng ONNX Runtime với đầu vào 384 × 256. Xem mục giấy phép trước khi tái phân phối trọng số.

## 3. Yêu cầu hệ thống

| Thành phần | Cấu hình triển khai |
| --- | --- |
| Máy tính nhúng | Raspberry Pi 5, kiến trúc ARM64 |
| Hệ điều hành | Ubuntu 24.04 LTS 64-bit |
| Python | 3.12 (khuyến nghị cho môi trường ROS 2 Jazzy) |
| Camera | Raspberry Pi Camera Module 3 (IMX708), kết nối CSI; có thể dùng webcam USB |
| AI runtime | NCNN, ONNX Runtime, OpenCV, NumPy |
| ROS 2 | Jazzy (chỉ cần khi tích hợp GNC) |
| Giao diện | XFCE/XRDP hoặc màn hình trực tiếp nếu cần hiển thị ảnh và hiệu chuẩn |

Trên PC Windows/Linux có thể thử nghiệm bằng webcam, ảnh và video với ONNX Runtime. Cấu hình CSI, ROS 2 và driver phụ thuộc thiết bị thực tế.

## 4. Cài đặt trên Raspberry Pi 5

Các bước dưới đây tổng hợp từ [Huong_dan_Robot_Trash_Pi5.txt](Huong_dan_Robot_Trash_Pi5.txt), điều chỉnh cho phiên bản hiện tại của repository. Chạy lần lượt từng khối lệnh; không chạy toàn bộ README như script.

### 4.1. Chuẩn bị Ubuntu và SSH

Sử dụng Raspberry Pi Imager để cài Ubuntu Server 24.04 LTS (64-bit). Có thể đặt hostname `trash-robot`, username `pi`, cấu hình Wi-Fi và bật SSH. Ghi lại thẻ SD sẽ xóa dữ liệu trên thẻ, do đó cần sao lưu trước nếu đang có hệ thống hoạt động.

Từ Windows PowerShell:

```powershell
ssh pi@trash-robot.local
```

Nếu mDNS không hoạt động, dùng địa chỉ IP thực tế của Pi. Thay username/hostname nếu đã đặt giá trị khác.

Cài thư viện hệ thống:

```bash
sudo apt update
sudo apt install -y python3-pip python3-venv python3-dev build-essential git curl wget unzip ffmpeg v4l-utils libgl1 libglib2.0-0t64 libopenblas-dev software-properties-common
```

### 4.2. Kiểm tra camera CSI

Kiểm tra trước khi cài driver bổ sung:

```bash
rpicam-hello --list-cameras
rpicam-still -n -t 2000 -o "$HOME/test.jpg"
```

Nếu đang sử dụng Ubuntu Server và chưa có driver/ứng dụng camera phù hợp, quy trình từng dùng thành công cho Camera Module 3 là:

```bash
sudo add-apt-repository -y ppa:manajev/pi5-camera
sudo apt update
sudo apt install -y libcamera-rpi libpisp-rpi rpicam-apps-rpi
sudo usermod -aG video,render "$USER"
sudo reboot
```

Đây là PPA bên thứ ba, không phải kho mặc định của Ubuntu. Kiểm tra tính tương thích của gói trước khi sử dụng; không cài lại nếu camera hiện đã hoạt động. Nếu apt báo xung đột libcamera, xem hướng dẫn gốc và xác định gói xung đột cụ thể trước khi gỡ bất kỳ gói hệ thống nào.

Backend hiện tại gọi `rpicam-vid` với ảnh YUV420 640 × 480, 30 FPS yêu cầu ở nguồn camera. FPS suy luận thực tế phải đo riêng.

### 4.3. Giao diện Remote Desktop (tùy chọn)

Nếu cần thao tác chuột khi hiệu chuẩn và chưa có desktop:

```bash
sudo apt install -y xfce4 xfce4-goodies dbus-x11 xrdp xorgxrdp
```

Nếu cần tạo phiên XFCE (sao lưu file `~/.xsession` hiện có trước khi ghi đè):

```bash
cat > ~/.xsession <<'EOF_X'
#!/bin/sh
unset DBUS_SESSION_BUS_ADDRESS
unset SESSION_MANAGER
exec dbus-run-session -- startxfce4
EOF_X
chmod +x ~/.xsession
sudo adduser xrdp ssl-cert
sudo systemctl enable --now xrdp
hostname -I
```

Windows: nhấn **Win + R**, nhập `mstsc`, kết nối tới IP của Pi, chọn phiên Xorg và đăng nhập. Không công khai cổng RDP 3389 ra Internet.

### 4.4. Clone repository và tạo môi trường Python

```bash
cd ~
git clone https://github.com/Khangtapcode-7error/AI_Robot_trash.git
cd AI_Robot_trash

python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements_pi5.txt

python -c "import cv2, numpy, ncnn, onnxruntime, yaml; print('AI LIBRARIES OK')"
```

Không copy thư mục `.venv` giữa Windows và Linux hoặc giữa các máy: tạo lại trên máy đích. Nếu ROS 2 đã cài, có thể source môi trường Jazzy trước khi kích hoạt venv.

**Không cần tạo lại `csi_camera.py` hoặc sửa `run_trash_robot.py` bằng script trong hướng dẫn cũ.** Hai file này đã tích hợp backend CSI trong phiên bản hiện tại.

### 4.5. Kiểm tra Python đọc camera

Từ thư mục repository, với venv đang hoạt động:

```bash
python - <<'PY'
from csi_camera import CSICamera
import cv2

cap = CSICamera(camera=0, width=640, height=480, fps=30)
try:
    ok, frame = cap.read()
    if not ok or frame is None:
        raise RuntimeError("Camera không trả về frame")
    cv2.imwrite("test_camera.jpg", frame)
    print("CAMERA OK:", frame.shape)
finally:
    cap.release()
PY
```

Kết quả mong đợi: `CAMERA OK: (480, 640, 3)`. Ảnh `test_camera.jpg` được tạo tại máy đang chạy, không cần phân phối ảnh mẫu riêng.

## 5. Hiệu chuẩn camera

Chạy hiệu chuẩn riêng một lần khi camera được lắp đúng vị trí. Chương trình chính **không tự gọi** công cụ hiệu chuẩn. Kết quả được ghi vào `config.yaml` và đọc khi chương trình chính hoặc node ROS 2 khởi động.

Sao lưu cấu hình:

```bash
cp config.yaml config_backup.yaml
```

### 5.1. Hiệu chuẩn nội tại bằng bàn cờ

Chuẩn bị bàn cờ 10 × 7 ô vuông, tương ứng 9 × 6 góc trong. Mỗi ô 25 mm, hoặc đo chính xác kích thước ô thực tế và thay `--square-m`.

```bash
python calibrate_camera.py --mode chessboard --source picam --board 9x6 --square-m 0.025
```

- Di chuyển bàn cờ qua nhiều vị trí, khoảng cách và góc nghiêng trong ảnh.
- Nhấn Space khi các góc được nhận diện để lấy mẫu; khuyến nghị 20–30 ảnh đa dạng.
- Nhấn `c` để tính và lưu các thông số `fx`, `fy`, `cx`, `cy`, `dist_coeffs`, FOV.
- Đảm bảo cùng chế độ camera/độ phân giải 640 × 480 khi chạy nhận thức.

### 5.2. Hiệu chuẩn góc pitch

Cố định pan ở hướng thẳng và tilt ở góc tham chiếu. Đo chiều cao H từ tâm ống kính đến mặt nước và khoảng cách ngang D từ hình chiếu của tâm ống kính đến chân vật mẫu. Sử dụng giá trị đo thật, không dùng chiều cao 0,163 m làm mặc định nếu cơ cấu lắp đặt đã thay đổi.

```bash
python calibrate_camera.py --mode pitch --source picam --height 0.163 --dist 1.0
```

Ví dụ trên dùng H = 0,163 m, D = 1,0 m. Click đúng điểm chân vật trên mặt phẳng, gần tâm ngang ảnh, rồi Enter. Chương trình ghi `camera_height_m`, `camera_pitch_deg` và `pitch_calibrated: true`. Đặt camera đứng yên và giữ roll gần 0 khi đo; chế độ pitch hiện chưa hiệu chỉnh méo của điểm click. Nếu hiệu chuẩn trên sàn có chiều cao khác mặt nước, cập nhật lại chiều cao thật trong config sau khi đo pitch.

Các cửa sổ hiệu chuẩn cần desktop/Remote Desktop. Chạy lại hiệu chuẩn khi thay camera, chế độ quang học hoặc cơ cấu lắp. Thống nhất với phần điều khiển về góc pan zero và offset camera theo vị trí lắp thực tế.

## 6. Chạy nhận thức độc lập

Raspberry Pi 5:

```bash
cd ~/AI_Robot_trash
source .venv/bin/activate

# Hiển thị ảnh trong phiên desktop
python run_trash_robot.py --source picam

# Chạy qua SSH, không hiển thị cửa sổ
python run_trash_robot.py --source picam --no-display

# Kiểm tra bằng phương pháp chiếu mặt phẳng nước
python run_trash_robot.py --source picam --mode ground_plane

# Chạy thử trên ảnh đã chụp ở mục 4.5
python usv_env_pipeline.py --source test_camera.jpg --no-display --save result.jpg
```

USB webcam dùng `--source usb:0`; nguồn video dùng đường dẫn file video. Dừng chương trình bằng Ctrl+C hoặc phím thoát trong giao diện.

`run_trash_robot.py` có chế độ `hybrid`, `ground_plane`, `pinhole`. Luồng ROS 2 sử dụng phép chiếu mặt phẳng nước, xuất trực tiếp tọa độ FLU tính tại camera; không cộng lại offset thu gom của chương trình độc lập.

### Chạy thử trên Windows (PC)

Cài Python 64-bit và Git, sau đó mở PowerShell:

```powershell
git clone https://github.com/Khangtapcode-7error/AI_Robot_trash.git
cd AI_Robot_trash
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements_pi5.txt
python run_trash_robot.py --source usb:0 --backend onnxruntime
```

Có thể thay `usb:0` bằng đường dẫn ảnh/video. Nếu PowerShell chặn script kích hoạt, có thể dùng trực tiếp `.\.venv\Scripts\python.exe` thay vì thay đổi thiết lập bảo mật hệ thống. Camera CSI và ROS 2 cần phần cứng/môi trường riêng; kiểm thử Windows không thay thế thử nghiệm trên Pi.

## 7. Tích hợp ROS 2 Jazzy

Cài ROS 2 Jazzy trên Ubuntu 24.04 theo [hướng dẫn chính thức](https://docs.ros.org/en/jazzy/Installation/Ubuntu-Install-Debs.html).

**Quan trọng:** các file `.msg` đi kèm là bản dự thảo để thử độc lập. Khi tích hợp sử dụng đúng gói `usv_interfaces` của phần điều khiển trong workspace chung, không build đồng thời hai gói trùng tên.

Ví dụ, sau khi đã có gói chính thức trong `~/ros2_ws/src`:

```bash
source /opt/ros/jazzy/setup.bash
cd ~/ros2_ws
colcon build --packages-select usv_interfaces
source install/setup.bash

cd ~/AI_Robot_trash
source .venv/bin/activate
python -c "import rclpy"
python ros2_usv_ai/usv_ai_node.py --check-interfaces
python ros2_usv_ai/usv_ai_node.py --source picam --rate-hz 20
```

Terminal thứ hai (source ROS 2 và workspace tương ứng):

```bash
source /opt/ros/jazzy/setup.bash
source ~/ros2_ws/install/setup.bash
ros2 topic info /usv/env_state -v
ros2 topic info /usv/camera_mount_state -v
ros2 topic echo /usv/env_state --once
ros2 topic hz /usv/env_state
```

Cổng giao tiếp:

| Topic | Kiểu message | Hướng | Nội dung |
| --- | --- | --- | --- |
| `/usv/env_state` | `usv_interfaces/msg/EnvironmentState` | AI → GNC | Timestamp, trạng thái, danh sách đối tượng, đường biên nước, tính hợp lệ |
| `/usv/camera_mount_state` | `usv_interfaces/msg/MountPoseState` | GNC → AI | Timestamp, pitch, roll, pan và trạng thái quay servo |

Mỗi `DetectedObject` chứa `class_id`, `confidence`, `track_id`, `norm_x_error`, `x_m`, `y_m`, `range_valid`, `invalid_reason`, `width_plane_m`, `size_valid`. Mặt nạ nhị phân hiện chưa tách riêng bờ và vật cản nổi: contour xuất dưới dạng đường biên hở. Lớp ROS `PERSON` và cờ `person_alert` tồn tại trong hợp đồng dữ liệu nhưng model ba lớp hiện tại **không nhận diện người**; node báo DEGRADED khi model thiếu lớp này.

Các đối tượng COAST không được gửi làm quan sát mới. Tọa độ chưa hiệu chuẩn, mount quá hạn, frame quá hạn hoặc phép chiếu không hợp lệ không được sử dụng để điều hướng. Phần điều khiển thực hiện xoay pan, cộng offset và chuyển sang odom/map; không bù pitch/roll lần hai.

Chỉ chạy thử với động cơ đã ngắt nguồn, bảo đảm cùng nguồn clock ROS. Mục tiêu phát bản tin ≥10 Hz cần đo khi chạy đầy đủ các node; không phải tốc độ đã được xác thực.

Chi tiết: [README_ROS2.md](ros2_usv_ai/README_ROS2.md).

## 8. Kiểm thử, huấn luyện và export

Kiểm thử logic không yêu cầu ROS 2 thật hay camera:

```bash
python -m unittest discover -s tests -v
```

Bộ kiểm thử dùng dữ liệu/mô hình giả lập để kiểm tra hợp đồng, không thay thế đánh giá trên thiết bị hoặc trên mặt nước.

Notebook `train.ipynb` mô tả huấn luyện YOLO26n/YOLO26s với Water Trash Dataset v3 trên Google Colab. Cần dữ liệu riêng và thiết lập đường dẫn Google Drive theo notebook. Không đưa API key vào lịch sử Git; lưu key Roboflow bằng Colab Secrets hoặc biến môi trường. Dataset không được đóng gói trong repository.

Các model YOLO đã export sẵn, không cần chạy export để suy luận thông thường. Nếu cần chuyển đổi lại trọng số trên môi trường hỗ trợ Ultralytics:

```bash
python -m pip install ultralytics onnx onnxslim
python export_pi5.py --weights best.pt --out-dir models --sizes 640 416
```

Chỉ thư mục NCNN 640 có sẵn trong bản repository được đối chiếu. NCNN 416 là lựa chọn bổ sung cần xuất và đánh giá lại. Không ghi đè model đã chạy tốt nếu chưa sao lưu.

## 9. Xử lý lỗi nhanh

| Hiện tượng | Hướng xử lý |
| --- | --- |
| Không có `rpicam-vid` | Kiểm tra driver và ứng dụng libcamera/rpicam theo mục 4.2 |
| OpenCV không đọc được camera CSI | Chọn `--source picam` thay vì tự sửa backend |
| Lỗi Qt/XCB khi dùng SSH | Chạy trong phiên desktop/XRDP hoặc dùng `--no-display` |
| Không tìm thấy thư viện Python | Kiểm tra `python --version`, kích hoạt đúng venv và cài requirements |
| Camera bị chiếm dụng | Dừng chương trình đang mở camera trước khi chạy chương trình khác |
| ROS không nhận message | Source đúng workspace và kiểm tra cả bốn message bằng `--check-interfaces` |
| `range_valid: false` | Kiểm tra pitch đã hiệu chuẩn, mount state, tuổi frame và `invalid_reason` |
| Sai lệch khoảng cách | Đo lại chiều cao camera, pitch, góc lắp và kiểm thử với vật mẫu thực tế |

## 10. Tài liệu và nguồn tham khảo

- [Huong_dan_Robot_Trash_Pi5.txt](Huong_dan_Robot_Trash_Pi5.txt): quy trình cài đặt Pi đã được thử nghiệm trước đây; phần sửa code thủ công chỉ dành cho phiên bản cũ.
- [ALGORITHMS_AND_CONTROL.md](ALGORITHMS_AND_CONTROL.md): mô tả thuật toán.
- [ros2_usv_ai/README_ROS2.md](ros2_usv_ai/README_ROS2.md): tích hợp ROS 2.
- [Ultralytics YOLO](https://docs.ultralytics.com/) và [điều khoản giấy phép](https://www.ultralytics.com/license).
- [Water Trash Dataset v3](https://universe.roboflow.com/ivan-sijuk/water-trash-jqfcd/dataset/3).
- [DDRNet for marine segmentation — Chenghao-Tan](https://github.com/Chenghao-Tan/DDRNet).
- [Boat-Obstacle-Avoidance](https://github.com/Chenghao-Tan/Boat-Obstacle-Avoidance).
- [Trọng số DDRNet gốc mIoU_0.9042.pth](https://github.com/Chenghao-Tan/DDRNet/blob/master/mIoU_0.9042.pth): mIoU 0,9042 là kết quả do tác giả nguồn công bố trên MaSTr1325, không phải kết quả kiểm thử độc lập của đồ án này tại kích thước 384 × 256.
- [Raspberry Pi camera software](https://www.raspberrypi.com/documentation/computers/camera_software.html).
- [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/).

## 11. Giấy phép và phạm vi sử dụng

Giấy phép đề xuất cho phần mã nguồn do chủ sở hữu dự án có quyền cấp phép là **GNU Affero General Public License v3.0** (xem [LICENSE](LICENSE)). Chủ sở hữu cần xác nhận quyền đối với mã nguồn và các đóng góp trước khi công bố theo giấy phép này.

- YOLO và các trọng số xuất từ Ultralytics chịu điều khoản giấy phép Ultralytics; metadata NCNN trong repository ghi AGPL-3.0. Tuân thủ các điều kiện của giấy phép áp dụng, bao gồm nghĩa vụ cung cấp mã nguồn khi cần.
- Giấy phép trong repository không tự cấp quyền sử dụng, chuyển đổi hay phân phối các tài sản của bên thứ ba. Quyền phân phối trọng số DDRNet từ Chenghao-Tan và các bộ dữ liệu phải được xác minh riêng; nếu chưa có quyền, không phân phối lại chúng.
- Thư viện, model và dữ liệu của bên thứ ba vẫn chịu điều khoản riêng tương ứng.
- Đây là hệ thống phục vụ nghiên cứu và thử nghiệm đồ án, chưa phải hệ thống điều hướng hoặc an toàn đã được chứng nhận.

