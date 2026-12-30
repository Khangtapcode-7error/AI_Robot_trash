# Thuật toán nhận thức môi trường USV

Tài liệu kỹ thuật của AI Robot Trash, phần Camera AI. Cài đặt và chạy chương trình xem [README.md](README.md); tích hợp và kiểm thử với bộ điều khiển xem [README_ROS2.md](ros2_usv_ai/README_ROS2.md).

**Phạm vi:** dự án thu ảnh, nhận diện rác, theo dõi đối tượng, ước lượng tọa độ trên mặt nước, phân vùng nước/bờ và cung cấp dữ liệu môi trường qua ROS 2. Không chứa thuật toán điều khiển động cơ, PID, FSM, PWM, UART, điều khiển pan-tilt hay lập kế hoạch đường đi. Bộ GNC của Kiên sử dụng dữ liệu AI để ra quyết định chuyển động.

## 1. Kiến trúc xử lý

```mermaid
flowchart TD
    A["Camera CSI / USB / video"] --> B["YOLO26n: bbox, nhãn, confidence"]
    A --> C["DDRNet23s: water mask"]
    M["Nội tại camera và góc lắp; mount state (ROS 2)"] --> D["Chiếu tia xuống mặt nước"]
    C --> D
    B --> E["Tracker 2 tầng"]
    E --> D
    D --> F["USVEnvPipeline: tọa độ FLU, trạng thái và cờ hợp lệ"]
    C --> F
    F --> G["Node ROS 2: /usv/env_state"]
    G --> H["GNC của Kiên (ngoài repository)"]
```

Hai chương trình thử độc lập:

- [run_trash_robot.py](run_trash_robot.py): chạy detector, ước lượng khoảng cách, tracker, phân vùng nước, hiển thị nếu cần; mặc định sử dụng phương pháp hybrid.
- [usv_env_pipeline.py](usv_env_pipeline.py): pipeline dữ liệu môi trường, dùng phép chiếu mặt phẳng và quy ước FLU tương ứng ROS 2, có thể thử không cần ROS.

Node [usv_ai_node.py](ros2_usv_ai/usv_ai_node.py) sử dụng USVEnvPipeline. Các bước segmentation và detection được gọi tuần tự trong pipeline của một frame; luồng capture và callback mount riêng giúp giảm độ trễ.

## 2. Nhận diện đối tượng — YOLO26n

Mô hình v3 đang có trong repository gồm 3 lớp (theo metadata NCNN):

| ID YOLO | Nhãn | Kích thước tham chiếu W × H (m) |
| --- | --- | --- |
| 0 | bottle | 0,065 × 0,210 |
| 1 | bottle_cap | 0,030 × 0,030 |
| 2 | can | 0,066 × 0,122 |

Kích thước trên chỉ là giả thiết cho phương pháp pinhole, không phải kích thước đo được của từng vật.

Luồng xử lý NCNN/ONNX: letterbox về kích thước mạng, chuyển BGR sang RGB, chuẩn hóa pixel, suy luận, giải mã bounding box và lọc bằng confidence/NMS khi đầu ra yêu cầu NMS; ánh xạ bbox về ảnh gốc. Trình chạy đọc tên lớp từ metadata nếu có.

| Tham số | Giá trị hiện tại trong config.yaml |
| --- | --- |
| Kích thước đầu vào YOLO | 640 × 640 |
| Backend ưu tiên Pi 5 (ARM) | NCNN 640 |
| Backend ưu tiên PC (x86) | ONNX 640 |
| Ngưỡng confidence cao | 0,45 |
| Ngưỡng IoU NMS | 0,45 |
| Ngưỡng confidence thấp của tracker | 0,12 |
| Số thread YOLO | 2 |
| Water ROI zoom / quét bổ sung | Tắt mặc định |

Có thể chọn model khác qua tham số chương trình. NCNN 416 là lựa chọn sau khi export, chưa có trọng số 416 trong repository hiện tại. PyTorch/Ultralytics chỉ cần nếu chạy trực tiếp .pt hoặc huấn luyện/export. Không khẳng định FPS dựa trên riêng thời gian suy luận.

## 3. Hình học camera và tính khoảng cách

Thực hiện trong [distance_estimator.py](distance_estimator.py). Giả sử điểm quan sát nằm trên mặt phẳng nước, biết độ cao camera và hướng lắp. Quy ước nội bộ: X sang phải, Y hướng xuống, Z tiến. Không đồng nhất các trục này với FLU ROS.

### 3.1. Nội tại camera

Với tiêu cự pixel fx, fy và tâm quang học cx, cy:

$$
K=\begin{bmatrix}f_x&0&c_x\\0&f_y&c_y\\0&0&1\end{bmatrix},\quad
x_n=\frac{u-c_x}{f_x},\quad y_n=\frac{v-c_y}{f_y}
$$

Nếu hệ số méo khác 0, code dùng `cv2.undistortPoints` để tính tia chuẩn hóa. Khi chưa có hiệu chuẩn, fx được ước lượng từ HFOV:

$$
f_x=\frac{W}{2\tan(FOV_h/2)},\quad f_y\approx f_x,\quad c_x=W/2,\quad c_y=H_{img}/2
$$

Tham số nội tại được scale theo chiều rộng/cao của frame thực tế; công thức scale không thay thế việc hiệu chuẩn lại nếu chế độ cảm biến, crop hoặc quang học thay đổi.

### 3.2. Giao tia với mặt phẳng nước (ground_plane)

Lấy điểm đáy giữa bbox: $u_b=(u_{min}+u_{max})/2$, $v_b=v_{max}$. Điểm này là xấp xỉ tiếp xúc với mặt nước, có thể sai nếu bị che, chìm một phần hoặc bbox sai.

Xoay tia chuẩn hóa theo roll $\gamma$, rồi pitch $\theta$ (pitch dương hướng xuống):

$$
a=x_n\cos\gamma-y_n\sin\gamma,\qquad b=x_n\sin\gamma+y_n\cos\gamma
$$

$$
r_x=a,\quad r_y=b\cos\theta+\sin\theta,\quad r_z=-b\sin\theta+\cos\theta
$$

Với độ cao tâm quang học $h_c$:

$$
\phi=\operatorname{atan2}(r_y,r_z),\qquad t=\frac{h_c}{r_y}
$$

Phép chiếu ROS FLU tại vị trí camera, đã bù roll/pitch, chưa xoay pan:

$$
x_m=t r_z,\qquad y_m=-t r_x
$$

X tiến, Y trái. Từ chối tia không hướng xuống/tiến, góc hạ nhỏ hơn 1,5°, hoặc X tiến ngoài khoảng (0; 12] m theo cấu hình hiện tại.

Riêng chế độ demo ground_plane/hybrid sử dụng hệ X phải, Z tiến và trừ offset camera: $X=t r_x-d_x$, $Z=t r_z-d_z$ (code kiểm tra giới hạn và chặn Z tối thiểu). Config hiện có $d_x=0$, $d_z=0{,}15$ m. **Pipeline ROS không áp dụng các offset này.**

Khoảng cách ngang và góc hướng trong hệ demo:

$$
D=\sqrt{X^2+Z^2},\qquad \psi=\operatorname{atan2}(X,Z)
$$

### 3.3. Phép đo theo kích thước vật (pinhole)

Với kích thước thật tham chiếu $W_r,H_r$ và bbox rộng/cao $w_b,h_b$ pixel, mặc định dùng trung bình hình học:

$$
Z_c=\frac{\sqrt{f_x f_y}\sqrt{W_r H_r}}{\max(1,\sqrt{w_b h_b})}
$$

Sau đó xoay tia tâm bbox sang hệ ngang và tính X, Z theo độ sâu ước lượng. Code còn hỗ trợ width, height, short_side, long_side. Với chế độ pinhole thuần không trừ offset Z.

Trung bình hình học giảm ảnh hưởng khi chiều rộng và chiều cao đổi chỗ, nhưng không bất biến với mọi góc nhìn, vật biến dạng hoặc bị chìm. Thích hợp kiểm tra demo; không dùng thay thế tọa độ mặt nước hợp lệ cho GNC.

### 3.4. Hòa trộn hai phương pháp (hybrid)

Nếu cả hai phép đo hợp lệ, tính trọng số theo góc hạ:

$$
\alpha=\operatorname{clip}\left(\frac{\phi-1.5^\circ}{8^\circ-1.5^\circ},0,1\right),\qquad w_p=0.35+0.50\alpha
$$

$$
(X,Z)=w_p(X_p,Z_p)+(1-w_p)(X_s,Z_s)
$$

Trong vùng góc hạ dưới 8°, nếu hai độ sâu chênh nhau hơn 2,5 lần, code giảm một nửa trọng số mặt phẳng. Nếu chỉ một phép đo hợp lệ, dùng phép đo đó. Đây là chế độ mặc định của demo, **không phải quy tắc xuất tọa độ ROS 2**.

### 3.5. Sai số và hiệu chuẩn

Khi roll bằng 0, độ nhạy khoảng cách tiến với sai số điểm ảnh theo phương đứng, bỏ qua méo ống kính, xấp xỉ:

$$
\left|\frac{\partial Z}{\partial v}\right|=\frac{h_c}{f_y(r_y)^2}
$$

Khi nhìn gần chân trời, $r_y$ nhỏ nên sai số tăng nhanh. Không thể cam kết sai số ±5% chỉ từ công thức.

Trong config hiện tại: camera 640 × 480, HFOV 66°, cao 0,163 m, pitch 25° tạm thời, roll 0°, nội tại chưa có giá trị đo và `pitch_calibrated: false`. Phải đo lại chiều cao sau khi lắp lên thuyền, hiệu chuẩn nội tại, pitch và kiểm nghiệm với mốc khoảng cách thực.

`calibrate_camera.py` chạy riêng, lưu YAML; chương trình chính và ROS node không tự hiệu chuẩn. Công thức hiệu chuẩn pitch khi chọn điểm ở gần trung tâm, camera đứng yên và biết khoảng cách ngang D:

$$
\theta=\operatorname{atan2}(h_c,D)-\arctan\left(\frac{v_b-c_y}{f_y}\right)
$$

Code pitch dùng trực tiếp v pixel, không khử méo điểm click; giữ mốc gần trục giữa và kiểm tra nhiều khoảng cách. Xem [README.md](README.md) để chạy lệnh chessboard/pitch.

## 4. Theo dõi đối tượng

Tracker tự cài đặt theo ý tưởng ghép cặp hai tầng của ByteTrack (không sử dụng nguyên thư viện ByteTrack):

1. Dự đoán vị trí bbox bằng vận tốc pixel; ghép cùng lớp dựa trên IoU và khoảng cách tâm.
2. Ghép các phát hiện confidence ≥ 0,45 trước; cứu track chưa khớp bằng nhóm 0,12 ≤ confidence < 0,45.
3. Phát hiện low-conf có phép đo hợp lệ có thể tạo track sau 3 lần khớp xác nhận. Confidence giữ nguyên, không được tăng giả tạo.
4. Track bị hụt có thể được duy trì tối đa 15 frame, coasting tối đa 10 frame sau ít nhất 2 lần đo.

Kalman 2D (trạng thái $[X,Z,\dot X,\dot Z]^T$) là tính năng tùy chọn có trong code. Cấu hình ROS hiện tại dùng `use_kalman: false`, `ema_alpha: 1.0`, nên giữ ID nhưng không làm mượt tọa độ thêm trước khi GNC xử lý. Dự đoán COAST chỉ phục vụ nội bộ/demo; adapter ROS loại bỏ hoàn toàn COAST khỏi mảng objects. Track ID không phải định danh toàn cục.

## 5. Phân vùng mặt nước — DDRNet23s

Thực hiện trong [water_segmentation.py](water_segmentation.py) bằng ONNX Runtime CPU. Mô hình `models/ddrnet23s_water_384x256.onnx` nhận ảnh 384 × 256.

- Resize, BGR → RGB, chuẩn hóa min-max, chạy ONNX. Chế độ `ddrnet_obstacle` diễn giải đầu ra xác suất bờ / vùng không phải nước; ngưỡng 0,85.
- Lọc vùng liên thông nhỏ hơn 0,4% (và ngưỡng pixel tối thiểu); sử dụng vị trí và diện tích thành phần để giảm nhiễu phản chiếu. Đây là heuristic, có thể bỏ sót vật cản nhỏ.
- Lấy phần bù clean_shore thành water mask, cắt trời bằng đường chân trời bù pitch/roll, loại vùng nước quá nhỏ. Tỷ lệ nước được tính trên vùng phía dưới chân trời; dưới 0,05 thì mask không hợp lệ.
- Kiểm tra bbox có thuộc vùng nước qua nhiều điểm và vùng lân cận, dung sai cấu hình 8 px. Không vượt qua kiểm tra thì `OUT_OF_WATER`.
- Quét mặc định 18 cột từ vùng dưới ảnh tìm biên nước → bờ; chiếu các điểm hợp lệ về FLU. Số điểm thực có thể ít hơn 18, thậm chí không có.
- Demo có thể dùng lại mask ở frame xen kẽ; ROS node bắt buộc chạy segmentation từng frame, không đóng stamp mới lên contour cũ.

Model nhị phân không phân biệt đầy đủ bờ và mọi loại vật cản nổi. Node chỉ xuất một contour mở loại CONTOUR_SHORE khi mask hợp lệ và có ít nhất 2 điểm. Không tự lập bản đồ free-space, điều khiển né bờ hoặc đảm bảo không va chạm.

Nguồn mô hình: [DDRNet](https://github.com/Chenghao-Tan/DDRNet), [Boat-Obstacle-Avoidance](https://github.com/Chenghao-Tan/Boat-Obstacle-Avoidance). mIoU 0,9042 là kết quả nguồn công bố, không phải kết quả kiểm thử độc lập mô hình ONNX 384 × 256 của dự án. Xem README về quyền sử dụng/phân phối.

## 6. Dữ liệu gửi sang GNC (ROS 2)

Node nhận `/usv/camera_mount_state` (MountPoseState) và phát `/usv/env_state` (EnvironmentState). Đọc kiểu và thứ tự trường chính xác từ gói usv_interfaces chuẩn của Kiên; bản .msg trong repo là dự thảo.

| Nhóm trường | Ý nghĩa |
| --- | --- |
| header.stamp, header.frame_id | Thời gian phần mềm khi đọc frame trước suy luận; camera_link |
| system_status | 0 READY, 1 RUNNING, 2 DEGRADED, 3 FAULT |
| person_alert | Có phát hiện người đạt ngưỡng, độc lập với range/mask nếu model hỗ trợ |
| objects[] | class_id, confidence, track_id, norm_x_error, x_m, y_m, range_valid, invalid_reason, width_plane_m, size_valid |
| shoreline_contours[] | Kiểu contour, closed, danh sách điểm x/y/z; z=0 theo hợp đồng dữ liệu 2D |
| mask_valid | Cờ hợp lệ của mặt nạ; không đồng nghĩa chắc chắn an toàn |

ID lớp bản tin khác ID YOLO: 0 TRASH, 1 OBSTACLE, 2 PERSON. Chai, nắp, lon đều ánh xạ thành TRASH.

Sai số lệch tâm (dương khi trái):

$$
e_x=\operatorname{clip}\left(\frac{W/2-u_c}{W/2},-1,1\right)
$$

Chiếu hai góc đáy bbox về mặt nước để ước lượng $width_{plane}=\lVert P_L-P_R\rVert_2$. Size không hợp lệ khi range không hợp lệ, phép chiếu lỗi hoặc bbox bị cắt hai bên. Với TRASH có range_valid và size_valid, nếu bề rộng > 0,18 m thì gán OBSTACLE. Đây là bề rộng hình chiếu, không phải phép đo kích thước 3D chính xác.

### Điều kiện hợp lệ

| invalid_reason | Ý nghĩa |
| --- | --- |
| COAST | Dự đoán mất dấu; không đưa vào bản tin ROS |
| MOUNT_STALE | Thiếu dữ liệu mount đồng bộ/hết hạn |
| PAN_MOVING | Pan đang di chuyển |
| BBOX_CLIP | Đáy bbox nằm gần mép dưới ảnh (5 px) |
| ABOVE_HORIZON | Không tìm được giao điểm hợp lệ, kể cả ngoài giới hạn chiếu |
| MASK_INVALID | Phân vùng nước không hợp lệ |
| OUT_OF_WATER | Vật không đạt kiểm tra thuộc vùng nước |
| GEOMETRY_UNVERIFIED | Adapter ROS chặn hình học chưa hiệu chuẩn |

Consumer phải dùng range_valid, size_valid và mask_valid; không suy diễn tọa độ 0 hoặc tọa độ kèm cờ false là vị trí hợp lệ.

### Phân công hệ tọa độ và đồng bộ

- AI cộng pitch/roll tĩnh và động theo cấu hình/gói mount; xuất tọa độ FLU đã bù nghiêng tại camera, chưa xoay pan và chưa cộng offset camera của GNC.
- GNC của Kiên xử lý pan, offset camera và chuyển sang odom/map; không bù pitch/roll lần hai.
- Node giữ frame mới nhất, dùng mount gần nhất không muộn hơn capture, ngưỡng thời gian mount 0,30 s. Tọa độ frame quá 0,35 s bị loại. Stamp là thời điểm đọc frame, không phải stamp phần cứng tại phơi sáng.
- Timer mặc định mục tiêu 20 Hz, ngưỡng DEGRADED FPS 10 Hz; thông lượng thực tế cần đo trên Pi 5 với cả hệ thống.

## 7. Giới hạn và kiểm chứng trên robot

- Model v3 hiện tại chưa có person. Node cảnh báo và đánh DEGRADED; person_alert không thể coi là cơ chế an toàn người.
- Cấu hình chưa xác nhận hiệu chuẩn pitch gây DEGRADED và vô hiệu dữ liệu hình học (trừ tùy chọn dành riêng cho thử bàn). Không dùng các tùy chọn bỏ qua kiểm tra khi chạy tàu thật.
- Chưa có bằng chứng FPS toàn hệ thống, sai số định vị trên mặt nước hoặc độ tương thích ROS với gói chuẩn của Kiên trên robot thật.
- Cần thử logic bằng `python -m unittest discover -s tests -v`, đo tọa độ trái/phải và khoảng cách tại nhiều mốc, so khớp message, kiểm thử mount stale/pan moving/clip và đo `ros2 topic hz /usv/env_state`. Thử tích hợp ban đầu khi actuator ngắt.
- Hướng dẫn cụ thể về các bước chạy, hiệu chuẩn, export và tích hợp: [README.md](README.md) và [README_ROS2.md](ros2_usv_ai/README_ROS2.md).
