# Thuật toán Tính khoảng cách Rác, Điều khiển Robot & Triển khai Raspberry Pi 5

Tài liệu này trình bày đầy đủ **cơ sở toán học, thuật toán thị giác máy tính (Monocular 3D), bộ điều khiển chuyển động (Visual Servoing + PID + FSM)** và **quy trình chuyển đổi mô hình `best.pt` (YOLO26n)** để tích hợp chạy thời gian thực trên **Raspberry Pi 5** trong dự án `robot_trash`.

---

## 1. Tổng quan Kiến trúc Hệ thống

Mô hình `best.pt` đã huấn luyện từ **YOLO26n** trên bộ dữ liệu *Water Trash v3* nhận diện 3 lớp rác chính:

| Class ID | Tên lớp | Kích thước tham chiếu ($W_{\text{real}} \times H_{\text{real}}$) | Kích thước tương đương $S_{\text{eq}} = \sqrt{W \cdot H}$ |
| :---: | :--- | :---: | :---: |
| `0` | `bottle` (Chai nhựa 500 ml) | $0.065\text{ m} \times 0.210\text{ m}$ | $0.1168\text{ m}$ |
| `1` | `bottle_cap` (Nắp chai) | $0.030\text{ m} \times 0.030\text{ m}$ | $0.0300\text{ m}$ |
| `2` | `can` (Lon nước 330 ml) | $0.066\text{ m} \times 0.122\text{ m}$ | $0.0897\text{ m}$ |

### Sơ đồ luồng xử lý toàn hệ thống

```mermaid
flowchart LR
    A["Camera<br/>(Pi Cam / USB)"] --> B["YOLO26n<br/>(NCNN / ONNX / PT)"]
    B --> C["Ước lượng 3D<br/>(Ground Plane + Pinhole Hybrid)"]
    C --> D["Multi-Object Tracker<br/>+ Kalman 2D (X, Z)"]
    D --> E["Khóa mục tiêu<br/>(Hysteresis Cost)"]
    E --> F["FSM + Dual PID<br/>(v, omega)"]
    F --> G["Động học Vi sai<br/>(PWM Trái / Phải)"]
    G --> H["Phần cứng<br/>(UART -> ESP32/Arduino<br/>hoặc GPIO Pi 5)"]
```

### Bảng Ký hiệu Toán học Tra cứu nhanh

| Ký hiệu | Ý nghĩa dễ hiểu | Đơn vị / Mặc định |
| :---: | :--- | :---: |
| $f_x, f_y, c_x, c_y$ | Tiêu cự và tâm quang học của camera | pixel (`px`) |
| $H, \theta, d_z$ | Độ cao camera, góc chúi xuống mặt nước và khoảng lệch tới miệng thu | $0{,}45\text{ m};\; 25^\circ;\; 0{,}15\text{ m}$ |
| $X_w, Z_w$ | Vị trí rác trong hệ Robot: lệch ngang (+ phải, − trái) và khoảng cách tiến | mét (`m`) |
| $D, \psi$ | Khoảng cách đường chim bay và góc lệch phương vị từ mũi robot tới rác | `m` và độ (`°`) |
| $v, \omega, L$ | Vận tốc tiến, vận tốc quay và khoảng cách 2 bánh/chân vịt | `m/s`, `rad/s`, $L=0{,}36\text{ m}$ |

### Quy ước Hệ tọa độ

1. **Hệ tọa độ Camera $(X_c, Y_c, Z_c)$** (chuẩn OpenCV):
   - $+X_c$: sang phải khung hình
   - $+Y_c$: hướng xuống dưới khung hình
   - $+Z_c$: hướng dọc theo trục quang ống kính về phía trước
2. **Hệ tọa độ Robot $(X_w, Y_w, Z_w)$**:
   - $+X_w$: lệch ngang sang phải so với trục giữa robot ($\text{m}$)
   - $+Y_w$: hướng thẳng đứng xuống mặt nước / mặt đất (mặt phẳng rác nằm tại $Y_w = H$)
   - $+Z_w$: khoảng cách tiến thẳng về phía trước tính từ **miệng thu rác (intake)** của robot ($\text{m}$)
3. **Tọa độ cực tới mục tiêu**:
   - Khoảng cách Euclid trên mặt phẳng: $D = \sqrt{X_w^2 + Z_w^2}$
   - Góc lệch phương vị (bearing angle): $\psi = \operatorname{atan2}(X_w, Z_w)$ (quy ước $\psi > 0$: rác ở **bên phải**; $\psi < 0$: rác ở **bên trái**).

---

## 2. Thuật toán & Công thức Tính khoảng cách đến Rác

Vì robot sử dụng **camera đơn (Monocular Camera)** để gọn nhẹ và tiết kiệm chi phí trên Raspberry Pi 5, hệ thống kết hợp **2 phương pháp hình học bổ trợ nhau** cùng **bộ lọc Kalman 2D** (cài đặt trong [`distance_estimator.py`](distance_estimator.py)).

### 2.1. Bước 0: Mô hình Camera Lỗ kim (Pinhole) & Chuẩn hóa Tia nhìn

Với ma trận nội tại camera $K = \begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \\ 0 & 0 & 1 \end{bmatrix}$:

- Nếu chưa hiệu chuẩn bàn cờ, tiêu cự pixel được ước lượng từ góc nhìn ngang $\text{FOV}_h$ và chiều rộng ảnh $W$:

$$f_x = \frac{W}{2 \tan(\text{FOV}_h / 2)}, \qquad f_y \approx f_x, \qquad c_x = \frac{W}{2}, \qquad c_y = \frac{H_{\text{img}}}{2}$$

- Mỗi điểm ảnh $(u, v)$ được chuyển về **tia chuẩn hóa (normalized camera ray)** $\mathbf{r}_c = [x_n, y_n, 1]^T$:

$$x_n = \frac{u - c_x}{f_x}, \qquad y_n = \frac{v - c_y}{f_y}$$

*(Nếu đã hiệu chuẩn méo ống kính $[k_1, k_2, p_1, p_2, k_3]$, hệ thống gọi `cv2.undistortPoints` để thu được $(x_n, y_n)$ không méo trước khi tính toán.)*

---

### 2.2. Phương pháp 1: Giao tuyến Tia 3D với Mặt phẳng Mặt nước / Mặt đất (`ground_plane`)

> **Đây là phương pháp chính xác và ổn định nhất cho robot thực tế**, vì chai/lon trôi trên mặt nước thường bị móp méo, chìm một phần hoặc xoay đủ hướng (làm thay đổi kích thước bounding box), nhưng **điểm đáy giữa của bounding box** luôn tiếp xúc mặt phẳng nước/đất tại $Y_w = H$.

Giả sử camera gắn ở độ cao $H$ (mét) so với mặt nước/mặt sàn, chúi xuống góc **pitch** $\theta > 0$, góc nghiêng ngang **roll** $\gamma$ (thường $\gamma \approx 0$ hoặc đọc động từ cảm biến IMU để chống sóng).

1. **Lấy điểm đáy giữa bounding box** $[x_1, y_1, x_2, y_2]$:

$$u_b = \frac{x_1 + x_2}{2}, \qquad v_b = y_2$$

2. **Chuyển vector tia $\mathbf{r}_c = [x_n, y_n, 1]^T$ sang hệ Robot ngang** bằng phép xoay khử roll $\gamma$ rồi xoay pitch $\theta$:

$$\begin{aligned}
x_1 &= x_n \cos\gamma - y_n \sin\gamma \\
y_1 &= x_n \sin\gamma + y_n \cos\gamma
\end{aligned}$$

$$\mathbf{r}_w = \begin{bmatrix} r_{wx} \\ r_{wy} \\ r_{wz} \end{bmatrix} = \begin{bmatrix} 1 & 0 & 0 \\ 0 & \cos\theta & \sin\theta \\ 0 & -\sin\theta & \cos\theta \end{bmatrix} \begin{bmatrix} x_1 \\ y_1 \\ 1 \end{bmatrix} = \begin{bmatrix} x_1 \\ y_1 \cos\theta + \sin\theta \\ -y_1 \sin\theta + \cos\theta \end{bmatrix}$$

3. **Giao điểm của tia $\mathbf{P}_w(t) = t \cdot \mathbf{r}_w$ với mặt phẳng rác $Y_w = H$** (điều kiện tia nằm dưới đường chân trời: $r_{wy} > 0$, góc hạ $\phi = \operatorname{atan2}(r_{wy}, r_{wz}) \ge \phi_{\min}$):

$$t = \frac{H}{r_{wy}} = \frac{H}{y_1 \cos\theta + \sin\theta}$$

4. **Tọa độ chính xác trên mặt phẳng robot** (trừ khoảng lệch lắp đặt camera $(d_x, d_z)$ so với miệng thu rác):

$$Z_{\text{plane}} = t \cdot r_{wz} - d_z = H \cdot \frac{\cos\theta - y_1 \sin\theta}{\sin\theta + y_1 \cos\theta} - d_z = \frac{H}{\tan(\theta + \arctan y_1)} - d_z$$

$$X_{\text{plane}} = t \cdot r_{wx} - d_x = \frac{H \cdot x_1}{y_1 \cos\theta + \sin\theta} - d_x$$

> **Lưu ý quan trọng về phép chiếu ngang $X_{\text{plane}}$:** Công thức dùng trực tiếp $t = H / r_{wy}$ cho giá trị $X_{\text{plane}}$ **chính xác tuyệt đối** ở mọi góc chúi $\theta$ (khắc phục sai số $1/\cos\theta$ của công thức xấp xỉ $X \approx Z \cdot x_n$ khi camera nghiêng mạnh).

#### Phân tích Độ nhạy Sai số (Error Sensitivity)

Lấy đạo hàm riêng của $Z_{\text{plane}}$ theo sai số 1 pixel theo trục đứng $v$ ($\Delta y_n = 1/f_y$):

$$\left|\frac{\partial Z_{\text{plane}}}{\partial v}\right| = \frac{H}{f_y (y_n \cos\theta + \sin\theta)^2} \approx \frac{Z^2 + H^2}{H \cdot f_y}$$

**Ý nghĩa thiết kế cơ khí:**
- Sai số khoảng cách tăng theo bình phương khoảng cách $Z^2$, nhưng **giảm tỷ lệ nghịch với độ cao lắp camera $H$**.
- Với $H = 0.45\text{ m}, f_y \approx 530\text{ px}$: tại $Z = 1.0\text{ m}$, sai số chỉ $\approx 0.5\text{ cm/pixel}$; tại $Z = 2.0\text{ m}$, sai số $\approx 1.8\text{ cm/pixel}$ — rất chính xác cho dẫn đường thu rác.
- Khi rác tiến gần ($Z < 1.5\text{ m}$), sai số giảm cực nhanh về vài milimet!

#### Ví dụ tính số cụ thể 1 (Đo khoảng cách từ 1 khung bao YOLO thực tế)

Giả sử $H = 0{,}45\text{ m}$, $\theta = 25^\circ$, $d_z = 0{,}15\text{ m}$, $f_x = f_y = 530\text{ px}$ trên ảnh $640 \times 480$. YOLO bắt được chai nhựa có điểm đáy giữa tại $(u_b = 426,\, v_b = 293)$:
- Tia chuẩn hóa: $x_n = (426 - 320)/530 = +0{,}20$; $y_n = (293 - 240)/530 = +0{,}10 \implies \alpha_y = \arctan(0{,}10) = 5{,}71^\circ$.
- Góc hạ toàn phần: $\varphi = 25^\circ + 5{,}71^\circ = 30{,}71^\circ \implies Z_{\text{plane}} = 0{,}45 / \tan(30{,}71^\circ) - 0{,}15 = \mathbf{0{,}61\text{ m}}$.
- Lệch ngang: $X_{\text{plane}} = (0{,}45 \times 0{,}20) / (0{,}10\cos 25^\circ + \sin 25^\circ) = \mathbf{+0{,}18\text{ m}}$ (lệch phải 18 cm).
- Kết quả: khoảng cách Euclid $D = \mathbf{0{,}63\text{ m}}$, góc lệch hướng $\psi = \operatorname{atan2}(0{,}18;\, 0{,}61) = \mathbf{+16{,}1^\circ}$ ($+0{,}281\text{ rad}$).

---

### 2.3. Phương pháp 2: Tam giác đồng dạng qua Kích thước Vật thể (`pinhole`)

Dùng khi kiểm thử cầm tay trên webcam PC (chưa lắp cố định trên robot) hoặc làm nguồn kiểm chứng / dự phòng khi vật thể ở gần đường chân trời.

Với vật thể nổi như chai nhựa (`bottle`) hoặc lon (`can`), vật có thể nằm ngang hoặc đứng thẳng. Nếu chỉ dùng bề rộng $w_{\text{px}}$ sẽ sai số lớn khi vật xoay $90^\circ$. Vì vậy hệ thống sử dụng **trung bình hình học bất biến góc xoay (Rotation-Invariant Geometric Mean)**:

$$S_{\text{eq}} = \sqrt{W_{\text{real}} \cdot H_{\text{real}}}, \qquad s_{\text{px}} = \sqrt{w_{\text{px}} \cdot h_{\text{px}}}$$

$$Z_{\text{cam}} = \frac{\sqrt{f_x f_y} \cdot S_{\text{eq}}}{s_{\text{px}}}$$

*(Kiểm chứng: khi chai xoay từ đứng sang nằm ngang, $w_{\text{px}}$ và $h_{\text{px}}$ hoán đổi cho nhau nhưng tích $w_{\text{px}} \cdot h_{\text{px}}$ và $\sqrt{w_{\text{px}} \cdot h_{\text{px}}}$ **không đổi**.)*

Sau đó chiếu từ hệ camera sang hệ robot ngang qua tâm bounding box $(x_{nc}, y_{nc})$:

$$Z_{\text{size}} = Z_{\text{cam}} (\cos\theta - y_{nc}\sin\theta) - d_z, \qquad X_{\text{size}} = Z_{\text{cam}} \cdot x_{nc} - d_x$$

---

### 2.4. Phương pháp 3: Hòa trộn Thích ứng (`hybrid`) — Khuyên dùng trên Robot

Kết hợp điểm mạnh của cả hai phương pháp dựa trên góc hạ $\phi = \operatorname{atan2}(r_{wy}, r_{wz})$:

$$w_p(\phi) = w_{\text{far}} + (w_{\text{near}} - w_{\text{far}}) \cdot \operatorname{clip}\!\left(\frac{\phi - \phi_{\min}}{\phi_{\text{trans}} - \phi_{\min}},\, 0,\, 1\right)$$

$$Z_{\text{fused}} = w_p Z_{\text{plane}} + (1 - w_p) Z_{\text{size}}, \qquad X_{\text{fused}} = w_p X_{\text{plane}} + (1 - w_p) X_{\text{size}}$$

- Khi vật ở **gần và trung bình** ($\phi \ge 8^\circ$): $w_p = 0.85$ (tin tưởng mạnh vào hình học mặt phẳng, miễn nhiễm với chai bị bẹp/nghiêng).
- Khi vật ở **rất xa sát chân trời** ($\phi \to 1.5^\circ$): giảm $w_p \to 0.35$ để tránh khuếch đại nhiễu pixel của $\cot(\phi)$.
- Nếu vật nằm **trên đường chân trời** (ví dụ đang test cầm tay trên bàn): tự động chuyển dự phòng sang `pinhole`.

---

### 2.5. Theo dõi Đa mục tiêu (ByteTrack 2 tầng) & Dự đoán Quán tính Kalman 2D

Khi robot di chuyển nhanh, quay đầu hoặc bị rung sóng nước, YOLO có thể gặp 3 vấn đề: rung khung bao $\pm 2\text{–}4\text{ px}$, tụt độ tin cậy do nhòe chuyển động (*motion blur*), hoặc bỏ sót hẳn vài khung hình liên tiếp. Hệ thống giải quyết triệt để bằng **4 lớp bảo vệ tracking** trong [`distance_estimator.py`](distance_estimator.py) và [`robot_controller.py`](robot_controller.py):

1. **Dự đoán vận tốc khung bao (Pixel Motion Prediction):** Mỗi track ước lượng vận tốc dịch chuyển trên ảnh $(v_{x,\text{px}}, v_{y,\text{px}})$ để dự đoán trước vị trí khung bao kế tiếp trước khi ghép cặp — giúp bám dính ngay cả khi robot quay nhanh làm vật trượt ngang mạnh trên màn hình.
2. **Ghép cặp 2 tầng theo chuẩn ByteTrack:** Tầng 1 ghép với các phát hiện tin cậy cao ($\text{conf} \ge 0.30$); Tầng 2 cứu các track chưa khớp bằng nhóm độ tin cậy thấp ($0.12 \le \text{conf} < 0.30$) khi ảnh bị nhòe/lóa sóng (nhưng **chỉ tạo track mới từ Tầng 1** để không bao giờ phát sinh báo giả).
3. **Bộ lọc Kalman 2D & Dự đoán quán tính (Kalman Coasting):**
   - **Vector trạng thái:** $\mathbf{x}_k = [X,\, Z,\, \dot{X},\, \dot{Z}]^T$, **đo lường:** $\mathbf{z}_k = [X_{\text{meas}},\, Z_{\text{meas}}]^T$.
   - **Bước Dự đoán (Predict):**

$$\hat{\mathbf{x}}_{k|k-1} = F \hat{\mathbf{x}}_{k-1}, \qquad P_{k|k-1} = F P_{k-1} F^T + Q, \qquad F = \begin{bmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}$$

   - **Bước Cập nhật (Update — dạng Joseph ổn định số học):**

$$K_k = P_{k|k-1} H^T (H P_{k|k-1} H^T + R_k)^{-1}, \qquad \hat{\mathbf{x}}_k = \hat{\mathbf{x}}_{k|k-1} + K_k(\mathbf{z}_k - H \hat{\mathbf{x}}_{k|k-1})$$

$$P_k = (I - K_k H) P_{k|k-1} (I - K_k H)^T + K_k R_k K_k^T$$

   - Khi YOLO bỏ sót hoàn toàn vật thể trong tối đa **8 khung hình liên tiếp (~0,3 s)** (`max_coast_frames = 8`), hệ thống tiếp tục xuất tọa độ dự đoán quán tính từ Kalman (vẽ khung nét đứt vàng `[COAST]` trên HUD) và giảm nhẹ tốc độ tiến còn 70% để robot bám mượt mà **không bị thắng gấp giật cục**, đồng thời tự nối lại đúng `track_id` cũ khi vật xuất hiện lại (bộ nhớ giữ tối đa 15 frame).
4. **Chuyển pha tự động khi rác trượt vào điểm mù đáy ảnh:** Nếu mục tiêu đang khóa ở sát mũi ($Z \le 0.65\text{ m}, |\psi| \le 18^\circ$) chạm mép dưới ảnh ($y_2 \ge 0.88\,H_{\text{img}}$) rồi biến mất, robot lập tức chuyển sang `COLLECT` đẩy gọn vào miệng thu rác.

---

## 3. Thuật toán & Công thức Điều khiển Robot tới đúng Vị trí Rác

Toàn bộ bộ điều khiển được cài đặt trong [`robot_controller.py`](robot_controller.py), sử dụng kiến trúc **Visual Servoing vòng kín** gồm 4 tầng:

### 3.1. Chọn và Khóa Mục tiêu có Trễ (Target Locking with Hysteresis)

Khi trên mặt nước có nhiều mảnh rác, nếu chọn đơn thuần vật gần nhất theo từng frame, robot sẽ dễ bị "lưỡng lự" đánh lái qua lại giữa 2 mảnh rác cách đều nhau. Hệ thống tính hàm chi phí ưu tiên rác **gần và thẳng mũi**:

$$J(i) = D_i + 0.30 \cdot |\psi_i|$$

Robot giữ nguyên mục tiêu đang khóa (`locked_target_id`), và **chỉ chuyển mục tiêu mới** khi có vật khác tốt hơn rõ rệt một ngưỡng trễ $\Delta J_{\text{hyst}} = 0.25\text{ m}$:

$$J(\text{new}) + 0.25 < J(\text{current})$$

---

### 3.2. Máy Trạng thái Hữu hạn (FSM — Finite State Machine)

```mermaid
stateDiagram-v2
    [*] --> SEARCH
    SEARCH --> ALIGN : "Thấy rác & |psi| > 18 deg"
    SEARCH --> APPROACH : "Thấy rác & |psi| <= 18 deg"
    ALIGN --> APPROACH : "|psi| < 8 deg (Hysteresis)"
    APPROACH --> ALIGN : "|psi| > 18 deg"
    APPROACH --> COLLECT : "Z <= 0.35m & |psi| <= 18 deg"
    COLLECT --> SEARCH : "Hết thời gian đẩy 2.0s"
    ALIGN --> SEARCH : "Mất mục tiêu > 1.5s"
    APPROACH --> SEARCH : "Mất mục tiêu > 1.5s"
```

Mô tả từng trạng thái:

1. **`SEARCH` (Tuần tra đi quét 3 pha khi không còn rác):** Khi không còn rác quá $1{,}2\text{ s}$, robot tự chạy chu trình quét tự động 3 pha liên hoàn để tìm vùng rác mới:
   - *Pha A (`SCAN_360`, 4,5 s):* Quay quét $360^\circ$ tại chỗ ($\omega = \pm 0{,}55\text{ rad/s}$, `PWM L=+32, R=-32`) ưu tiên quay về phía mảnh rác kế tiếp đã ghi nhớ.
   - *Pha B (`PATROL_FWD`, 4,0 s):* Nếu xung quanh không có rác, tự động tiến thẳng chậm ($v = 0{,}45\,v_{\max}, \omega = 0$, `PWM L=+55, R=+55`) sang khu vực mặt nước/sàn mới trong khi camera vẫn quét 25–30 FPS.
   - *Pha C (`PATROL_ARC_R / PATROL_ARC_L`, 2,5 s):* Rẽ vòng cung đổi hướng (`PWM L=+59, R=+27` rồi luân phiên `L=+27, R=+59` giữa các chu kỳ theo quỹ đạo chữ S zic-zắc mở rộng, không chạy lặp vòng tại chỗ).
   - **Ngắt tức thì:** Ở bất kỳ pha nào, hễ camera phát hiện rác → ngắt ngay trong `< 1` khung hình, khóa rác gần nhất và chuyển sang `ALIGN` / `APPROACH`!
2. **`ALIGN` (Căn chỉnh hướng):** Khi góc lệch lớn ($|\psi| > 18^\circ$), đặt $v = 0$ và xoay tại chỗ bằng PID hướng cho đến khi $|\psi| < 8^\circ$. Dùng 2 ngưỡng $18^\circ / 8^\circ$ (Hysteresis) giúp tránh dao động bật/tắt trạng thái.
3. **`APPROACH` (Tiếp cận bám mục tiêu):** Vừa tiến về phía trước vừa chỉnh hướng mượt bằng PID kép để đưa mũi robot hướng chính tâm rác `#1` gần nhất.
4. **`COLLECT` (Thu gom — Xử lý điểm mù camera & chuyển tiếp sang rác kế tiếp):** Khi rác tiến vào khoảng $Z \le 0{,}35\text{ m}$ (hoặc chạm mép đáy ảnh $y_2 \ge 88\%$ rồi khuất), robot đẩy thẳng đều ($v = 0{,}45\,v_{\max}, \omega = 0$) trong $T_{\text{push}} = 2{,}0\text{ s}$ để xúc trọn rác. Ngay khi xúc xong, tăng bộ đếm `collected_count` và **lập tức khóa mảnh rác gần nhất kế tiếp** (`[Q2]`) trong khung hình mà không tốn thời gian dừng!
5. **`STOP` (An toàn):** Ngắt toàn bộ PWM về `0` khi dừng khẩn cấp hoặc thoát chương trình.

---

### 3.3. Bộ điều khiển PID kép (Dual PID) & Giảm tốc theo Góc lệch

#### a) PID Điều khiển Góc hướng (Heading PID)

Với sai số góc lệch $e_\psi = \psi$ (đặt $e_\psi = 0$ trong vùng chết $|\psi| < 2.5^\circ$ để chống rung lái):

$$\omega_{\text{cmd}}(k) = \operatorname{clip}\!\Big(K_{p,\psi} e_\psi(k) + K_{i,\psi} I_\psi(k) + K_{d,\psi} \tilde{D}_\psi(k),\; -\omega_{\max},\; +\omega_{\max}\Big)$$

Trong đó:
- **Chống bão hòa tích phân (Anti-windup):** $I_\psi(k) = \operatorname{clip}\!\big(I_\psi(k-1) + e_\psi(k)\Delta t,\; -I_{\max},\; +I_{\max}\big)$
- **Lọc thông thấp đạo hàm (D-LPF)** chống nhảy gai do nhiễu khung hình:

$$\tilde{D}_\psi(k) = \alpha \cdot \frac{e_\psi(k) - e_\psi(k-1)}{\Delta t} + (1 - \alpha)\,\tilde{D}_\psi(k-1), \qquad \alpha = 0.35$$

#### b) PID Khoảng cách kết hợp Giảm tốc Cosine (Cosine-Coupled Linear Velocity)

$$v_{\text{raw}}(k) = \text{PID}_d\!\left(\max\!\left(0,\; Z(k) - 0.5\,Z_{\text{collect}}\right)\right)$$

$$v_{\text{cmd}}(k) = \operatorname{clip}\!\Big(v_{\text{raw}}(k) \cdot \max(0, \cos\psi)^2,\;\; v_{\min}\cos^2\psi,\;\; v_{\max}\Big)$$

**Tại sao nhân hệ số $\cos^2\psi$?**
- Khi rác còn hơi lệch ($|\psi| \approx 15^\circ$), robot tự giảm tốc nhẹ để bám cua gọn không bị vọt lố qua bên cạnh rác.
- Khi rác ở chính giữa mũi ($\psi \approx 0^\circ \implies \cos^2\psi = 1$), robot tiến thẳng tối đa tới đúng tâm rác và giảm tốc êm khi tiến sát $Z_{\text{collect}}$.

---

### 3.4. Động học Nghịch Vi sai / 2 Chân vịt (Differential Drive / Twin-Thruster Mixer)

Với robot 2 bánh chủ động hoặc tàu 2 chân vịt đặt đối xứng cách nhau khoảng cách $L$ (`wheel_base_m = 0.36 m`):

$$v_L = v_{\text{cmd}} + \frac{\omega_{\text{cmd}} \cdot L}{2}, \qquad v_R = v_{\text{cmd}} - \frac{\omega_{\text{cmd}} \cdot L}{2}$$

- Kiểm tra chiều: khi rác ở **bên phải** ($\psi > 0 \implies \omega > 0$), $v_L > v_R \implies$ động cơ trái đẩy mạnh hơn động cơ phải $\implies$ robot rẽ **PHẢI** hướng về rác.
- **Chuẩn hóa bảo toàn bán kính cong (Proportional Desaturation):** Nếu $\max(|v_L|, |v_R|) > v_{\text{wheel,max}}$, nhân cả hai với hệ số $s = \frac{v_{\text{wheel,max}}}{\max(|v_L|, |v_R|)}$ thay vì cắt cứng từng kênh, giữ nguyên quỹ đạo cua.
- **Bù vùng chết động cơ (Deadband Compensation):** Motor DC/chân vịt thực tế không quay khi PWM quá nhỏ (ví dụ $< 18\%$). Với tỷ lệ chuẩn hóa $r \in [-1, 1]$:

$$\text{PWM} = \begin{cases} 0 & \text{nếu } |r| < 0.02 \\ \operatorname{sign}(r) \cdot \left(\text{PWM}_{\min} + |r| \cdot (\text{PWM}_{\max} - \text{PWM}_{\min})\right) & \text{ngược lại} \end{cases}$$

#### Ví dụ tính số cụ thể 2 (Từ vị trí chai ở Ví dụ 1 → Xuất lệnh PWM gửi ESP32)

Với chai nhựa ở $Z = 0{,}61\text{ m}$, $\psi = +16{,}1^\circ$ ($+0{,}281\text{ rad}$), vì $|\psi| \le 18^\circ$ và $Z > 0{,}35\text{ m}$ nên robot ở trạng thái `APPROACH`:
- PID tính vận tốc: $\omega_{\text{cmd}} = 1{,}35 \times 0{,}281 = +0{,}38\text{ rad/s}$; $v_{\text{cmd}} = 0{,}75\,(0{,}61 - 0{,}175)\cos^2(16{,}1^\circ) = 0{,}30\text{ m/s}$.
- Động học vi sai ($L = 0{,}36\text{ m}$): $v_L = 0{,}30 + 0{,}38 \times 0{,}18 = 0{,}37\text{ m/s}$; $v_R = 0{,}30 - 0{,}38 \times 0{,}18 = 0{,}23\text{ m/s}$.
- Gói tin UART gửi xuống ESP32: `CMD,68,50,APPROACH,1,LOCK_NEAREST` (bánh trái mạnh hơn phải 68% > 50% → cua phải mượt vào chính tâm chai).

### 3.5. Kinh nghiệm Tinh chỉnh PID thực tế (Tuning Guide)

| Hiện tượng quan sát được | Nguyên nhân | Cách chỉnh trong [`config.yaml`](config.yaml) |
| :--- | :--- | :--- |
| Robot lắc qua lắc lại (rắn bò) khi bám rác | $K_{p,\psi}$ quá lớn hoặc $K_{d,\psi}$ quá nhỏ | Giảm `heading_pid.kp` xuống 20–30%, tăng nhẹ `heading_pid.kd` |
| Robot xoay chậm, không đuổi kịp rác trôi | $K_{p,\psi}$ quá nhỏ | Tăng dần `heading_pid.kp` (+0.2 mỗi bước) |
| Robot luôn lệch cố định sang 1 bên (do dòng chảy/lệch motor) | Thiếu thành phần tích phân $I$ | Tăng nhẹ `heading_pid.ki` (0.05 → 0.15) |
| Robot lao quá nhanh đẩy trôi chai ra xa trước khi vào vợt | $v_{\max}$ hoặc $K_{p,d}$ cao | Giảm `max_linear_speed_mps` (0.35–0.45 m/s) và tăng `collect_distance_m` |

---

## 4. Quy trình Hiệu chuẩn Camera & Góc Lắp đặt

Để sai số khoảng cách nhỏ hơn **$\pm 5\%$**, cần chạy hiệu chuẩn **1 lần duy nhất** sau khi gắn cố định camera lên robot (kết quả tự động lưu vào [`config.yaml`](config.yaml)):

### Bước 1: Hiệu chuẩn tiêu cự camera (`fx`, `fy`)

- **Cách nhanh (30 giây — không cần in bàn cờ):** Đặt 1 chai nhựa đường kính `6.5 cm` (`0.065 m`) đứng thẳng cách ống kính đúng `1.0 m`, chạy:
  ```bash
  python calibrate_camera.py --mode quick --source 0 --dist 1.0 --real-size 0.065
  ```
  Công thức áp dụng: $f = \frac{p_{\text{px}} \cdot D_0}{W_{\text{real}}}$.
- **Cách chuẩn nhất (khử luôn méo ống kính góc rộng):** In bàn cờ Caro $9 \times 6$ góc trong (cạnh ô $2.5\text{ cm}$) và chạy:
  ```bash
  python calibrate_camera.py --mode chessboard --source 0 --board 9x6 --square-m 0.025
  ```

### Bước 2: Hiệu chuẩn góc chúi camera $\theta$ (`camera_pitch_deg`)

Đo bằng thước độ cao $H$ từ mặt nước/mặt sàn tới tâm ống kính (ví dụ `0.45 m`). Đặt 1 chai nhựa nằm trên mặt nước/sàn cách điểm chiếu thẳng đứng của camera đúng $Z_0 = 1.5\text{ m}$, chạy:

```bash
python calibrate_camera.py --mode pitch --source 0 --dist 1.5 --height 0.45
```

Click vào đúng điểm đáy chạm mặt nước của chai; công thức nghịch tự tính chính xác góc chúi (không cần thước đo góc vật lý):

$$\theta = \operatorname{atan2}(H, Z_0) - \arctan\!\left(\frac{v_b - c_y}{f_y}\right)$$

---

## 5. Thống nhất 1 Cách chạy Tối ưu trên Cả PC và Raspberry Pi 5

### 5.1. Lý do chọn Kiến trúc Thống nhất: Pure NCNN (`yolo26n_416_ncnn_model`)

Để **demo báo cáo mượt mà trên PC** và **triển khai thực tế trên Raspberry Pi 5** bằng **cùng một mô hình, cùng một thư viện và cùng một câu lệnh**, hệ thống thống nhất sử dụng **Pure NCNN 416×416** (`models/yolo26n_416_ncnn_model/`):

- **Không cần nạp PyTorch / Ultralytics khi chạy thực tế** (chỉ cần gói `ncnn`, `opencv-python`, `numpy`, `pyyaml`, `pyserial` tổng dung lượng ~30 MB).
- **Thời gian khởi động < 1 giây** trên cả Windows lẫn Raspberry Pi 5.
- **Tốc độ thời gian thực ổn định 25–30 FPS** trên cả CPU laptop phổ thông lẫn CPU ARM Cortex-A76 của Raspberry Pi 5 (tận dụng tập lệnh SIMD ARM NEON).

**So sánh thực nghiệm đo trực tiếp từ `best.pt` (`2.39M params`, 3 lớp `bottle / bottle_cap / can`):**

| Cấu hình mô hình & Runtime | Tensor Đầu vào → Đầu ra | FLOPs | Dung lượng | Tốc độ PC (i5-10210U) | Dự kiến Pi 5 (ARM Cortex-A76) | Kết luận |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Pure NCNN 416×416 (Mặc định)** | `[1, 3, 416, 416]` → `[7, 3549]` | **2.29G** | 9.26 MB | **36.2 ms (27.7 FPS)** | **~25–30 FPS** | **Tối ưu nhất — Thống nhất PC & Pi 5** |
| Pure NCNN 640×640 | `[1, 3, 640, 640]` → `[7, 8400]` | 5.50G | 9.32 MB | 98.2 ms (10.2 FPS) | ~14–16 FPS | Tùy chọn khi cần phát hiện nắp chai xa |
| Pure ONNX Runtime 640×640 | `[1, 3, 640, 640]` → `[1, 7, 8400]` | 5.50G | 9.40 MB | 56.3 ms (17.8 FPS) | ~10–13 FPS | Dùng để biên dịch Hailo AI HAT+ |
| PyTorch `.pt` (Ultralytics) | `[1, 3, 640, 640]` → `[1, 7, 8400]` | 5.50G | 5.21 MB | 135.0 ms (7.4 FPS) | ~5–7 FPS | Chỉ dùng để huấn luyện / export |

### 5.2. Bước 1: Chuyển đổi `best.pt` (chỉ làm 1 lần trên PC)

```bash
python export_pi5.py --weights best.pt --sizes 640 416 --benchmark
```

Script tự động xuất sẵn thư mục `models/yolo26n_416_ncnn_model/` (và dự phòng `yolo26n_640_ncnn_model/`, `yolo26n_640.onnx`).

### 5.3. Bước 2: Cài đặt 1 lệnh duy nhất trên Cả PC và Raspberry Pi 5

Copy thư mục dự án (`config.yaml`, `distance_estimator.py`, `robot_controller.py`, `run_trash_robot.py`, `calibrate_camera.py`, `requirements_pi5.txt`, và `models/`) sang Raspberry Pi 5, sau đó cài **đúng 1 lệnh giống hệt nhau**:

```bash
# Trên Raspberry Pi 5 (tạo venv giữ picamera2 hệ thống):
python3 -m venv --system-site-packages ~/venv_trash
source ~/venv_trash/bin/activate

# Cài đặt giống hệt nhau cho cả PC và Raspberry Pi 5 (KHÔNG cần PyTorch):
pip install -r requirements_pi5.txt
```

### 5.4. Bước 3: Thống nhất 1 Lệnh Chạy Demo & Triển khai Thực tế

1. **Lệnh chuẩn chạy demo trực tiếp bằng Webcam (giống hệt trên PC và Raspberry Pi 5):**
   ```bash
   python run_trash_robot.py
   ```
   *(Mặc định nạp `models/yolo26n_416_ncnn_model` bằng Pure NCNN, mở camera `0`, chạy chế độ `hybrid` ở trạng thái mô phỏng an toàn `--motor sim`. Khi cầm chai test ngang trước webcam laptop, thêm `--mode pinhole` hoặc nhấn phím `m` trực tiếp trên màn hình demo.)*

2. **Lệnh chạy thực tế trên Robot Raspberry Pi 5 (Pi Camera + gửi UART sang ESP32/Arduino + không cần màn hình):**
   ```bash
   python run_trash_robot.py --source picam --motor serial --serial-port /dev/ttyUSB0 --no-display
   ```

3. **Lệnh chạy demo từ Video/Ảnh có sẵn & xuất file kết quả báo cáo:**
   ```bash
   python run_trash_robot.py --source video_demo.mp4 --save ket_qua_demo.mp4
   ```

---

## 6. Kết nối Phần cứng Động cơ (Kiến trúc Khuyên dùng cho Robot)

Trên robot thực tế, **nên dùng Raspberry Pi 5 làm bộ não AI + thị giác**, gửi lệnh PWM qua cáp USB-Serial (`115200 baud`) xuống **ESP32 / Arduino** điều khiển cầu H (BTS7960 / L298N) hoặc ESC chân vịt. Cách này cách ly nhiễu dòng điện lớn của động cơ và có cơ chế **watchdog tự dừng sau 500 ms** nếu mất tín hiệu từ Pi 5.

### 3.6. Xử lý 2 Tình huống Thực tế: Nhiều Rác cùng lúc & Không còn Rác

| Tình huống | Hành vi Robot & Chiến lược xử lý | Gói tin UART gửi xuống ESP32/Arduino (20 Hz) |
| :--- | :--- | :--- |
| **1. Nhiều rác trong khung hình** (VD: 3 chai/lon) | Sắp xếp hàng đợi `[Q1] → [Q2] → [Q3]` theo chi phí $J(i)=D_i + 0{,}30|\psi_i|$; **khóa chặt `[Q1]` gần nhất** (trễ $0{,}30\text{ m}$ chống loạn hướng); ghi nhớ hướng của `[Q2]`. Xúc xong `[Q1]` lập tức chuyển ngay sang rác gần nhất còn lại cho đến khi sạch rác. | `CMD,58,-58,ALIGN,3,LOCK_NEAREST`<br>`CMD,74,68,APPROACH,3,LOCK_NEAREST`<br>`CMD,55,55,COLLECT,3,SCOOPING` |
| **2. Không còn rác trong khung hình** (`0` rác) | Tự động chạy chu trình **Tuần tra 3 pha**: (A) Quay quét $360^\circ$ tại chỗ (`4,5 s`) → (B) Tiến thẳng sang vùng mới (`4,0 s`) → (C) Rẽ vòng cung chữ S đảo Trái/Phải (`2,5 s`) → lặp lại. **Thấy rác lập tức ngắt quét trong `< 36 ms`** và tiến tới thu gom! | `CMD,32,-32,SEARCH,0,SCAN_360`<br>`CMD,55,55,SEARCH,0,PATROL_FWD`<br>`CMD,59,27,SEARCH,0,PATROL_ARC_R`<br>`CMD,27,59,SEARCH,0,PATROL_ARC_L` |

Định dạng gói tin UART chuẩn (20 Hz):

```text
CMD,<pwm_left>,<pwm_right>,<STATE>,<trash_count>,<SUB_MODE>\n
```

*(Khi đang ở trạng thái `SEARCH` đi tuần tra tự do, vi điều khiển ESP32 có thể đọc thêm cảm biến siêu âm HC-SR04/JSN-SR04T phía trước mũi: nếu phát hiện bờ hồ/tường $< 40\text{ cm}$ thì tự lùi nhẹ và quay né $120^\circ$ để tránh va chạm.)*

### Code mẫu nhận lệnh trên ESP32 / Arduino (có Watchdog an toàn)

```cpp
// Arduino / ESP32: Nhận gói tin "CMD,<pwmL>,<pwmR>,<STATE>\n" từ Raspberry Pi 5
const int L_PWM = 5, L_IN1 = 18, L_IN2 = 19;
const int R_PWM = 6, R_IN1 = 21, R_IN2 = 22;
unsigned long lastCmdMs = 0;

void driveMotor(int pwmPin, int in1, int in2, int pwmPercent) {
  pwmPercent = constrain(pwmPercent, -100, 100);
  int duty = map(abs(pwmPercent), 0, 100, 0, 255);
  if (pwmPercent > 0)      { digitalWrite(in1, HIGH); digitalWrite(in2, LOW);  analogWrite(pwmPin, duty); }
  else if (pwmPercent < 0) { digitalWrite(in1, LOW);  digitalWrite(in2, HIGH); analogWrite(pwmPin, duty); }
  else                     { digitalWrite(in1, LOW);  digitalWrite(in2, LOW);  analogWrite(pwmPin, 0);    }
}

void setup() {
  Serial.begin(115200);
  pinMode(L_PWM, OUTPUT); pinMode(L_IN1, OUTPUT); pinMode(L_IN2, OUTPUT);
  pinMode(R_PWM, OUTPUT); pinMode(R_IN1, OUTPUT); pinMode(R_IN2, OUTPUT);
}

void loop() {
  if (Serial.available()) {
    String line = Serial.readStringUntil('\n');
    if (line.startsWith("CMD,")) {
      int c1 = line.indexOf(',', 4);
      int c2 = line.indexOf(',', c1 + 1);
      if (c1 > 0 && c2 > 0) {
        int pwmL = line.substring(4, c1).toInt();
        int pwmR = line.substring(c1 + 1, c2).toInt();
        driveMotor(L_PWM, L_IN1, L_IN2, pwmL);
        driveMotor(R_PWM, R_IN1, R_IN2, pwmR);
        lastCmdMs = millis();
      }
    }
  }
  // Watchdog: tự động dừng động cơ nếu quá 600ms không nhận lệnh từ Pi 5
  if (millis() - lastCmdMs > 600) {
    driveMotor(L_PWM, L_IN1, L_IN2, 0);
    driveMotor(R_PWM, R_IN1, R_IN2, 0);
  }
}
```

### 6.2. Kịch bản Demo 5 Phút trước Giảng viên

Chạy 1 lệnh duy nhất `python run_trash_robot.py --mode pinhole` (hoặc `python run_trash_robot.py` khi đặt camera trên giá nghiêng) và trình diễn 4 bước:

1. **Đo khoảng cách & Radar:** Đưa 1 chai nhựa lại gần/xa, sang trái/phải → khoảng cách $D$, $(X, Z)$, góc $\psi$, chấm Radar và thanh PWM L/R thay đổi trực tiếp.
2. **Tracking chống mất khung hình:** Dùng tay che nhanh chai trong ~0,25 s → hiện khung nét đứt vàng `[COAST]` giữ nguyên `#ID`, động cơ bám mượt không dừng giật.
3. **Nhiều rác tuần tự:** Đặt 2–3 chai/lon cùng lúc → tự gắn nhãn `[Q1] → [Q2] → [Q3]`, vẽ lộ trình thu gom trên Radar và khóa chặt `[Q1]` gần nhất.
4. **Không còn rác → đi quét:** Cất sạch chai khỏi khung ~10 s → tự chuyển `SCAN_360 → PATROL_FWD → PATROL_ARC_R`; đưa chai trở lại → lập tức ngắt quét (`< 36 ms`) và tiến tới thu gom.

---

## 7. Phân vùng Mặt nước (`DDRNet23s`) Chống Lên Bờ & Giao tiếp ROS 2 (`/usv/env_state`)

Để robot **luôn chạy trên mặt nước, tuyệt đối không leo lên bờ** và kết nối trực tiếp vào kiến trúc ROS 2 của đội theo đặc tả `interfaces .docx`, hệ thống tích hợp thêm mô hình phân vùng ngữ nghĩa siêu nhẹ **`DDRNet23s`** (trained trên **MaSTr1325**, $\text{mIoU} = 0{,}9042$, dung lượng `22,84 MB`, tốc độ `16,6 ms / 60,4 FPS` CPU tại $384\times 256$).

### 7.1. Cách ly Mặt nước, Lọc Bờ & Né Bờ (`water_segmentation.py`)

1. **Mặt nạ nước `WATER_MASK`:** `DDRNet23s` phân tách vùng bờ/tường/vật cản ($\text{prob} > 0{,}80$), lọc bỏ đốm nhiễu phản chiếu bóng nước ($< 0{,}4\%$ diện tích ảnh) và cắt phần trời phía trên đường chân trời có bù góc nghiêng IMU (`roll_rad`, `pitch_rad`):

$$y_n^{\text{hor}}(u) = \frac{-\tan(\theta_0 + \text{pitch\_rad}) - x_n(u)\sin(\text{roll\_rad})}{\cos(\text{roll\_rad})}, \qquad v_{\text{hor}}(u) = c_y + f_y\,y_n^{\text{hor}}(u)$$

2. **Trích xuất đường bờ `boundary_points_m[]` (10–25 điểm):** Quét 18 cột đều nhau từ đáy ảnh đi lên để tìm pixel chuyển tiếp Nước $\to$ Bờ $(u_k, v_{\text{edge},k})$ và chiếu xuống mặt phẳng nước $z = -h_{\text{cam}}$.
3. **Chống lên bờ & lọc rác trên bờ:**
   - Rác nằm ngoài `WATER_MASK` tự động bị gắn `range_valid = false` (`"OUT_OF_WATER"`), robot không đuổi theo rác nằm trên bờ.
   - Ở chế độ chạy độc lập, nếu có $\ge 2$ điểm đường bờ phía trước nằm trong ngưỡng an toàn $x_{\text{FLU}} < 0{,}80\text{ m},\; |y_{\text{FLU}}| \le 0{,}45\text{ m}$, trạng thái `SHORE_AVOID` lập tức ngắt tiến và xoay về phía có mặt nước thoáng hơn.

### 7.2. Chuẩn Tọa độ ROS FLU (`camera_link`) & Bản tin `/usv/env_state`

- **Hệ tọa độ ROS FLU tại `camera_link`:** $+x_m$ hướng thẳng trước ống kính, $+y_m$ hướng sang **TRÁI**, $+z_m$ hướng lên trời (mặt nước tại $z = -h_{\text{cam}}$):

$$x_m = t\,r_{wz} = \frac{h_{\text{cam}}(\cos\theta_{\text{eff}} - y_1\sin\theta_{\text{eff}})}{\sin\theta_{\text{eff}} + y_1\cos\theta_{\text{eff}}}, \qquad y_m = -t\,r_{wx} = \frac{-h_{\text{cam}}\,x_1}{\sin\theta_{\text{eff}} + y_1\cos\theta_{\text{eff}}}$$

- **Sai số lệch tâm chuẩn hóa & bề rộng thực tế:**

$$\text{norm\_x\_error} = \frac{W/2 - u_c}{W/2} \in [-1,\,+1], \qquad \text{width\_plane\_m} = \|P_L - P_R\|_2$$

- **4 cờ kiểm tra độ tin cậy `range_valid`:** `"PAN_MOVING"` $\to$ `"BBOX_CLIP"` ($v_{\max} \ge H - 5$) $\to$ `"ABOVE_HORIZON"` $\to$ `"OUT_OF_WATER"`.
- **Chạy kiểm thử độc lập (PC/Pi 5):** `python usv_env_pipeline.py --source 0`
- **Chạy ROS 2 Node trên Pi 5:** `python3 ros2_usv_ai/usv_ai_node.py --source picam` (tài liệu build ở [ros2_usv_ai/README_ROS2.md](ros2_usv_ai/README_ROS2.md)).


