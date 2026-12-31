# Thuật toán Camera AI và tích hợp ROS 2

Camera đơn ước lượng vị trí rác nổi và đường tiếp giáp mặt nước. Trong chế độ ROS 2, node AI phát dữ liệu nhận thức để các thành phần điều hướng trong workspace của tàu sử dụng.

## Luồng xử lý

~~~mermaid
flowchart LR
    A["Khung hình camera"] --> B["YOLO26n + vùng zoom"]
    A --> C["DDRNet23s + mặt nạ nước"]
    C --> B
    B --> D["Ước lượng vị trí + tracking"]
    C --> E["Lấy mẫu đường bờ"]
    M["Tư thế giá camera"] --> D
    M --> E
    D --> F["EnvironmentState"]
    E --> F
~~~

- [Bộ nhận diện](run_trash_robot.py) chạy YOLO26n trên toàn khung hình. Nếu bật zoom, nó suy luận thêm trên các vùng cắt và gộp kết quả. Cấu hình mặc định có CLAHE và luân phiên một vùng zoom mỗi khung hình video.
- [Pipeline ROS 2](usv_env_pipeline.py) kết hợp mặt nạ nước, vật thể đã tracking và trạng thái giá camera. [Node AI](ros2_usv_ai/usv_ai_node.py) chuyển kết quả thành các bản tin ROS 2.
- [Demo độc lập](run_trash_robot.py) dùng chế độ đo trong cấu hình, mặc định là `hybrid`. Pipeline ROS 2 dùng `ground_plane` và đặt các độ lệch về 0 để tọa độ có gốc ở `camera_link`.

## Ước lượng khoảng cách

### Chuẩn hóa tia nhìn

Với pixel $(u,v)$, tia chuẩn hóa là $\mathbf{r}_c=[x_n,y_n,1]^\mathsf{T}$, trong đó $x_n=(u-c_x)/f_x$ và $y_n=(v-c_y)/f_y$. Nếu đã khai báo hệ số méo, `cv2.undistortPoints` được dùng để tính tia. Khi thiếu nội tại, bộ ước lượng dùng góc nhìn ngang và kích thước ảnh, với $f_x=W/(2\tan(\mathrm{FOV}_h/2))$.

### Giao tia với mặt nước (`ground_plane`)

Lấy điểm giữa cạnh đáy của hộp phát hiện, $(u_b,v_b)=((u_{\min}+u_{\max})/2,v_{\max})$. Sau khi bù roll rồi pitch, tia trong hệ cục bộ có dạng $(r_x,r_y,r_z)$ theo ba hướng phải, xuống và trước. Với độ cao camera $H$ so với mặt nước, hệ số giao tuyến là $t=H/r_y$.

$$
X_{\mathrm{plane}}=t r_x-d_x,\qquad
Z_{\mathrm{plane}}=t r_z-d_z.
$$

Ở đây $d_x,d_z$ là độ lệch cấu hình của demo. Khi phát ROS 2, phép đổi sang FLU là $x_m=t r_z$ và $y_m=-t r_x$. Tia phải hướng về phía trước và đạt góc hạ tối thiểu, mặc định $1.5^\circ$. Phép chiếu FLU cũng từ chối tọa độ tiến ngoài khoảng $(0,12]$ m theo cấu hình hiện tại. Gần đường chân trời, sai số của đáy hộp và góc chúi có thể khuếch đại mạnh vì $r_y$ nhỏ.

Ví dụ minh họa với $H=0.45$ m, pitch $25^\circ$, roll bằng 0, $f_x=f_y=530$ px, tâm ảnh $(320,240)$ và đáy hộp ở $(426,293)$. Phép chiếu ROS 2 cho $(x_m,y_m)\approx(0.76,-0.18)$ m, tức vật ở phía trước và lệch phải camera. Đây là kết quả từ công thức với nội tại giả định.

### Ước lượng theo kích thước (`pinhole`)

Với chế độ kích thước mặc định `geom_mean`, khoảng cách theo trục quang được tính từ kích thước tham chiếu và hộp pixel.

$$
Z_{\mathrm{cam}}=
\frac{\sqrt{f_x f_y}\,\sqrt{W_{\mathrm{real}}H_{\mathrm{real}}}}
     {\max(1,\sqrt{w_{\mathrm{px}}h_{\mathrm{px}}})}.
$$

Tâm hộp được dùng để chuyển sang hệ cục bộ. Phương pháp này nhạy với kích thước vật thực, phần chìm và góc nhìn. Các giá trị tham chiếu lấy từ [config.yaml](config.yaml).

| Lớp YOLO | Rộng tham chiếu | Cao tham chiếu |
| --- | ---: | ---: |
| `bottle` | 0.065 m | 0.210 m |
| `bottle_cap` | 0.030 m | 0.030 m |
| `can` | 0.066 m | 0.122 m |

### Hòa trộn (`hybrid`)

Khi cả hai phép đo hợp lệ, bộ ước lượng trộn hai tọa độ theo trọng số của phép chiếu mặt phẳng. Trọng số tăng từ 0.35 lên 0.85 khi góc hạ đi từ $1.5^\circ$ đến $8^\circ$. Dưới $8^\circ$, nếu hai ước lượng khoảng cách tiến chênh nhau hơn 2.5 lần, trọng số mặt phẳng giảm một nửa. Khi chỉ có một phép đo hợp lệ, demo dùng phép đo đó.

## Tracking và vùng nước

[Tracking trong bộ đo khoảng cách](distance_estimator.py) dự đoán vị trí hộp trước khi ghép. Nó ghép các phát hiện có độ tin cậy từ 0.22 trước, rồi dùng nhóm 0.12 đến dưới 0.22 để nối những track chưa ghép. Ứng viên độ tin cậy thấp có tọa độ hợp lệ có thể thành track sau ba lần khớp. Bộ lọc Kalman 2D dùng trạng thái vị trí và vận tốc ngang, dọc. Cấu hình hiện tại giữ track tối đa 15 khung mất dấu và cho phép dự đoán tối đa 10 khung với track đủ ổn định.

[Phân vùng mặt nước](water_segmentation.py) dùng DDRNet23s ONNX ở kích thước đầu vào 384 × 256. Kết quả được làm sạch theo các vùng liên thông và đường chân trời có bù roll, pitch. Bộ lấy mẫu quét 18 cột theo cấu hình, tìm ranh giới nước–bờ rồi chiếu các điểm hợp lệ sang FLU. Chế độ mặc định có thể dùng lại kết quả phân vùng ở khung xen kẽ khi camera đứng yên. Khi đang pan hoặc tỷ lệ nước dưới ngưỡng, `mask_valid` là `false`.

## Hợp đồng dữ liệu ROS 2

Node đóng dấu thời gian ngay trước khi gọi đọc khung hình. Nó dùng giá trị roll, pitch và cờ pan từ bản tin giá camera gần nhất. Pitch hiệu dụng là góc chúi cấu hình cộng pitch nhận từ giá camera. Tọa độ được gửi theo camera, với +X về phía trước, +Y về phía trái và +Z hướng lên. Các điểm đường bờ được biểu diễn với `z = 0` trong bản tin.

`EnvironmentState.objects` chứa `DetectedObject`. Dùng tọa độ khi `range_valid=true` và dùng chiều rộng khi `size_valid=true`. Các lý do làm phép đo không hợp lệ gồm `PAN_MOVING`, `BBOX_CLIP`, `ABOVE_HORIZON` và `OUT_OF_WATER`. Sai lệch ngang chuẩn hóa là $(W/2-u_c)/(W/2)$, giới hạn trong $[-1,1]$, với giá trị dương ở bên trái ảnh. Khi có điểm đường bờ, node phát một `ShorelineContour` loại `CONTOUR_SHORE` với `closed=false`.

| Trạng thái | Điều kiện trong mã |
| --- | --- |
| `READY` (0) | Node gửi bản tin khởi tạo sau khi mở nguồn hình và tạo timer. |
| `RUNNING` (1) | Pipeline xử lý được khung hình. |
| `DEGRADED` (2) | FPS làm mượt thấp hơn ngưỡng cấu hình hoặc dữ liệu giá camera thiếu/cũ khi bật `--require-mount-sync`. |
| `FAULT` (3) | Callback không đọc được khung hình hoặc gặp lỗi trong bước xử lý ảnh. |

Bản tin hỗ trợ `CLASS_PERSON`. Pipeline chỉ bật `person_alert` với phát hiện người thực, đạt ngưỡng tin cậy và không đến từ bước dự đoán track. Model YOLO đi kèm chỉ xuất ba lớp rác, nên khả năng cảnh báo người phụ thuộc vào việc dùng model có lớp tương ứng.
