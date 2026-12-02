# Báo cáo Day 18

Giữ đúng bốn mục dưới đây. Mỗi mục cần ít nhất 80 ký tự văn xuôi. Bảng, tiêu đề và dòng gợi ý không được tính. Thay các dấu `…` ở chỗ cần điền.

Mã số: 2A202603142
Link fork GitHub: https://github.com/o0DzeroK0o/K5-L2-DAY18-VuDuyKhanh-2A202603142-DomainGapAugmentation
Nơi train và thiết bị (CPU/GPU): Windows 11, CPU Intel Core i7-6820HQ, PyTorch 2.15.0+cpu, Ultralytics 8.4.214.

## 1. Dữ liệu và rà nhãn

> Ghi số box giữ, chỉnh, thêm và xóa từ lệnh `labels`. Nêu lỗi gán nhãn và một trường hợp khó quyết định. Dẫn ít nhất hai tên ảnh.

| Tập ảnh | Số ảnh | Giữ nguyên | Chỉnh | Thêm | Xóa | `car` | `person` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `test_real` | 24 | 77 | 17 | 1 | 49 | 80 | 15 |
| `real_train` | 30 | 109 | 8 | 4 | 60 | 116 | 5 |

Nhãn sơ bộ nhầm nắp ca-pô của xe gắn camera thành `car` trong `r019.jpg` và gán người đang đạp xe thành `person` trong `r025.jpg`. Các khung đó đã được xóa. Ở `r058.jpg`, người đi bộ đứng sát nhau và vùng che mặt làm mất một phần đường viền. Khi rà, mình bổ sung những người có thể phân biệt qua phần thân và chân còn nhìn thấy, đồng thời giới hạn từng khung theo phần nhìn thấy của người đó.

Trong `r050.jpg`, vùng tối sau bụi cây bên phải trông giống đầu xe nên ban đầu mình thêm nhãn `car`. Khung `(374, 137)–(407, 155)` có kích thước 33 × 18 px (594 px²), đạt ngưỡng diện tích 144 px² của lệnh `labels`. Khi phóng to ảnh gốc, phần nhìn thấy vẫn chưa đủ để xác nhận đây là một chiếc xe riêng, nên khung này đã được bỏ khỏi bản XML hiện tại.

## 2. Baseline và domain gap

> Lấy số liệu từ hàng `synth_only` trong `compare`. Điền AP50 synth trừ AP50 thật vào dòng dưới, làm tròn đến một chữ số thập phân. Dẫn tên ảnh có vật bị bỏ sót và nêu một khác biệt giữa ảnh thật với ảnh mô phỏng.

Domain gap (điểm AP50): 56.9

| Baseline | AP50 thật | AP50 car (thật) | AP50 person (thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 51,1 | 77,8 | 24,4 | 85,0 |
| synth_only | 42,9 | 59,0 | 26,8 | 99,8 |

Trên cùng 24 ảnh thật, `real_only` đạt 51,1 AP50 với 30 ảnh train. Khi chỉ học từ 448 ảnh CARLA, `synth_only` đạt 99,8 AP50 trên 24 ảnh mô phỏng và 42,9 trên 24 ảnh thật, chênh 56,9 điểm. Ở ngưỡng tin cậy 0,25, cấu hình này tìm đúng 33/80 xe và 4/15 người trên ảnh thật.

Trong `r028.jpg`, người có khung (99, 139)–(116, 180) chỉ rộng 17 px, cao 41 px. Ở ngưỡng tin cậy 0,25, mô hình chỉ học ảnh mô phỏng bỏ sót 4/4 người trong ảnh này. Người đi bộ đứng giữa bóng cây và xe đỗ, đường viền khó tách khỏi nền. Trong ảnh CARLA `g001.jpg`, người mặc đồ màu cam nổi rõ trên nền đường sáng. Chênh lệch tương phản là một cách giải thích có thể kiểm tra thêm. [Ảnh thật r028](data/images/test_real/r028.jpg) · [Khung bỏ sót](results/synth_only_misses.jpg) · [Ảnh mô phỏng g001](data/images/test_synth/g001.jpg)

## 3. Quá trình thử nghiệm

> Với mỗi lượt, ghi giả thuyết, thay đổi, kết quả và quyết định cho lượt sau. Nêu cách lọc và số ảnh mô phỏng đã dùng. Dẫn ảnh để nhận xét vật thể và box sau biến đổi.

Mỗi lượt trộn dùng cùng 30 ảnh thật. Trong 448 ảnh CARLA có 224 ảnh ban ngày (`night = 0`). Lab xếp các ảnh ban ngày theo seed 0 rồi lấy 200 ảnh đầu cho `thu1` và 100 ảnh đầu cho `thu2`–`thu4`. Vì 100 ảnh đều thuộc nhóm 200, phép so sánh `thu1` với `thu2` đo tác động của việc bỏ bớt 100 ảnh ở cùng điều kiện lọc. Tỷ lệ ảnh thật trong danh sách train tăng từ 13,0% lên 23,1%. Các lượt dùng cùng trọng số khởi tạo YOLO26n, ảnh đầu vào 480 px, `freeze = 10` và mục tiêu 400 batch.

| Lượt | Giả thuyết và thay đổi | AP50 thật | Chênh với đối chứng | Quyết định tiếp theo |
|---|---|---:|---|---|
| `thu1` | Thêm 200 ảnh CARLA ban ngày có thể giúp nhận ra nhiều xe và người hơn. | 55,5 | +4,4 so với `real_only` | Giảm số ảnh CARLA còn 100 ở lượt kế tiếp để kiểm tra ảnh hưởng của tỷ lệ trộn. |
| `thu2` | Giảm số ảnh CARLA từ 200 xuống 100 làm tăng tỷ trọng ảnh thật và có thể giảm ảnh hưởng của lệch miền. | 55,5 | +0,0 so với `thu1` | Giữ đúng 100 ảnh này để thử riêng phép lật ngang. |
| `thu3` | Lật ngang với xác suất 0,5 có thể giúp mô hình nhận ra vật thể ở hai phía của đường. | 54,5 | -1,0 so với `thu2` | Giữ phép lật và thêm mosaic để đo phần thay đổi do ghép cảnh. |
| `thu4` | Thêm mosaic với xác suất 0,5 có thể giúp mô hình nhận ra vật nhỏ hoặc vật sát mép ảnh. | 55,0 | +0,5 so với `thu3` | Đối chiếu cả bốn lượt với hai baseline để chọn theo AP50 thật. |

Giảm từ 200 xuống 100 ảnh mô phỏng cho cùng AP50 chung khi làm tròn một chữ số. Trên bộ 100 ảnh đó, lật ngang giúp AP50 của xe tăng 2,2 điểm nhưng AP50 của người giảm 4,2 điểm. Thêm mosaic đưa AP50 của người trở lại 30,4, trong khi AP50 của xe giảm 3,2 điểm so với lượt chỉ lật. Lab tắt mosaic ở 5 epoch cuối trong tổng số 24 epoch của `thu4`.

| Lượt | Quan sát trên ảnh đưa vào model | Bằng chứng |
|---|---|---|
| `thu1` | Trong `train-s-03-0072.jpg`, người đi trước xe buýt vẫn nhận ra được và khung lớp 0 bao quanh người. | [Batch](results/thu1_batch.jpg) · [Ảnh bỏ sót](results/thu1_misses.jpg) |
| `thu2` | Trong `train-s-03-0015.jpg` ở góc trên phải của batch, xe con nằm sát mép trái ảnh, còn người đi bộ đứng bên phải xe buýt. Đây là ảnh đối chứng cho lượt lật. | [Batch](results/thu2_batch.jpg) · [Ảnh bỏ sót](results/thu2_misses.jpg) |
| `thu3` | Cũng ở ảnh đó, sau khi lật, người chuyển sang trái và xe con sang mép phải. Khung lớp 0 đi theo người và khung lớp 1 vẫn bao phần xe nhìn thấy ở mép ảnh. | [Batch](results/thu3_batch.jpg) · [Ảnh bỏ sót](results/thu3_misses.jpg) |
| `thu4` | Trong ô `val-s-03-0002.jpg` ở góc dưới trái, mosaic ghép hai cảnh xe buýt theo chiều dọc. Cả hai người đều còn nhìn rõ và có khung riêng, nhưng đường ghép tạo ra hai mặt đường cùng nằm trong một ô ảnh. | [Batch](results/thu4_batch.jpg) · [Ảnh bỏ sót](results/thu4_misses.jpg) |

## 4. Kết quả và kết luận

> Dán bảng từ `python scripts/lab.py compare`. Ghi cấu hình đã chọn, chênh lệch AP50 so với `real_only` và một giới hạn của việc chọn cấu hình trên cùng 24 ảnh thật.

| Thử nghiệm | Thật+Synth+Aug | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0+0 | 400 | 480 | 10 | 51.1 | 77.8 | 24.4 | 63.2 | 76.9 | 85.0 |
| synth_only | 0+448+0 | 400 | 480 | 10 | 42.9 | 59.0 | 26.8 | 38.9 | 92.5 | 99.8 |
| thu1 | 30+200+0 | 400 | 480 | 10 | 55.5 | 81.5 | 29.4 | 64.2 | 77.2 | 98.0 |
| thu2 | 30+100+0 | 400 | 480 | 10 | 55.5 | 80.6 | 30.4 | 64.2 | 78.2 | 96.2 |
| thu4 | 30+100+0 | 400 | 480 | 10 | 55.0 | 79.6 | 30.4 | 66.3 | 75.0 | 99.5 |
| thu3 | 30+100+0 | 400 | 480 | 10 | 54.5 | 82.8 | 26.2 | 64.2 | 78.2 | 97.8 |

**Chọn `thu2`** với 30 ảnh thật và 100 ảnh CARLA ban ngày. Trên 24 ảnh thật, `thu2` và `thu1` cùng đạt 55,5 AP50, cao hơn `real_only` 4,4 điểm. Lý do chọn `thu2` là số ảnh mô phỏng giảm một nửa và AP50 của người đạt 30,4 so với 29,4 ở `thu1`. Đổi lại, AP50 của xe giảm từ 81,5 xuống 80,6. Tại ngưỡng tin cậy 0,25, `thu2` tìm đúng 56/80 xe và 5/15 người. [Cấu hình đã chọn](experiments/thu2.json) · [Số liệu theo lớp](results/thu2.json)

Cả sáu cấu hình được so trên cùng 24 ảnh và một seed. Tập này chỉ có 15 người, nên vài trường hợp bỏ sót có thể làm thứ hạng thay đổi. Việc chọn giá trị cao nhất trên tập so sánh cũng có thể làm mức cải thiện trông lớn hơn khi đem sang cảnh mới. Cần tập chấm riêng để kết luận cấu hình đã chọn có cải thiện trên dữ liệu độc lập.
