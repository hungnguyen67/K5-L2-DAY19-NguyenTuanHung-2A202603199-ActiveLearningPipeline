# Báo cáo Day 19 · Active learning

Giữ các đề mục và điền nội dung vào từng chỗ trống. Nếu chưa có dữ liệu, điền `N/A` và lý do. Giữ thông tin cá nhân ngoài báo cáo.

## 1. Dữ liệu

- **Weight khởi tạo** `yolo26n.pt` (COCO), giữ nguyên cho các vòng.
- **Số ảnh test và số box theo từng lớp** (`car`, `truck`, `pedestrian`): 30 ảnh; `car` 78, `truck` 17, `pedestrian` 3 (tổng 98 box).
- **Cách tôi chọn 20 ảnh vòng 0 và lý do**: dùng `init --seed 42`; công cụ trải mẫu qua các đoạn ghi để tập đầu có bối cảnh đa dạng. Không sửa danh sách sau khi tạo.
- **Quy ước tôi tự thêm khi gán nhãn** (kèm ID ảnh nếu có): N/A — không ghi nhận quy ước ngoài [hướng dẫn gán nhãn](docs/GUIDELINE.md).
- **Lưu ý quy trình:** nhãn test và vòng 0 được tự gán box từ đầu, sau đó rà soát và duyệt.
- **Môi trường train:** local CPU, PyTorch 2.9.1+cpu, Ultralytics 8.4.215; mỗi vòng 50 epoch, ảnh 640, `freeze=23`.

## 2. Kết quả từng phase

Dán bảng từ `results/summary.md` sau khi chạy `python3 tools/al.py summary`.

**AP50** đo chất lượng phát hiện của từng lớp ở ngưỡng [IoU](docs/GUIDELINE.md#2-cách-vẽ-box) 0,50. **mAP50** là trung bình AP50 của các lớp có nhãn trong bộ test. Dấu `–` nghĩa là chỉ số chưa xác định, chẳng hạn AP50 của một lớp không có nhãn test.

| Model | Ảnh train | mAP50 | Precision | Recall | F1 | AP50 car | AP50 truck | AP50 pedestrian |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 0 | 0.696 | 0.857 | 0.857 | 0.857 | 0.952 | 0.804 | 0.333 |
| round0 | 20 | 0.834 | 0.853 | 0.827 | 0.839 | 0.946 | 0.745 | 0.810 |
| round1 | 35 | 0.707 | 0.866 | 0.857 | 0.862 | 0.952 | 0.779 | 0.391 |
| round2 | 50 | 0.711 | 0.838 | 0.847 | 0.843 | 0.953 | 0.789 | 0.391 |
| round3 | 65 | 0.721 | 0.854 | 0.837 | 0.845 | 0.949 | 0.813 | 0.400 |

## 3. Từng vòng active learning

Dùng số ảnh trong `selections/roundN.txt` làm mẫu số. Lấy số box từ `labels/roundN.edits.json`. Nếu còn ảnh chưa duyệt, ghi lý do.

| Vòng | Số ảnh đã duyệt / số ảnh được chọn | Số box giữ / chỉnh / đổi lớp / thêm / xóa | ID ảnh bất định tiêu biểu và vì sao model phân vân |
|---|---:|---|---|
| round1 | 15/15 | 60 / 0 / 0 / 1 / 8 | `d19_030.jpg`, uncertainty 0.9103; 8 dự đoán, nhiều box có độ tin cậy chưa chắc chắn. |
| round2 | 15/15 | 49 / 0 / 0 / 1 / 4 | `d19_192.jpg`, uncertainty 0.9083; 7 dự đoán và điểm bất định cao. |
| round3 | 15/15 | 24 / 0 / 0 / 0 / 0 | `d19_110.jpg`, uncertainty 0.5000; model không đề xuất box nào nên có thể là ảnh trống hoặc model bỏ sót vật. |

Nếu đã hoàn thành vòng 3, thêm một dòng vào bảng.

## 4. Phân tích

- **So sánh model sau train với baseline COCO** (dùng AP50 theo từng lớp nếu có): mAP50 tăng từ 0.696 lên 0.721 ở round3 (+0.025), nhưng không tăng đều; round0 đạt 0.834 rồi các vòng sau thấp hơn. Từ baseline đến round3, AP50 car đổi từ 0.952 thành 0.949, truck từ 0.804 thành 0.813, pedestrian từ 0.333 thành 0.400.
- Lớp nào cải thiện nhiều nhất, lớp nào kém nhất và vì sao? Pedestrian tăng nhiều nhất so với baseline ở round3 (+0.067; round0 từng đạt 0.810), nhưng vẫn là lớp yếu nhất với AP50 0.400. Bộ test chỉ có 3 pedestrian nên mỗi dự đoán sai ảnh hưởng lớn. Car ổn định quanh 0.95; truck giảm ở round0 rồi phục hồi lên 0.813 ở round3.
- **Lỗi theo ID ảnh** (một ví dụ bỏ sót và một ví dụ nhận nhầm nếu có, kèm giả thuyết cho từng lỗi): round3 bỏ sót car ở `d19_123.jpg` (nhãn test có box nhỏ khoảng 24 × 17 px, không có dự đoán cùng lớp đạt IoU 0.50); có thể do xe nhỏ và xa. Ở `d19_024.jpg`, model dự đoán `car` (conf 0.745) gần trùng box `truck` trong nhãn test; đây là nhận nhầm lớp, có thể do hình dáng xe tải/xe con khó phân biệt ở xa.
- Ảnh model chọn khác gì so với ảnh tôi tự chọn ở vòng 0? Vòng 0 là mẫu seed 42 trải qua các đoạn ghi; active learning ưu tiên điểm bất định cao như `d19_030.jpg` và `d19_192.jpg`. Ở round3, model còn chọn ảnh không có box như `d19_110.jpg`, vì trường hợp không dự đoán được gán điểm bất định 0.5.

Tìm dự đoán theo ID trong `results/roundN/test_predictions.csv`. Trong `preview.jpg`, box xanh là nhãn test và box đỏ là dự đoán. CSV và preview chỉ hiện dự đoán có độ tin cậy từ 0,25. AP50 còn tính dự đoán dưới ngưỡng này.

Nếu `fn = 0` (bỏ sót) hoặc `fp = 0` (nhận nhầm) trong `metrics.json`, ghi `N/A` cho loại lỗi tương ứng, ví dụ `N/A (FP = 0)`.

## 5. Giới hạn

- Bộ test 30 ảnh từ ba đoạn ghi giới hạn cách tôi diễn giải kết quả như thế nào? Chỉ 30 ảnh, không đại diện mọi điều kiện giao thông. Nhãn mất cân bằng (78 car, 17 truck, 3 pedestrian), vì vậy AP pedestrian biến động mạnh; dùng cùng test giúp so sánh các vòng nhưng không chứng minh khả năng tổng quát hóa.
- Tôi dừng ở vòng nào, vì sao và sẽ làm gì nếu có thêm hai giờ? Tôi dừng ở round3. Nếu có thêm hai giờ, tôi sẽ rà kỹ các lỗi xe nhỏ/xa và phân biệt truck–car, rồi gán thêm ảnh đa dạng trong pool; không dùng test để chọn cấu hình.
