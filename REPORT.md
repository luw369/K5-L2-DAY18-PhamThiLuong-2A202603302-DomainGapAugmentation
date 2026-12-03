# BÁO CÁO DAY 18

**Mã số:** 2A202603302  
**Link fork GitHub:** https://github.com/luw369/K5-L2-DAY18-PhamThiLuong-2A202603302-DomainGapAugmentation.git
**Nơi train và thiết bị:** Máy tính cá nhân, Windows, Python 3.12.10, PyTorch 2.15.0+cpu, CPU Intel Core i5-1135G7 @ 2.40GHz  
**Model sử dụng:** YOLO26n

## 1. Dữ liệu và rà nhãn

Tôi sử dụng hai tập ảnh thật gồm 30 ảnh train và 24 ảnh test. Nhãn ban đầu được tạo bằng YOLO26x, sau đó tôi kiểm tra lại từng ảnh và chỉnh sửa bounding box để đảm bảo nhãn phù hợp với đối tượng thực tế.

Các lớp được giữ lại gồm `car` và `person`. Tôi loại bỏ các đối tượng không thuộc hai lớp này như xe buýt, người đang đi xe đạp hoặc xe máy và những vật thể quá nhỏ, khó xác định chính xác.

**Kết quả rà nhãn:**
- Tập test: giữ nguyên 120 box, chỉnh sửa 2 box, thêm 8 box, xóa 21 box.
- Tập train: giữ nguyên 147 box, chỉnh sửa 0 box, thêm 16 box, xóa 30 box.

Các lỗi đáng chú ý trong quá trình rà nhãn gồm bounding box chưa ôm sát đối tượng, box bị lệch hoặc có kích thước chưa phù hợp. Một số đối tượng ở xa có kích thước nhỏ nên khó xác định chính xác phạm vi bounding box. Ngoài ra, các trường hợp phương tiện bị che khuất một phần cũng cần được kiểm tra kỹ để tránh gán nhãn không chính xác.

Hai ảnh được rà soát kỹ là `r011.jpg` trong tập test và `r045.jpg` trong tập train.

Một trường hợp khó quyết định là các phương tiện xuất hiện ở xa hoặc bị che khuất bởi phương tiện khác. Trong những trường hợp này, việc xác định đầy đủ phạm vi của đối tượng không dễ dàng, đặc biệt khi kích thước vật thể trên ảnh khá nhỏ. Tôi cần kiểm tra kỹ hình ảnh gốc để tránh tạo bounding box quá rộng hoặc bỏ sót đối tượng.

## 2. Baseline và domain gap

Domain gap (điểm AP50): 65.0

| Baseline | AP50 thật | AP50 car (ảnh thật) | AP50 person (ảnh thật) | AP50 synth |
|---|---:|---:|---:|---:|
| real_only | 48.3 | 67.7 | 28.9 | 77.5 |
| synth_only | 34.8 | 50.3 | 19.3 | 99.8 |

Domain gap được tính bằng AP50 trên ảnh synthetic trừ AP50 trên ảnh thật của mô hình `synth_only`:

**99.8 - 34.8 = 65.0 điểm.**

Kết quả cho thấy mô hình chỉ được huấn luyện bằng ảnh mô phỏng đạt AP50 99.8 trên ảnh synthetic nhưng chỉ đạt 34.8 trên ảnh thật. Trong khi đó, mô hình `real_only` đạt 48.3 trên ảnh thật.

Điều này cho thấy mô hình học tốt trên dữ liệu synthetic nhưng chưa nhận diện tốt khi chuyển sang dữ liệu thực tế. Sự khác biệt giữa hai miền dữ liệu có thể đến từ điều kiện ánh sáng, góc nhìn camera, nền cảnh và kích thước của đối tượng.

Một trường hợp bỏ sót được quan sát trong ảnh `synth_only_misses.jpg` là các xe ô tô nhỏ ở xa hoặc một người đi bộ gần mép ảnh. Khung đỏ biểu thị ground truth bị bỏ sót. Qua đó có thể thấy mô hình `synth_only` vẫn gặp khó khăn với vật thể nhỏ, tách biệt khỏi camera và các đối tượng gần mép khung hình trong ảnh thật.

## 3. Quá trình thử nghiệm

Tôi thực hiện bốn thử nghiệm, sử dụng cùng cấu hình cơ bản gồm YOLO26n, 400 bước, imgsz 480, freeze 10 và seed 0. Mục tiêu là tìm ra cách kết hợp dữ liệu thật, dữ liệu synthetic và augmentation để cải thiện kết quả trên ảnh thật.

**Thử nghiệm thu1: Kết hợp 30 ảnh thật và 200 ảnh synthetic**

Tôi giả thuyết rằng việc bổ sung thêm dữ liệu synthetic vào tập ảnh thật sẽ giúp mô hình học được nhiều đặc điểm của đối tượng hơn và cải thiện khả năng tổng quát hóa.

Kết quả AP50 trên ảnh thật đạt 43.4, thấp hơn baseline `real_only` 4.9 điểm. Điều này cho thấy việc bổ sung quá nhiều ảnh synthetic chưa chắc đã cải thiện hiệu suất trên dữ liệu thật. Vì vậy, tôi quyết định giảm số lượng ảnh synthetic ở lượt tiếp theo.

**Thử nghiệm thu2: Giảm số lượng ảnh synthetic xuống 100**

Tôi tiếp tục sử dụng 30 ảnh thật và giảm số ảnh synthetic từ 200 xuống 100. Giả thuyết là việc giảm tỷ lệ dữ liệu synthetic có thể hạn chế ảnh hưởng của sự khác biệt giữa hai miền dữ liệu.

Kết quả AP50 trên ảnh thật đạt 48.4, gần bằng baseline `real_only` và tốt hơn thu1. Vì vậy, tôi giữ số lượng 100 ảnh synthetic để tiếp tục thử nghiệm với augmentation.

**Thử nghiệm thu3: Bổ sung augmentation lật ngang**

Tôi giả thuyết rằng augmentation lật ngang (`fliplr`) có thể giúp mô hình học được thêm các biến thể về vị trí và hướng xuất hiện của đối tượng.

Thử nghiệm sử dụng 30 ảnh thật, 100 ảnh synthetic và augmentation lật ngang. Kết quả AP50 trên ảnh thật đạt 51.0, tăng 2.7 điểm so với baseline `real_only`.

Kết quả này cho thấy augmentation lật ngang có tác động tích cực đến hiệu suất của mô hình trong thử nghiệm. Vì vậy, tôi tiếp tục thử nghiệm với các phương pháp augmentation khác.

**Thử nghiệm thu4: Bổ sung Mosaic**

Tôi giả thuyết rằng Mosaic có thể giúp mô hình tiếp xúc với nhiều cách bố trí đối tượng và bối cảnh ghép khác nhau hơn trong quá trình huấn luyện.

Tôi sử dụng 30 ảnh thật, 100 ảnh synthetic và Mosaic với hệ số 0.5.

Kết quả AP50 trên ảnh thật đạt 46.9. Mức này thấp hơn baseline `real_only` 1.4 điểm và thấp hơn thu3 4.1 điểm. Vì vậy, Mosaic 0.5 không cải thiện AP50 tổng thể trong cấu hình thử nghiệm này.

**Dữ liệu synthetic và kiểm tra augmentation**

Về dữ liệu synthetic, tôi sử dụng:
- Baseline `synth_only`: 448 ảnh synthetic.
- Thu1: 200 ảnh synthetic.
- Thu2, thu3 và thu4: mỗi lượt sử dụng 100 ảnh synthetic.

Cách lọc dữ liệu: các lượt thu1 và thu2 không đặt điều kiện theo cảnh ngày/đêm, mưa, sương hoặc số lượng vật thể. Tập synthetic được chọn ngẫu nhiên theo seed `0`, lần lượt lấy 200 ảnh cho thu1 và 100 ảnh cho thu2–thu4.

Qua kiểm tra các ảnh batch, tôi nhận thấy lật ngang tạo thêm chiều biến thể cho vị trí đối tượng, còn Mosaic ghép nhiều cảnh vào cùng một ảnh. Tôi cần kiểm tra kỹ để các đối tượng vẫn rõ ràng và bounding box còn khớp sau khi biến đổi.

Các ảnh được sử dụng để kiểm tra gồm:
- `results/thu3_batch.jpg`
- `results/thu4_batch.jpg`

Hai lượt này không dùng `offline.copies`, nên không có `*_augmented.jpg`. Các ảnh batch giúp kiểm tra dữ liệu thật sự đưa vào model và phát hiện trường hợp bố trí hoặc ghép ảnh chưa phù hợp.

## 4. Kết quả và kết luận

**Bảng tổng hợp kết quả**

| Thử nghiệm | Dữ liệu và augmentation | Bước | imgsz | freeze | AP50 thật | car | person | Recall | Precision | AP50 synth |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| real_only | 30+0, không aug | 400 | 480 | 10 | 48.3 | 67.7 | 28.9 | 57.0 | 70.9 | 77.5 |
| synth_only | 0+448, không aug | 400 | 480 | 10 | 34.8 | 50.3 | 19.3 | 32.8 | 89.4 | 99.8 |
| thu1 | 30+200, không aug | 400 | 480 | 10 | 43.4 | 68.2 | 18.6 | 53.1 | 72.3 | 99.8 |
| thu2 | 30+100, không aug | 400 | 480 | 10 | 48.4 | 69.2 | 27.6 | 60.2 | 72.0 | 99.8 |
| thu3 | 30+100, fliplr | 400 | 480 | 10 | 51.0 | 72.2 | 29.8 | 57.8 | 78.7 | 99.6 |
| thu4 | 30+100, mosaic | 400 | 480 | 10 | 46.9 | 68.2 | 25.5 | 59.4 | 69.1 | 99.7 |

Từ kết quả trên, tôi lựa chọn thu3 là cấu hình tốt nhất trong các thử nghiệm đã thực hiện vì đạt AP50 trên ảnh thật là 51.0, cao hơn baseline `real_only` 2.7 điểm. Thu3 cũng đạt AP50 của lớp `car` là 72.2 và Precision là 78.7, cao nhất trong bảng.

Tuy nhiên, thu4 chỉ đạt 46.9 AP50 tổng thể dù dùng augmentation nâng cao Mosaic. Điều này cho thấy Mosaic có thể cần thêm điều chỉnh epoch, tỷ lệ hoặc tỷ lệ dữ liệu thật/synthetic trước khi mang lại lợi ích trong cấu hình hiện tại.

Qua các thử nghiệm, tôi nhận thấy việc bổ sung dữ liệu synthetic không phải lúc nào cũng giúp mô hình hoạt động tốt hơn trên ảnh thật. Cụ thể, thu1 sử dụng 200 ảnh synthetic chỉ đạt 43.4 AP50, trong khi thu2 giảm xuống 100 ảnh synthetic đạt 48.4. Khi dùng augmentation đơn giản, thu3 cải thiện lên 51.0; trong khi Mosaic ở thu4 giảm xuống 46.9.

Như vậy, việc lựa chọn số lượng dữ liệu synthetic phù hợp và áp dụng augmentation có ảnh hưởng đến hiệu suất của mô hình. Trong phạm vi thử nghiệm này, cấu hình thu3 cho kết quả tốt nhất về AP50 tổng thể trên ảnh thật.

Tuy nhiên, kết quả vẫn còn một số hạn chế. Tập dữ liệu đánh giá chỉ gồm 24 ảnh thật nên chưa thể đại diện đầy đủ cho các điều kiện thực tế khác nhau. Ngoài ra, khả năng nhận diện lớp `person` vẫn còn thấp hơn đáng kể so với lớp `car`.

Trong thời gian tới, cần thử nghiệm trên tập dữ liệu thật lớn và đa dạng hơn, đồng thời tiếp tục kiểm tra các trường hợp bỏ sót hoặc nhận diện chưa chính xác để đánh giá rõ hơn khả năng tổng quát hóa của mô hình.

Qua Day 18, tôi đã thực hiện rà soát nhãn, xây dựng baseline và tiến hành các thử nghiệm kết hợp dữ liệu thật với dữ liệu synthetic. Tôi cũng thử nghiệm các phương pháp augmentation như lật ngang và Mosaic để cải thiện kết quả nhận diện.

Kết quả tốt nhất đạt được là AP50 51.0 trên ảnh thật với cấu hình thu3. So với baseline `real_only` đạt 48.3, mô hình đã cải thiện 2.7 điểm AP50.

Qua bài thực hành, tôi hiểu rõ hơn ảnh hưởng của chất lượng dữ liệu, tỷ lệ dữ liệu synthetic và augmentation đến quá trình huấn luyện mô hình. Đồng thời, tôi nhận thấy cần đánh giá trên dữ liệu thật một cách cẩn thận thay vì chỉ dựa vào kết quả cao trên dữ liệu mô phỏng.