# Tách loss S1b và chạy tiếp phép đo fusion

**Kết quả đọc trực tiếp từ UIT-HPC ngày 28/12/2026.** Job 502934 dừng ở phần đo T02 sau khi hoàn thành T04. Đã kiểm tra hash bốn checkpoint cuối, 62.258 lượt mẫu và 15.565 cập nhật mỗi nhánh, hash lịch mẫu trùng nhau. Chấm lại 52.095 bản ghi, gồm năm cấu hình × ba điều kiện × 3.473 câu. Mọi điểm MMF khớp dự đoán lưu. So sánh theo cặp, 10.000 bootstrap theo cụm ảnh, seed 42. Các khoảng dưới đây là CI 95%, đơn vị điểm phần trăm.

## Thiết lập và cách đọc

Cùng kiến trúc S1b spatial residual sau Merger, Qwen2.5-VL-3B đóng băng. Huấn luyện từ đầu trên 19.758 ảnh / 31.129 câu train_inner, hai epoch, seed 42, lịch khoảng 40% CLEAN và 60% LR4. AdamW 2e-4, weight decay 0,01, tích lũy 4 và clip 1. Đánh giá toàn bộ val_inner 2.195 ảnh / 3.473 câu ở CLEAN, LR4 và Gaussian Blur radius 2. Không train Blur trong lượt này. Bộ val đã dùng phát triển, không phải tập test độc lập.

Loss đầy đủ là CE đáp án + MSE tới feature CLEAN + hệ số phạt Δ². MSE có hệ số 1. Phạt Δ² là 0,01 trên LR4 và 0,11 trên CLEAN. no_feature vẫn giữ CE và phạt Δ. no_vqa giữ MSE và phạt Δ. no_reg giữ CE và MSE. Thay đúng một thành phần trong mỗi nhánh. A0 không train.

| Nhánh | Thành phần còn lại | CLEAN % | LR4 % | Blur % |
|---|---|---:|---:|---:|
| A0 | Qwen gốc | 83,930 | 65,609 | 69,951 |
| S1b đầy đủ, uniform | CE + MSE + phạt Δ | 85,468 | 66,758 | 72,537 |
| no_feature | CE + phạt Δ | **86,594** | **68,005** | **72,871** |
| no_reg | CE + MSE | 85,799 | 67,080 | 72,462 |
| no_vqa | MSE + phạt Δ | 83,547 | 64,535 | 69,522 |

Mốc uniform trong bảng là S1b được train lại với cùng ngân sách. Không lấy checkpoint 11305 hoặc S1b của nghiên cứu khác làm mốc chính. Điều này tránh trộn chênh lệch do lượt train và lượt sinh.

## Tác động của từng thành phần

| Nhánh trừ S1b đầy đủ | CLEAN [CI] | LR4 [CI] | Blur [CI] |
|---|---:|---:|---:|
| Bỏ MSE | **+1,126 [0,523, 1,755]** | **+1,247 [0,598, 1,899]** | +0,334 [−0,336, 1,008] |
| Bỏ phạt Δ | +0,331 [−0,232, 0,902] | +0,322 [−0,265, 0,915] | −0,075 [−0,686, 0,549] |
| Bỏ CE đáp án | **−1,921 [−2,802, −1,064]** | **−2,223 [−3,142, −1,329]** | **−3,015 [−3,943, −2,093]** |

CI là khoảng cho từng contrast, không phải khoảng đồng thời. Bảng T04 gốc đã áp dụng Holm cho họ 12 phép so, kể cả A0 trừ uniform. Bỏ MSE trên CLEAN/LR4 vẫn có p_Holm = 0,0024, bỏ CE ở cả ba miền có p_Holm = 0,0012. Không thấy lợi ích rõ khi bỏ regularization. CI chứa 0 không chứng minh hai cách tương đương.

**Kết luận mạnh nhất trong phạm vi cấu hình này.** CE đáp án rất quan trọng. MSE đều toàn ảnh với hệ số 1 làm hạn chế chất lượng VQA trên CLEAN và LR4. Chưa có bằng chứng rằng mọi giám sát CLEAN đều gây hại, hoặc rằng hệ số nhỏ hơn và giám sát có chọn lọc cũng thất bại. Cần giữ no_feature làm đối chứng cho các loss relational, utility và routing.

no_feature vẫn là mô-đun hiệu chỉnh latent học được ngoài Qwen. Không thay kiến trúc sang A1, không gắn LoRA A2 và không cập nhật Qwen. Vì không còn mục tiêu ghép feature CLEAN, kết quả này thể hiện giá trị hiệu chỉnh phục vụ tác vụ, chưa tự chứng minh khôi phục thông tin ký tự đã mất.

## Lợi ích phục hồi riêng và bảo toàn đáp án

So no_feature với A0, CLEAN tăng 2,663 điểm, LR4 tăng 2,396 [1,456, 3,320] và Blur tăng 2,920 [1,958, 3,905]. Tuy nhiên, câu hỏi quan trọng hơn là bỏ MSE có đặc biệt giúp ảnh suy giảm hay chỉ giúp hành vi trả lời chung.

Hiệu số tương tác (no_feature − uniform) trên LR4 trừ trên CLEAN bằng **+0,121 [−0,746, 0,985]**. Chưa xác nhận lợi ích của bỏ MSE tập trung riêng ở LR4. Không thể quy toàn bộ mức tăng cho phục hồi nét chữ.

Trên LR4, khi chuyển từ uniform sang no_feature có **70 câu từ 0 lên 1 và 35 câu từ 1 xuống 0**. Nếu xét ngưỡng trọn điểm, kể cả điểm lẻ, có 89 câu lên trọn điểm và 49 câu mất trọn điểm. Các con số này so với uniform, không phải A0. Cần tiếp tục xem nhóm 35 câu hỏng trước khi kết hợp preservation.

## Chi phí đã ghi

| Nhánh | Thời gian train ghi trong COMPLETE, giờ | Peak CUDA train, GiB |
|---|---:|---:|
| uniform | 7,46 | 7,60 |
| no_feature | 6,92 | 7,58 |
| no_reg | 7,04 | 7,59 |
| no_vqa | 4,02 | 7,41 |

Trường seconds_this_session chỉ đo phiên train được ghi, không gồm tải model, probe, đánh giá hoặc các phiên trước nếu có resume. Chưa có benchmark latency/TFLOPs suy luận riêng bốn checkpoint trong T04. Kiến trúc không đổi, số token không đổi nhưng đầu ra sinh có thể thay đổi độ dài. Không suy luận latency từ thời gian train.

## Lỗi T02 và job chạy tiếp

FusionQwen.replacement yêu cầu danh sách feature theo từng ảnh, đúng thứ tự image_grid_thw. Code cũ cat hai feature rồi truyền một tensor vào hàm này, dẫn đến kiểm tra len(feature) theo số token thay vì số ảnh. Bản sửa truyền danh sách hai tensor sau khi chỉ áp dụng S1b vào full ảnh. Tensor cat chỉ còn dùng đếm tổng token. Giữ query gốc, crop không phục hồi, pad20 và hai chế độ fair576/native.

Không sửa script cũ để bảo toàn protocol và checksum kết quả. Mã sửa nằm trong thư mục mới trên HPC

/datastore/dungmt/textvqa/Tuan/qlrg-latent-next/runs/fusion-cost-recovery-v1

Đã submit **522539**, tên qlrg-fusion-cost, một MIG 35 GB, 6 giờ, không dependency. PENDING vì AssocGrpJobsLimit khi ghi nhận. Chỉ thực thi fusion_live_cost.py và tổng hợp các tệp kết quả đã có. Không gọi train hoặc đánh giá lại T01/T03/T04/T05/T06. Giữ nguyên log lỗi 502934. Sau thành công, ghi T02 kèm nguồn recovery, marker hoàn thành T02 và tổng hợp COMPLETE cũ.

Đo 40 ảnh đầu manifest, mỗi ảnh lấy câu đầu, ba lần mỗi mode và ba ảnh làm nóng mỗi mode. Tổng 240 mẫu đo. Có selector Vision-RL2 7B chạy thật ở tiến trình riêng, tải ảnh, suy giảm, PNG IPC, pad20, processor, encoder, S1b full và Qwen sinh cố định 8 token. Không tính tải trọng số. VRAM reader và selector đo riêng, không cộng peak để khẳng định peak toàn hệ. Job này đo latency, không thêm TFLOPs selector. Không phải đánh giá accuracy crop.

Kiểm thử CPU tái hiện lỗi truyền tensor cat và xác nhận logits hai ảnh bằng đường native, đồng thời sinh đủ 8 token trên Qwen thu nhỏ ngẫu nhiên. Không có accuracy 3B trong kiểm thử này. Job GPU có identity native/injected riêng cho fair/native trong lượt làm nóng. Lưu từng mẫu đo thành shard để tiếp tục nếu lỗi.

## Bước tiếp theo

1. Đưa no_feature vào mọi bảng đánh giá loss mới, cùng A0 và S1b đầy đủ. Chưa cần train lại nhánh này.
2. Thử giảm hệ số feature MSE và so với CE + phạt Δ, ưu tiên đo xung đột gradient CE/MSE trên token chữ và ngữ cảnh. Không kết luận từ loss feature nhỏ.
3. Đọc kết quả activation patching và routing trước khi chọn kiến trúc tiếp theo. Các ứng viên cần vượt đối chứng no_feature để chứng minh ích lợi của giám sát mới.
4. Xác nhận với seed khác khi chọn được ứng viên. Một seed và val_inner đã dùng nhiều lần chưa đủ kết luận tổng quát.

Nguồn tái lập gồm T04.json, analysis.json, analyze.py, test.log và SHA256 trong thư mục này. analysis.json có băm checkpoint cuối, lịch mẫu, CI chấm lại và chuyển trạng thái. Không có kết quả GPU mới của 522539 tại thời điểm ghi.
