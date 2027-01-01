# Phân tích Notebook 06 — PSU ablation

Nguồn: `notebook06_results.zip` đã tải về. Hai nhánh khởi tạo cùng Enhancer, dùng đúng cùng `sample_keys` ở cả 800/800 optimizer updates; mỗi nhánh hoàn thành 800 bước, không có skipped/nonfinite update. Chọn checkpoint tốt nhất bằng capped macro CER trên cùng holdout 150 crop: **PSU bước 700**, **không PSU bước 300**. Đánh giá recognition dùng 200 crop đã xem trong Notebook 03; TextVQA dùng cùng 1.000 câu/ROI của Notebook 04. Đây là một seed và các cohort đã được dùng trong project.

## Kết quả chính

| Cấu hình | Capped macro CER ↓ | Corpus CER ↓ | Word accuracy ↑ | TextVQA soft accuracy ↑ |
|---|---:|---:|---:|---:|
| Raw blurred | 0.6713 | 1.1195 | 26.31% | — |
| Clean | 0.4105 | 0.5308 | 65.01% | — |
| Baseline TextVQA, không Enhancer | — | — | — | 68.27% |
| Enhancer + PSU | 0.6112 | 0.6662 | 27.71% | 68.86% |
| Enhancer không PSU | 0.6184 | 0.7355 | 27.59% | **69.27%** |

**OCR:** PSU có CER thấp hơn không PSU 0.0072, nhưng paired bootstrap CI95% **[-0.0251, +0.0114]** chứa 0. Trên 200 crop, PSU tốt hơn 29, kém hơn 18, bằng nhau 153. Cả hai Enhancer đều cải thiện capped macro CER so với raw: PSU −0.0601 (CI95% [-0.0948, -0.0283]); không PSU −0.0529 (CI95% [-0.0834, -0.0252]). Các CI raw được tính lại từ `recognition_*.json` bằng paired bootstrap 4.000 lần, seed 1337.

**TextVQA:** PSU − không PSU = **−0.41 điểm phần trăm**, image-cluster CI95% **[-1.10, +0.24] pp**. PSU tốt hơn trên 6 câu, kém trên 12, không đổi điểm trên 982; 67 câu đổi chuỗi câu trả lời, nhưng chỉ 18 câu đổi điểm. So với baseline, PSU +0.59 pp (CI95% [-0.69, +1.90]); không PSU +1.00 pp (CI95% [-0.19, +2.22]). Cả ba khoảng tin cậy so sánh TextVQA đều chứa 0: chưa chứng minh được PSU gây hại, không PSU tốt hơn, hoặc một Enhancer tốt hơn baseline trên cohort này.

## Training và feature diagnostics

- Holdout best capped macro CER: PSU 0.64147 (bước 700); không PSU 0.64390 (bước 300). Ở cùng bước 300, hai nhánh gần như bằng nhau: 0.6440 và 0.6439. Ở bước 800: 0.6499 và 0.6478. Không có ưu thế PSU ổn định theo từng mốc.
- CE train trung bình 50 bước đầu/cuối: PSU 3.2595 → 2.8609; không PSU 3.2589 → 2.8619. Mean optimizer-step time: 7.92 s với PSU, 7.72 s không PSU (~2.7% chênh lệch trong log; chưa tính toàn bộ runtime).
- Gradient probe ban đầu: Enhancer nhận norm 0.1466 từ OCR CE và 0.00000377 từ PSU đã nhân weight 0.01; cosine −0.010. PSU head nhận gradient 0.1110. Một probe chỉ mô tả tín hiệu tại một batch, không kết luận động lực học toàn quá trình.
- Residual/input ratio: 0.4906 PSU, 0.4917 không PSU. Token cap fraction: 91.76% PSU, 92.37% không PSU. Feature behavior rất gần nhau; không thấy cơ chế rõ ràng giải thích khác biệt VQA từ các thống kê này.
- Có đủ 3.000/3.000 dự đoán TextVQA, không có inference error. Mean latency 3.501 s baseline, 3.433 s PSU, 3.433 s không PSU. PSU không được gọi tại inference; chênh lệch latency không phải bằng chứng PSU làm inference nhanh hơn.

## Giới hạn quan trọng

Hai nhánh đã train công bằng từ cùng initialization, cùng 800 sample-key sequences và cùng optimizer-update budget. Tuy nhiên báo cáo đánh giá **best checkpoints ở hai bước khác nhau (700 so với 300)**. Vì thế chênh lệch cuối giữa hai best checkpoints bao gồm cả checkpoint selection/tổng thời lượng tiếp tục train, không phải ước lượng thuần tác dụng PSU tại cùng bước. Chỉ có `best.pt` và `last.pt` được xuất; không có prediction cho cả hai nhánh ở cùng bước 300 hoặc 700 để làm paired TextVQA ở matched step.

## Quyết định cho Notebook 07

Theo quy tắc đã khóa trong Notebook 07 (chỉ giữ PSU khi TextVQA PSU−không PSU dương **và** CER PSU−không PSU không dương), kết quả này chọn **bỏ PSU**, dùng `checkpoints/no_psu/best.pt` bước 300 làm checkpoint chung cho hai nhánh 07. Đây là quyết định thực dụng cho thí nghiệm tiếp theo, **không** phải kết luận PSU gây hại hoặc không có giá trị. Nếu muốn giữ thiết kế gốc 02b_v2 để trả lời một câu hỏi khác, cũng được, nhưng cần báo cáo rõ đó là continuation có PSU và không dùng kết quả 06 để chọn policy.

ROI cache đã tạo cho Notebook 07 trước đó chỉ phụ thuộc ảnh blur + câu hỏi + Qwen grounder, không phụ thuộc trọng số Enhancer/PSU; có thể tái sử dụng khi đổi checkpoint nếu manifest train khớp. Không được tái sử dụng checkpoint/log huấn luyện 07 từ chính sách cũ sau khi đổi reference.
