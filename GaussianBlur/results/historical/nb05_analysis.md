# Phân tích output Notebook 05 (28/11/2026)

Nguồn: `notebook05_results.zip`. Đây là phân tích lại các artifact đã tải về; không chạy thêm Qwen và không thay đổi checkpoint, ROI hay prediction.

## Kiểm tra tính đầy đủ

- Checkpoint step 300, config hash `8f6e2cb52947fb61` trên mọi prediction.
- Development: 300 câu/300 ảnh, đủ 5 scale, 1.500 prediction; confirmation: 828 câu/828 ảnh, đủ 3 scale đã định, 2.484 prediction. Không có lỗi, bản ghi lặp, score thiếu, token budget hoặc ROI lệch giữa các scale cùng câu.
- Development và confirmation không giao nhau theo ảnh; 120 ảnh recognition development không giao hai cohort này. Không giao ảnh TextVQA Notebook 03/04 hoặc tập train/holdout 02b.
- Giới hạn phát hiện thêm: 200 ảnh recognition đã đánh giá trong Notebook 03 đều nằm lại trong cohort TextVQA mới: 53 development, 147 confirmation. Điều này trái mục tiêu loại trừ recognition set cũ; không gọi toàn bộ confirmation là ảnh chưa từng được đánh giá ở dự án.
- `vision_nonfinite`/`nonfinite_scores`: 0. VisionGuard báo clamp trên 35/300 ảnh development và 100/828 ảnh confirmation, nhưng cờ clamp giống hệt ở mọi scale của cùng ảnh. Feature diagnostics của token ROI sau scale ghi clamp fraction bằng 0; không có tín hiệu scale nhỏ làm giảm clamp.

## TextVQA

| Scale | Development (300) | Confirmation (828) |
|---:|---:|---:|
| 0.00 | 71,10% | 66,98% |
| 0.25 | 71,47% | Không chạy theo protocol |
| 0.50 | 71,20% | Không chạy theo protocol |
| 0.75 | **72,17%** | 67,79% |
| 1.00 | 71,27% | **68,01%** |

Scale 0,75 được chọn đúng quy tắc đã khóa trên development. Nó hơn 1,00 **+0,90 điểm phần trăm** trên development, nhưng kém **−0,22 điểm phần trăm** trên confirmation: CI95% ghép cặp theo ảnh **[−0,93; +0,50]** điểm phần trăm. CI chứa 0, nên chưa xác nhận 0,75 tốt hơn hoặc tương đương 1,00. Trên confirmation, so với baseline 0,00: scale 1,00 đạt **+1,03 pp**, CI [−0,27; +2,27], 24 câu tăng điểm/18 giảm; scale 0,75 đạt **+0,81 pp**, CI [−0,25; +1,90], 19 tăng/15 giảm. Scale 0,75 giảm 3 ca giảm điểm nhưng cũng mất 5 ca tăng điểm. Dự đoán đổi 163 câu so với baseline ở scale 0,75, so với 223 câu ở scale 1,00. So trực tiếp 0,75 với 1,00 có 82 câu đổi câu trả lời, nhưng chỉ 4 tăng điểm và 6 giảm điểm.

Phân tích độ nhạy **sau khi xem kết quả**, loại 147 ảnh confirmation giao với recognition Notebook 03, còn 681 câu: baseline 64,67%; scale 0,75 65,52%; scale 1,00 66,08%. Scale 0,75 trừ 1,00 = **−0,56 pp**, CI bootstrap [−1,42; +0,18]. Hướng kết quả vẫn không ủng hộ giảm residual; subset này không phải confirmation đã khóa trước.

## Recognition development (120 crop)

| Scale | CER crop có cap | CER corpus | Word accuracy | CE |
|---:|---:|---:|---:|---:|
| 0.00 | 0,6522 | 1,0772 | 32,35% | 3,3180 |
| 0.25 | 0,6317 | 0,8948 | 32,35% | 3,2304 |
| 0.50 | 0,6354 | 0,7358 | 32,75% | 3,1405 |
| 0.75 | 0,6304 | **0,6824** | **30,20%** | 3,0690 |
| 1.00 | **0,6106** | 0,7868 | **33,53%** | **3,0263** |

Bootstrap ghép cặp 10.000 lần theo crop: CER crop 0,75 − 1,00 = **+0,0197**, CI95% **[+0,0043; +0,0419]** (0,75 kém trên tập development này). 0,75 − raw = −0,0218, CI [−0,0558; +0,0101] (chưa chắc khác raw). 1,00 − raw = −0,0415, CI [−0,0809; −0,0061]. Các CI này chỉ mô tả 120 crop development, không phải recognition confirmation độc lập. CER corpus của 0,75 thấp hơn 1,00 do metric corpus nhạy với crop ngoại lệ; quy tắc chọn scale dùng CER crop có cap.

Quy tắc duy trì ít nhất 50% cải thiện CER gốc cho ngưỡng **0,631415**; 0,75 đạt **0,630390**, còn 0,25 trượt rất sát ở **0,631695**. Đây là quyết định theo point estimate, không phải chứng cứ chắc chắn giữ lợi ích nhận dạng. Trong 38 crop có chữ số, number exact là 7/38 ở raw, 6/38 ở cả 0,75 và 1,00; mẫu quá nhỏ để kết luận riêng về số.

## Feature diagnostics

Cap gốc kích hoạt trên khoảng **91,6% token** của 120 crop, đo trước scale. Mean residual/input ratio tăng theo công thức: 0 → 0,123 → 0,245 → 0,368 → 0,491. Cosine với clean giảm từ **0,557** ở raw xuống **0,524** ở 0,75 và **0,501** ở 1,00; relative L2 với clean tăng **1,129 → 1,212 → 1,274**. Dù cách clean xa hơn, scale 1,00 có CER crop tốt nhất và TextVQA confirmation cao hơn 0,75. Vì vậy độ gần clean không phải tiêu chí chọn scale. Tương quan 0,382 giữa distortion và accuracy trên 5 scale development chỉ mang tính mô tả, không chứng minh quan hệ nhân quả.

## Kết luận

Giả thuyết “giảm residual strength cải thiện TextVQA trong khi giữ lợi ích OCR” **không được confirmation ủng hộ**. Scale 0,75 thắng development nhưng không lặp lại trên confirmation; recognition development còn kém scale 1,00 theo CER crop và word accuracy. Chưa có căn cứ đổi phương pháp cuối sang scale 0,75 hoặc mở thêm grid search. Giữ scale 1,00 làm đối chứng hiện tại, đồng thời báo rõ lợi ích TextVQA so với baseline vẫn chưa chắc chắn do CI chứa 0. Hướng kế tiếp hợp lý là ablation PSU đã lên protocol ở Notebook 06, không tuning thêm residual dựa trên chính cohort này.

Giới hạn: một checkpoint, một bộ scale cố định, recognition development 120 crop, TextVQA confirmation 828 ảnh nhưng 147 ảnh đã từng xuất hiện trong recognition Notebook 03. Các subgroup và phân tích loại ảnh giao nhau là hậu kiểm.
