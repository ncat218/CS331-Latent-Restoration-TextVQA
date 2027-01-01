# SỔ TAY PHƯƠNG PHÁP BLURRY TEXTVQA

Mỗi mục là một trang học tập: khái niệm, vai trò trong project và giới hạn của kết quả.

## 01. Bài toán TextVQA

Ảnh chứa chữ, câu hỏi và 10 đáp án người chú giải. Model phải xác định đúng vùng chữ, đọc và suy luận. OCR đúng toàn ảnh chưa chắc VQA đúng vì câu hỏi chỉ cần một phần.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

\pagebreak

## 02. Gaussian blur

Convolution Gaussian làm mềm biên ký tự. Bán kính r là biến kiểm soát. NB09 cho thấy tăng r làm điểm giảm mạnh. Gaussian blur không mô phỏng hết motion blur hoặc compression.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** Nếu ảnh có chữ “JR HIGHWAY BUS” và câu hỏi hỏi dòng dưới ký tự Nhật, chỉ đọc “HIGHWAY BUS” vẫn chưa đủ. Q34803 từ NB14 là ví dụ thật: raw score 0, enhanced score 1 khi thêm “JR”.

**Cần nhớ:** Điểm dễ nhầm: TextVQA không phải một bảng điểm OCR đơn thuần.

\pagebreak

## 03. TextOCR

TextOCR cung cấp transcript, word bounding box và image ID. Box dùng để giám sát hoặc đo độ phủ, không mặc nhiên là chữ liên quan câu hỏi. Phải kiểm annotation coverage trước audit.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** Ở r0–r4 của NB09, raw giảm 78,79 xuống 43,36%. Enhancer cũng giảm 79,57 xuống 44,30%. Đường chênh enhanced−raw không đủ để nói phương pháp chịu mọi mức mờ; chỉ r2 có CI dương rõ theo report.

**Cần nhớ:** Hãy nói rõ mức blur trước khi nêu điểm.

\pagebreak

## 04. ROI geometry

ROI theo question_id phải thuộc đúng image_id. Kiểm tra bbox trong biên ảnh, coordinate convention, expansion, fallback và manifest. Cache chỉ đáng tin khi source/config/hash tương ứng.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** Một box được chứa trọn ROI có thể là nhãn nền, còn chữ hỏi nằm ngoài crop. Khi tính coverage, cần tách fully contained, partially contained và non-intersecting. Nếu không có annotation đối ứng, đánh dấu missing thay vì gán 0.

**Cần nhớ:** Điểm dễ nhầm: coverage 0 và annotation missing khác nhau.

\pagebreak

## 05. Qwen vision encoder

Qwen2.5-VL chia ảnh thành patch rồi merger tạo token 2048 chiều. Source config: depth 32, hidden 1280, patch 14, merge 2. Trong adaptive, số token biến theo kích thước ảnh.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** Một bbox [x1,y1,x2,y2] phải được so với width/height của đúng ảnh, không dùng kích thước sau resize để xác nhận tọa độ ảnh gốc. ROI cache từ lần code cũ không được tự động tin nếu hash generator hoặc preprocessing đổi.

**Cần nhớ:** Checklist: image_id, dimensions, bbox, fallback, source hash.

\pagebreak

## 06. Global và ROI

Global cho ngữ cảnh, ROI phóng chữ. Một nguồn đơn lẻ có thể thiếu thông tin. NB15 global-only 61,95, ROI-only 43,85, raw fusion 63,78, enhanced fusion 65,18 trong letterbox.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** Ảnh tỉ lệ ngang và ảnh dọc có số token khác nhau khi resize adaptive. Trong NB14 có case 888 global + 280 ROI token. Con số 288+288 ở NB15 là letterbox cố định, không phải trần token chung của các notebook.

**Cần nhớ:** Khi hỏi fairness, nêu preprocessing trước điểm.

\pagebreak

## 07. PlugNet

Paper gốc dùng FSM, FEM, PSU cho CNN–LSTM scene text recognition. Dự án lấy ý tưởng phục hồi feature và train-only PSU, nhưng đặt enhancer trên token Qwen hậu merger.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** NB14 O10 global sạch/ROI mờ đạt 79,59%, còn O01 global mờ/ROI sạch 72,96%. Đây là phép can thiệp sạch để chẩn đoán, không phải ranking giữa hai module. NB15 kiểm fusion trong protocol letterbox riêng.

**Cần nhớ:** Không suy từ một oracle thành kiến trúc production.

\pagebreak

## 08. Enhancer bốn mức

Module có biến đổi LayerNorm/Linear nhiều mức, GELU, depthwise convolution 3×3 và MLP. Đầu ra cùng chiều token để cộng residual. Full variant NB08 có 12.900.353 tham số.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** FSM và FEM trong paper gốc xử lý representation cho recognizer CNN–LSTM. Enhancer của dự án xử lý Qwen token và câu trả lời VQA. PSU xuất hiện trong một arm train NB06 rồi bỏ ở inference. Nêu rõ đâu là paper-derived, đâu là engineering choice.

**Cần nhớ:** Không gọi module hậu merger là PlugNet nguyên bản.

\pagebreak

## 09. Residual zero-init

y=x+gate·cap(delta,x). Output zero-init khiến lúc đầu gần identity. Gate và cap giảm khả năng phá đặc trưng ban đầu; chúng không bảo đảm từng câu sau train đều tốt.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** NB08 cùng 800 update cho full 69,08%, single-level 69,06%, no-spatial 69,07%. Chênh 0,01–0,02 điểm không thể chứng minh cấu trúc sâu hơn hữu ích; cũng không chứng minh nó không thể hữu ích nếu dữ liệu/budget đổi.

**Cần nhớ:** Luôn nêu đối chứng và budget.

\pagebreak

## 10. Cap tương đối

Source đặt relative update tối đa 0,5 từng token. NB03 91,35% token chạm cap. NB05 giảm strength 0,75 không cải thiện confirmation; dấu hiệu chạm cap không chứng minh cap là nguyên nhân.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** Nếu Δ=0 lúc khởi đầu, output bằng x dù gate khác 0. Sau vài update, Δ thay đổi và giới hạn cap có thể tác động. Q35363 minh họa cập nhật cũng có thể làm answer xấu đi: raw “R” score 1, enhanced “I” score 0,3.

**Cần nhớ:** Identity ở step 0 không bảo vệ mọi prediction về sau.

\pagebreak

## 11. OCR loss và PSU

OCR cross entropy dạy transcript từ ROI. PSU là giám sát phụ train-only. NB06 PSU có CER hơi tốt hơn nhưng không có lợi ích VQA chắc so no-PSU.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** Khi 91,35% token chạm cap, cap có thể chi phối training/inference. Nhưng test NB05 scale 0,75 cho 67,79% so 68,01% ở 1,0 với CI qua 0. Dấu hiệu cơ chế không thay phép kiểm can thiệp.

**Cần nhớ:** Đừng suy nguyên nhân chỉ từ thống kê chạm trần.

\pagebreak

## 12. Soft accuracy

Source dùng leave-one-out agreement trên 10 đáp án đã chuẩn hóa. Score mỗi câu có thể nằm giữa 0 và 1; mean là soft accuracy. Không thay bằng exact match.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** Nếu PSU có lợi cho OCR nhưng không cho TextVQA, nhiệm vụ phụ có thể kéo đặc trưng về transcript mà không giúp chọn đáp án. NB06 PSU 68,86% và no-PSU 69,27%; CI hiệu PSU−noPSU bao 0. Chọn no-PSU là lựa chọn thực nghiệm, không tuyên bố PSU vô dụng mọi nơi.

**Cần nhớ:** PSU train-only không tăng chi phí inference.

\pagebreak

## 13. CER và CE

Corpus CER cộng edit distance trước khi chia tổng ký tự. Macro CER mean từng crop; capped chặn từng crop ở 1. Teacher-forced CE là likelihood transcript với prefix đúng.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** Q35363 raw “R” score 1 và enhanced “I” score 0,3 vì annotator trả các chữ khác nhau. Soft score không chỉ là 0/1. Một thay đổi chuỗi đáp án có thể vẫn giữ nguyên score; NB03 có 261 câu đổi chuỗi nhưng chỉ 54 câu đổi điểm.

**Cần nhớ:** Báo số changed answers và changed scores riêng.

\pagebreak

## 14. Bootstrap ghép cặp

Dùng cùng câu hỏi và input cho hai arm, tính chênh từng câu. Resample theo đơn vị độc lập thích hợp, như image cluster nếu nhiều câu chung ảnh. CI chứa 0 chưa xác nhận chiều hiệu.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** Nếu một crop có transcript dài 2 ký tự và sai 4 edit, CER crop là 2; capped CER biến thành 1. Corpus CER lại cộng edit trên mọi ký tự, nên từ dài có trọng lượng hơn. Vì vậy ba con số CER không được gọi chung là “CER” mà thiếu định nghĩa.

**Cần nhớ:** Đặt scope cap ở từng crop.

\pagebreak

## 15. Checkpoint và selection

Best checkpoint được chọn ở dev/holdout; test phải độc lập. NB02b best step 300, NB06 no-PSU best step 300. Tái dùng cohort lịch sử nhiều lần tạo selection bias.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** Cùng 1.000 question_id nhưng có thể ít hơn 1.000 image_id. Bootstrap theo question_id giả định các câu độc lập, có thể làm CI hẹp nếu cùng ảnh. NB14 nêu image-cluster CI, là lựa chọn phù hợp với cấu trúc ảnh/câu.

**Cần nhớ:** Nêu đơn vị resampling trong chú thích bảng.

\pagebreak

## 16. Oracle

NB14 thay ROI hoặc global bằng ảnh sạch. O01 ROI sạch 72,96 so R1 enhanced 69,20 và O00 raw 68,02. Oracle là phép đo dư địa, không phải phương pháp deploy từ ảnh mờ.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** Một checkpoint step 300 được chọn vì holdout CER nhỏ nhất thì không còn là phép đo độc lập trên holdout đó. NB16 có các số best-dev cao hơn fixed-step; kết luận primary phải dùng arm, bước và cohort đã khóa trước.

**Cần nhớ:** Hash gồm source, ROI, manifest, config để tránh resume sai.

\pagebreak

## 17. LoRA

LoRA học adapter hạng thấp, Qwen base frozen. NB16 3.686.400 adapter params; tương tác LoRA×enhancer −0,49 điểm CI bao 0.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** NB14 O00 68,02; R1 69,20; O01 72,96. Khoảng cách R1−O00 1,18 điểm, O01−R1 3,76 điểm. Không được nói enhancer đã phục hồi 1,18/4,94 phần trăm chữ vì đây là accuracy gap, không là tỉ lệ thông tin.

**Cần nhớ:** Oracle dùng ảnh sạch không sẵn có khi triển khai.

\pagebreak

## 18. Kết quả âm

NB07,08,10,11,12,13b,16 chưa thắng rõ trong budget tương ứng. Kết quả âm chỉ nói về protocol hiện có, không phủ nhận mọi khả năng của paper nguồn.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** NB16 C train LoRA trên raw và eval raw, D dùng cùng adapter nhưng eval enhanced; E/F tương tự với adapter train trên enhanced. So sánh factorial cần các hiệu có cùng cohort và fixed-step; tương tác −0,49 điểm với CI [-2,01;+1,01].

**Cần nhớ:** Best-dev là phân tích phụ.

\pagebreak

## 19. ROI text coverage

Đếm box contained/partial/non-intersecting, retained area và clipping. Box bị cắt không chắc là chữ cần hỏi; box đầy đủ không chắc ROI đúng ngữ nghĩa.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** NB11 KD âm trong setting này không nói KD-LTR paper sai. NB12 CAM âm cũng không phủ định mask refinement. Bản dự án đổi backbone, vị trí feature, loss và budget. Khi trả lời phản biện, nói chính xác “không có lợi ích được xác nhận trong protocol này”.

**Cần nhớ:** Không biến kết quả âm thành kết luận phổ quát.

\pagebreak

## 20. Cách trình bày

Nêu baseline clean–blur, cơ chế enhancer, OCR độc lập, VQA với CI, oracle và ablation âm, rồi giới hạn. Giữ NB15 tách protocol, NB17 ở hướng tiếp theo.

**Tự kiểm tra:** Hãy tự giải thích vì sao kết quả này không tự động bảo đảm TextVQA tăng trên một cohort mới.

**Ví dụ:** Nếu ROI có 10 box và 2 box cắt bởi biên, clipped-box percentage là 20%; nhưng chúng có thể là chữ không liên quan. Ngược lại một box duy nhất quan trọng bị cắt là lỗi lớn cho q. Geometry metric là proxy hình học; manual validation cần người thật.

**Cần nhớ:** Đừng biến overlap thành nhãn correctness.