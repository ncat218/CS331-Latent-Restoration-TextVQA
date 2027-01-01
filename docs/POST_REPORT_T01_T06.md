> Archived author note. External-workspace links below are provenance references; use EXPERIMENT_INDEX.md for this export's runnable source and artifacts.

# Tổng hợp thực nghiệm S1b cho báo cáo CS331

Cập nhật ngày 28/12/2026. Tài liệu tập trung sáu thí nghiệm T01–T06, gồm phương pháp, thiết lập, bảng kết quả, kết luận có thể trình bày và giới hạn. Các con số đã đo được tách khỏi phần đang chờ chạy. Không dùng mã Slurm làm tên phương pháp trong bảng báo cáo.

## 1. Mục tiêu và workflow

**Câu hỏi nghiên cứu.** Có thể cải thiện Scene Text VQA trên ảnh suy giảm bằng cách hiệu chỉnh latent trước khi đưa vào Qwen đóng băng hay không? So với phục hồi RGB, phương pháp đánh đổi chất lượng và chi phí như thế nào? Thành phần loss nào thực sự giúp trả lời?

### Phương pháp chính

Ảnh LR4 → processor Qwen → Vision Transformer → Merger → S1b → visual token đã hiệu chỉnh + câu hỏi → LLM Qwen đóng băng → đáp án.

LR4 được tạo bằng giảm mỗi chiều ảnh xuống một phần tư, sau đó bicubic về kích thước ảnh gốc. S1b can thiệp sau Merger, trước decoder. Mỗi visual token có 2.048 chiều. Số token thay đổi theo kích thước ảnh và processor.

S1b dùng LayerNorm → Linear 2.048 xuống 224 → GELU → hai SpatialBlock → Linear 224 lên 2.048. Mỗi SpatialBlock gồm depthwise convolution 3×3, GELU và pointwise convolution 1×1, có residual. Module dự đoán Δ rồi cộng vào feature đầu vào. Tổng 1.029.152 tham số học được. Qwen giữ nguyên toàn bộ trọng số. Phương pháp không xuất ảnh RGB đã phục hồi.

Khi train, ảnh CLEAN cùng ảnh suy giảm tạo thành cặp giám sát. Loss gốc gồm CE đáp án, MSE feature CLEAN và phạt độ lớn Δ. Khi suy luận, chỉ cần ảnh suy giảm và câu hỏi.

### Đối chứng phục hồi RGB

Ảnh thật ở độ phân giải thấp W/4 × H/4 → SwinIR ×4 → ảnh RGB phục hồi → processor, ViT, Merger và Qwen gốc → đáp án.

Dùng checkpoint pretrained SwinIR-M classical SR ×4 trên DF2K, không finetune thêm trên TextVQA trong thí nghiệm này. SwinIR nhận cùng ảnh thấp phân giải trước bước phóng bicubic của đối chứng LR4. Không tạo CLEAN làm đầu vào cho SwinIR. Chỉ resize về canvas gốc nếu làm tròn kích thước khiến lệch tối đa vài pixel.

### Nhánh mở rộng full ảnh + crop

Ảnh LR4 + câu hỏi → Vision-RL² 7B chọn box → nới biên 20% → crop pixel → encode riêng full và crop. Chỉ full được hiệu chỉnh bằng S1b. Hai nhóm visual token cùng câu hỏi đi vào Qwen đóng băng. Fair dùng 288 token mỗi ảnh, tổng 576. Native dùng số token động của hai ảnh. Chi phí chọn vùng phải tính vào toàn pipeline.

## 2. Dữ liệu, độ đo và cách so sánh

| Nội dung | Thiết lập |
|---|---|
| Backbone | Qwen2.5-VL-3B-Instruct đóng băng |
| Module S1b | 1.029.152 tham số |
| Train_inner | 19.758 ảnh / 31.129 câu |
| Huấn luyện | 2 epoch, 62.258 lượt mẫu, 15.565 cập nhật, seed 42 |
| CLEAN khi train | Khoảng 40%, phần còn lại LR4 |
| Optimizer | AdamW, LR 2e-4, weight decay 0,01, tích lũy 4, clip norm 1 |
| Val_inner | 2.195 ảnh / 3.473 câu |
| Val chính thức | Không dùng cho các bảng T01–T06 dưới đây |
| Confidence interval | 10.000 paired bootstrap theo image ID, seed 42 |
| GPU đo chi phí | H200 MIG 2g.35gb, batch 1, Qwen BF16 |

TextVQA accuracy là trung bình điểm đồng thuận theo MMF, nhân 100. Mỗi câu có 10 đáp án của người gán nhãn. Sau chuẩn hóa, khớp với 1, 2, 3 hoặc ít nhất 4 người tương ứng 0,3, 0,6, 0,9 hoặc 1 điểm theo cách chấm loại từng người rồi lấy trung bình. Không dùng exact match một đáp án để thay metric VQA.

Các chênh lệch được tính trên cùng câu và cùng lượt đánh giá. CI theo cụm ảnh xử lý tương quan giữa các câu cùng ảnh, chưa phản ánh dao động khi train nhiều seed. CI dưới đây là khoảng cho từng phép so. T04 và T05 có kiểm định hoán vị theo ảnh, hiệu chỉnh Holm cho các họ contrast ghi trong JSON gốc.

Đơn vị chênh lệch là **điểm phần trăm**, ký hiệu pp. Ví dụ từ 65% lên 67% là tăng 2 điểm, không phải tăng tương đối 2%.

## 3. Trạng thái sáu thí nghiệm

| ID | Câu hỏi kiểm tra | Trạng thái | Cỡ mẫu chính |
|---|---|---|---|
| T01 | S1b so Qwen gốc và SwinIR về chất lượng, chi phí | Có kết quả | 3.473 câu accuracy, 40 ảnh timing, 10 ảnh FLOPs |
| T02 | Chi phí thực full phục hồi + crop, có selector | Chưa có số liệu hoàn chỉnh, đã sửa và submit lại | Dự kiến 40 ảnh × 3 lần × 2 chế độ |
| T03 | Thay CLEAN tại token chữ có hơn random cùng ngân sách? | Có kết quả | 2.181 ảnh / 3.452 câu |
| T04 | CE, MSE và phạt Δ đóng góp như thế nào? | Có kết quả mới | 2.195 ảnh / 3.473 câu |
| T05 | S1b có còn hiệu quả ở suy giảm nhẹ và nặng hơn? | Có kết quả | 2.195 ảnh / 3.473 câu |
| T06 | S1b có giúp Qwen chép đúng từ khi biết box? | Có kết quả | 2.180 ảnh, một từ mỗi ảnh |

T01, T05 và T06 dùng checkpoint S1b gốc của lần huấn luyện 11305. T04 train lại cả bốn nhánh cùng lịch để tách loss. Vì vậy không gộp các hàng S1b giữa các bảng thành một checkpoint duy nhất.

## 4. T01 — Qwen gốc, S1b và SwinIR

### 4.1. Chất lượng và chi phí

| Cấu hình | TextVQA LR4 % | Δ so Qwen gốc [CI 95%] | P50 ms | P95 ms | TFLOPs đăng ký | Peak VRAM GiB | Tham số module |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen gốc | 65,482 | Mốc | 386,87 | 687,13 | 11,0177 | 7,333 | 0 |
| Qwen + S1b | 67,285 | +1,802 [0,853, 2,731] | 384,29 | 627,37 | 11,0197 | 7,337 | 1.029.152 |
| SwinIR → Qwen | **70,849** | +5,367 [4,177, 6,563] | 704,06 | 1.100,27 | 12,3709 | 7,886 | 11.900.199 |

SwinIR hơn S1b **3,565 điểm [2,242, 4,847]**, đồng thời P50 cao hơn **319,77 ms**, khoảng 1,83 lần. S1b thêm khoảng 0,00193 TFLOPs so Qwen gốc trong bộ đo này. SwinIR thêm khoảng 1,35314 TFLOPs so Qwen gốc. Các giá trị là chi phí toàn pipeline được bộ đếm hỗ trợ, không phải riêng module.

### 4.2. Protocol chi phí

Accuracy dùng 3.473 câu, token ảnh trung bình 929,52. Timing dùng cùng 40 ảnh đầu manifest, mỗi ảnh ba lần, ba lượt làm nóng, CUDA đồng bộ, sinh cố định 8 token. Trung bình token trên 40 ảnh là 937,55, còn 10 ảnh FLOPs là 945,20. Không dùng 929,52 để mô tả riêng cỡ token của bộ timing.

Mỗi arm đo trong tiến trình riêng. Phạm vi gồm tải và chuẩn bị ảnh theo pipeline, processor, encoder, module nếu có và decoder. Không gồm tải trọng số ban đầu. Các arm chạy lần lượt, không xen kẽ toàn bộ phép đo giữa model. Vì vậy sai số thời điểm chạy hoặc trạng thái phần cứng vẫn có thể tồn tại.

TFLOPs là số phép toán của các operator PyTorch ghi nhận, không phải TFLOP/s và có thể bỏ sót operator. P50 là trung vị thời gian, P95 là ngưỡng mà 95% lượt đo không vượt qua.

P50 S1b thấp hơn Qwen 2,57 ms nhưng CI bootstrap của **hiệu hai P50** là [−5,60, 1,39] ms, chứa 0. **Không kết luận S1b nhanh hơn Qwen gốc.** Phải phân biệt hiệu hai P50 với trung vị các chênh lệch từng ảnh.

### 4.3. Đoạn kết luận có thể dùng

“Hiệu chỉnh latent bằng S1b cải thiện 1,802 điểm TextVQA so với Qwen gốc trên cùng tập đánh giá. So với phục hồi RGB bằng SwinIR, S1b có độ chính xác thấp hơn nhưng giảm thời gian xử lý và chi phí tính toán. Kết quả thể hiện một lựa chọn đánh đổi giữa chất lượng và hiệu suất, chưa cho thấy latent restoration vượt pixel restoration về accuracy.”

## 5. T02 — Đo trực tiếp full phục hồi + crop

Lượt chạy trước dừng do truyền một tensor ghép của hai ảnh vào injection, trong khi FusionQwen yêu cầu danh sách hai tensor theo đúng hai image grid. Đã sửa, tái hiện lỗi cũ và kiểm tra identity hai ảnh cùng sinh 8 token trên Qwen thu nhỏ. Job GPU mới có kiểm tra identity trước khi đo.

Job chạy tiếp **522539**, tên qlrg-fusion-cost, đang PENDING khi kiểm tra ngày 28/12/2026. Chỉ chạy T02 và tổng hợp kết quả cũ, không train lại hoặc sinh lại dự đoán các thí nghiệm đã xong.

| Cấu hình sẽ đo | Token reader | Phục hồi |
|---|---|---|
| Full + crop fair | 288 + 288 = 576 | S1b chỉ full |
| Full + crop native | Động theo hai ảnh | S1b chỉ full |

Pipeline đo trực tiếp gồm tải ảnh, tạo LR4, truyền PNG giữa hai tiến trình, selector Vision-RL² 7B, padding/crop, processor, encode hai ảnh, S1b và Qwen sinh 8 token. Loại thời gian tải model và các lượt làm nóng. Selector và reader cùng hiện diện, đo VRAM riêng từng tiến trình, không cộng hai peak để gọi là peak tổng. T02 hiện chưa bổ sung FLOPs selector.

**Chưa điền latency T02 bằng cách cộng số đo các thành phần từ những job khác.** Khi có T02.json sẽ bổ sung P50, P95, token selector/reader và phạm vi đo. Bộ 40 ảnh này phục vụ chi phí, không thay thế bảng accuracy 3.473 câu.

## 6. T03 — Oracle token chữ so mask ngẫu nhiên

Với mỗi ảnh, encode CLEAN và LR4 có cùng lưới. Thay k token LR4 tại vùng chữ bằng feature CLEAN cùng vị trí sau Merger. So với ba mask ngẫu nhiên, mỗi mask thay đúng k token từ toàn lưới. Random có thể lấy trúng chữ. Giữ toàn bộ token khi trả lời. Mask TextOCR nhận một ô khi giao ít nhất 5% diện tích. Trung bình theo câu, token chữ chiếm 15,74%.

| Đầu vào feature | TextVQA % | Phần khoảng cách CLEAN − LR4 thu hồi |
|---|---:|---:|
| LR4 | 65,487 | 0% |
| Random, trung bình 3 lượt | 70,709 | 28,41% |
| Thay tại vùng chữ | **81,466** | **86,92%** |
| CLEAN | 83,870 | 100% |

| Phép so | Δ điểm [CI 95%] |
|---|---:|
| Oracle chữ − LR4 | +15,979 [14,557, 17,416] |
| Oracle chữ − trung bình random | **+10,757 [9,563, 11,937]** |
| Oracle chữ − CLEAN | −2,404 [−3,210, −1,612] |

Random được lấy trung bình theo từng câu trước khi bootstrap, không coi ba lượt là ba mẫu độc lập. Tỷ lệ thu hồi bằng (điểm can thiệp − điểm LR4) / (điểm CLEAN − điểm LR4).

**Kết luận dùng cho động cơ phương pháp.** Feature CLEAN tại vùng chữ mang thông tin hữu ích hơn đáng kể so thay ngẫu nhiên cùng ngân sách token. Nhưng đây là oracle có thông tin CLEAN đặc quyền. Token trên chữ sau ViT còn chứa ngữ cảnh. Chưa chứng minh module học được có thể suy ra feature này từ ảnh LR4.

Các số 15,74% và 86,92% thuộc tập 3.452 câu mới. Không thay bằng con số khoảng 13% hoặc 92% ở cohort 500 ảnh cũ.

## 7. T04 — Ablation từng thành phần loss

Loss đầy đủ là L = CE_VQA + MSE_feature + λ_reg × mean(Δ²), với λ_reg = 0,01 cho LR4 và 0,11 cho CLEAN. Cả bốn nhánh giữ cùng kiến trúc, mẫu và số bước. MSE có hệ số 1.

| Cấu hình | Loss còn lại | CLEAN % | LR4 % | Blur % |
|---|---|---:|---:|---:|
| Qwen gốc | Không train | 83,930 | 65,609 | 69,951 |
| S1b đầy đủ | CE + MSE + phạt Δ | 85,468 | 66,758 | 72,537 |
| Bỏ MSE | CE + phạt Δ | **86,594** | **68,005** | **72,871** |
| Bỏ phạt Δ | CE + MSE | 85,799 | 67,080 | 72,462 |
| Bỏ CE đáp án | MSE + phạt Δ | 83,547 | 64,535 | 69,522 |

| So với S1b đầy đủ | CLEAN, Δ [CI] | LR4, Δ [CI] | Blur, Δ [CI] |
|---|---:|---:|---:|
| Bỏ MSE | +1,126 [0,523, 1,755] | **+1,247 [0,598, 1,899]** | +0,334 [−0,336, 1,008] |
| Bỏ phạt Δ | +0,331 [−0,232, 0,902] | +0,322 [−0,265, 0,915] | −0,075 [−0,686, 0,549] |
| Bỏ CE | −1,921 [−2,802, −1,064] | **−2,223 [−3,142, −1,329]** | −3,015 [−3,943, −2,093] |

Bỏ MSE trên CLEAN/LR4 vẫn có p sau hiệu chỉnh Holm bằng 0,0024. Bỏ CE ở ba miền có p_Holm = 0,0012. Lượt huấn luyện hiện tại chưa chứng minh lợi ích riêng của phạt Δ.

So với A0, bản bỏ MSE tăng 2,396 điểm trên LR4 [1,456, 3,320]. So với S1b đầy đủ trên LR4, nó cứu 70 câu từ 0 lên 1 và làm hỏng 35 câu từ 1 xuống 0. Đây là chuyển điểm mềm 0/1, không bao gồm mọi thay đổi điểm lẻ.

**Diễn giải.** Giám sát từ đáp án là thành phần quan trọng. MSE đều toàn ảnh với hệ số 1 có thể cản trở VQA trong cấu hình này. Chưa bác bỏ MSE hệ số thấp hoặc mục tiêu feature có chọn lọc. Bỏ MSE vẫn giữ S1b và Qwen đóng băng, khác đối chứng LoRA A2 và adapter A1.

Hiệu số (bỏ MSE − đầy đủ) trên LR4 trừ cùng hiệu số trên CLEAN là +0,121 [−0,746, 0,985]. Chưa xác nhận phần cải thiện tập trung riêng trên ảnh suy giảm. Không gọi tất cả lợi ích là khôi phục nét chữ.

S1b đầy đủ trong T04 đạt LR4 66,758%, khác S1b checkpoint 11305 đạt 67,285% trong T01. Đây là hai lần train khác nhau. Chỉ so trực tiếp các hàng bên trong từng thí nghiệm, không lấy S1b cũ thay mốc ablation.

Phân tích T04 đầy đủ, thời gian train và checkpoint (`loss_T04_recovery/REPORT.md`).

## 8. T05 — Nhiều mức suy giảm

Dùng checkpoint 11305 đã học CLEAN/LR4, không train lại cho từng mức. LR2 và LR8 cũng giảm rồi bicubic về canvas gốc. Blur4 dùng Gaussian Blur radius 4.

| Điều kiện | Qwen gốc % | S1b % | Δ so Qwen [CI 95%] |
|---|---:|---:|---:|
| LR2 | 81,155 | 83,766 | +2,612 [1,742, 3,493] |
| LR8 | 38,989 | 40,489 | +1,500 [0,635, 2,371] |
| Blur4 | 45,140 | 47,282 | +2,142 [1,278, 3,013] |

Cả ba phép so còn có ý nghĩa sau Holm trong họ T05, p hiệu chỉnh lần lượt khoảng 0,00030, 0,00140 và 0,00030.

S1b cải thiện ở mức suy giảm khác mức train, nhưng accuracy trên LR8 và Blur4 vẫn thấp. Đây là chuyển giao trên suy giảm nhân tạo. Chưa đủ bằng chứng về ảnh chụp mờ tự nhiên, nhiều thiết bị hoặc suy giảm phối hợp thực tế.

## 9. T06 — Đọc OCR khi biết vị trí

Mỗi ảnh chọn một từ TextOCR theo hash xác định trước. Đầu vào vẫn là toàn ảnh, câu hỏi yêu cầu đọc riêng nội dung trong box tọa độ chuẩn hóa 0–1000. Không đưa từ đích vào prompt. Không crop riêng từ và không dùng OCR detector dự đoán trong lượt này.

| Điều kiện | Exact match Qwen % | Exact match S1b % | Δ exact [CI 95%] | CER Qwen | CER S1b |
|---|---:|---:|---:|---:|---:|
| CLEAN | 21,514 | 20,826 | −0,688 [−1,927, 0,550] | 1,114 | 1,405 |
| LR4 | 16,651 | 15,963 | −0,688 [−1,789, 0,459] | 0,987 | 1,215 |
| Blur2 | 16,972 | 16,560 | −0,413 [−1,606, 0,734] | 1,029 | 1,253 |

Exact match dùng chuỗi strip rồi casefold, không dùng điểm đồng thuận MMF. CER là khoảng cách chỉnh sửa trên chuỗi casefold chia độ dài từ tham chiếu, lấy trung bình theo ảnh, có thể lớn hơn 1 khi sinh dài hoặc sai nhiều. CI CER là đơn vị tỷ lệ CER, không phải điểm phần trăm.

| Điều kiện | Δ CER S1b − Qwen [CI 95%] |
|---|---:|
| CLEAN | +0,291 [0,217, 0,363] |
| LR4 | +0,228 [0,172, 0,285] |
| Blur2 | +0,225 [0,171, 0,281] |

S1b chưa cho cải thiện exact match rõ. CER tăng ở cả ba điều kiện, dù điểm VQA tăng trong T01/T05. Bài đọc từ này vẫn đòi hỏi Qwen hiểu tọa độ, chọn đúng box và tuân thủ yêu cầu trả ngắn. Điểm thấp có thể gồm lỗi định vị hoặc sinh chuỗi. Không kết luận S1b làm hỏng khả năng nhận dạng ký tự thuần túy chỉ từ phép thử này.

Phân tích hậu kiểm LR4 cho thấy đầu ra dài hơn từ đích tăng từ 21,24% lên 31,51%, chênh +10,28 điểm [8,49, 12,16]. Dài hơn không tự đồng nghĩa với bịa chữ, vì có thể chép thêm chữ thật xung quanh. Nguồn này là phân tích thêm từ dự đoán T06, không phải một phép train khác.

## 10. Các kết luận nên đưa vào report

1. **Lợi ích thực tế của S1b.** Đã tăng VQA so Qwen gốc trên LR4 với cùng tập câu và CI dương.
2. **Đánh đổi với phục hồi RGB.** SwinIR đạt điểm cao hơn, S1b nhẹ hơn về module và chi phí pipeline trong protocol đang đo. Không tuyên bố vượt SwinIR về accuracy.
3. **Động cơ ưu tiên vùng chữ.** Oracle chữ vượt random cùng ngân sách, cho thấy thông tin tại các vị trí này đáng nghiên cứu. Đây là trần tiềm năng từ CLEAN đặc quyền.
4. **Vai trò supervision tác vụ.** Bỏ CE làm giảm rõ. Bỏ MSE toàn ảnh hệ số 1 giúp CLEAN/LR4 tăng, cho thấy tối ưu tái tạo feature và tối ưu VQA có thể xung đột.
5. **Giới hạn tổng quát hóa và OCR.** Có cải thiện khi đổi severity, nhưng suy giảm nặng vẫn khó. VQA tăng chưa bảo đảm chép từ chính xác hơn.
6. **Fusion còn thiếu chi phí đầy đủ.** T02 đã sửa và đang chờ, cần bổ sung trước khi khẳng định ưu thế hiệu suất cho nhánh full + crop.

Đoạn tổng kết có thể chỉnh để đưa vào report

> Thực nghiệm cho thấy mô-đun S1b cải thiện khả năng trả lời câu hỏi trên ảnh suy giảm khi giữ nguyên Qwen. Phục hồi latent đạt chi phí thấp hơn đối chứng SwinIR trong bộ đo hiện tại, đồng thời có độ chính xác thấp hơn. Oracle cho thấy feature CLEAN ở vùng chữ mang thông tin quan trọng, nhưng ablation loss chỉ ra rằng ép feature toàn ảnh về gần CLEAN chưa phải mục tiêu tối ưu cho VQA. Giám sát từ đáp án giữ vai trò thiết yếu. Những kết quả này định hướng nghiên cứu phục hồi có chọn lọc và phục vụ tác vụ, đi kèm bảo toàn các đáp án vốn đúng và kiểm tra chi phí toàn pipeline.

## 11. Giới hạn cần công bố

- Một seed huấn luyện. CI theo ảnh chưa đo bất định do khởi tạo hoặc thứ tự train.
- Val_inner đã được dùng nhiều lần để phát triển. Các bảng này không phải kết quả test độc lập.
- Có nhiều phép so. CI riêng lẻ và p đã Holm là hai loại bằng chứng khác nhau, không đổi lẫn.
- T03 dùng tập con có TextOCR phù hợp. T06 chọn một từ mỗi ảnh, không đại diện mọi từ và mọi câu hỏi.
- Chi phí đo trên cùng loại MIG, có độ lệch do thứ tự tiến trình và operator FLOPs chưa được hỗ trợ.
- Không dùng thay đổi MSE hoặc CER một mình để khẳng định cơ chế VQA đã cải thiện.

## 12. Nguồn số liệu và dấu vết tái lập

Các kết quả gốc trên HPC ở /datastore/dungmt/textvqa/Tuan/qlrg-latent-next/runs/completion-bench-v1. Lượt 502934 hoàn thành các bảng T01, T03, T04, T05, T06 rồi FAILED ở T02. Kết quả đã lưu được giữ lại. Lượt phục hồi 522539 chỉ xử lý phần còn thiếu, mã ở fusion-cost-recovery-v1.

- T01 accuracy và CI (`mechanism_guided/results/paired_partial.json`), hậu kiểm latency (`mechanism_guided/results/latency_audit.json`).
- T01 A0 cost (`CS331_T01_T06_sources/T01_A0_cost.json`), S1b cost (`CS331_T01_T06_sources/T01_S1b_cost.json`), SwinIR cost (`CS331_T01_T06_sources/T01_SwinIR_cost.json`).
- T03 gốc (`CS331_T01_T06_sources/T03.json`), T03 chấm lại và random trung bình (`mechanism_guided/results/remeasured.json`).
- T04 gốc (`loss_T04_recovery/T04.json`), chấm lại, checkpoint và chuyển trạng thái (`loss_T04_recovery/analysis.json`).
- T05 (`CS331_T01_T06_sources/T05.json`), T06 (`CS331_T01_T06_sources/T06.json`), hậu kiểm độ dài OCR (`mechanism_guided/results/ocr.json`).
- Protocol nguồn và SHA (`CS331_T01_T06_sources/protocol.json`), mã sửa T02 (`loss_T04_recovery/fusion_live_cost.py`), trạng thái T02 khi submit (`loss_T04_recovery/scheduler.log`).

Tên checkpoint pretrained SwinIR là 001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth. SHA được ghi trong protocol. Các số liệu trong tài liệu là đo đạc của dự án, không lấy bảng benchmark paper làm số đo riêng.
