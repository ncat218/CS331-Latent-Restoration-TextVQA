> Archived author note. External-workspace links below are provenance references; use EXPERIMENT_INDEX.md for this export's runnable source and artifacts.

# CS331 — Technical Verification and Final Report Handoff — Nhánh Tuấn

**Phạm vi** Nguyễn Châu Anh Tuấn, LR4, Q-LRG/S1b, oracle vùng chữ, mở rộng crop theo câu hỏi và đối chứng liên quan. Không kiểm toán độc lập mã hay notebook của Nguyễn Đức Danh trong lần này. Các thông số ROI Enhancer 12,9M, PSU, gate/cap và NB01–NB18b của nhánh Blur phải do nhánh đó xác nhận, không lấy lời mô tả trong báo cáo nhóm làm chứng cứ chạy thực tế.

**Ngày lập** 28/12/2026. Chỉ đọc mã, metadata, dự đoán và tài liệu. Không submit GPU job, huấn luyện, inference mới, sửa source/checkpoint/kết quả cũ hay thay đổi hàng đợi. Lượt đầu SSH timeout, lượt bổ sung theo yêu cầu người dùng đã kết nối và kiểm tra trực tiếp checkpoint11305, training metadata, demo63914, Git HEAD và selector config. Số liệu dựa vào bản artifact đã tải và kiểm tra trước đây, cùng mã local hiện có. Trạng thái job mới nhất bên dưới luôn kèm giới hạn thời điểm.

## 1. Executive Summary

| Nhóm | Trạng thái | Kết luận có thể bảo vệ |
|---|---|---|
| Kiến trúc S1b | VERIFIED | Module residual sau Merger, bottleneck 224, 2 SpatialBlock, đúng 1.029.152 tham số |
| Quy trình huấn luyện tham chiếu | PARTIALLY VERIFIED | 19.758 ảnh / 31.129 câu, 2 epoch, 62.258 lượt mẫu, seed 42, checkpoint cuối. Đã xác minh thời gian bước train riêng S1b khoảng7,259giờ |
| Benchmark official validation | VERIFIED, bằng artifact local | 5.000 câu / 3.166 ảnh, S1b 64,958% LR4 so A0 63,692%, tăng 1,266 điểm [0,474, 2,064] |
| So pixel restoration | VERIFIED, T01 trên val_inner | S1b 67,285%, SwinIR 70,849%. SwinIR cao điểm hơn và tốn chi phí hơn trong protocol đã đo |
| Ablation loss T04 | VERIFIED | Bỏ MSE tăng 1,247 điểm LR4 [0,598, 1,899] so full loss, bỏ CE giảm 2,223 điểm [−3,142, −1,329] |
| Oracle chữ | VERIFIED | Feature CLEAN tại vùng chữ hơn random cùng số token. Oracle có thông tin đặc quyền, không phải kết quả module học được |
| Crop Fusion | VERIFIED về accuracy và hậu kiểm chi phí lịch sử | Full S1b + crop gốc đạt 65,246% Fair / 66,964% Native trên 5.000 câu. Chi phí toàn pipeline lịch sử là phép ghép theo từng mẫu |
| T02 đo trực tiếp fusion | FAILED ở lượt cũ, PARTIALLY VERIFIED cho recovery | 502934 lỗi injection hai ảnh. Recovery 522539 đã submit trước lượt audit này, lần kiểm chứng gần nhất còn pending. Không có số đo hoàn chỉnh mới trong gói |
| Demo Tuấn | VERIFIED cho CLI, UNVERIFIED cho GUI | Có log63914,COMPLETE và baJSON, mỗiảnh8output. Chưa xác minh appGradiolive |
| Tính mới, hội tụ và tổng quát hóa | AUTHOR CONFIRMATION REQUIRED / UNVERIFIED | Chưa đủ bằng chứng để nói SOTA, hội tụ tối ưu hoặc hiệu quả trên suy giảm tự nhiên |

**Workflow nên giữ trong report** full LR4 → Qwen Vision Encoder/Merger frozen → S1b → frozen Qwen LLM + câu hỏi → đáp án. Crop Fusion là mở rộng, A2 là đối chứng adaptation, SwinIR là đối chứng RGB. T04 là bằng chứng nghiên cứu bổ sung sau đồ án, chỉ thêm vào phụ lục cập nhật nếu chủ động mở rộng phạm vi báo cáo.

**Phân định thời điểm cho báo cáo đồ án.** Nội dung đồ án đã chốt gồm S1b11305, official evaluation52963, S0, crop fusion68268, các đối chứng cũ và demo63914. T01–T06 của502934 cùng các nghiên cứu cuối tháng12 là **thực nghiệm bổ sung sau đồ án**. Các bảng đó được giữ ở tài liệu như phụ lục truy vết, không tự trình bày như kết quả đã có lúc báo cáo hoặc thay workflow/claim ban đầu. Nếu thêm vào bản báo cáo sửa theo feedback, đặt nhãn “thực nghiệm bổ sung sau báo cáo”. Mọi job kiến trúc/gate/utility/routing mới không thuộc kết quả đồ án.

**Nguồn chủ đạo** E01–E19 trong Evidence Manifest ở mục 12. Những file Markdown nghiên cứu cũ chỉ là chỉ dẫn, khi khác với JSON/CSV đã đo thì ưu tiên JSON/CSV. “VERIFIED” ở đây xác nhận điều có chứng cứ, không đồng nghĩa đã chạy tái lập toàn bộ từ đầu.

## 2. Verified Architecture and Methodology

### 2.1. Backbone và vị trí can thiệp — VERIFIED

- Model ID `Qwen/Qwen2.5-VL-3B-Instruct`, revision `66285546d2b821cf421d4f5eb2576359d3770cd3`. Nguồn E01, khóa `lock.model`.
- ViT có 32 block, hidden 1.280, patch 14×14, temporal patch 2 cho cơ chế ảnh/video Qwen. Global-attention block [7,15,23,31] đếm từ 0, spatial merge size 2. Không hiểu temporal patch 2 thành ảnh có hai frame độc lập. E01 `model_config.vision_config`.
- Decoder có 36 layer, hidden 2.048, 16 attention head Q và 2 head KV. Kiến trúc dùng causal self-attention trên chuỗi chứa ảnh và câu hỏi. E01 `model_config`.
- S1b nằm sau Merger và sau khi khôi phục đúng thứ tự lưới token của encoder. Giữ nguyên số token. ViT, Merger, embedding, decoder và LM head đều frozen. Chỉ S1b được optimizer cập nhật. E02/E03.

Merger gộp nhóm không gian 2×2. Bốn vector 1.280 chiều được ghép thành 5.120 chiều rồi MLP trộn và chiếu về một vector 2.048 chiều. Không phải chọn một trong bốn vector. Khi H,W chia hết cho 28, ví dụ hình học:

| Vị trí | Ảnh 448×448 | Ảnh 224×224 |
|---|---|---|
| Sau patch/Vision Encoder | 1.024 × 1.280 | 256 × 1.280 |
| Trước MLP Merger theo nhóm | 256 × 5.120 | 64 × 5.120 |
| Sau Merger, đầu vào S1b | **256 × 2.048** | **64 × 2.048** |

Đây là ví dụ kích thước sau processor. Ảnh thực dùng dynamic resolution. Không ghi ảnh 224×224 tạo 256 token sau Merger.

### 2.2. Forward S1b — VERIFIED

Cho F_d có shape [N,2048], N = H_m W_m.

1. X = GELU(W_in LN(F_d) + b_in), shape [N,224].
2. Chuyển thành [1,224,H_m,W_m] theo raster đã căn chỉnh.
3. Lặp hai lần Z ← Z + PWConv(GELU(DWConv(Z))).
4. Trải lưới về [N,224], Δ = W_out Z + b_out, shape [N,2048].
5. F_r = float32(F_d) + Δ. Cast F_r sang dtype Qwen khi injection.

Mã gốc dùng `base.float()` trong module. S1b có tham số float32 trong đường train này, dù backbone dùng BF16. Không ghi mọi phép tính của cả hệ đều BF16. E02 `VisualResidual.forward`.

| Thành phần | Cấu hình | Tham số |
|---|---|---:|
| LayerNorm | normalized_shape=2048, affine weight/bias, eps mặc định PyTorch 1e-5 | 4.096 |
| Linear vào | 2048→224, bias=True | 458.976 |
| DWConv mỗi block | 224→224, kernel 3×3, stride 1, padding 1, dilation 1, groups 224, bias=True | 2.240 |
| PWConv mỗi block | 224→224, kernel 1×1, stride 1, padding 0, groups 1, bias=True | 50.400 |
| Hai SpatialBlock | 2 × (2.240 + 50.400) | 105.280 |
| Linear ra | 224→2048, bias=True | 460.800 |
| **Tổng** | Không có attention, query input hay learned gate trong S1b gốc | **1.029.152** |

GELU dùng `F.gelu` / `nn.GELU()`, approximation mặc định none. Activation không có tham số học. LayerNorm có gamma/beta học theo kênh. Hai convolution bổ sung đường tương tác cục bộ tối đa 5×5 ô, trên feature vốn đã được ViT contextualize. Không coi đây là receptive field của toàn hệ Qwen. E02, E04.

Linear cuối được zero-init cả weight/bias. Do đó Δ=0 ở thời điểm khởi tạo và đầu ra bằng đầu vào. Residual trong SpatialBlock và residual F_d+Δ là hai phép cộng khác nhau. Không có norm cap hoặc scalar gate trong bản S1b tham chiếu.

### 2.3. Loss, gradient và inference — VERIFIED

L = L_VQA + 1,0 L_feature + λ_reg L_reg.

- L_VQA là CE trung bình chỉ trên token đáp án và EOS, causal teacher forcing. Không tính CE toàn prompt. Đích train được chọn từ các câu trả lời không rỗng theo hash seed, epoch và question ID, cắt tối đa 32 token rồi thêm EOS. Không luôn lấy majority answer. E03 `training_examples`, E02 `teacher_forced_loss`.
- L_feature = MSE(F_r,F_CLEAN), trung bình trên token và chiều feature, teacher cùng Qwen frozen và đã detach.
- L_reg = mean(Δ²), λ_reg = 0,01 cho LR4, **0,11 cho CLEAN**, do 0,01 cơ sở + 0,1 riêng CLEAN. Không ghi CLEAN chỉ là 0,1.
- CE + MSE + phạt Δ là recipe thực tế, chưa có bằng chứng các hệ số tối ưu. Hệ số loss không cho biết tỷ lệ norm gradient.

Qwen frozen nghĩa `requires_grad=False` trên trọng số. Forward LLM phục vụ CE vẫn xây graph theo input feature để gradient trở về S1b. Không bọc toàn bộ student LLM trong no_grad. Teacher feature được trích xuất không gradient. Dùng non-reentrant gradient checkpointing cho decoder khi train. E02 `text_training`, E03.

Inference chỉ cần ảnh và query. Không cần CLEAN, nhãn đáp án hoặc TextOCR. Câu hỏi được đưa cho LLM, S1b không nhận trực tiếp embedding câu hỏi. Không tái tạo ảnh RGB.

### 2.4. Phân biệt các biến thể — VERIFIED / PARTIALLY VERIFIED

| Tên | Khác S1b gốc | Cách ghi trong báo cáo |
|---|---|---|
| S1a | Học feature và regularization, lịch phạt không hoàn toàn giống S1b | Đối chứng lịch sử, không cô lập riêng CE |
| A1 | Adapter từng token, không có hai SpatialBlock, học từ đáp án | Đối chứng adaptation, không phải ablation kiến trúc khớp |
| A2 | LoRA Q/V của LLM, rank 4, alpha 8, 921.600 delta parameters | Đối chứng ngoài phạm vi backbone hoàn toàn frozen của phương pháp chính |
| Pre | Module trước Merger, khoảng 1.027.482 tham số, mục tiêu ghép feature sau Merger | Ablation vị trí với recipe gần khớp, chưa khớp FLOPs/GPU-hours |
| VR | LoRA phía vision encoder/Merger | Tham số Qwen gốc giữ, có delta trong backbone. Không mô tả giống module S1b ngoài backbone |
| T04 no_feature | Cùng S1b, bỏ MSE, vẫn CE + phạt Δ | Hiệu chỉnh latent hướng tác vụ, không đồng nhất A1 |
| Crop-trained S1b | Cùng họ module nhưng học qua các view crop | Cần ghi checkpoint selection theo run, không lấy mặc định của 11305 |
| Các nhánh global/window/graph/routing mới | Chưa có kết quả GPU hoàn thành trong evidence dùng cho audit | Không đưa vào phương pháp đã kiểm chứng hoặc kết quả chính thức |

Nguồn E05/E06/E07/E08, audit chi tiết lịch sử tại E14.

## 3. Training Configuration and Environment

### 3.1. Checkpoint S1b tham chiếu 11305

| Thuộc tính | Giá trị thực tế đã có bằng chứng | Trạng thái |
|---|---|---|
| Dữ liệu | 19.758 ảnh / 31.129 câu train_inner | VERIFIED |
| Ngân sách | 2 epoch, 62.258 lượt, 15.565 optimizer updates | VERIFIED |
| Tỷ lệ CLEAN/LR4 | Chọn khoảng 40% image ID CLEAN mỗi epoch, mọi câu của ảnh theo cùng điều kiện | VERIFIED |
| Microbatch / accumulate | 1 ảnh-câu / 4 lượt | VERIFIED |
| Batch hiệu dụng | 4 lượt mẫu, không đảm bảo 4 ảnh khác nhau. Nhóm cuối có thể ít hơn 4 | VERIFIED |
| Optimizer | AdamW, LR 0,0002, weight decay 0,01, clip norm 1 | VERIFIED |
| Betas / epsilon | Không truyền riêng trong mã được đọc, mặc định AdamW 0,9/0,999 và 1e-8 | VERIFIED ở source được đối chiếu |
| Scheduler/warmup | Vòng lặp được đọc không có scheduler hay warmup, LR cố định | VERIFIED ở source, không suy ra config khác |
| Seed | 42 | VERIFIED |
| Init | Output zero. Các lớp còn lại dùng init module mặc định PyTorch theo seed | VERIFIED |
| Chọn checkpoint | Bản cuối ngân sách, không early stopping, không xác nhận best epoch | VERIFIED theo metadata/run khóa |
| Thiết bị | Một H200 MIG 2g.35gb | VERIFIED từ evidence đã lưu |
| Precision/attention | Qwen BF16, SDPA, module/loss feature float32 | VERIFIED |
| Thời gian train riêng S1b | 26.131,529 giây = 7,259 giờ theo tổng thời gian các bước trong training.json | VERIFIED trực tiếp HPC, E19 |

Tỷ lệ 40/60 là theo ảnh mỗi epoch. Tỷ lệ lượt câu có thể hơi khác vì số câu mỗi ảnh khác nhau. Ví dụ kế hoạch full LR4 kế thừa đã audit có 24.855 CLEAN và 37.403 LR4 trong 62.258 lượt, không phải đúng 40% câu. Không tự gán số này cho raw training log 11305 khi chưa lấy lại log gốc. E03, E01, E07.

Checkpoint chính

`/datastore/dungmt/textvqa/Tuan/Q-LRG-Robust-Scene-Text-VQA/runs/s1-20261107T051836Z-wymhdtwk/s1/variants/S1b/checkpoint.pt`

SHA-256 `e94d739466192bf61bb5ae158ea8a70841df84fe3fdb81dce359d905f951d77f`.

A2 cùng run có SHA `978e31823703d25b3731145b88e8590e62d74f7c7f76836716936001b2a06515`. Pre nằm tại `/datastore/dungmt/textvqa/Tuan/Q-LRG-crop/runs/pre-11305-pWZx2Ojh/pre.pt`, SHA `7e02b9e640c327767d206b98c7df88c90ec124bb188053ae4e865b3c40214a92`. Path và hash theo E05 `checkpoints`, không băm lại HPC trong lượt này.

Training metadata S1b gốc vừa được đọc trực tiếp ghi 62.258 lượt, 15.565 bước, 1.029.152 tham số và peak_allocated_bytes=8.110.324.224, khoảng7,553GiB. Tổng seconds trong15.565 dòng history khớp training_seconds=26.131,529345. Đây là thời gian bước train có ghi, khoảng7,259GPU-giờ cho mộtGPU, không bao gồm toàn bộ tải model, evaluation, cácarm khác hoặc thời gian allocation rỗi. Slurm11305 COMPLETED, exit0, elapsed42giờ17phút20giây là tổng job nhiềuarm, không phải thời gian riêng S1b.

### 3.2. Môi trường và provenance

| Thành phần | Giá trị | Nguồn |
|---|---|---|
| Python | 3.10.22 | E01 `python` |
| PyTorch / build CUDA | 2.14.1+cu130 / CUDA 13.0 | E01 và E10 `shared.packages` |
| Transformers reader | 4.57.6 | E01 |
| Pillow | 11.3.0 | E01 |
| NumPy | 2.2.6 | E01 |
| torchvision | 0.29.1+cu130 | E10 `shared.packages` |
| tokenizers / safetensors | 0.22.2 / 0.7.0 | E10 |
| huggingface-hub | 0.36.0 | E10 |
| Selector Transformers | 4.51.3 trong tiến trình riêng | E09 `Selector.__init__` |
| Reader source SHA | f5051523300145f66de080765c06bd8080350c15692c096d2c38e73fe9d03099 | E01 `lock.model.source_sha256` |
| Snapshot evaluation | 3ca59926fa9bbaa5f0394db7561a07e042cc8bae | E01 `snapshot` |

Các version là môi trường thực nghiệm được khóa trong artifact, không suy ra từ pip mới nhất. Không dùng `transformers_version` trong model config gốc thay phiên bản package runtime.

### 3.3. T04 và cross-degradation không phải checkpoint 11305

T04 retrain từ đầu bốn nhánh, cùng recipe/plan, một seed. Các SHA, updates và thời gian nằm trong E07 `train`. Cross-degradation 403578 train ba S1b mới LR4/Blur/MIX và đánh giá thêm 11305. Mô hình train LR4 mới không hoàn toàn tái tạo điểm của 11305 dù cùng recipe công bố. E01 `training`, E13.

| T04 | Giờ trong seconds_this_session | Peak CUDA train GiB | Loss |
|---|---:|---:|---|
| uniform | 7,457 | 7,599 | Đầy đủ |
| no_feature | 6,919 | 7,584 | CE + reg |
| no_reg | 7,037 | 7,592 | CE + MSE |
| no_vqa | 4,016 | 7,411 | MSE + reg |

Đây là thời gian phiên train ghi trong COMPLETE, không tự coi là GPU-hours toàn vòng đời bao gồm probe, evaluation, resume. Screening 18970 chỉ 4.000 ảnh / 6.306 lượt / 1 epoch / 1.577 cập nhật, không trộn với bảng train full.

## 4. Dataset and Evaluation Protocol

### 4.1. Nguồn và chia dữ liệu — VERIFIED

TextVQA annotation được đọc bằng tên `TextVQA_0.5.1_train.json` và `TextVQA_0.5.1_val.json`. Ảnh path tương đối `train_images/{image_id}.jpg` theo dataset layout đang dùng. TextOCR chẩn đoán dùng `TextOCR_0.1_train.json`, SHA `5bac8303c5999a3ddf630efde8ac9743b4461be6022b193a1075df90fbd2ce0c`. E01, E03.

| Split | Ảnh thực dùng | Câu thực dùng | Vai trò |
|---|---:|---:|---|
| Train_inner | 19.758 | 31.129 | Train S1b full |
| Val_inner | 2.195 | 3.473 | Phát triển, diagnostics và các bảng T01/T04/T05 |
| Official validation | 3.166 | 5.000 | Benchmark 52963, fusion 68268, đã xem nhiều lần |
| Official train sau gom theo ảnh trong manifest | 21.953 | 34.602 | Tổng train_inner + val_inner, không mặc định bằng thống kê mọi bản phân phối TextVQA |
| Official test | Không dùng chấm local | Không có ground truth trong protocol | Không gọi official validation là official test |

`split_inner` xếp image ID theo SHA-256 của chuỗi seed:image_id, tie-break theo ID. Lấy khoảng 10% đầu cho val_inner. Seed 42. Manifest giữ ảnh, SHA-256 ảnh, kích thước, EXIF orientation, câu/10 đáp án, hash annotation và split. Kiểm không giao nhau theo image ID, question ID và byte SHA ảnh. Suy giảm tạo sau chia.

Không phải split ngẫu nhiên theo từng câu. Train S1b chính không cần TextOCR. Manifest mở rộng không loại ảnh chỉ vì không có TextOCR, khác manifest chẩn đoán S0 đời đầu. Nếu mô tả “toàn bộ TextVQA train”, phải ghi còn giữ val_inner, không gộp val_inner vào train.

Các tập validation đã sử dụng nhiều lần, không còn là holdout chưa xem. Chưa xác nhận một tập external hoặc official test chưa dùng cho chọn phương pháp. Số crop độc lập của các study crop-trained chưa có tổng duy nhất được kiểm lại trong audit này, không suy số crop từ số câu hay lượt lấy mẫu.

### 4.2. Preprocessing — VERIFIED / PARTIALLY VERIFIED

| Mục | Cách thực hiện |
|---|---|
| LR4 | PIL bicubic giảm về max(1,floor(W/4)), max(1,floor(H/4)), bicubic về W,H |
| Blur2 / Blur4 | PIL ImageFilter.GaussianBlur(radius=2 hoặc 4), không tự gọi radius là sigma của mọi thư viện |
| Crop ở nhánh LR4 | Tạo LR4 full trước rồi crop, không crop CLEAN rồi mới giảm 4× |
| Pixel SR | SwinIR nhận low-resolution thật trước upsample, output ×4, chỉnh canvas nếu floor gây lệch |
| Processor reader | Fast, min_pixels=3.136, max_pixels=786.432, dynamic resolution |
| Full Native | Processor resize theo ảnh, không letterbox cố định toàn tập thành 448×448 |
| Fair canvas | `fit_token_canvas` chọn h×w có đúng số token, giữ aspect bằng resize và nền RGB (127,127,127), cạnh là bội 28 |
| Token mask | Polygon được chiếu lên lưới merged, kiểm overlap ít nhất 5% diện tích ô |
| ROI invalid | Box ngoài ảnh/không đúng thứ tự gây lỗi. Mask không có foreground trả None. Không âm thầm xem box invalid là đúng |

Crop min-size và fallback tiny token thuộc từng thí nghiệm. `fallback_reason` có ngưỡng token trong nhánh query_crop ablation, không mặc định áp vào mọi bảng fusion. Với fusion chính dùng đủ câu, không ROI thì fallback full theo metadata; cần giữ tần suất. Không áp quy tắc filtering OCR của Danh vào train S1b.

### 4.3. Prompt, decoding và metric — VERIFIED

Prompt VQA của reader theo E01/E10

~~~text
Answer the question using the image. Return only the short answer, with no explanation.
Question: {question}
~~~

Chat template có ảnh trước text, thêm generation prompt. Greedy `do_sample=False`, num_beams=1, max_new_tokens=16, repetition_penalty=1,05. Temperature không điều khiển sampling khi do_sample=False. Timing dùng min/max_new_tokens=8 để khớp độ dài sinh, khác accuracy.

Prompt OCR T06 là

~~~text
Read only the text inside the bounding box [x0, y0, x1, y1]. Coordinates are normalized to 0-1000.
~~~

TextVQA dùng MMF scorer revision `72f898ec35af86567423c7a019dd1dc5175d1a5a`. Chuẩn hóa dấu câu, số, mạo từ và dạng rút gọn. Điểm là trung bình qua 10 lần bỏ một annotator rồi min(matches_in_other_9/3,1). Với k người khớp 0/1/2/3/≥4, kết quả là 0/0,3/0,6/0,9/1. Không nhầm “3 người là trọn điểm” với công thức leave-one-out này.

T06 exact match dùng strip + casefold, CER dùng edit distance / max(len(target),1), trung bình theo ảnh. CER có thể >1, không capped như một số phép đo của nhánh Danh. CER corpus và macro là hai phép đo khác nhau. E12.

Paired bootstrap resample image ID 10.000 lần, seed 42, giữ các câu cùng ảnh. T04 có 12 planned contrasts trong JSON gốc, p-value hoán vị và Holm theo họ đó. CI từng contrast không phải simultaneous CI. Bảng 52963 và các hậu kiểm khác chưa có cùng họ p/Holm thì không điền p giả định. ANLS chưa phải metric chính đã chạy của TextVQA trong các bảng này.

## 5. Grounding and Crop Configuration

### 5.1. Nguồn selector — VERIFIED về ID, PARTIALLY VERIFIED về toàn bộ trọng số hiện tại

| Thành phần | Giá trị |
|---|---|
| Tên đúng | Vision-RL², region-level policy optimization trên proposal twig SD-RPN |
| Paper | Region-Level Policy Optimization for Fine-grained MLLM Perception, arXiv:2609.19745 |
| Model | YuhengSSS/VisionRL2-Qwen2.5-VL-7B |
| Model revision | 47d656abd90a837d902d296c4f986ca6acc7415d |
| Vendor | github.com/YuHengsss/VisionRL2 |
| Vendor revision trong selector_assets.py | 2141e48cf57f374ae63f0a862ecdd3c3185cc2a5 |
| Processor | Qwen/Qwen2.5-VL-7B-Instruct, cc594898137f460bfe9f0759e9844b3ce807cfb5 |
| Twig config được assert | K18/T3, roi_source=qk, multi-head bật |
| Dtype/runtime | BF16, SDPA, Transformers 4.51.3, fork riêng |
| Pixels selector | min 3.136, max 288×28×28 = 225.792 |
| Threshold | roi_conf_thresh=0,15 |
| Số tham số loaded chính xác | UNVERIFIED trong các artifact T02 đã hoàn tất. “7B” là tên kích thước, không thay một số đếm chính xác |

Model card xác nhận đây là stage 2, RL trên twig proposal SD-RPN. Stage 1 `YuhengSSS/SDRPN-Qwen2.5-VL-7B` là checkpoint khác, revision `2dedcb3c4ed298c96f3174771b96288078d469ee`. Không đổi tên lẫn SD-RPN 3B cũ, SD-RPN 7B và Vision-RL² 7B. [Model card tác giả](https://huggingface.co/YuhengSSS/VisionRL2-Qwen2.5-VL-7B), [paper chính thức](https://arxiv.org/abs/2609.19745), [repo tác giả](https://github.com/YuHengsss/VisionRL2).

Không gán Vision-RL² cho paper có tên gần giống. Đọc model card hiện tại không tự xác nhận mọi byte ở revision cũ; lần truy cập URL README ghim revision không thành công. ID/revision sử dụng dựa vào source và run metadata E09/E10.

### 5.2. Từ query đến box — VERIFIED ở source

Selector nhận LR4 và prompt VQA có câu hỏi gốc. Gọi generate tối đa 1 token chỉ để đi đến prefill hook, bắt ngoại lệ RegionSelected, không dùng đáp án selector làm VQA answer. ROI heatmap sigmoid, Gaussian smoothing torchvision sigma=1, threshold 0,15, lấy enclosing box rồi map từ merged grid về tọa độ pixel ảnh gốc. Không dùng dòng text sinh ra để parse tọa độ. E09 `capture_region`.

Box phải thỏa 0≤x0<x1≤W, 0≤y0<y1≤H. Không có foreground thì box None. Helper vendor tham gia chuyển tọa độ, không nhầm với prompt OCR tọa độ chuẩn hóa 0–1000.

Padding pad20 tính dx=ceil(0,2×box_width), dy=ceil(0,2×box_height), mở rộng **mỗi phía** rồi clip vào canvas. Nếu chưa chạm biên, tổng width/height tăng khoảng 40%, không phải 20%.

### 5.3. Fusion và token — VERIFIED

Full và crop encode riêng theo native multi-image Qwen, có hai placeholder spans và hai image_grid_thw. Truyền danh sách feature theo view vào injection. S1b được áp đúng full feature trong cấu hình chọn cho report, crop giữ nguyên. Không chọn thêm một tập con token chữ trong crop.

Fair576 đặt full-only 576 token hoặc fusion 288+288. Native full trung bình 929,416 token, fusion 1.320,986 trong official val 68268. Fair chỉ khớp reader token, chưa khớp selector, preprocessing và tổng compute.

Main matrix dùng cached proposals từ `crop-benchmark-02j6px_m/visionrl2_7b` theo E16, có 10/5.000 câu fallback. T02 recovery chủ động gọi live selector. Không gọi cached timing là live benchmark. Crop matrix có 32 arm, bao gồm reader A0/A2 và các vị trí bật S1b, nhưng report chính nên dùng A0 để giữ decoder frozen.

## 6. Verified Experimental Results

Các mục6.1/6.2S0/6.5 và các đối chứng cũ có trước thời điểm đồ án. Các bảng T01/T03/T04/T05/T06 và nghiên cứu403578 là cập nhật sau đồ án. Trạng thái hoàn thành kỹ thuật không thay thế việc ghi đúng thời điểm trong report.

### 6.1. Benchmark chính — VERIFIED, E05

Cùng 5.000 câu / 3.166 ảnh official validation, cùng A0 reader và protocol 52963.

| Phương pháp | Checkpoint train | CLEAN % | LR4 % | Δ LR4 so A0 [CI 95%] |
|---|---|---:|---:|---:|
| A0 | Qwen gốc | 78,992 | 63,692 | Mốc |
| S1b post | 11305, CLEAN/LR4 | 80,026 | 64,958 | +1,266 [0,474, 2,064] |
| Pre | 48633, recipe 11305 | 80,136 | 64,234 | +0,542 [−0,244, 1,301] |
| A2 LoRA LLM | 11305, CLEAN/LR4 | 80,814 | 65,274 | +1,582 [0,758, 2,414] |

S1b−Pre trên LR4 +0,724 [0,134, 1,301]. S1b−A2 −0,316 [−0,993, 0,354]. Tương tác (S1b−A0)_LR4 − (S1b−A0)_CLEAN bằng +0,232 [−0,679, 1,154]. Không kết luận thắng A2 hoặc toàn bộ gain là phục hồi suy giảm. Chưa có p/Holm cho cùng họ kiểm định này trong evidence đang dùng.

### 6.2. Oracle S0 và T03 — VERIFIED, E06/E12

| Lượt | Cỡ mẫu | LR4/O0 % | Oracle chữ % | CLEAN/O1 % | Token chữ TB theo câu | Thu hồi gap |
|---|---|---:|---:|---:|---:|---:|
| S0 đời đầu 10756 | 500 ảnh / 792 câu | 66,200 | 82,917 | 84,369 | 15,58% | Khoảng 92,0% |
| T03 | 2.181 ảnh / 3.452 câu | 65,487 | 81,466 | 83,870 | 15,74% | 86,92% |

S0 O2−O0 +16,717 [13,954, 19,569]. Nhóm grounded 150 câu riêng có tỷ lệ mask 12,97%, không gán cho toàn 792. O3 là answer-grounded bằng nhãn, không phải query-only grounding. O4 cũ khớp ngân sách O3, không khớp O2.

T03 thêm ba mask random cùng đúng k token mỗi ảnh. Trung bình điểm random theo từng câu đạt 70,709%. Oracle chữ hơn trung bình random **10,757 điểm [9,563, 11,937]** và hơn LR4 **15,979 [14,557, 17,416]**, vẫn dưới CLEAN 2,404 [−3,210, −1,612] nếu viết hiệu oracle−CLEAN. Ngẫu nhiên được phép chạm chữ. Không tăng cỡ mẫu bằng ba realization.

Đây là can thiệp có teacher CLEAN, không phải checkpoint phục hồi. Đã đủ bằng chứng cho giá trị của vị trí chữ, chưa chứng minh chữ là yếu tố duy nhất hoặc mô hình có thể khôi phục toàn bộ thông tin mất.

### 6.3. T01 — Pixel vs latent, VERIFIED, E11

Cùng 2.195 ảnh / 3.473 câu LR4, checkpoint S1b11305, decoder frozen.

| Phương pháp | Accuracy % | Δ so A0 [CI] |
|---|---:|---:|
| A0 | 65,482 | Mốc |
| S1b | 67,285 | +1,802 [0,853, 2,731] |
| SwinIR + Qwen | 70,849 | +5,367 [4,177, 6,563] |

SwinIR−S1b +3,565 [2,242, 4,847]. Không trừ các điểm trên với Bảng 6.1 vì tập khác và lượt sinh khác. T01 là benchmark trực tiếp cùng protocol, thay thế nhận định pixel phục hồi luôn quá chậm hoặc không có ích cho VQA.

### 6.4. T04 — Loss ablation full budget, VERIFIED, E07

Cùng 3.473 câu / 2.195 ảnh, train lại bốn S1b cùng kiến trúc và lịch 62.258 lượt. Đây là checkpoint riêng, không thay tên uniform thành checkpoint11305.

| Nhánh | CLEAN % | LR4 % | Blur2 % | Δ LR4 so uniform [CI] |
|---|---:|---:|---:|---:|
| A0 | 83,930 | 65,609 | 69,951 | — |
| Uniform, đủ CE/MSE/reg | 85,468 | 66,758 | 72,537 | Mốc |
| Bỏ MSE | **86,594** | **68,005** | **72,871** | **+1,247 [0,598, 1,899]** |
| Bỏ regularization | 85,799 | 67,080 | 72,462 | +0,322 [−0,265, 0,915] |
| Bỏ VQA CE | 83,547 | 64,535 | 69,522 | **−2,223 [−3,142, −1,329]** |

Bỏ MSE so uniform trên CLEAN +1,126 [0,523, 1,755], Blur +0,334 [−0,336, 1,008]. p_Holm CLEAN/LR4 = 0,0024. Bỏ CE giảm ở cả ba miền, p_Holm = 0,0012. Bỏ reg chưa cho khác biệt rõ.

Bỏ MSE vẫn tăng so A0 LR4 +2,396 [1,456, 3,320], nhưng tương tác mức tăng LR4 trừ CLEAN chỉ +0,121 [−0,746, 0,985]. Không coi đây là bằng chứng đọc ký tự tốt hơn. T04 là bằng chứng mạnh rằng CE phục vụ tác vụ quan trọng và MSE đồng đều hệ số 1 có thể cản trở. Không kết luận mọi feature supervision hoặc mọi hệ số MSE đều gây hại.

Đã chấm lại 52.095 dự đoán T04 bằng MMF trong lượt trước. Không chạy lại inference ở audit này. Chưa có ablation bỏ đồng thời MSE và reg để thành CE-only với nguyên SpatialBlock. A1 không thay được phép so đó.

### 6.5. Question-guided Crop Fusion — VERIFIED về accuracy, E10

Cùng 5.000 câu / 3.166 ảnh, reader A0, S1b11305. Crop Vision-RL² pad20. Tất cả bảng cùng cohort.

| Cấu hình | Fair576 % | Native % |
|---|---:|---:|
| Full gốc | 62,686 | 63,660 |
| Full + S1b | 63,972 | 64,944 |
| Crop gốc | 61,072 | 62,264 |
| Crop + S1b | 62,426 | 63,718 |
| Full gốc + crop gốc | 63,878 | 65,926 |
| **Full S1b + crop gốc** | **65,246** | **66,964** |
| Full gốc + crop S1b | 64,934 | 66,836 |
| Full S1b + crop S1b | 65,174 | 67,006 |

| Contrast | Fair Δ [CI] | Native Δ [CI] |
|---|---:|---:|
| Thêm crop gốc vào full gốc | +1,192 [0,252, 2,136] | +2,266 [1,628, 2,902] |
| Thêm S1b full khi đã có crop | +1,368 [0,682, 2,044] | +1,038 [0,323, 1,740] |
| Thêm crop gốc vào full S1b | **+1,274 [0,337, 2,192]** | **+2,020 [1,413, 2,635]** |

Không chọn cả hai view restored chỉ vì Native cao hơn 0,042 điểm so restored full + original crop. Chưa có CI riêng cho contrast đó trong bảng trích này. Khi reader là A2, bật S1b full-only làm giảm Fair −0,904 [−1,475, −0,360], Native −0,988 [−1,518, −0,455]. Không giả định hai thành phần tăng riêng sẽ cộng được khi phối hợp.

### 6.6. Cross-degradation — VERIFIED, E13

403578 dùng 19.758 ảnh, hai epoch, ba checkpoint fresh với CLEAN và LR4/Blur/MIX. Cùng val_inner 3.473 câu. MIX chia phần suy giảm giữa LR4/Blur.

| Checkpoint | CLEAN | LR4 | Blur2 | Blur2 rồi LR4 | LR4 rồi JPEG50 |
|---|---:|---:|---:|---:|---:|
| A0 | 83,850 | 65,554 | 69,997 | 61,503 | 65,033 |
| S1b11305 | 86,090 | 67,221 | 73,234 | 63,858 | 67,233 |
| LR4 fresh | 85,603 | 66,677 | 72,773 | 63,331 | 66,749 |
| Blur fresh | 85,393 | 67,213 | 72,165 | 63,138 | 66,398 |
| MIX fresh | 85,171 | 66,599 | 72,554 | 63,282 | 66,582 |

Train LR4/test Blur tăng +2,776 [1,85, 3,72] so A0. Train Blur/test LR4 tăng +1,659 [0,78, 2,55]. MIX chưa hơn chuyên biệt rõ. Đây không phải bảng NB06/B2 của Danh. Không dùng bảng này để xác nhận hai checkpoint nhánh Danh cùng ngân sách.

E13 còn lưu study 349478, 6.400 ảnh và official val 5.000 câu với Fair/Native, full/fusion. Giữ riêng file đó khi cần đối chiếu ngân sách nhỏ, không thay bằng 403578 hoặc NB06/B2. Chưa xác nhận ngang kiến trúc/loss/số lượt với Danh trong audit này.

### 6.7. T05/T06 và các kết quả âm — VERIFIED, E12/E14

| T05, checkpoint11305 | A0 % | S1b % | Δ [CI] |
|---|---:|---:|---:|
| LR2 | 81,155 | 83,766 | +2,612 [1,742, 3,493] |
| LR8 | 38,989 | 40,489 | +1,500 [0,635, 2,371] |
| Blur4 | 45,140 | 47,282 | +2,142 [1,278, 3,013] |

T05 dùng 3.473 câu, không train lại từng severity. p_Holm LR2/Blur4 khoảng 0,00030, LR8 0,00140. Ảnh nặng vẫn khó, LR8 accuracy tuyệt đối chỉ 40,49%.

| T06 một từ/ảnh, 2.180 ảnh | Exact A0→S1b % | Δ exact [CI] | Macro CER A0→S1b |
|---|---|---|---|
| CLEAN | 21,514→20,826 | −0,688 [−1,927, 0,550] | 1,114→1,405 |
| LR4 | 16,651→15,963 | −0,688 [−1,789, 0,459] | 0,987→1,215 |
| Blur2 | 16,972→16,560 | −0,413 [−1,606, 0,734] | 1,029→1,253 |

CER tăng CLEAN +0,291 [0,217, 0,363], LR4 +0,228 [0,172, 0,285], Blur +0,225 [0,171, 0,281]. CI CER là tỷ lệ, không phải pp. Bài đọc box vẫn có lỗi hiểu tọa độ/tuân thủ prompt/sinh dư. Chưa có probe nhận dạng ký tự độc lập để phân giải cơ chế.

| Study hoàn thành | Kết quả chính và giới hạn |
|---|---|
| VR/SR confirmation 166502, 5.000 câu | A0 LR4 63,870; S1b 64,908; VR 64,692; A2 65,126; VR+A2 66,114. VR+A2−A2 +0,988 [0,158, 1,836], nhưng đã thêm adaptation trong backbone và LLM, không phải frozen-Qwen S1b |
| RGB SR matrix 166502 | Có ma trận full/crop/fusion qua A0/A2, Fair/Native. Đây là stage riêng, không lấy A0 từ bảng VR thay cho A0 SR. JSON E08 giữ toàn bộ điểm/CI |
| Semantic 180855, 5.000 câu | Continued 64,638, KD 64,798, KD+patch 64,658, old S1b 64,832. KD−continued +0,160 [−0,380, 0,695], chưa hơn rõ |
| OCR auxiliary 218046, 5.000 câu full | Control 64,718 LR4, OCR 64,682, chênh −0,036 [−0,574, 0,496]. Có tăng OCR theo phép đo study đó, không chuyển thành gain VQA rõ. Final-only, no early stopping, OCR CE weight 0,1 |
| Text Relational nhỏ 18970 | 4.000 ảnh, một epoch. LR4 S1b 63,703; weighted ×5 58,742; relational+weighted 57,279. Thêm relation giảm −1,463 [−2,426, −0,470] so weighted, không quy toàn giảm cho relation |
| Mask chỉ sửa chữ từ S1b full | Kém full correction −1,831 [−2,745, −0,932], 3.473 câu. Không bác bỏ train selective từ đầu |
| Text4 | Hơn random cùng trọng số +0,101 [−0,394, 0,601], chưa có lợi ích riêng vị trí chữ rõ |
| HEED/gate | Hơn uniform +0,547 [−0,081, 1,172] và +0,441 [−0,100, 0,989] LR4, chưa hơn rõ |

Giữ kết quả âm trong phụ lục hoặc thảo luận. Phạm vi report chính không cần liệt kê toàn bộ các nhánh nghiên cứu đang pending.

## 7. Computational Efficiency Benchmark

### 7.1. T01 đo trực tiếp — VERIFIED, E11, bổ sung sau đồ án

| Hệ | Extra loaded params | Trainable lúc inference | P50/P95 ms | Registered TFLOPs/request | Peak GiB |
|---|---:|---:|---|---:|---:|
| A0 | 0 | 0 | 386,87 / 687,13 | 11,01773 | 7,333 |
| S1b | 1.029.152 | 0 | 384,29 / 627,37 | 11,01966 | 7,337 |
| SwinIR + A0 | 11.900.199 | 0 | 704,06 / 1.100,27 | 12,37087 | 7,886 |

Khi train phương pháp S1b, trainable=1.029.152. Extra loaded của SwinIR là trọng số pretrained phục vụ inference, không phải số tham số được train trên TextVQA. Tổng loaded reader A0 3.754.622.976, S1b system 3.755.652.128, SwinIR system 3.766.523.175 theo cost JSON. “3B” là nhãn model, không thay tổng số đếm thực tế.

Timing 40 ảnh đầu ×3 lần, ba warmup, CUDA sync, fixed decode8, một tiến trình riêng mỗi arm, thứ tự A0→S1b→SwinIR. Tính cả đọc ảnh/suy giảm/processor/encoder/module/LLM, loại thời gian tải model. SwinIR float32, reader BF16. SwinIR là pretrained DF2K `001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth`, không finetune TextVQA. SHA `4e78e33f22c1aa8a773db0cf4a7381bae97c2362c717f155439ebc690cbd9215`.

Accuracy trung bình 929,52 image token trên 3.473 câu, nhưng bộ timing 40 ảnh là 937,55 token TB, FLOPs 10 ảnh là 945,20. Không trình bày ba cỡ mẫu như một.

TFLOPs dùng PyTorch FlopCounterMode theo operator được hỗ trợ. Không phải tốc độ TFLOP/s, không bảo đảm bao phủ tất cả phép toán. Theo convention bộ đếm PyTorch thường tính matmul hai phép cho nhân–cộng, nhưng audit này chưa kiểm riêng mọi mapping của phiên bản counter nên không tuyên bố toàn bộ bảng được tính độc lập theo một convention ngoài code.

P50 S1b−A0 −2,57 ms, CI [−5,60, 1,39], không chứng minh S1b nhanh hơn. P50 SwinIR−S1b +319,77 ms, CI [305,57, 493,19]. Không suy ra tốc độ thêm module bằng cách trừ hai median không cùng workload. Không có benchmark throughput đo riêng. 1000/P50 chỉ là nghịch đảo mô tả, không ghi là throughput hệ thống.

### 7.2. Cost official-val fusion lịch sử — PARTIALLY VERIFIED cho end-to-end, E10

Đây là số replay theo từng sample và ghép selector timing đã lưu, không đo lại request end-to-end. Reader FLOPs chỉ profile ba ảnh, decode8. Extra selector parameters chưa có số exact verified. Selector P50/P95 153,23/165,21 ms, mean 155,21 ms trên 5.000 câu, nhưng nguồn có khác allocation/warmup so T01.

| A0 reader | Token TB | Accuracy % | Reader TFLOPs | Pipeline P50/P95 replay ms | S1b-only P50 ms |
|---|---:|---:|---:|---|---:|
| Fair full | 576 | 62,686 | 6,69821 | 164,43 / 246,58 | 0 |
| Fair full S1b | 576 | 63,972 | 6,69938 | 164,74 / 231,18 | 0,538 |
| Fair full + crop | 576 | 63,878 | 6,65510 | 320,41 / 401,27 | 0 |
| Fair full S1b + crop | 576 | 65,246 | 6,65569 | 319,53 / 392,72 | 0,506 |
| Native full | 929,416 | 63,660 | 11,65496 | 243,41 / 319,90 | 0 |
| Native full S1b | 929,416 | 64,944 | 11,65700 | 243,22 / 309,60 | 0,605 |
| Native full + crop | 1.320,986 | 65,926 | 17,52589 | 481,50 / 618,84 | 0 |
| Native full S1b + crop | 1.320,986 | 66,964 | 17,52793 | 476,93 / 596,64 | 0,623 |

Tính percentile sau khi cộng theo từng row là đúng cho dữ liệu replay, nhưng không biến nó thành benchmark trực tiếp. Không cộng median selector với median reader. Không so speedup những số này với T01 vì protocol, image cohort và phạm vi timing khác.

### 7.3. T02 mới nhất — FAILED cũ / chưa có kết quả recovery được xác nhận

502934 FAILED sau 31 giờ 27 phút 56 giây, phần train và bảng T01/T03–T06 đã lưu. Failure ở `fusion_live_cost.py`, ValueError “Feature count does not match image count”. Recovery tách riêng 522539, thư mục `fusion-cost-recovery-v1`, chỉ đo live full S1b + original crop Fair/Native rồi summary. Lần kiểm tra thành công gần nhất trước audit ghi PENDING. SSH audit hiện timeout, không xác nhận job đã xong.

Khi có kết quả phải đọc `T02.json`, `identity.json`, `COMPLETE.json`, Slurm exitcode và số samples=240. Phạm vi tính live selector Vision-RL² 7B, tải/giảm ảnh, PNG IPC, pad20, vision hai view, S1b full và fixed decode8. Phần này chưa có measured FLOPs selector. Peak hai tiến trình không cộng thành peak đồng thời bằng phép cộng đơn giản. Model loading ngoài timing.

Không điền số replay mục 7.2 vào chỗ số T02 mới. Restoration-only, vision, LLM và preprocessing chưa có đầy đủ phép đo tách riêng cùng protocol T01/T02. Các cột chưa đo để trống và ghi UNVERIFIED.

## 8. Research History and Design Rationale

### 8.1. Lịch sử có bằng chứng

| Giai đoạn | Bằng chứng có sẵn | Kết luận nên dùng |
|---|---|---|
| D0 và S0, tháng 11 | Baseline/identity, oracle 500 ảnh | Kiểm chứng đường injection và giá trị token chữ |
| Pilot S1 10820 | 2.048 ảnh, một epoch, checkpoint/report cũ | Khả thi kỹ thuật, chưa đủ xếp hạng năng lực |
| Full S1b11305 | 19.758 ảnh, hai epoch, 6 arm | Checkpoint tham chiếu ổn định, không chứng minh hội tụ |
| Pre/Post và official eval52963 | Cùng 5.000 câu, source/CSV/hash | Lý do thực nghiệm giữ Post cho phạm vi đã thử |
| Crop và ma trận68268 | Cached ROI, toàn bộ câu, reader A0/A2, fair/native | Tách view, phạm vi phục hồi và token budget |
| VR/SR/semantic/OCR | Bảng E08, E14, E15 | Có cả kết quả âm, nhiều giả thuyết chưa chuyển thành VQA gain |
| Cross-degradation403578 | Các expert và MIX cùng ngân sách | Có chuyển giao nhân tạo, chưa cần giả định gate phân loại suy giảm |
| T01–T06, cuối tháng 12 | Chi phí trực tiếp, random oracle, loss ablation, severity, OCR | Bổ sung phản biện về hiệu suất và mục tiêu tối ưu |

Mốc này là trình tự theo artifact và tài liệu đã lưu. Không tự suy diễn ai là người đề xuất đầu tiên một thành phần, hoặc paper nào được đọc trước ngày viết code nếu thiếu Git history/log.

### 8.2. Paper và phạm vi kế thừa

| Nguồn | Vai trò có thể xác nhận | Không nên viết |
|---|---|---|
| Qwen2.5-VL technical report và source HF | Backbone và boundary Vision/Merger/decoder | Nhóm đề xuất hoặc train Qwen |
| Uni-DocRobust | Động cơ phục hồi feature trong MLLM theo tài liệu nghiên cứu của nhóm | S1b là tái lập nguyên bản Uni-DocRobust, universal core/multi-teacher đã được triển khai |
| Residual learning / depthwise-separable convolution | Cơ sở kiến trúc cho học Δ và trộn không gian nhẹ | Đó tự thân là contribution hoàn toàn mới |
| Vision-RL² paper/source | Selector pretrained cho crop query-guided | Nhóm tự train selector hoặc Vision-RL² là module phục hồi latent |
| SwinIR paper/checkpoint DF2K | Baseline pixel SR | Đã finetune SwinIR trên TextVQA hoặc latent thắng SwinIR về accuracy |
| PlugNet | Tài liệu nhóm dẫn làm cảm hứng nhánh Blur/OCR của Danh | S1b lấy nguyên kiến trúc PlugNet khi chưa có source/history chứng minh |

Nguồn Uni-DocRobust có trong notes literature (`research/mechanism_guided/literature_notes.md`), [trang proceedings](https://proceedings.mlr.press/v306/zhou26aw.html). Phạm vi kế thừa S1b phải phân biệt giữa lời giải thích hồi cứu và chứng cứ paper đã được dùng khi thiết kế. Tên “PlugNet-inspired” thuộc nhánh Danh, chưa audit độc lập ở đây.

### 8.3. Phân loại quyết định

| Quyết định | Loại bằng chứng | Điều đã biết / chưa biết |
|---|---|---|
| Can thiệp sau Merger | Nguyên lý kiến trúc + thực nghiệm | Boundary 2.048 chiều phù hợp LLM, Post hơn Pre trong phép so khớp recipe gần đúng |
| Full ảnh làm pipeline chính | Kiến trúc + empirical scope | Giữ ngữ cảnh và không cần selector. Crop-only có thể mất thông tin, nhưng không kết luận full luôn tốt hơn |
| Bottleneck224 | Giới hạn tài nguyên / kinh nghiệm | Ít tham số và tính toán. Chưa có sweep 128/224/256 đã hoàn tất để nói tối ưu |
| Hai SpatialBlock | Nguyên lý local mixing / kinh nghiệm | Có tương tác lân cận. Chưa có ablation số block khớp ngân sách chứng minh hai tốt nhất |
| Zero-init output | Nguyên lý residual + kiểm tra identity | Δ=0 lúc đầu, không bảo đảm không phá câu đúng sau train |
| MSE hệ số1 | Recipe đã chạy | T04 cho thấy bỏ nó tốt hơn CLEAN/LR4 trong một seed, không thể khẳng định lựa chọn tối ưu từ pilot |
| CE đáp án | Thực nghiệm T04 | Bỏ CE giảm rõ, hỗ trợ task supervision |
| Regularization và CLEAN40 | Nguyên lý bảo toàn / kinh nghiệm | Chưa có sweep ratio/weight để nói cần đúng các giá trị đó |
| Crop pad20 | Kinh nghiệm + thí nghiệm cũ cải thiện crop | Chưa là padding tối ưu trên mọi selector/miền |
| Fusion giữ full restored + crop original | Empirical + phạm vi nhất quán | Có contrast positive so full restored. Không là cấu hình thắng tuyệt đối mọi bảng |

Không viết “các hệ số được chọn vì pilot chứng minh tốt nhất” nếu không cung cấp lưới đã chạy, metric chọn và bảng kết quả.

## 9. Demo and Reproducibility

### 9.1. Demo CLI — VERIFIED trực tiếp; GUI — UNVERIFIED

Có source CLI `run_final_demo.py` và tài liệu `docs/demo_runbook.md`, có HTML replay `demo.html`, `review_lr4.html`, `review_clean.html`. Đây là Python CLI và HTML có sẵn, chưa đủ để nói đã có Gradio/Streamlit live.

CLI nhận `--evaluation`, `--image`, `--question`, `--output`, load checkpoint A0/S1b/Pre/A2 đã khóa, tạo input và LR4 từ ảnh người dùng, sinh JSON có answer/token/generation_seconds. Nhãn CLEAN ở CLI biểu thị ảnh nạp vào, không bảo đảm ảnh thực sự sạch. Trong demo cần gọi input và input-LR4 khi dùng ảnh ngoài.

Đã kiểm tra trực tiếp job63914 COMPLETED, exit0, 50giây. COMPLETE.json ghi demo_cases=3 và all_arms_and_conditions=true. Mỗi JSON37947/37183/36855 có đúng8 output, bốnarm A0/S1b/Pre/A2 × CLEAN/LR4. Log ghi “Live inference demo passed on 3 images”. Runbook local còn ghi pending là trạng thái cũ, đã bị kết quả thực tế thay thế. Chức năng CLI và kiểm thử này là VERIFIED. GUI Gradio live chưa có chứng cứ trong lần kiểm tra.

Path cần xác minh trên HPC `/datastore/dungmt/textvqa/Tuan/Q-LRG-crop/runs/final-demo-check-WI4KmnsB`. Main official evaluation `.../Q-LRG-crop/runs/final-tooling-xszFH1L0/runs/final-official_val-5zxrc8y1`.

Chưa xác nhận CLI đó có nút upload, crop selector hay bbox visualization live. HTML replay có thể xem ảnh và câu trả lời lưu, không phải inference vừa sinh. Các thư mục ảnh review cũ có thể đã được dọn, nên không bảo đảm mọi link ảnh cũ còn tồn tại.

### 9.2. Repository và source

Repo origin đọc trực tiếp từ Git local `https://github.com/ncat218/Q-LRG-Robust-Scene-Text-VQA.git`. Checkout đã audit ở `C:/Users/ADMIN/Documents/Codex/qlrg-cost-benchmark`, HEAD `09c6b98781f21ebf0254aea5c78ad2bd604a758e`, branch crop-branch theo lần kiểm tra lịch sử E14. Không dùng HEAD local này thay snapshot thực thi mọi job trên HPC.

Snapshot checkpoint-matrix đánh giá có revision `3ca59926fa9bbaa5f0394db7561a07e042cc8bae`. Audit HPC trước đây ghi main5230c5a, crop dea24897…, nhưng **HEAD HPC hiện tại đã kiểm tra trực tiếp, main5230c5a8ba80c4539ce9e3d89542caf3e8960a3e, cropdea24897e412210d08b7c4a2acff876e02431e4a**. Model/checkpoint/code dùng trong thí nghiệm được khóa bằng metadata và hash, không chỉ branch name.

Đã hash source local sau CRLF→LF. Năm file `s1_model.py`, `s1_data.py`, `qwen_wrapper.py`, `feature_injection.py`, `grid_alignment.py` khớp E01 `lock.source_hashes`. Các source khác như selector đã đọc và lưu bản sao, không tuyên bố toàn bộ repo hiện tại khớp mọi run.

### 9.3. Lệnh tham khảo, không thực thi trong audit

~~~bash
# Kiểm tra archive official evaluation trên CPU
python3 scripts/verify_final_artifacts.py "$evaluation"

# Inference CLI khi đủ môi trường và checkpoint
python3 run_final_demo.py --evaluation "$evaluation" +  --image /absolute/path/to/image.jpg +  --question "What does the sign say?" +  --output /absolute/path/to/result.json
~~~

Train S1b có launcher `run_all.py --mode s1 --s1-config configs/s1_expanded.json`, resume bằng `--resume <run>`, nhưng đây là giao diện launcher, không tự đủ để tái tạo11305 với checkout hiện tại. Phải dùng run.json, config được khóa, data-dir, model revision, dependency và source snapshot tương ứng. Không chạy lệnh mặc định mới rồi gọi đó là exact reproduction. Với T04 hoặc cross-degradation, dùng worker đã archive của chính run.

Một gói tái lập cần ảnh/annotations có quyền truy cập, pinned Qwen/selector/SwinIR checkpoint, Python env đúng, snapshot/source hash, manifest, train plan và checkpoint module. Local hiện không chứa đầy đủ tất cả trọng số và ảnh. **Không xác nhận tái lập end-to-end hoàn toàn offline chỉ từ Markdown hoặc ZIP mã.**

## 10. Report Corrections and Discrepancies

Bản có nội dung đúng nhóm được chọn để đối chiếu là `C:/Users/ADMIN/Documents/CS331/CS331_Noi_dung_bao_cao_nhom_v2.pdf`, 42 trang, tự ghi phiên bản3 ngày30/11 và có bổ sung07/12. Đây là bản nội dung report dùng chung, chưa xác nhận là bản cuối cùng người dùng sẽ nộp. File mới hơn tên “Báo cáo đồ án cuối kỳ CS331 _ ng khac.pdf” là đề tài In-Context Segmentation của hai tác giả khác, không lấy làm báo cáo hiện tại. Không sửa file PDF gốc.

| Vị trí PDF | Câu nguyên văn / nội dung đang ghi | Vấn đề | Bằng chứng | Đề xuất sửa | Trạng thái |
|---|---|---|---|---|---|
| Tr.19, §3.3.3 | “Chưa có bộ ablation loss cùng kiến trúc và protocol hoàn chỉnh…” | Đã lỗi thời | T04 E07 đã đủ bốn nhánh | Thêm bảng T04 và nhận định CE quan trọng, MSE hệ số1 chưa tốt | VERIFIED |
| Tr.19, cùng đoạn | “Kết quả lịch sử hỗ trợ việc kết hợp giám sát feature và tác vụ…” | Dễ hiểu thành mọi loss cần thiết | S1a đổi cả regularization, T04 bỏ MSE tốt hơn | Giữ động cơ, thêm giới hạn và kết quả mới, không suy ra necessity của MSE | VERIFIED |
| Tr.27, B2 | “Random mask cùng ngân sách O2 chưa xác nhận.” | Đúng ở S0 cũ, thiếu cập nhật | T03 3.452 câu có ba random cùngk | Ghi rõ S0 không có, thêm T03 ở bảng riêng | VERIFIED |
| Tr.28 B4a / đầu tr.29 | Ba contrast fusion ghi “chưa có CI” | Mâu thuẫn với đoạn bổ sung ngay sau | Tr.29 đã có CI, E10 khớp | Điền CI vào bảng, xóa đoạn obsolete thay vì giữ cả hai | CONFLICT |
| Tr.28 B3 | Latency 275,68ms S1b từ52963 | Không sai, khác T01 mới384,29ms | Cohort/phạm vi/đợt đo khác | Giữ nhãn protocol, thêm T01 so SwinIR riêng. Không gộp một bảng speedup | VERIFIED |
| Tr.19, tỷ lệ CLEAN40/LR460 | Có thể bị hiểu là đúng40% câu | Lựa chọn theo ảnh mỗi epoch | E03 sampler | Viết “khoảng40% ảnh mỗi epoch”, lượt câu phụ thuộc số câu/ảnh | VERIFIED |
| Tr.20–21, crop | “nới20% mỗi phía”, fusion ngân sách reader | Nội dung này phù hợp code | E09 padded_box, E10 | Giữ, nhấn tổng kích thước có thể tăng40% trước clipping | VERIFIED |
| Tr.20, đối chứng Pre | Post hơn Pre nên chọn sau Merger | Không chứng minh mất thông tin không thể hồi phục | Cùng recipe gần khớp, chưa khớp compute | Giới hạn kết luận trong thiết lập đã thử | VERIFIED |
| Tr.19, checkpoint | Checkpoint cuối, không khẳng định epoch tối ưu | Phù hợp chứng cứ | E05/metadata | Giữ, không đổi thành best checkpoint | VERIFIED |
| Phần demo về cuối PDF | “Kế hoạch demo chính thức… Gradio live” và chưa xác nhận hoàn thành | Chưa có chứng cứ GUI mới | Source CLI + runbook không phải Gradio app | Ghi CLI/replay đã có, GUI chỉ khi có code và log/ảnh chạy thật | PARTIALLY VERIFIED |
| Phần kết luận SwinIR/latent | Nếu dùng lời “latent tốt hơn pixel” | Mạnh hơn kết quả | T01 SwinIR hơn3,565 điểm | Thay bằng đánh đổi accuracy–chi phí | VERIFIED |
| Toàn bộ bảng | Dùng job ID làm tên cấu hình | Người đọc khó hiểu phương pháp | Các phương pháp đã xác định ở mục6 | Đặt tên kỹ thuật đầy đủ, job ID chuyển footnote/provenance | VERIFIED |
| Slide/script cũ về Merger | Nếu ảnh224×224 được ghi256 token sau Merger | Sai kích thước nếu có | patch14, merge2 | 224→64 token sauMerger;448→256. PDFtr.7 đã dùng448 nên không gán lỗi này cho PDF | Chỉ cảnh báo đối chiếu, không dựng câu trích |
| Toàn report | OCR/VQA hoặc CER capped/uncapped bị trộn | Các task/normalization khác nhau | T06 vs OCR auxiliary và nhánh Danh | Ghi prompt, cỡ mẫu, loại CER, baseline riêng | VERIFIED |
| Hình minh họa network | Layout hình có thể khác implementation | Audit lần này chủ yếu text và source | Chưa render kiểm toàn bộ hình42trang | Không đóng dấu mọi sơ đồ đã đúng. Dùng shape/công thức mục2 làm chuẩn khi sửa hình | UNVERIFIED về fidelity hình |

Không tạo câu nguyên văn cho các nhận định không tìm thấy trong PDF. Những dòng “nếu…” là cảnh báo để rà bản mới, không quy lỗi cho bản đã đọc. T02 phần mới chưa có số đo, không điền dự đoán vào report chính thức.

## 11. Unresolved Questions for Authors

Những mục đã có code/metadata ở trên không cần hỏi lại. Các câu sau thực sự cần tác giả hoặc artifact còn thiếu.

| Dành cho | Nội dung cụ thể cần xác nhận | Tại sao và ảnh hưởng | Đã biết | Chưa biết |
|---|---|---|---|---|
| Tuấn | Bản PDF/LaTeX nào là bản cuối cùng sẽ nộp? Có source tương ứng không? | Mục corrections phải bám đúng bản | Có report42trang và nhiều slide | Bản cuối sau cập nhật T04/T01 |
| Tuấn | Paper nào thực sự được dùng lúc viết S1b ban đầu, ở commit/log nào? | Related work và claim đóng góp | Có Uni-DocRobust làm động cơ trong tài liệu | Trình tự đọc paper→thiết kế và người đề xuất đầu |
| Tuấn | Vì sao chọn224 chiều, haiSpatialBlock,40%CLEAN và hệ số loss? Có bảng pilot chọn siêu tham số không? | Design rationale, tránh gọi lựa chọn kinh nghiệm là tối ưu thực nghiệm | Recipe đã train và T04 | Lưới/tập chọn và tiêu chí quyết định ban đầu |
| Đã giải quyết bằng E19 | Thời gian bước train S1b là7,259giờ, không cần hỏi lại | Compute training budget | Biết số lượt/bước/checkpoint | Chi phí toàn vòng đời riêng arm và resume overhead |
| Tuấn, chỉ còn GUI | Log63914, baJSON vàCOMPLETE đã kiểm tra, cần xác nhậnGUI hiện tại nếu có | Chứng cứ demo đã chạy | CLI source và tài liệu ghi đã qua | Artifact live hiện tại, Gradio framework/port/screenshot |
| Tuấn | Sau khi SSH hoạt động,522539 có T02/identity/COMPLETE và exitcode nào? | Bảng chi phí fusion direct | Recovery đã submit, testCPU qua | Kết quả GPU mới và exact selector loaded params |
| Tuấn | Các study crop-trained chọn best-validation hay cuối? Có eval history và selection metadata của từng run không? | So crop/restoration công bằng | Một số run cũ có convergence study, OCR218046 final_only | Không thể gom thành một quy tắc selection chung |
| Tuấn | Có TextVQA test submission hoặc external heldout thật chưa? | Generalization claim | Official val đã dùng nhiều lần | Tập chưa dùng cho phát triển |
| Tuấn | Có benchmark latency từng thành phần cùng protocol, FLOPs selector, throughput request thực không? | Không trộn cost rows | Có tổng pipelineT01 và replay crop | Phân rã đồng nhất và live all-config |
| Danh | NB06/B2 có cùng kiến trúc, sampleID/crop unique, updates, optimizer, seed, selection không? Cung cấp notebook/output gốc | Bảng cross-degradation chung | Báo cáo nhóm và ảnh số liệu có mô tả | Đối chiếu độc lập ngang điều kiện, không suy từ bảng Tuấn |
| Danh | Xác nhận no-PSU enhancer, taps,5120→512,5nhánh,gate init/normcap/epsilon/tham số bằng code/checkpoint chính? | Phương pháp nhánh Blur | Có mô tả trong report nhóm | Audit implementation mới nhất ngoài workspace này |
| Danh | Có D01/D02 cost gốc, model pixel-deblur/checkpoint/pretrained data và demo code/screenshot không? | Feedback thầy về compute và demo | Không có evidence độc lập ở auditTuấn | Bảng so trực tiếp trên cùng protocol |

Nếu các artifact này không còn, giữ trạng thái UNVERIFIED hoặc AUTHOR CONFIRMATION REQUIRED, không điền giá trị hợp lý theo trí nhớ.

## 12. Evidence Manifest

Các link là bản local để tra cứu. Hash/đường dẫn HPC trong JSON cho phép nối về run gốc. Bản source mới sao vào thư mục audit chỉ là bằng chứng đọc, không thay code thí nghiệm.

| ID | Nguồn | Nội dung sử dụng |
|---|---|---|
| E01 | audit.json (`research/mechanism_guided/results/audit.json`) và audit kỹ thuật (`research/mechanism_guided/audit.md`) | Model ID/revision, config ViT/decoder, recipe11305 tham chiếu, package, split/hash, checkpoint cross-domain |
| E02 | S1b source (`research/final_audit_evidence/qlrg__s1_model.py`), wrapper (`research/final_audit_evidence/qlrg__qwen_wrapper.py`), injection (`research/final_audit_evidence/qlrg__feature_injection.py`) | Forward, parameter defaults, CE, frozen gradient và dtype |
| E03 | data sampler (`research/final_audit_evidence/qlrg__s1_data.py`), manifest (`research/final_audit_evidence/qlrg__s1_manifests.py`), data (`research/final_audit_evidence/qlrg__data.py`) | Split, seed/hash, lịch CLEAN và đích đáp án |
| E04 | parameter arithmetic (`research/final_audit_evidence/architecture_params.json`), grid alignment (`research/final_audit_evidence/qlrg__grid_alignment.py`) | Số tham số và mask |
| E05 | 52963run (`research/evidence/52963_run.json`), accuracy (`research/evidence/52963_accuracy.csv`), pairedCI (`research/evidence/52963_paired.csv`), interaction (`research/evidence/52963_interaction.csv`), cost (`research/evidence/52963_cost.csv`) | Benchmark chính và checkpoint path/hash |
| E06 | S0CSV (`research/evidence/10756_oracle_summary.csv`), audit lịch sử (`research/01_existing_work_audit.md`) | O0/O1/O2 và phân biệt grounded subset |
| E07 | T04gốc (`research/loss_T04_recovery/T04.json`), T04 chấm lại (`research/loss_T04_recovery/analysis.json`), báo cáo (`research/loss_T04_recovery/REPORT.md`) | Ablation, checkpoint hashes, CI/Holm, thời gian/VRAM |
| E08 | VR166502 (`research/evidence/166502_vr_summary.json`), SR166502 (`research/evidence/166502_sr_summary.json`) | Đối chứng vision adaptation và RGB SR |
| E09 | selector (`research/final_audit_evidence/scripts__visionrl2_select.py`), assets (`research/final_audit_evidence/scripts__selector_assets.py`), bbox (`research/final_audit_evidence/scripts__sdrpn_select.py`), padding (`research/final_audit_evidence/scripts__query_crop.py`), fusion (`research/final_audit_evidence/scripts__crop_fusion.py`) | Selector/checkpoint/geometry và multi-image |
| E10 | fusionrun (`research/fusion_68268_supplement_2026_12_02/source_run.json`), accuracy (`research/fusion_68268_supplement_2026_12_02/source_accuracy.csv`), pairedCI (`research/fusion_68268_supplement_2026_12_02/fusion_paired_ci.csv`), replayedcost (`research/fusion_68268_supplement_2026_12_02/fusion_replayed_cost.csv`), selector audit (`research/fusion_68268_supplement_2026_12_02/selector_cost_audit.json`) | Same5000 fusion, provenance và giới hạn chi phí |
| E11 | T01CI (`research/mechanism_guided/results/paired_partial.json`), T01latency (`research/mechanism_guided/results/latency_audit.json`), A0cost (`research/CS331_T01_T06_sources/T01_A0_cost.json`), S1bcost (`research/CS331_T01_T06_sources/T01_S1b_cost.json`), SwinIRcost (`research/CS331_T01_T06_sources/T01_SwinIR_cost.json`), protocol (`research/CS331_T01_T06_sources/protocol.json`) | Params,accuracy,rawtiming,TFLOPs,scope |
| E12 | T03 (`research/CS331_T01_T06_sources/T03.json`), T05 (`research/CS331_T01_T06_sources/T05.json`), T06 (`research/CS331_T01_T06_sources/T06.json`), T03 remeasure (`research/mechanism_guided/results/remeasured.json`), OCR hậu kiểm (`research/mechanism_guided/results/ocr.json`) | Oracle, severity và OCR |
| E13 | 403578summary (`research/latent_next_403577_403578_20261216/mixture-20261214/summary.json`), báo cáo cross-domain (`research/mechanism_guided/REPORT.md`), 349478summary (`research/crossdeg_349478_20261211/summary.json`) | Cross-degradation theo từng cohort |
| E14 | audit phương pháp cũ (`research/01_existing_work_audit.md`), TextRelational audit (`research/token_relations_audit.md`), 18970metadata (`research/evidence/18970_remote_audit.json`), late reanalysis (`research/routing/results/history.json`) | Cấu hình nhỏ, kết quả âm và hash |
| E15 | OCR218046summary (`research/results_218046_2026_12_02/summary.json`), sổ kết quả (`research/Q-LRG_S1b_den_Utility.md`) | OCRaux,semantic,Text4,HEED/gate và lịch sử |
| E16 | phương pháp reportTuấn (`bao_cao_mon_hoc/Q-LRG_Bao_cao_do_an_workflow_S1b_2026-11-30.md`), CLI (`research/final_audit_evidence/run_final_demo.py`), runbook (`research/final_audit_evidence/docs__demo_runbook.md`) | Quyết định phạm vi, path, demo và câu hỏi còn thiếu |
| E17 | PDF nội dung nhóm (`<C:/Users/ADMIN/Documents/CS331/CS331_Noi_dung_bao_cao_nhom_v2.pdf>`), text theo trang (`research/final_audit_evidence/CS331_Noi_dung_bao_cao_nhom_v2.txt`) | Nội dung nguyên văn trong bảng corrections |
| E19 | HPC kiểm chứng đồ án (`research/final_audit_evidence/course_hpc_verified.json`), script đọc metadata (`research/final_audit_evidence/verify_course_readonly.py`) | Checkpoint11305/hash, thời gian train, peak, demoCLI và selector config, chỉ đọc, không inference |
| E18 | recovery metadata (`research/loss_T04_recovery/scheduler.log`), code sửa (`research/loss_T04_recovery/fusion_live_cost.py`), resume chỉT02 (`research/loss_T04_recovery/resume.py`), CPUtest (`research/loss_T04_recovery/test.log`) | Trạng thái đã ghi, nguyên nhân lỗi và protocol recovery |

Đường dẫn run quan trọng trên HPC

~~~text
/datastore/dungmt/textvqa/Tuan/Q-LRG-Robust-Scene-Text-VQA/runs/s1-20261107T051836Z-wymhdtwk/
/datastore/dungmt/textvqa/Tuan/Q-LRG-crop/runs/final-tooling-xszFH1L0/runs/final-official_val-5zxrc8y1/
/datastore/dungmt/textvqa/Tuan/qlrg-s1-crop-81bcfd0/runs/crop_matrix-8ikp1szr/
/datastore/dungmt/textvqa/Tuan/qlrg-restore2/runs/confirm-official-20261126/run/
/datastore/dungmt/textvqa/Tuan/qlrg-latent-next/runs/mixture-20261214/
/datastore/dungmt/textvqa/Tuan/qlrg-latent-next/runs/completion-bench-v1/
/datastore/dungmt/textvqa/Tuan/qlrg-latent-next/runs/fusion-cost-recovery-v1/
~~~

Các nghiên cứu có /home/dungmt được giữ đúng path trong E16, không tự thay sang /datastore. Mỗi con số chính có EID, file và key/bảng tương ứng. Evidence local có thể chứng minh kết quả đã tải nhưng không xác nhận file HPC hiện vẫn tồn tại sau dọn đĩa.

## 13. Final Completion Checklist

- [x] VERIFIED — Đã định danh đúng workspace nhánhTuấn, tách các yêu cầu nhánhDanh chưa audit.
- [x] VERIFIED — Backbone/revision, frozen/trainable, tensor shape, residual, tham số và loss S1b có source/metadata.
- [x] VERIFIED — Xác minh source S1b/wrapper/injection khớp snapshot sau chuẩn hóa newline.
- [x] VERIFIED — Giữ đúng tập5000 cho benchmark chính, tập3473 cho T01/T04/T05 và cohort con oracle/OCR.
- [x] VERIFIED — T01 pixel-vs-latent có accuracy,CI,params,latency,FLOPs,VRAM và phạm vi đo.
- [x] VERIFIED — T03 có random cùng số token, T04 đủ bốn nhánh và kết quả âm, T05/T06 có số liệu.
- [x] VERIFIED — Nguồn Vision-RL² đã đối chiếu model card, paper và source, padding20% mỗi phía.
- [x] PARTIALLY VERIFIED — Crop fusion accuracy/CI xong, chi phí lịch sử có replay, chưa thay bằng T02 live.
- [ ] PARTIALLY VERIFIED — Kiểm lại trực tiếp522539 khi SSH hoạt động, không đưa pending thành completed.
- [x] VERIFIED — DemoCLI63914 có log,COMPLETE và24output. GUIlive vẫn UNVERIFIED.
- [x] VERIFIED — Thời gian bước train S1b11305 khoảng7,259giờ và peak metadata. Exact selector loaded params, FLOPs selector, throughput và phân rã latency đồng nhất vẫn UNVERIFIED.
- [ ] AUTHOR CONFIRMATION REQUIRED — Bản report cuối, provenance ý tưởng, lý do chọn siêu tham số và crop checkpoint selection.
- [ ] UNVERIFIED — Nhiều seed, hội tụ tối ưu, test external và suy giảm tự nhiên.
- [ ] PARTIALLY VERIFIED — Đã đối chiếu text PDF và công thức, chưa kiểm fidelity toàn bộ hình minh họa.

**Nội dung đồ án gốc đủ để chốt** S1b đầy đủ loss làm workflow tham chiếu, benchmark officialval52963, S0, Pre/A2, cropfusion68268 cùng giới hạn costreplay và demoCLI. T01–T06 cùng kết quả cuối tháng12 đặt riêng phần “bổ sung sau báo cáo”, không gắn ngược chúng vào lịch sử phương pháp. Các nghiên cứu mới tiếp tục nằm ngoài phạm vi đồ án.

### Cập nhật các câu hỏi đã được giải quyết bằng SSH

- Thời gian trainS1b và checkpoint hash đã xác minh bằngE19, không cần hỏi tác giả lại giá trị7,259giờ hoặc1.029.152tham số. Chỉ còn hỏi nếu cần toàn bộallocation overhead.
- DemoCLI63914 đã xác minh bằnglog/COMPLETE/JSON. Chỉ còn câu hỏi vềGUIlive vàscreenshots.
- Selector revision vàvendorGitHEAD trênHPC khớp47d656… và2141e48… trong mãassets. Số tham sốexact vẫn chưa đếm trongaudit này.
- Recovery522539 vẫnPENDING theoSlurm tronglượtSSH bổ sung. Đây là công việc sauđồán, không phải điều kiện chứng minhdemo63914 hoặcbenchmark52963.
