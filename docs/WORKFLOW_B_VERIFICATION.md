> Bản lưu tại thời điểm xuất mã. Xem [D01 hoàn tất · 534052](../GaussianBlur/results/post_report/D01_534052/report.md), [Final Rev](../docs/report/CS331_Final_Rev.pdf), [Local Replay](../demo/README.md) và [checkpoint](../docs/CHECKPOINT_MANIFEST.md) để biết cập nhật sau đó.

> Archived author note. External-workspace links below are provenance references; use EXPERIMENT_INDEX.md for this export's runnable source and artifacts.

# CS331 — Xác minh cuối cùng nhánh Blur của Nguyễn Đức Danh

Ngày kiểm tra 28/12/2026. Đã SSH đọc source, config, metadata checkpoint, lịch sử train, CSV/JSON và log trong thư mục Danh. Không sửa, xóa, submit, train hoặc inference. Có khởi tạo Enhancer trên CPU để đếm tham số và đọc checkpoint trên CPU, không gọi forward mô hình.

Gốc nguồn trên HPC là /datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1. Những thí nghiệm mới ngoài đồ án không được gộp vào phương pháp chính. Các nghiên cứu bổ sung sau feedback được ghi riêng.

Trạng thái dùng trong tài liệu

- VERIFIED — Có source hoặc artifact thực tế hỗ trợ, nêu rõ mức đã kiểm.
- PARTIALLY VERIFIED — Xác nhận được một phần, còn thiếu evidence.
- UNVERIFIED — Chưa có đủ bằng chứng.
- FAILED — Lượt chạy thất bại, không xem kết quả dở dang là benchmark cuối.
- AUTHOR CONFIRMATION REQUIRED — Cần Danh chốt ý đồ nghiên cứu hoặc phiên bản report.

## 1. Phương pháp chính của nhánh Blur

**VERIFIED.** Workflow có bằng chứng phù hợp là PlugNet-inspired ROI Enhancer, no-PSU, học bằng OCR Cross-Entropy qua Qwen đóng băng.

Train dùng crop ngữ cảnh từ TextOCR, tạo Gaussian Blur trên toàn ảnh trước khi crop, mã hóa crop bằng Qwen, lấy bốn tầng ViT và feature sau Merger, qua Enhancer, đưa token đã sửa vào Qwen LLM để chép transcript. Chỉ Enhancer được train. Transcript đích từ annotation OCR, không phải đáp án câu hỏi TextVQA.

Inference VQA dùng ảnh Blur toàn cảnh và câu hỏi để chọn ROI. Qwen nhận hai view global và ROI. Global token giữ nguyên, ROI feature sau Merger đi qua Enhancer. Không chạy PSU, không dùng Recognition Head CTC, không finetune LoRA LLM trong phương pháp no-PSU chính.

### 1.1. Checkpoint chính và vai trò notebook

**VERIFIED.** Checkpoint NB06 no-PSU là **best step300**, SHA-256

`57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54`.

Bản copy đã đọc trực tiếp nằm ở

`plugnet_notebook14_h200/input/nb06/no_psu_best.pt`.

Metadata xác nhận arm=no_psu, step300, đủ state Enhancer và nạp strict vào kiến trúc hiện tại. NB14 dùng checkpoint này để đánh giá và phân tích, không phải huấn luyện checkpoint mới.

NB04 có vai trò kiểm chứng VQA trên cohort độc lập với cohort thử ban đầu. Report NB04 ghi 1.000 câu / 1.000 ảnh, cohort seed1338, không giao cohort cũ, train/holdout02b và recognition subset liên quan. Kết quả baseline68,27%, enhanced68,85%, tăng0,58 điểm với CI95%[−0,65;1,78], chưa phân giải gain. NB04 không phải checkpoint no-PSU NB06. Cohort lịch sử này được tái sử dụng về sau nên không còn là unseen test ở mọi notebook.

Nguồn NB04 report (`research/danh_final_confirmation/nb04_final_report.md`), NB06 analysis (`research/danh_final_confirmation/nb06_analysis.md`), checkpoint metadata đọc trực tiếp (`research/danh_final_confirmation/checkpoint_metadata.json`).

### 1.2. Số tham số và forward

**VERIFIED bằng đếm module và tensor state checkpoint.** Enhancer có đúng **12.900.353 tham số**, chỉ tính Enhancer. Không bao gồm PSU, Recognition Head CTC hoặc trọng số Qwen. no-PSU vẫn có cùng Enhancer này.

Cho mỗi ROI có Nr token sau Merger. Bốn feature tap 1.280 chiều trước Merger được regroup theo nhóm 2×2, căn chỉnh về bốn tensor [Nr,5120]. Feature post-Merger P có shape[Nr,2048].

| Thành phần | Phép biến đổi | Tham số |
|---|---|---:|
| Bốn LayerNorm level | Mỗi nhánh5120 chiều | 40.960 |
| Bốn Linear level | Mỗi nhánh5120→512 có bias | 10.487.808 |
| Post LayerNorm | 2048 chiều | 4.096 |
| Post Linear | 2048→512 có bias | 1.049.088 |
| DWConv | 512 kênh,3×3,padding1,stride1,groups512,bias | 5.120 |
| MLP Linear | 512→512 có bias rồi GELU | 262.656 |
| Output Linear | 512→2048 có bias, zero-init | 1.050.624 |
| Scalar gate alpha | Một nn.Parameter | 1 |
| **Tổng** | Enhancer, không PSU/head | **12.900.353** |

Z = post_proj(post_norm(P)) + tổng level_proj_i(level_norm_i(F_i)).

Z ← GELU(Z), rồi Z ← Z + DWConv(Z) trên lưới ROI. Δ = Linear_out(GELU(Linear_mlp(Z))).

Gate alpha học được, init0,1. Đặt U=alpha×Δ. Với từng token i

~~~text
cap_i = 0.5 * ||P_i||₂
factor_i = min(1, cap_i / max(||U_i||₂, 1e-6))
output_i = P_i + factor_i * U_i
~~~

Cap sau gate. Linear output weight và bias zero-init, đầu ra identity lúc bắt đầu. Không khẳng định sau train identity luôn giữ đúng.

Hook lấy block[7,15,23,31], đếm từ0, tương ứng layer8/16/24/32 nếu dùng cách đếm từ1. Việc regroup phải giữ window_index và thứ tự Merger, không reshape tùy ý. Global token của view đầu không bị thay, hook thay roi_index=1 cho view ROI trong VQA.

Nguồn Enhancer (`research/danh_course_readonly/enhancer.py`), qwen_wrap (`research/danh_final_confirmation/qwen_wrap.py`), metadata (`research/danh_final_confirmation/checkpoint_metadata.json`).

## 2. Nguồn gốc ý tưởng và lý do thiết kế

Code và report hỗ trợ một số lập luận, nhưng không thay lời xác nhận quá trình nghiên cứu của tác giả.

| Câu hỏi | Bằng chứng đã thấy | Trạng thái và cách ghi |
|---|---|---|
| Kế thừa PlugNet gì? | Source có Enhancer, Recognition Head BiLSTM/CTC và PSU theo hướng OCR/SR; các notebook sau chuyển reader sang Qwen frozen | PARTIALLY VERIFIED. Gọi PlugNet-inspired, không gọi reproduction toàn bộ paper |
| Vì sao ROI? | Train contextual crop và VQA global+ROI. Global giữ ngữ cảnh, ROI tập trung chữ | Nguyên lý và dữ liệu hỗ trợ động cơ, chưa chứng minh ROI restoration hơn full restoration trong ablation khớp toàn bộ |
| Vì sao taps7/15/23/31? | Mã lấy bốn mức, khớp các full-attention block của ViT Qwen | Có cơ sở kiến trúc, chưa có sweep vị trí taps để nói tối ưu |
| Vì sao512 chiều? | Config và số tham số được xác nhận | AUTHOR CONFIRMATION REQUIRED về lý do chọn ban đầu |
| Vì sao DWConv+MLP? | DWConv tạo mixing lân cận, Linear phối hợp kênh; NB08 có no-spatial control | Cơ sở kiến trúc rõ, hiệu quả riêng chưa chứng minh vì NB08 chênh rất nhỏ |
| Gate0,1 và cap0,5? | Comment code ghi trước đây outlier feature lớn, residual trôi do mục tiêu có normalization; zero-init để tránh nhiễu lúc đầu | PARTIALLY VERIFIED về lịch sử, VERIFIED về công thức. Comment không tự là sweep chứng minh tối ưu |
| Vì sao OCR supervision? | CTC stage cũ chưa đạt mục tiêu;02b dùng Qwen làm reader trực tiếp; NB07 thử thêm VQA | Có lịch sử thiết kế, cần Danh xác nhận lời giải thích lựa chọn cuối |

NB08 cùng800 updates cho full69,08%, single-level69,06%, no-spatial69,07%. Chênh0,01–0,02 điểm không đủ để khẳng định bốn taps hoặc DWConv tạo lợi ích riêng. Đây là kết quả cần giữ, không lược bỏ để kể kiến trúc luôn tốt hơn.

NB06 chọn no-PSU là quyết định thực dụng theo quy tắc đã ghi trong NB07. PSU có OCR tốt hơn một chút nhưng VQA thấp hơn point estimate; CI so hai nhánh chứa0. Không kết luận PSU gây hại ở mọi trường hợp.

Danh cần xác nhận nguồn paper cụ thể, phần mượn, phần tự điều chỉnh, thời điểm quyết định và lý do chọn512/taps/gate/cap. Không viết “đã thử nhiều cấu hình và chọn tốt nhất” nếu không có bảng sweep tương ứng.

## 3. Thông số huấn luyện checkpoint chính

### 3.1. Các thông số xác minh được

| Thông số | Giá trị | Bằng chứng |
|---|---|---|
| Backbone | Qwen2.5-VL-3B-Instruct frozen | Source wrapper, NB14 model_load |
| Optimizer | AdamW | build_optimizer |
| Learning rate gốc | 2e-4 | Protocol và config LLMReader |
| Weight decay | 0,01 | Protocol và code |
| Scheduler | LambdaLR, warmup tuyến tính, cosine decay về floor0,1 của LR gốc | train.py lr_lambda và train_llm.py build_optimizer |
| Warmup | 50 bước | blur_training_protocol |
| Microbatch | 1 crop | config |
| Accumulation | 8 crop, hiệu dụng8 | protocol/checkpoint history |
| Gradient clip | norm1 | protocol/code |
| Seed | 1337 | protocol/config |
| Loss no-PSU | Chỉ OCR token CE | micro_loss, sr=None |
| Tổng budget | 800 optimizer updates×8=6.400 crop exposures | Audit NB06 |
| Checkpoint chọn | best step300 | Metadata và SHA trực tiếp |
| Tiêu chí chọn | capped macro CER theo crop | Protocol/NB06 analysis |
| Dev chọn checkpoint | 150 crop/ảnh | Protocol/NB06 audit |
| PSU và Recognition Head | Không thuộc đường train no-PSU LLM reader chính | micro_loss và checkpoint Enhancer |

Ở step300 đã dùng khoảng2.400 lượt crop.800updates là budget toàn run, không viết checkpointstep300 đã học đủ6.400lượt. Tương tự B1/B2 bên dưới train xong800 nhưng đánh giá bảnbest300.

No-PSU train chỉ Enhancer; gradient OCR CE đi qua frozen Qwen LLM tới ROI latent. Trọng số LLM không cập nhật. Recognition Head CTC trong file dùng cho nhánh khác, không cần khi reader là Qwen LLM.

OCR instruction chính xác

~~~text
Read all the text in the image.
~~~

Target được dựng từ các từ hợp lệ trong crop theo thứ tự đọc, cắt ở ranh giới từ để không vượt64 Qwen tokens, teacher forcing chỉ tính CE các token đích theo code. Không lấy câu trả lời TextVQA làm transcript OCR. Khi có PSU thì thêm L1 với hệ số0,01, nhưng phương pháp chính no-PSU không có loss đó.

### 3.2. Precision, thiết bị và thời gian

NB14 audit model_load ghi **vision float32, LLM float16**, Enhancer float32. Không ghi toàn hệ BF16 như S1b của Tuấn. Các cost/demo mới có thể dùng BF16 vì pipeline khác.

Checkpoint NB06 step300 có tổng thời gian các dòng train đến bước300 là2.378,742giây, khoảng39,65phút. NB06 analysis ghi meanoptimizer-step no-PSU toàn run khoảng7,72giây, tương ứng khoảng1,72giờ cho800bước nếu nhân trung bình đã làm tròn. Đây không phải tổng walltime allocation đã đo chính xác. Không gán GPU H200 của eval cho train Kaggle lịch sử.

**UNVERIFIED cho NB06 lịch sử trong audit này** thiết bị train chính xác, sốGPU, peakVRAM train, tổng walltime tất cả resume và phiên bản Python/Torch/Transformers/CUDA lúc train. Snapshot ban đầu nhắc KaggleT4FP16, cần fingerprint/runtime log của đúngrun để chốt. Không lấy package của B1/B2 hoặcNB14 thay môi trường trainNB06.

NB14 model_load ghi allocated8,847GB/reserved9,349GB tại tải model, không phải peakVRAM train hoặc benchmark D01.

## 4. Dataset và quy trình xử lý

### 4.1. TextOCR và sampling

Protocol/audit ghi TextOCR train, pool553.112 vị trí từ hợp lệ trên19.354ảnh. Train sampling cân bằng theo ảnh, chọn seed word và contextual ROI theo seed/image/word/variant. Ngưỡng config gồm seed word ít nhất2 ký tự mã hóa được, cạnh word box tối thiểu4pixel, max_label_len20 cho bộ lọc liên quan, min_inside0,5 cho từ nằm trong crop. Có lọc annotation invalid/unreadable và transcript không mã hóa được. Các ngưỡng cần đọc theo đúng stage, không áp giới hạn20ký tự cho tổng transcript crop64token.

Ảnh và crop không phải cùng đơn vị. NB06 lịch sử có6.400lượt crop theo budget, chưa chứng minh6.400ảnh duy nhất từ nguyên metadataNB06 được đọc trong audit này. B1/B2 có manifest riêng xác nhận6.400ảnh/seed exposures khác nhau. Không dùng con sốpool19.354như sốảnhNB06thựcđãtrain.

Crop clean và blurred cùng vùng/cùng resize để hỗ trợ đối chứng và PSU khi có. Main no-PSU không cần CLEAN teacherfeature cho loss giốngS1b.

### 4.2. Blur, grounding và resize

Blur là PIL ImageFilter.GaussianBlur(radius=2), áp toàn ảnh RGB rồi crop. Không áp blur saucrop. Kích thước ảnh giữ nguyên. Traincrop cũng tuân theo thứ tự này.

Grounding dùng Qwen2.5-VL-3B frozen trên ảnhBlur. Đây là **Qwen sinh tọa độ**, khác Vision-RL² củaTuấn. Prompt

~~~text
Question about this image: {question}
Locate the single image region that contains the text or object needed to answer the question. Output its bounding box in JSON format, e.g. [{"bbox_2d": [x1, y1, x2, y2]}].
~~~

Parser nhậnbox trên ảnh resize củaQwen, map vềpixelgốc, clip/validate. Bbox mở0,2×width/height **mỗi phía**. Grounding thất bại có full-image fallback, ghi nhãnnguồn và lýdo. Trên matchedNB18b1000câu có980ROI và20full fallback.

Global adaptive resize có max_pixels1024×28×28=802.816, min_pixels256×28×28=200.704 trong wrapperNB06. ROI adaptive có max_pixels512×28×28=401.408, cùng min_pixels200.704. Làmtròn theo28, bicubic, không dùng letterbox củaNB15 thay cho adaptiveNB06.

Prompt VQA

~~~text
{question}
Answer the question using a single word or phrase.
~~~

Decoding mặc định do_sample=False,num_beams=1,max_new_tokens32. OCR generation có max_target_tokens64 và gen_margin8. Phải giữVQA32 vàOCR72 riêng. Các invocation thực tế có thểoverride; không dùng thông sốdecoderTuấn16token/repetition1,05 choNB06.

### 4.3. Cohort và kiểm trùng

NB04 report ghi cohort1.000câu/1.000ảnh, seed1338, chọn trước grounding/dự đoán, khác cohort thử ban đầu, train/holdout02b vàrecognitioneval liênquan. Cohort này dùng lại nhiều lần trong project, nên không gọi làunseen test cho mọi notebook sau.

NB18b sourceaudit kiểm train/dev/eval không giao imageID,dev150ảnh/crop,train6.400ảnh distinct,eval1.000ảnh. Pipeline vẫn dựa trên cùng ảnhclean vàROI coordinates khi đổiBlur/LR4.

Softaccuracy dùng leave-one-out trên10answers sau chuẩn hóa. CER chính để chọn checkpoint là mean min(edit_distance/target_length,1) theo crop. CorpusCER, uncappedmacroCER và cappedmacroCER phải ghi riêng. Từ “CER tốt hơn” phải chỉ rõ metric và cohort.

## 5. Cross-degradation B1 và B2 — bổ sung sau đồ án

**VERIFIED trực tiếp checkpoint và lịch sử800bước.**

| Kiểm tra | Kết quả |
|---|---|
| B1/B2 trainbudget | Cảhai800updates,6.400lượt,batch8 |
| Initialization | initial_state_hash và checkpointinitial_hash khớp |
| Config hash | Khớp |
| Toàn bộ sample_key sequence | Khớp từngbước trong800dòng |
| Skippedupdates | 0 và0 |
| Source/train/dev manifest guards | Khác chủ yếu nhãnarm vàdegradation; source vàmanifestđãkhóa |
| Checkpoint thực tế đánh giá | **best.pt step300 cho cảB1 vàB2** |
| B1 SHA | ab6a903b7bff72115e96baa8e3ad8fd4d351c081991bef9ad38ab95cb157e2b8 |
| B2 SHA | a7c9a0fd61ff840da9b56fabbfbfb009f06bfeaf9b2cf5d58ecf514597edadb1 |
| Tiêu chí selection | Cùngdev cappedmacroCER, mỗi miền cóloss/metric riêng |

Optimizer củacheckpoint800 ghi initial_lr0,0002,weight_decay0,01,betas0,9/0,999,eps1e-8,LRcuối2e-5. Beststep300 tronghistory cóLR0,000155. GiátrịLRđanggiảm không phải LRgốc củarun. Chưa kiểm bitwise mọi optimizerstate; chúng đương nhiên học khác vì suy giảm khác.

Thời gian cộng các dòng bước train800 làB1 1.640,729giây, B2 1.639,915giây, khoảng27,35/27,33phút. Không gồm load/eval. Không so tốc độ này vớiNB06Kaggle để suy ra phương pháp đổi compute.

| Checkpoint | Blur % | GainBlur [CI95%,điểm] | LR4 % | GainLR4 [CI95%,điểm] |
|---|---:|---|---:|---|
| Raw global+ROI | 68,02 | Mốc | 63,71 | Mốc |
| NB06Blurhistorical step300 | 69,20 | +1,18 [0,04;2,35] theoNB14 | 65,10 | +1,39, CI theo bảng chuyển miền lịch sử |
| B1Blurretrained best300 | 68,98 | +0,96 [−0,21;2,120] | 65,24 | +1,53 [0,470;2,650] |
| B2LR4retrained best300 | 68,68 | +0,66 [−0,59;1,91] | 65,28 | +1,57 [0,45;2,73] |

B1/B2 là pairtrain khớp cóbằngchứng tốt. NB06 lịch sử khác lầntrain nên đểrowriêng. Không ghépNB06Blur69,20 vớiB1LR465,24 vào mộtcheckpoint. CảhaiB1/B2 tăngpointestimate, nhưngBlurCIđềuchứa0. Không viết “mọiôđềutăng cóýnghĩa”.

LR4pixel củaTuấn được đọc đúngprotocol bicubicdown/up nhưng đi quaNB06two-imageprompt/processor. Không phải nativeS1bprotocol. SourceSPEC cóphânbiệtP1/P2, khôngpool kếtquảhaiđường.

## 6. Pixel vs latent, chi phí và kết quả âm

### 6.1. Những gì đã có

- NB15 cóglobal-only/ROI-only/fusionbudget, nhưng dùngletterbox,khácadaptiveNB14. BảngđókhôngthaybaselineNB14.
- NB14 córawglobal+ROI68,02% vàenhancedROI69,20%, gain1,18điểm,CI95%[0,04;2,35],p_raw=p_Holm≈0,0484 trongphépsoR1−O00đượcghi.
- NB06 ablation choOCR tốt hơn khôngbảođảmVQA tăng. Bảngdưới làcùngstudy,nhưngbestPSUstep700vànoPSUstep300,cầngiữcaveatselection.

| NB06,200cropOCR và1.000QA | CappedmacroCER↓ | CorpusCER↓ | Wordaccuracy% | VQA% |
|---|---:|---:|---:|---:|
| Rawblur | 0,6713 | 1,1195 | 26,31 | 68,27 |
| Enhancer+PSU | **0,6112** | **0,6662** | 27,71 | 68,86 |
| EnhancernoPSU | 0,6184 | 0,7355 | 27,59 | **69,27** |

PSU−noPSUCER−0,0072,CI[−0,0251;0,0114]. VQA−0,41điểm,CI[−1,10;0,24]. **Chỉ là ví dụ xu hướng metrickhác nhau, chưa chứngminh nghịchlýcóýnghĩathốngkê giữaPSUvànoPSU.** Cảhai giảmCERsoRawcóCIdươngtheohướngcảithiện, trongkhiVQAgainsoRawCIchứa0. Cóthểviết “cải thiện mục tiêu trung gian chưa đủ chứng minh cải thiện tác vụ cuối”.

### 6.2. D01/D02 mới nhất

**FAILED.** Job đo ROI cost522775 đã qua preflight, warmup và ghi đến LATENCY10/100 rồi dừng với lỗi

~~~text
RuntimeError: Live grounding changed between arms at question 36801
~~~

Metadata ghi H200 MIG2g.35gb, PyTorch2.14.1+cu130, Transformers4.57.6, seed20261228, năm warmup, 100 ảnh latency và 12 ảnh FLOPs, batch1, grounding live riêng cho mỗi arm. Artifact chỉ có latency_rows.jsonl, metadata.json và selection.json, chưa có bảng tổng kết hoàn chỉnh. Đây là phép đo bổ sung sau đồ án.

| Cấu hình cần benchmark | Accuracy đã có | Chi phí trực tiếp đã hoàn tất? |
|---|---|---|
| Qwen Global-only | Có bảng NB15 nhưng khác letterbox/protocol | Chưa xác nhận |
| Qwen Global+ROI | NB14 raw68,02% | Chưa hoàn tất D01 |
| Qwen Global+ROI Enhancer | NB14 enhanced69,20% | Chưa hoàn tất D01 |
| Pixel Deblurring+Qwen | Chưa xác minh bảng hoàn chỉnh đúng phạm vi CS331 | Chưa xác nhận D02 |

P50/P95, latency riêng restoration/grounding, registered TFLOPs/request, peak VRAM và token trung bình của D01/D02 **chưa đủ để lập bảng kết quả chính thức**. Không điền từ các mẫu trước khi lỗi hoặc từ benchmark khác.

NB18b có mean latency khoảng0,93–0,95giây và token trung bình1.220,709 trên bốn arm A0–A3. Đó là protocol khác, không phải P50 hay benchmark live grounding. Không cộng median riêng để suy ra end-to-end median. Không dùng SwinIR LR4 của Tuấn thay baseline pixel deblurring cho Gaussian Blur.

Trong thư mục Danh có các nghiên cứu TereDiff, Wiener và SwinIR khác. Lượt audit này chưa xác minh đầy đủ chúng là D02 được chọn cho đồ án. Nếu dùng cần khóa tên model, checkpoint, pretrained data, degradation và phạm vi timing.

## 7. Demo và source code

### 7.1. Framework, checkpoint và mức kiểm thử

**VERIFIED có source và log smoke.** Demo ở textvqa_demo_h200 dùng Python ThreadingHTTPServer với index.html/client.js. Không phải Gradio hoặc Streamlit.

Engine nạp Qwen reader BF16 frozen, Enhancer Danh float32 và checkpoint NB06 no-PSU step300. Đồng thời có S1b11305 LR4 của Tuấn và một S1b Blur riêng. Có code upload ảnh, nhập câu hỏi, preview, grounding, box/crop và so sánh câu trả lời.

Log demo3d321858 ghi DEMO_SMOKE_OK và DEMO_READY ở port7860. Sau đó job bị CANCELLED sau29giờ. Điều đó không phủ nhận smoke đã qua, nhưng không chứng minh server hiện đang online hoặc mọi chức năng đều đã kiểm thử.

Demo tự ghi protocol “Tuan prompt/processor, Danh ROI resize; qualitative demo, dynamic tokens”. Không dùng đáp án demo thay benchmark NB14/18b. Các file test_clean/test_lr4/upload_test.json là request chứa ảnh, chưa đủ chứng minh toàn bộ chức năng đã chạy thành công.

### 7.2. Ảnh giao diện và tái lập

**UNVERIFIED.** Chưa tìm thấy screenshot giao diện tổng quan, Blur/LR4 ngay trong thư mục demo chính. Report có demo_replay và ảnh gallery, chưa phải screenshot GUI live. Cần Danh chỉ đúng bộ ảnh được chọn để trình bày.

File khởi chạy gồm run.slurm, run_3day.slurm, server.py, index.html và client.js. Port mặc định7860 qua DEMO_PORT. Cần môi trường và checkpoint pinned đúng. Không đọc hoặc sao chép access_token.txt trong audit này.

**AUTHOR CONFIRMATION REQUIRED.** Repo GitHub chính thức của nhánh Danh chưa xác định. Không tự gán repo Tuấn cho Danh. Có README Kaggle/source trong bộ report, nhưng chưa đủ để xác nhận tái lập toàn hệ chỉ bằng một lệnh cài đặt.

## 8. Những điểm chỉ Danh có thể chốt

1. Workflow chính thức vàreport LaTeX cuối cóđúngNB06noPSU/NB14không? Source và artifact ủng hộ lựa chọn này,nhưngtác giả cần chốt phạm vi.
2. Nguồn PlugNet, thành phần kế thừa/tự thiết kế, lý do chọn 512,taps,DWConv/gate/cap. Có comment và ablation NB08,chưa có bằng chứng mọi giá trị là tốt nhất.
3. Runtime fingerprint vàtổng GPU-hours và peak train của NB06 lịch sử. Không thay bằng H200 eval hoặc B1/B2 retrain.
4. Số ảnh/crop duy nhất trong NB06 gốc. Budget 6400 không tự là số ảnh duy nhất, khác cặp B1/B2 có manifest đã audit.
5. Repo GitHub chính thức, môi trường demo, ảnh UI/Blur/LR4 và output kiểm thử chức năng.
6. Có muốn chạy lại phần D01/D02 bổ sung đồ án không? Audit này không sửa job 522775, trạng thái hiện FAILED. Nếu đưa bảng khác, phải khóa protocol và path.

## 9. Evidence Manifest

Các path dưới đây là bản sao local chỉ đọc phục vụ audit, không thay source gốc.

| Nội dung | File |
|---|---|
| Metadata checkpoint, step, tham số, init/samples | checkpoint_metadata.json (`research/danh_final_confirmation/checkpoint_metadata.json`) |
| Script auditCPU khônginference | read_metadata.py (`research/danh_final_confirmation/read_metadata.py`) |
| Enhancer | source (`research/danh_course_readonly/enhancer.py`) |
| Config | config.py (`research/danh_final_confirmation/config.py`) |
| TrainOCR,loss,optimizer | train_llm.py (`research/danh_final_confirmation/train_llm.py`) |
| Scheduler | train.py (`research/danh_final_confirmation/train.py`) |
| Gradient/update flow | trainer_nb06.py (`research/danh_final_confirmation/trainer_nb06.py`) |
| Hook,resize,dtype | qwen_wrap.py (`research/danh_final_confirmation/qwen_wrap.py`) |
| Crop sampling/filter | train_data.py (`research/danh_final_confirmation/train_data.py`) |
| Grounding | roi_gen.py (`research/danh_final_confirmation/roi_gen.py`) |
| Blur | blur.py (`research/danh_final_confirmation/blur.py`) |
| Bboxpadding | roi.py (`research/danh_final_confirmation/roi.py`) |
| B1/B2 eval checkpointselection | eval_C.py (`research/danh_final_confirmation/eval_C.py`), guard (`research/danh_final_confirmation/run_guard.json`) |
| NB06protocol | blur_training_protocol.json (`research/danh_final_confirmation/blur_training_protocol.json`) |
| NB06 ablation vàselection | nb06_analysis.md (`research/danh_final_confirmation/nb06_analysis.md`) |
| NB04vai trò | nb04_final_report.md (`research/danh_final_confirmation/nb04_final_report.md`) |
| NB14 VQA/CI | factorial_comparison.json (`research/danh_final_confirmation/factorial_comparison.json`) |
| NB14modeldtype | model_load.json (`research/danh_final_confirmation/model_load.json`) |
| Crossaccuracy/CI | matrix (`research/danh_course_readonly/cross_degradation_matrix.csv`), allarms (`research/danh_course_readonly/textvqa_results.csv`) |
| Exposure | training_exposure_comparison.csv (`research/danh_course_readonly/training_exposure_comparison.csv`) |
| Bảnghistorical | experiment_summary.csv (`research/danh_course_readonly/experiment_summary.csv`) |
| Sổclaim | report_evidence_registry.csv (`research/danh_course_readonly/report_evidence_registry.csv`) |
| D01newmetadata vàlỗi | metadata.json (`research/danh_final_confirmation/metadata.json`), stderr522775 (`research/danh_final_confirmation/roi-cost-522775.err`) |

Tổngkếtxácminh. PhươngphápnoPSU/OCRCE,checkpoint NB06step300,sốtham số12.900.353 vàpairB1/B2best300đãcóbằngchứngtrựctiếp. Nhữngphầnnênđểthiếu làbenchmarkdirectcosthoànchỉnh,pixeldeblurringđúngscope,runtimeNB06gốc,ảnhGUI vànguồngốcthiếtkếtácgiả. Khôngcầngửilạicácthôngsốđãđọcđượctừserver.


Phạm vi kiểm tra và trạng thái Slurm đã đọc (`research/danh_final_confirmation/verification_scope.json`).

## Bổ sung: đối chiếu checklist môi trường và thiết kế NB06

Đã SSH đọc lại nguồn trong `/datastore/dungmt/textvqa/Danh/projects/nckh_restart_v1/`. Hai notebook gốc được lưu tại `final_course_project_report/source/kaggle_snapshot/06_psu_ablation.ipynb` và `06_psu_ablation_resume.ipynb`; bản sao nằm trong `research/danh_final_confirmation/`. Cả hai có 0 output lưu lại. Có lệnh in GPU, PyTorch/CUDA và peak memory trong code, nhưng không có giá trị runtime trong các notebook này. Tìm theo tên trong cây thư mục Danh không thấy `notebook06_results.zip`, `source_fingerprint.json`, `initialization_runtime.json` hoặc `training_summary.json`. Điều này chỉ mô tả phạm vi đã tìm, không khẳng định artifact đã bị xóa hay không còn ở nơi khác.

| Mục checklist | Bằng chứng và kết luận | Còn cần bổ sung |
|---|---|---|
| GPU, số GPU, MIG | Notebook gọi `cuda:0`, hai arm chạy tuần tự, một GPU mỗi arm theo thiết kế; chưa có output GPU thực tế | Tên GPU, số GPU được cấp/nhìn thấy và MIG của đúng phiên NB06; không lấy H200 của eval |
| Precision | Notebook gọi `Q.load_qwen` không override dtype; wrapper mặc định vision FP32, LLM FP16; Enhancer tạo ở dtype mặc định FP32 | Có thể ghi là cấu hình source; runtime fingerprint nếu cần xác nhận thực thi lịch sử |
| Thời gian và peak VRAM | Checkpoint best step300 có tổng thời gian dòng train 2.378,742 giây; analysis toàn run ghi trung bình 7,72 giây/update no-PSU | Tổng walltime các phiên/resume và peak VRAM đúng arm; không coi tổng thời gian dòng train là walltime |
| Python, PyTorch, Transformers, CUDA | Notebook có code ghi torch/CUDA nhưng snapshot không lưu output/fingerprint | Phiên bản thực tế đúng run; không dùng phiên bản môi trường HPC hiện tại |
| Ảnh/crop duy nhất | 800×8=6.400 lượt lấy mẫu, best300 tương ứng 2.400 lượt; pool không phải số mẫu đã dùng | Full train log/sample keys và metadata crop để đếm image ID, seed/variant và hình học crop riêng biệt |
| PlugNet | Report trên server nêu kế thừa feature enhancement và PSU train-only; chuyển sang token hậu Merger Qwen, global+ROI, OCR CE; nhánh chính bỏ PSU | Danh xác nhận lịch sử phát triển và phần tự điều chỉnh; không gọi reproduction PlugNet |
| ROI và OCR supervision | Pipeline hỗ trợ giải thích: global giữ ngữ cảnh, ROI tập trung chữ, OCR CE qua Qwen frozen học transcript | Danh xác nhận động cơ; chưa có matched full-image-restoration ablation để nói ROI tốt hơn toàn ảnh |
| Taps, hidden512, gate, cap | Taps7/15/23/31, hidden512, gate0,1, cap0,5 có trong source; comment cap ghi nhận feature drift; NB08 không cho ưu thế rõ của multi-level/spatial | Chưa thấy sweep chứng minh tối ưu; cần Danh xác nhận cơ sở chọn thông số |

Không cần yêu cầu Danh gửi lại toàn bộ cấu hình đã có. Phần cần hỏi tập trung vào runtime NB06, số mẫu duy nhất và lịch sử/lý do thiết kế chưa được source xác nhận.

### Đối chiếu bổ sung về H200 và partition normal

Người dùng xác nhận NB06 chạy HPC H200, job normal. Có thể ghi thông tin này với nguồn là xác nhận người dùng; chưa đánh dấu đã xác minh bằng log NB06.

Script `plugnet_notebook07_h200/notebook07_h200.slurm` ghi partition normal, qos mig2-35, gres gpu:2g.35gb:1, một node và một task. Log `plugnet_notebook07_h200/logs/nb07-h200-193103.out` xác nhận node h200node02, NVIDIA H200, một MIG 2g.35gb và bộ nhớ thiết bị 34,89660928 GB. Tuy nhiên, đây là **NB07**: log ghi nạp checkpoint NB06 no-PSU step300 đã hoàn thành trước đó, SHA-256 57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54. Vì vậy không chuyển MIG, số GPU, VRAM hoặc runtime của NB07 thành thông số thực thi NB06. Chưa tìm thấy script train NB06 tương ứng trong lượt rà script .slurm/.sbatch/.sh dưới Danh/projects.
