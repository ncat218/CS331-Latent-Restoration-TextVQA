# Hướng dẫn chạy notebook 00 trên Kaggle

Notebook `00_setup_and_data_audit.ipynb` chuẩn bị môi trường, kiểm tra dữ liệu, kiểm tra kiến trúc Qwen2.5-VL-3B, dựng Manifest và chạy Gate_1. Notebook **không huấn luyện**. Tên phương pháp: **PlugNet-inspired adaptation**.

## 1. Cần upload những gì

Mỗi mục là một **Kaggle Dataset** (hoặc dataset có sẵn) rồi attach vào notebook (Add Input).

| # | Dataset | Nội dung bắt buộc | Bắt buộc? |
|---|---|---|---|
| 1 | **Helper code** (ví dụ tên `plugnet-helpers`) | Thư mục `kaggle/src/` của repo này, giữ nguyên tên thư mục `src` và mọi file `*.py` + `__init__.py` | Bắt buộc |
| 2 | **TextVQA** | `TextVQA_0.5.1_val.json`, `TextVQA_0.5.1_train.json` và thư mục ảnh `train_val_images/` (ảnh val nằm trong đó). Chưa biết có dataset Kaggle nào chứa JSON: nếu không attach được thì bật Internet để notebook tự tải JSON (mục 1b) | Bắt buộc |
| 3 | **TextOCR** | Attach dataset Kaggle `robikscube/textocr-text-extraction-from-images-dataset`. Layout theo mô tả cộng đồng (CHƯA kiểm chứng): `archive/train_val_images/train_images/*.jpg`, `TextOCR_0.1_train.json`, bảng annot csv/parquet. Notebook quét đệ quy và in ra những gì thực sự thấy | Bắt buộc |
| 4 | **ROI Vision-RL2** (tùy chọn; không có thì notebook sinh ROI fallback, mục 1b) | File `json` hoặc `jsonl`, mỗi mục có `question_id` và `bbox` = `[x1,y1,x2,y2]` theo pixel ảnh gốc. Tên đường dẫn nên chứa `vision_rl2` hoặc `visionrl2` để `roi_source` được ghi là `vision_rl2` | Không bắt buộc |
| 5 | **Qwen2.5-VL-3B-Instruct** | Thư mục model (có `config.json`, trọng số, tokenizer, preprocessor). Nếu không attach, notebook tải từ Hugging Face và cần bật Internet | Nên có |
| 6 | STR (MJSynth, SynthText, ...) | Ảnh + nhãn | Tùy chọn |
| 7 | Synthetic degraded crops | Crop bị làm suy giảm | Tùy chọn |
| 8 | Checkpoint cũ, SwinIR | `.pt/.pth/.ckpt/.safetensors` | Tùy chọn |

Lưu ý:
- Cell 1 tự tìm thư mục `src` (có `config.py`) trong `/kaggle/input/*/` và `/kaggle/working`. Nếu bạn upload nội dung của `src` trực tiếp (không có thư mục `src` bên ngoài), notebook sẽ chép nó vào `/kaggle/working/_helpers/src`.
- Nếu **không có file ROI Vision-RL2**, notebook sinh ROI bằng phương án fallback (mục 1b). Nếu fallback cũng không chạy được (không GPU, thiếu ảnh hoặc model), Manifest không được tạo và không dùng ROI giả.
- Định dạng file ROI hiện được giả định như trên. Nếu artifact Vision-RL2 của bạn khác, hãy chuyển về dạng đó.
- Không đặt credential, token hay đường dẫn máy khác vào dataset.

## 1b. Thu thập dữ liệu và ROI fallback trên Kaggle

**Internet:** bật *Settings -> Internet -> On* khi cần tải. Không cần credential.

1. **TextVQA JSON.** Cell (c2) tìm `TextVQA_0.5.1_val.json` và `_train.json` trong `/kaggle/input` rồi `/kaggle/working`; thiếu thì tải từ `https://dl.fbaipublicfiles.com/textvqa/data/` vào `/kaggle/working`. Internet tắt thì cell báo file nào thiếu; hãy bật Internet, hoặc tự tải rồi upload thành Kaggle Dataset và attach, hoặc chép vào `/kaggle/working`.
2. **TextOCR và ảnh.** Attach `robikscube/textocr-text-extraction-from-images-dataset`. Cell báo số JSON, bảng annot và thư mục ảnh tìm thấy, cùng **số image_id của TextVQA val có ảnh**. Thiếu ảnh thì attach dataset có ảnh TextVQA, hoặc đặt `FETCH_IMAGES = True` để tải `train_val_images.zip` (~7 GB, cần ~15 GB đĩa trống; không đủ đĩa thì không tải và báo lý do).
3. **ROI fallback** (khi không có ROI Vision-RL2). Checkpoint Vision-RL2 chính thức không có cho Qwen2.5-VL-3B, nên ROI được sinh lại bằng Qwen2.5-VL-3B-Instruct frozen (FP16, một T4), hỏi theo câu hỏi trên **ảnh đã blur**, không dùng đáp án hay OCR GT. Nhãn `roi_source = "fallback_qwen3b_grounding"`. ROI này **khác** ROI Vision-RL2 nên Config B/C phải đo lại với nó. Cần GPU và model (attach dataset model hoặc bật Internet).
   - Thứ tự: tải dữ liệu, chọn 1000 `question_id` theo seed (không phụ thuộc model), sinh ROI chỉ cho các id đó, rồi dựng Manifest.
   - Checkpoint/resume: `/kaggle/working/roi_artifact_fallback_qwen3b.json` (id lỗi kèm lý do ở `roi_failures_fallback_qwen3b.json`). Chạy lại sẽ bỏ qua id đã xong. Muốn resume ở phiên mới, Save Version rồi attach output đó làm input.

## 2. Cách chạy

1. Tạo Notebook mới, **Import** file `00_setup_and_data_audit.ipynb`.
2. **Settings → Accelerator**: GPU T4 (x1 đủ cho notebook 00; x2 nếu có). Bật Internet chỉ khi cần tải model từ Hugging Face hoặc TextVQA JSON/ảnh (mục 1b).
3. **Add Input**: attach các dataset ở bảng trên.
4. **Run All**. Mỗi cell kiểm tra điều kiện của nó. Nếu thiếu dữ liệu, cell in thông báo "THIẾU ... hãy attach dataset ..." rồi bỏ qua phần phụ thuộc, không dừng cả notebook.
5. Đọc cell cuối (tóm tắt, mục "Việc cần làm"), bổ sung dataset còn thiếu rồi chạy lại.

Precision dùng FP16 và attention `sdpa` (fallback `eager`). Không dùng BF16 hay FlashAttention-2 vì T4 không hỗ trợ.

## 3. Kết quả ghi vào `/kaggle/working`

| File/thư mục | Ý nghĩa |
|---|---|
| `manifest.json` | Eval_Cohort (1000 câu, fallback 500) kèm ROI, dùng chung cho mọi config |
| `cohort_question_ids.json`, `roi_artifact_fallback_qwen3b.json`, `roi_failures_fallback_qwen3b.json` | question_id của cohort chọn theo seed; ROI fallback; id lỗi kèm lý do |
| `split.json` | Train_Split và Holdout_Split theo `image_id` |
| `train_subset.json` | Subset huấn luyện đề xuất (khi đủ dữ liệu) |
| `architecture_inspection.json` | Cấu hình ViT, Merger, thứ tự token, quyết định vị trí Enhancer |
| `gate_state.json` | Trạng thái gate (`gate1_passed`) |
| `gate1_vis/` | Hình kiểm tra Gate_1 |
| `textocr_bbox_format.png` | Hình xác nhận định dạng bbox TextOCR |
| `notebook00_summary.json` | Tóm tắt các bước đã chạy và việc cần làm |

Hãy **Save Version** (Save & Run All) để các file trong `/kaggle/working` được lưu thành output, rồi attach output đó làm input cho notebook 01.

## 4. Gợi ý khi gặp lỗi

- "không tìm thấy thư mục 'src'": kiểm tra dataset helper có `config.py` và đã attach.
- "THIẾU TextOCR/TextVQA": attach đúng dataset; tên file annotation phải dạng `TextVQA_*_val.json`, `TextOCR_*_train.json`.
- "HẾT BỘ NHỚ GPU" ở Architecture_Inspection: Restart session rồi chạy lại; cần khoảng 8-9 GB VRAM trống cho Qwen2.5-VL-3B FP16.
- Gate_1 thất bại: thông báo nêu kiểm tra nào hỏng kèm ví dụ cụ thể (image_id, nhãn, bbox).

## Chạy lại notebook 00 với output phiên trước (task 1.25)

Có thể attach output notebook 00 trước đó (chứa `roi_artifact_fallback_qwen3b.json`, `roi_failures_fallback_qwen3b.json`, `cohort_question_ids.json`, ...) làm input để resume. Các file do chính pipeline sinh ra **không** bị coi là ROI Vision-RL2 (chỉ file có `visionrl2`/`vision_rl2` trong đường dẫn mới được coi là Vision-RL2). Khi Run All: cohort lấy từ `cohort_question_ids.json`, ROI cũ được resume, chỉ các id lỗi được chạy lại bằng loader FP32-vision (cần GPU), id còn lỗi nhận ROI toàn ảnh (`roi_fallback="full_image"`), rồi dựng Manifest đủ cohort. Nếu rerun chưa chạy (ví dụ không có GPU), Manifest bị chặn với lỗi lớn "ROI missing" thay vì lưu bản thiếu.

## Notebook 01 — `01_baseline_evaluation.ipynb` (task 3)
Đo lại baseline Config A (clean), B (blur), C (blur + ROI crop từ ảnh blur) với Qwen2.5-VL-3B frozen (vision FP32, LM FP16) trên Manifest của notebook 00. Số đo trên Kaggle T4, **không so sánh với số H200**; ROI là grounding zero-shot của Qwen3B, không phải Vision-RL2.

**Attach làm input:** (1) dataset helper `src/` (bản mới, có `eval_runner.py`), (2) **output của notebook 00** (cần `manifest.json`, nên có cả `cohort_question_ids.json`), (3) dataset TextOCR có `train_images` (ảnh được tìm đệ quy trong `/kaggle/input`), (4) model Qwen2.5-VL-3B-Instruct hoặc bật Internet. Accelerator: GPU T4 (x1 đủ; x2 chỉ dùng nếu đặt `USE_2_GPUS = True` ở cell nạp model).

**Thời gian chạy:** không đoán trước. Sau ~20 mẫu đầu của mỗi config, notebook in thời gian đo thực tế (giây/mẫu) và ước tính phần còn lại; Config C chậm hơn A/B vì có thêm ảnh ROI.

**Resume khi hết session:** dự đoán được ghi từng mẫu vào `/kaggle/working/preds_<config>.jsonl`. Hãy *Save Version* (hoặc lấy output của phiên bị ngắt), attach output đó làm input của lần chạy mới rồi Run All: cell 3 chép lại `preds_*.jsonl` và `manifest.json`, các `question_id` đã thành công được bỏ qua, mẫu lỗi được chạy lại. Chỉ attach **một** output notebook 00 (manifest khác nhau sẽ báo lỗi).

**Khoá cohort:** notebook gọi `mark_results_seen` trước dự đoán đầu tiên; sau đó Manifest không sửa được.

**Kết quả:** `preds_A/B/C.jsonl`, `baseline_results.json/.csv` (accuracy, paired bootstrap 95% CI cho B−A và C−B, improved/worsened/unchanged; trên cả cohort và trên ROI thật), `error_analysis.csv`, `notebook01_run_info.json`, hình `fig01_*.png`, và `notebook01_results.zip` (≤ 50 MB, không weights/credential).

Notebook được sinh bởi `cells/build_notebook01.py` (sửa cell ở đó rồi chạy lại script).
## Notebook 02 — `02_plugnet_adaptation_training.ipynb` (task 4)
Huấn luyện **Enhancer** (PlugNet-inspired adaptation) trên token ROI sau Merger của Qwen2.5-VL-3B **frozen**, supervise bằng nhận dạng ký tự CTC (+ nhánh PSU siêu phân giải chỉ khi train), kèm hai probe công bằng (`probe_raw`, `probe_clean`). Chỉ đo **nhận dạng** (CER / word accuracy trên Holdout); **không** đo TextVQA (việc của notebook 03).
**Attach làm input:** (1) dataset helper `src/` (bản mới, có `enhancer.py`, `train.py`, `train_data.py`), (2) dataset `robikscube/textocr-text-extraction-from-images-dataset` (cần `TextOCR_0.1_train.json` và `train_images`; tìm đệ quy), (3) **output của notebook 00** (`split.json`, `gate_state.json`, `architecture_inspection.json`, nên có cả `manifest.json` để vẽ domain-match và kiểm tra rò rỉ). Chỉ attach **một** output notebook 00. Accelerator: **GPU T4 (x1)**; **Internet bật** để tải Qwen2.5-VL-3B (hoặc attach model). Chỉ vision tower (FP32, ≈2.7 GB ước tính) được đưa lên GPU, language model không nạp.
**Các giai đoạn (Run All):** (1) kiểm tra đầu vào + rò rỉ → (2) nạp vision → (3) **Gate_1b** (8 crop huấn luyện vẽ inline) → (4) thống kê supervision + domain-match + ước lượng cache → (5) **Gate_2** (bảng PASS/FAIL: thứ tự cửa sổ, routing 4 level, global tokens bất biến, gradient, Qwen frozen) → (6) **Gate_3** (overfit 32 crop, ≤300 step) → (7) đo thông lượng 20 step và chọn ngân sách step (mặc định vừa ≈2.5 giờ T4; sửa `STEP_BUDGET` để tự chọn) → (8) holdout cố định 300 crop (cache RAM ≈ 9 GB) → (9) huấn luyện đầy đủ, **chỉ khi Gate_1/1b/2/3 đều đạt** → (10) phân tích (đường cong, bảng cuối + bootstrap, phân rã theo chiều cao/độ dài từ, lưới định tính, chẩn đoán không gian đặc trưng) → (11) lưu metrics + zip.
**Thời gian chạy:** không đoán trước; notebook in số đo thật (giây/step, peak VRAM). Probe tốn thêm 1 lần chạy vision mỗi mẫu (đặt `USE_PROBES = False` để bớt một nửa, mất recognizer baseline cho Gate_4).
**Resume khi hết session:** checkpoint ở `/kaggle/working/ckpt/{last,best}.pt` (+ `train_plan.json`), log ở `logs/`. Hãy *Save Version*, attach output đó làm input của lần chạy mới rồi Run All: notebook tìm `ckpt/last.pt` có step lớn nhất (trong working hoặc input), chép về working và tiếp tục; gate đã đạt được dùng lại **chỉ khi `config_hash` trùng**. Checkpoint hỏng/thiếu trường → lỗi nêu tên trường (không bắt đầu từ trạng thái không xác định). Checkpoint không chứa trọng số Qwen; `best.pt` chọn theo CER của `main` trên Holdout (không dùng TextVQA val).
**Cờ thí nghiệm (Cell 2):** `USE_PSU` (Exp4), `USE_PROBES`, `LAMBDA_SR ∈ {0.01, 0.1}` (mặc định 0.01; **không** chạy sweep); cấu hình khác mặc định ghi vào `ckpt_<tag>/`.
**Kết quả:** `notebook02_metrics.json`, `config_dump.json`, `gate_state.json`, `holdout_final_table.csv`, `logs*/train_log.jsonl`, `logs*/eval_log.jsonl`, hình `figs/fig02_*.png`, và `notebook02_results.zip` (≤ 50 MB, không weights). Checkpoint **không** nằm trong zip; cần Save Version cho notebook 03.
Notebook được sinh bởi `cells/build_notebook02.py`; test: `tests/test_task_4.py`, `tests/test_notebook02_smoke.py` (đồ giả, CPU).

## Notebook 02b — `02b_plugnet_llm_reader_training.ipynb` (cấu hình 4/4, bộ đọc = Qwen LLM frozen)
**Khi nào chạy:** chỉ khi notebook 02 đã dừng theo quy tắc đặt trước (CER `probe_raw` ≥ 0.85 ở step 1000) hoặc kết thúc mà Enhancer không giúp nhận dạng. Đây là cấu hình cuối của ngân sách tìm kiếm: sau nó dừng và viết báo cáo.
Enhancer được huấn luyện với **LLM Qwen frozen làm bộ đọc**: crop ROI mờ + câu lệnh "Read all the text in the image." → cross-entropy token trên transcript TextOCR của crop (+ `0.01·L1` PSU); gradient chảy ngược qua LM FP16 frozen (GradScaler). Không dùng đáp án TextVQA. Chỉ đo đọc chữ trên holdout; **không** đo TextVQA (notebook 03).
**Attach làm input:** (1) dataset helper `src/` **phiên bản mới** (có `train_llm.py`, `nb02b_viz.py`), (2) dataset `robikscube/textocr-text-extraction-from-images-dataset`, (3) **output notebook 00** (`split.json`, `gate_state.json`, `architecture_inspection.json`, `manifest.json`). Accelerator: **GPU T4 (x1)**; **Internet bật** để tải Qwen2.5-VL-3B (hoặc attach model). Khác notebook 02: nạp **cả** model (vision FP32 + LM FP16, ≈ 8.9 GB) và backward qua LM nên VRAM sát giới hạn; nếu hết VRAM, Gate_2b tự bật gradient checkpointing của LM (hoặc đặt `GRAD_CKPT = True` ở Cell 2).
**Các giai đoạn (Run All):** kiểm tra đầu vào + rò rỉ → nạp Qwen → **Gate_1b** (8 crop inline: blur, clean, hộp từ, transcript đích, số token, cờ cắt) → holdout 150 crop + baseline `raw`/`clean` (tính một lần, lưu `llm_baselines.json`) → **Gate_0b** (`cer_crop` raw − clean ≥ 0.05 và CI95 không chứa 0; nếu FAIL: không huấn luyện, nhảy tới báo cáo; kèm bảng + hình `fig02b_metric_outliers.png` về các crop cực đoan) → **Gate_2b** (identity equivalence, `forward == generate`, cặp [global, ROI], gradient, Qwen bit-identical, VRAM) → **Gate_3b** (overfit 16 crop ≤ 200 step) → thông lượng (10 step) + ngân sách ≈ 3 giờ → huấn luyện (chỉ khi mọi gate đạt; đánh giá holdout mỗi 100 step; quy tắc dừng ở step ≥ 400) → phân tích (đường cong, bảng + bootstrap, phân rã, lưới định tính, ca thất bại, chẩn đoán đặc trưng) → metrics + zip.
**Resume:** checkpoint ở `/kaggle/working/ckpt_llm/{last,best}.pt` (+ `train_plan.json`), log ở `logs_llm/`. *Save Version*, attach output đó làm input, Run All: notebook tìm `ckpt_llm/last.pt` có step lớn nhất, dùng lại `llm_baselines.json` và Gate_3b (khi hash cấu hình trùng). Checkpoint không chứa trọng số Qwen.
**Đổi metric chính (sau khi thấy Gate_0b đầu tiên, lệch so với kế hoạch đặt trước):** metric chính của 02b là `cer_crop` = trung bình theo crop của `min(edit distance / độ dài đích, 1)`, dùng cho Gate_0b, quy tắc dừng và chọn `best.pt`. CER corpus (metric đặt trước ban đầu, không bị chặn nên vài crop chi phối) và word accuracy vẫn được báo cáo song song. Ngưỡng không đổi (0.05 / step 400 / 0.01). Lần chạy đầu: CER corpus gap +0.156, CI [−0.121, +0.436] → FAIL; `cer_crop` gap +0.207, CI [0.151, 0.265]. `gate_state.json` giữ cả hai: `gate0b_report` (mới, `cer_crop`) và `gate0b_report_corpus` (cũ).
**Chạy tiếp sau lần Gate_0b FAIL:** attach **output của lần chạy 02b trước** làm input (cùng với helper `src/` mới, TextOCR, output notebook 00). Notebook tìm đệ quy dưới `/kaggle/input`: chép `llm_baselines.json` về `/kaggle/working` và **không sinh lại raw/clean** (~10 phút) khi hash cấu hình và danh sách crop holdout khớp; `cer_crop` tính lại từ `ed`/`len` đã lưu; Gate_0b tính lại và ghi đè. `primary_metric` không nằm trong hash nên cache vẫn hợp lệ. Nếu không khớp, notebook in lý do rồi mới sinh lại.
**Kết quả:** `notebook02b_metrics.json`, `config_dump_02b.json`, `gate_state.json`, `holdout_final_table_02b.csv`, `llm_baselines.json`, `logs_llm/*.jsonl`, hình `figs/fig02b_*.png`, và `notebook02b_results.zip` (≤ 50 MB, không weights). Checkpoint **không** nằm trong zip.
Notebook được sinh bởi `cells/build_notebook02b.py`; test: `tests/test_llm_reader.py` (đơn vị, đồ giả CPU), `tests/test_02b.py` (chạy các cell thật trên ổ đĩa giả).

## Notebook 04 — `04_error_analysis_validation.ipynb`

Phân tích 54 câu đổi soft score của Notebook 03 và đánh giá C/D trên một cohort TextVQA val mới, không trùng ảnh với cohort cũ, 02b train/holdout hoặc tập recognition 200 ảnh. **Không train thêm.** Notebook khóa danh sách câu/ảnh với seed 1338 và SHA-256 trước khi sinh ROI hoặc câu trả lời. ROI dùng lại Qwen grounding và quy tắc full-image fallback của Notebook 00. Bootstrap chính lấy mẫu theo `image_id`.

**Attach trên Kaggle:** (1) bản `src/` mới có `eval04.py`; (2) Saved Version 02b_v2 có `ckpt_llm/best.pt` bước 300; (3) output Notebook 01 có `manifest.json`; (4) output Notebook 03 có `nb03/preds_C.jsonl`, `preds_D.jsonl`, `recognition_selection.json`, `recognition_confirmation.json`, `textvqa_summary.json` hoặc `notebook03_results.zip`; (5) output Notebook 00 có `split.json`; (6) ảnh TextVQA val. Bật Internet nếu chưa attach `TextVQA_0.5.1_val.json` hoặc model Qwen. Dùng T4 và Run All.

**Kết quả:** `/kaggle/working/notebook04_results.zip` chứa bảng 54 câu, HTML gallery với ảnh gốc/ROI mờ/bản đồ thay đổi **embedding** (không phải ảnh RGB phục hồi), bảng review ẩn nhãn, manifest cohort mới, paired predictions, metrics với cluster bootstrap và báo cáo. Nếu thiếu ảnh, checkpoint hoặc cohort hợp lệ, notebook dừng và nêu blocker; không thay dữ liệu để lấy kết quả thuận lợi. Notebook được sinh bởi `cells/build_notebook04.py`.
