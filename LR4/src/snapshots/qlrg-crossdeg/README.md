# S1b: chuyển suy giảm LR4 ↔ Blur

Yêu cầu ngày 10/12/2026: giữ kiến trúc S1b, đánh giá checkpoint LR4 có sẵn trên Blur mà không train lại; train hai bản nhỏ trên cùng **6.400 ảnh khác nhau** để kiểm tra chiều ngược lại. Nhánh mở rộng chỉ phục hồi **full**, crop Vision-RL² luôn giữ nguyên feature. Qwen 3B đóng băng; không A2 trong thí nghiệm này.

## Các phép so

| Reader/module | Dữ liệu module đã học | CLEAN | LR4 | Blur radius 2 |
|---|---|---|---|---|
| A0: Qwen gốc | Không train thêm | Đánh giá | Đánh giá | Đánh giá |
| S1b 11305 | 19.758 ảnh, 2 epoch, CLEAN/LR4 | Đánh giá lại | Đánh giá lại | **Chuyển suy giảm, không train lại** |
| S1b-LR4-6400 | 6.400 ảnh, CLEAN/LR4 | Bảo toàn ảnh tốt | Trong miền | Chuyển miền |
| S1b-Blur-6400 | Cùng 6.400 ảnh, CLEAN/Blur | Bảo toàn ảnh tốt | Chuyển miền | Trong miền |

Mỗi ô chạy 4 cấu hình: `full / Fair576`, `full / Native`, `full+crop / Fair576`, `full+crop / Native`. Tổng 48 arm, cùng **3.166 ảnh / 5.000 câu official validation** (số thực tế kiểm bằng manifest). Không bỏ câu khi selector không có ROI: fallback full, ghi coverage.

- Fair576: full dùng 576; fusion chia 288+288. Khi fallback fusion dùng full 576. Giữ nguyên aspect ratio bằng token canvas như benchmark trước. Fair chỉ khớp reader, không che chi phí selector.
- Native: dynamic resolution của Qwen theo protocol cũ, báo token thực tế.
- Crop: chạy lại **Vision-RL² 7B trên đúng CLEAN/LR4/Blur + câu hỏi gốc**, không dùng nhãn đáp án/TextOCR để chọn ROI, nới 20% mỗi phía rồi cắt pixel. Toàn bộ token của crop vào LLM. Không phục hồi crop.
- LLM nhận cả feature ảnh và câu hỏi trong mọi cấu hình.

## Ngân sách train đã chốt trong cấu hình

6.400 image ID lấy cố định từ `train_inner`, mỗi ảnh chọn **một câu hỏi bằng hash ID**, không chọn theo đáp án hay kết quả model. Hai nhánh dùng cùng ảnh, cùng câu, cùng thứ tự, cùng khởi tạo và optimizer; chỉ đổi toán tử suy giảm. Một lượt gồm 6.400 mẫu → batch hiệu dụng 8 → **800 optimizer updates**.

Khớp Danh ở phần ngân sách/optimizer: AdamW, LR 2e-4, WD .01, clip 1, seed 1337, warm-up tuyến tính 50 updates, batch hiệu dụng 8. Sau warm-up giữ LR cố định. Nguồn read-only: `Danh/projects/nckh_restart_v1/plugnet_notebook08_h200/training_config.json`.

Giữ từ S1b: post-Merger 2048→224→2 SpatialBlock→2048, residual zero-init, 1.029.152 tham số; loss VQA CE + 1×feature MSE + regularization (LR4/Blur .01; CLEAN .11), tỷ lệ 40% CLEAN và 60% suy giảm, BF16/SDPA, frozen backbone. Như vậy 6.400 ảnh đều được thăm, khoảng 2.560 ở CLEAN và 3.840 ở miền suy giảm. Hai domain dùng đúng cùng phân công này.

**Không gọi toàn bộ protocol giống Danh**: Danh dùng OCR crop/CE và module khác; ở đây dùng full ảnh và loss S1b. 6.400 lượt crop lịch sử của Danh không đồng nghĩa 6.400 ảnh khác nhau. Các điểm này phải giữ trong báo cáo. Cấu hình mới cũng khác recipe 11305 về ngân sách, seed và batch; phép so 11305-vs-6400 không tách riêng tác động số ảnh.

Không early stopping, không chọn checkpoint trên official val: chấm bản cuối ở update 800. Không xem bản này là đã hội tụ/tối ưu. Ghi loss từng thành phần và gradient norm để biết tín hiệu học; đây là phép thử ngân sách khớp, không dùng để bác bỏ mọi khả năng train dài.

## CI và chi phí

- MMF TextVQA Soft Accuracy như pipeline cũ; accuracy và chênh lệch kèm paired image-cluster bootstrap 10.000 resamples, CI95%. CI của một checkpoint không bao phủ biến thiên train nhiều seed.
- Mọi contrast khóa cùng question IDs và kiểm đủ arm trước khi xuất report. Có S1b−A0 trên từng condition/layout/budget; Blur-trained−LR4-trained trên cùng câu; fusion−full cho từng module, với cùng ngân sách reader.
- 40 ảnh chọn bằng hash, một câu/ảnh; 2 lượt warm-up và 3 lần đo/arm, báo p50/p95. Pass chi phí sinh **cố định 8 token** để so công bằng; accuracy vẫn sinh ngắn theo cấu hình gốc tối đa 16 token.
- Latency reader đo lại prepare+vision+S1b+LLM, không tái dùng cache feature khi đo. Bộ chọn đo riêng trong **cùng allocation**, báo selector và pipeline **composed**, không gọi là đo đầu-cuối trực tiếp hai model. Percentile pipeline lấy sau khi cộng timing từng mẫu, không cộng hai median.
- FLOPs dùng `FlopCounterMode`, 10 ảnh, riêng pass với latency; báo **registered TFLOPs/inference**, không phải TFLOP/s. Selector cũng instrument riêng; nếu custom operator không hỗ trợ thì ghi thiếu/lý do, không điền 0 hay giả định bằng reader. Chi phí không gồm load model; không đảm bảo bao phủ mọi toán tử.
- VRAM reader và selector ghi riêng; không cộng peak của hai model chạy lần lượt.

## Chạy trên HPC

Không đổi repo/run cũ, không chỉnh thư mục Danh. Tái sử dụng env và model cache sẵn có, không cài lại chúng. `config.json` chứa các đường dẫn/runtime/resource đã kiểm tra; thư viện không chứa credential.

```bash
cd /datastore/dungmt/textvqa/Tuan/qlrg-crossdeg
python3 run.py
```

Launcher chụp source vào run, tạo `.sbatch`, tự submit một allocation. Trong allocation: prepare → selector smoke → GPU identity/gradient/FLOP gate → selector toàn tập → **chấm checkpoint 11305 trước** → train LR4 → train Blur → chấm hai checkpoint mới → đo chi phí → kiểm đủ artifact. Smoke chỉ là gate, không thay kết quả toàn tập.

```bash
python3 run.py --resume /absolute/path/to/run
```

Không submit trùng run đang pending/running; allocation có file lock. Train giữ một `last.pt` ghi đè tối đa 5 lần định kỳ, thêm lần khẩn khi nhận tín hiệu sắp hết giờ, và một `final.pt` nhẹ/arm; có optimizer và RNG để resume. Evaluation/selector resume theo image shard; kết quả cũ bất biến nếu binding thay đổi. Không xóa/checkpoint/feature của các run khác.

Không cache feature ra NFS, không xuất hàng nghìn ảnh review. Ước tính persistent outputs dưới khoảng 1–2 GB (predictions JSON, proposals, checkpoints), không phải bảo đảm quota cá nhân; kiểm khả năng ghi trước khi submit. Walltime 48h là giới hạn, không phải dự đoán thời lượng.

## File cần đọc

- `preflight.json`, `train_manifest.json`, `binding.json`: số ảnh/câu, optimizer budget, phiên bản, hash, không giao tập.
- `gpu_probe.json`, `identity.json`: kiểm gradient/đường injection.
- `transfer_summary.md/.json`: kết quả checkpoint 11305 không train lại trên 3 điều kiện, có ngay trước train.
- `train/LR4/{history.json,final.pt,COMPLETE.json}`, `train/BLUR/...`: checkpoint mới và quá trình học.
- `summary.md/.json`: toàn bộ 48 arm và CI.
- `cost.md/.json`, `cost_shards/`: token, latency, registered TFLOPs, VRAM.
- `COMPLETE.json` chỉ ghi sau khi đánh giá và đo chi phí kết thúc; `job_id.txt` và `logs/` dùng kiểm Slurm.

Không so accuracy với bảng 1.000 câu của Danh rồi gọi là so trực tiếp. Muốn xếp hạng hai phương pháp phải chấm checkpoint Danh trên cùng manifest và protocol reader; lần này đo cross-degradation của S1b.
