> Bản lưu tại thời điểm xuất mã. Xem [D01 hoàn tất · 534052](GaussianBlur/results/post_report/D01_534052/report.md), [Final Rev](docs/report/CS331_Final_Rev.pdf), [Local Replay](demo/README.md) và [checkpoint](docs/CHECKPOINT_MANIFEST.md) để biết cập nhật sau đó.

# CS331 GitHub Export Manifest

> Đã push source lên https://github.com/ncat218/CS331-Latent-Restoration-TextVQA, nhánh main, sau khi người dùng cho phép. Commit source đầu tiên: 9a6010a. Phần trạng thái staging bên dưới ghi lại thời điểm chuẩn bị trước khi push. Không chạy GPU job hay sửa HPC gốc.

## Trạng thái lúc chuẩn bị staging

Đã tạo staging repository riêng tại CS331-Latent-Restoration-TextVQA, khởi tạo Git local với nhánh main. Chưa tạo commit, chưa cấu hình remote và chưa push. Không thay đổi workspace HPC gốc, không huấn luyện, không chạy inference và không submit GPU job.

Target dự kiến: https://github.com/ncat218/CS331-Latent-Restoration-TextVQA

## Cây thư mục thực tế

```text
CS331-Latent-Restoration-TextVQA/
  LR4/
    src/snapshots/       Các source root lịch sử độc lập
    configs/ scripts/ experiments/ results/ checkpoints/ slurm/
  GaussianBlur/
    src/snapshots/       Notebook và source NB00–NB07
    configs/ scripts/ experiments/ results/ checkpoints/ slurm/
  demo/
    historical/ dependencies/ fixtures/ results/
    server.py start.py index.html client.js README.md
  docs/
    report/ slides/ CHECKPOINT_MANIFEST.md REPRODUCIBILITY.md
    FILE_INVENTORY.csv ARTIFACT_INDEX.csv SOURCE_HASH_AUDIT.json
  assets/
  configs/ tools/ tests/
  README.md EXPERIMENT_INDEX.md .gitignore requirements.txt
```

Cây đầy đủ từng file ở [docs/TREE.txt](docs/TREE.txt). [FILE_INVENTORY.csv](docs/FILE_INVENTORY.csv) liệt kê tên, dung lượng, SHA-256, nguồn HPC hoặc nguồn local/generated. Inventory không tự hash chính nó, TREE.txt và manifest này để tránh tham chiếu vòng.

## Phạm vi đã gom

Workflow A gồm Qwen baseline, Oracle S0, S1a/S1b, A1/A2 và clean controls, Pre-Merger, VR/SR, SwinIR, crop fusion, checkpoint matrix, cross-degradation và bổ sung T01–T06. Workflow B gồm baseline/OCR/notebook training, NB06 no-PSU, NB14, NB15, các notebook ablation, B1/B2. D01 giữ bằng chứng chạy dở và thất bại, D02 chưa có kết quả hoàn chỉnh xác minh được. Demo giữ source gốc và bản thích nghi đường dẫn.

[EXPERIMENT_INDEX.md](EXPERIMENT_INDEX.md) liên kết các nhóm thực nghiệm. [ARTIFACT_INDEX.csv](docs/ARTIFACT_INDEX.csv) là danh mục run/config/result ở mức file. [CHECKPOINT_MANIFEST.md](docs/CHECKPOINT_MANIFEST.md) và CHECKPOINT_REFERENCES.json liên kết trọng số với metadata/thực nghiệm. Các bổ sung sau báo cáo nằm trong post_report, không được gộp thành kết quả cũ.

## Source lịch sử và tính xác minh

Giữ nhiều snapshot thay vì chép riêng HEAD. Đối chiếu được 528/541 bản ghi hash source với file đã xuất tại thời điểm audit; các bản ghi trùng hash được đếm riêng theo metadata. Còn 5 hash source duy nhất chưa khớp, chi tiết [UNRESOLVED_SOURCE_HASHES.json](docs/UNRESOLVED_SOURCE_HASHES.json). Hash một module khớp không đồng nghĩa xác nhận được toàn bộ checkout của một lần train.

11305 có source=null trong run.json, nên chưa chứng nhận được toàn bộ source tại thời điểm launch. Các file config, kiến trúc tương thích checkpoint và bằng chứng từng module vẫn được giữ. Selector bị thiếu của T01–T06 đã thử tìm đọc Git lịch sử nhưng không thấy bản đúng hash. Không tự thay bằng HEAD rồi gọi là tái lập chính xác.

## File bị loại

Không đưa dataset ảnh đầy đủ, Hugging Face model weights, cache feature, checkpoint binary/trung gian, virtualenv, CUDA packages, Git object gốc, credentials, SSH key hay access token. Notebook đã xóa output/execution/widget metadata nhưng giữ code cells. Cache build/editor chỉ bị xóa trong staging. Danh sách loại ở bước thu thập gồm 156,835 mục, lưu trong [EXCLUDED_FILES.json.gz](docs/EXCLUDED_FILES.json.gz). Các thay đổi khi đóng gói có [PORTABILITY_CHANGES.md](docs/PORTABILITY_CHANGES.md) và EXPORT_CHANGES.json. Không đưa các run nghiên cứu HEED/Utility/routing mới vào phạm vi kết quả đồ án.

## Kiểm tra

- Parse thành công 1032 file Python ở lần kiểm tra đầu, không có lỗi cú pháp.
- Năm CLI inference/train/demo/notebook-preparation trả --help thành công.
- Import module gốc và khởi tạo trên CPU xác nhận S1b 1.029.152 tham số, ROI Enhancer no-PSU 12.900.353 tham số.
- Pattern scan không thấy Hugging Face/GitHub token hay header private key trong các file text được quét.
- Chưa kiểm thử GPU end-to-end. Dependency Qwen/Transformers/CUDA, dataset và checkpoint lớn là tài nguyên ngoài repository. File Slurm/snapshot gốc vẫn giữ đường dẫn HPC cho provenance; không tuyên bố chạy portable nguyên trạng tất cả file lịch sử.

Kết quả máy đọc được ở [VALIDATION.json](docs/VALIDATION.json). Chạy `python -B tools/validate_export.py` để kiểm tra inventory và cú pháp trên CPU.

## Dung lượng

Tại thời điểm lập manifest có khoảng 2,097 file, tổng 112.17 MB (106.97 MiB), chưa tính Git local và chính manifest/inventory cuối. Dung lượng cuối chính xác được ghi trong EXPORT_SIZE.json sau khi hoàn tất.

## Còn thiếu/cần xác nhận

1. Nguồn tải công khai cho checkpoint do nhóm train và một số checksum chưa đủ bằng chứng. Không có checkpoint lớn trong bản source.
2. Source 11305 đầy đủ, các hash source còn thiếu, runtime NB06 đầy đủ và raw predictions để tính lại mọi CI.
3. D01 chưa hoàn thành, D02 chưa có bộ code/kết quả hoàn chỉnh để đưa thành benchmark.
4. Chọn đúng bản report/slide cuối cùng và xác nhận quyền công bố code/hình minh họa, license, nơi hosting checkpoint.

[MISSING_AND_CONFIRMATIONS.md](docs/MISSING_AND_CONFIRMATIONS.md) giải thích từng mục. Không bịa số liệu, source version hoặc URL tải. Chưa push theo yêu cầu.
