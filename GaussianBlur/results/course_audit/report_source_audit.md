# Audit nguồn — 30/11/2026

Đã đọc snapshot notebook Kaggle 00–07 và kết quả 01,03,04,05. NB06 dùng report/artifact H200, không sao chép ZIP 593 MB. NB07–16 kiểm tra report, prediction và cấu hình trên server. NB17 chưa có matched prediction hoàn chỉnh, không đưa vào bảng thắng thua.

experiment_summary.csv tự tính lại soft score từ prediction cho 91 arm/radius, ghi N, nguồn và protocol. NB11 d800 có một dòng q37958 lặp hệt, bỏ bản sao khi tính mean. report_evidence_registry.csv ghi nguồn và giới hạn cho 35 kết luận.

Đã kiểm source enhancer.py, metrics.py, roi_gen.py và Qwen config. Enhancer có 4 mức, residual zero-init và cap 0,5; PSU train-only. Soft accuracy source tính leave-one-out trên 10 câu trả lời chuẩn hóa.

Không giả định TextOCR phủ tất cả TextVQA. Không dùng nhãn AI reviewer có kappa 0,016 như ground truth. NB15 letterbox khác NB06 adaptive. NB16 supplementary và NB17 chưa có kết quả xác nhận đầy đủ lúc chốt. Không submit GPU job, train hay inference mới.
