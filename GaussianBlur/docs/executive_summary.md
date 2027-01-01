# Tóm tắt một trang

Blur làm TextVQA giảm từ 78,72% ảnh sạch xuống 66,43% ảnh mờ ở NB01. Enhancer residual trên ROI token hậu Qwen merger, lấy cảm hứng PlugNet, cải thiện capped macro CER 0,6713 xuống 0,6144 trên 200 crop OCR độc lập (NB03; CI95 hiệu [-0,0867; -0,0293]). TextVQA NB03 tăng +0,89 điểm nhưng CI bao 0.

Trong NB14 historical 1.000 câu, raw 68,02% và enhanced 69,20%, +1,18 điểm, image-cluster CI [+0,04; +2,35], Holm p=0,0484. Oracle ROI sạch 72,96%, còn dư địa 3,76 điểm so enhanced nhưng không deploy từ ảnh mờ.

Các ablation phức tạp và LoRA chưa thêm lợi ích chắc. Benchmark lịch sử đã xem nhiều lần; cần confirmation độc lập theo image_id. NB15 dùng preprocessing khác; NB17 chưa có kết quả hoàn chỉnh.
