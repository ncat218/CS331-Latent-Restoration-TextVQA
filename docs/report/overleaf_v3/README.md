# CS331 — Báo cáo tổng kết đồ án

## Mở trên Overleaf

1. Vào Overleaf → New Project → Upload Project, chọn file ZIP này (không cần giải nén trước).
2. Trong Menu/Settings, chọn **Compiler: pdfLaTeX** và **Main document: main.tex**. Dự án dùng UTF-8, bộ mã T5/vntex và font Times tương tự mẫu CS532; không cần tải font riêng.
3. Recompile. Mục lục, danh mục hình/bảng, số trang và trích dẫn sẽ tự cập nhật sau các lượt biên dịch.

## Cấu trúc

- `main.tex`: cấu hình LaTeX (A4, bìa, màu tiêu đề, header, danh mục) và thứ tự các phần.
- `sections/00_cover.tex`, `00_frontmatter.tex`: bìa, thành viên, phân công, tóm tắt.
- `sections/01_introduction.tex` đến `07_conclusion.tex`: nội dung báo cáo.
- `sections/references.tex`: tài liệu tham khảo đánh số bằng `thebibliography`.
- `sections/appendix.tex`: provenance, mã thực nghiệm, tái lập và liên kết source code.
- `figures/`: logo từ mẫu CS532, biểu đồ vector từ số liệu T01/T03/T04/T05. Đã tích hợp hình minh họa và sơ đồ đã chọn; còn ảnh demo thực tế, xem `FIGURE_CHECKLIST.md`. Upload file đúng tên (PDF/PNG/JPG) để tự thay khung chờ.
- `evidence/`: tài liệu số liệu T01–T06 được cung cấp, phục vụ đối chiếu khi chỉnh sửa; không được chèn vào PDF và không thay thế repository source code chính thức.

## Các mục cần cập nhật trước khi nộp

- [x] `00_frontmatter.tex`: cập nhật công việc theo thông tin Tuấn cung cấp; hai thành viên hoàn thành 100% phần việc được giao.
- [ ] Bổ sung hình demo thực tế và thay sơ đồ SpatialBlock nếu có bản sửa kernel minh họa; kiểm tra không còn khung chờ.
- [ ] `06_results.tex`: cập nhật T02 khi có kết quả trực tiếp (không cộng median timing từ job khác). Phần FLOPs selector và VRAM cần ghi phạm vi đúng.
- [ ] `06_results.tex`, `05_setup.tex`: bổ sung D01/D02 nếu có; chi phí toàn pipeline nhánh Danh, môi trường GPU và recipe xác nhận từ handoff. Không trộn protocol hoặc so trực tiếp CER của hai nhánh.
- [ ] `appendix.tex`: thay link repository nhánh Tuấn chưa đầy đủ bằng source code chính thức; thêm repository Danh; kiểm tra README và quyền viewer.
- [ ] `06_results.tex`: xác nhận trạng thái demo và bổ sung hình ảnh thực tế nếu có.
- [ ] Kiểm tra thông số kỹ thuật và nguồn số liệu từ handoff của hai thành viên; không coi bản này là kết quả tái lập độc lập.
- [ ] Rà lại tóm tắt, RQ6, hạn chế và kết luận sau khi có số liệu mới.
- [ ] Chốt ngày trên bìa (hiện dùng tháng 01/2027 dựa trên deadline) và các thông tin hành chính.

## Nguyên tắc đã áp dụng

- Sử dụng tên gọi “Thực nghiệm bổ sung” và tên thực nghiệm khoa học, không dùng cụm “sau buổi bảo vệ”.
- Tách official validation (5.000 QA), val_inner (3.473 QA) và các cohort OCR/Oracle.
- Giữ S1b gốc làm phương pháp chính; no-MSE là biến thể ablation T04, không thay checkpoint chính.
- T01 là benchmark trực tiếp SwinIR–S1b trên val_inner. T02 chưa có kết quả hoàn chỉnh. Không khẳng định latent luôn thắng pixel, hoặc S1b khôi phục đúng ký tự.
- Phương pháp chính và các kết quả mở rộng được đặt theo RQ; bỏ bảng điểm, storyboard slide, Q&A nội bộ.

Project được biên dịch thử bằng pdfLaTeX tại môi trường tạo file. Dự án chưa được upload hoặc chạy trực tiếp trên tài khoản Overleaf của nhóm.

## Biên dịch nhanh
Khi chỉ sửa văn bản, chọn Fast [draft] trong menu Recompile của Overleaf hoặc bỏ dấu % ở dòng `\setkeys{Gin}{draft}` trong main.tex. Khôi phục chế độ Normal và comment lại dòng này trước khi xuất PDF. Tránh Recompile from scratch liên tục; dùng pdfLaTeX.
