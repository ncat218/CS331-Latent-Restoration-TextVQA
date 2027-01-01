# PHỤC HỒI ĐẶC TRƯNG THỊ GIÁC NHẬN BIẾT CHỮ CHO TEXTVQA TRÊN ẢNH MỜ

Báo cáo tổng hợp đồ án nghiên cứu — 30/11/2026.

Phạm vi: Notebook 00–16. Notebook 17 chỉ là hướng đang tiếp tục. Số liệu được đối chiếu bằng report_evidence_registry.csv và experiment_summary.csv. Đây là công việc tổng hợp, không chạy inference hoặc huấn luyện mới.

\pagebreak

# Tóm tắt

Blur làm giảm khả năng đọc chữ và trả lời TextVQA. Ở baseline Notebook 01, Qwen đạt 78,72% trên ảnh sạch, 66,43% trên ảnh mờ và 66,44% khi thêm ROI mờ. Dự án học một enhancer residual nhỏ trên ROI token sau Qwen vision merger. Phương pháp lấy ý tưởng từ PlugNet nhưng cắm vào kiến trúc khác.

Notebook 03 đo 200 TextOCR crop độc lập: capped macro CER giảm 0,6713 xuống 0,6144, CI95 của hiệu enhanced−raw [-0,0867; -0,0293]. TextVQA tăng 66,44% lên 67,33%, nhưng CI95 của +0,89 điểm là [-0,26; +2,09]. Trong phép thử H200 lịch sử Notebook 14, raw ROI 68,02%, enhanced ROI 69,20%; +1,18 điểm, image-cluster CI95 [+0,04; +2,35], Holm p=0,0484. Oracle ROI sạch đạt 72,96%, chỉ ra dư địa còn lại chứ không là model có thể triển khai từ ảnh mờ.

Các thử nghiệm PSU, joint training, kiến trúc, multi-severity, distillation, CAM, FiLM và LoRA chưa cung cấp lợi ích bổ sung chắc chắn. Tập 1.000 câu lịch sử đã được xem nhiều lần; kết quả cần confirmation theo image_id chưa từng xem.

# 1. Lý do và mục tiêu

TextVQA không chỉ nhận diện vật thể. Câu hỏi có thể yêu cầu một chữ cái trên áo, chữ dưới ký tự Nhật, nhãn hiệu máy tính hoặc dãy số trên bảng. Đáp án đòi hỏi định vị đúng vùng, đọc chữ và liên hệ với câu hỏi. Gaussian blur làm mép ký tự hòa vào nhau, đặc biệt ở chữ nhỏ. Nó là phép suy giảm kiểm soát được, không thay thế mọi hiện tượng ngoài đời như motion blur hay thiếu sáng.

Đề tài hỏi ba điều: blur ảnh gây tổn thất thế nào; enhancer trên đặc trưng ROI có giúp đọc chữ và VQA không; khi hiệu VQA nhỏ, điểm nghẽn nằm ở thông tin ROI, global hay khả năng chuyển chữ thành đáp án? Các kết quả âm là một phần của nghiên cứu. Chúng giúp ngăn suy luận đơn giản rằng thêm module hay thêm loss luôn tăng điểm.

Đóng góp chính là pipeline hai ảnh global–ROI, enhancer hậu merger, phép đo OCR và VQA tách biệt, nhiều ablation có đối chứng, phép oracle chẩn đoán dư địa và sổ bằng chứng truy ngược nguồn. Báo cáo không tuyên bố state of the art.

# 2. Phát biểu bài toán

Cho ảnh I, câu hỏi q và bán kính blur r. Từ ảnh mờ I_r, bộ định vị tạo ROI R(q,I_r). Qwen nhận ảnh toàn cảnh và crop ROI cùng prompt để sinh câu trả lời y. Trong cặp thử chính, cùng q, ảnh, bbox, prompt và decoding; so F(global,ROI,q) với F(global,E(ROI),q), trong đó E chỉ đổi token thị giác ROI sau merger.

Cần khóa ánh xạ question_id–image_id, bbox trong biên ảnh, coordinate convention, expanded ROI và fallback. ROI có thể chứa nhiều chữ nhưng không chứa chữ liên quan câu hỏi; một text box nằm trong crop chỉ là bằng chứng geometry. Phép audit TextOCR annotation vì vậy đo coverage, không tự quyết định ROI đúng.

Đầu ra có hai mức: OCR trên TextOCR crop và TextVQA trên câu hỏi. Một module cải thiện CER nhưng không tăng VQA có thể vì ROI sai, chữ được phục hồi không liên quan, global image bị mờ hoặc language model suy luận sai.

# 3. Cơ sở và nguồn gốc phương pháp

TextVQA [1] cung cấp câu hỏi và 10 đáp án để đánh giá đọc chữ trong ảnh. TextOCR [2] cung cấp word boxes và transcript để giám sát/đánh giá OCR. Qwen2.5-VL [4] biến ảnh thành token thị giác; source config đã kiểm tra có 32 vision block, hidden 1280, patch size 14, spatial merge 2, output hidden 2048, full-attention block 7/15/23/31. Số token trong preprocessing adaptive thay đổi theo ảnh.

PlugNet [3] gốc cho scene text recognition CNN–LSTM có FSM, FEM và PSU. Dự án kế thừa ý tưởng tăng cường feature và giám sát phụ PSU ở train, nhưng module hiện tại đặt trên token hậu Qwen merger, dùng ảnh toàn cảnh cùng ROI và đánh giá TextVQA. Không gọi bản triển khai là kiến trúc PlugNet nguyên bản.

Enhancer dự án xử lý bốn mức qua LayerNorm/Linear, hợp nhất rồi GELU, depthwise convolution 3×3 và MLP. Đầu ra zero-initialized để lúc đầu gần identity. Gate học được và residual cap tương đối mỗi token 0,5 tránh cập nhật quá lớn. Cap là giới hạn chuẩn update trên token, không phải cắt nửa ảnh. KD-LTR [5], CAM [6], FiLM [7] và LoRA [8] là nguồn ý tưởng cho các ablation, không là bản sao trực tiếp paper gốc.

# 4. Dữ liệu và protocol

NB03 dùng 200 TextOCR val crop, một crop mỗi ảnh, tách khỏi 02b train/holdout và cohort VQA. NB03 TextVQA có 1.000 câu lịch sử. NB04 là cohort 1.000 khác. NB05 confirmation có 828 câu nhưng audit phát hiện 147 ảnh overlap với recognition cũ. NB06 và nhiều thí nghiệm H200 dùng lại 1.000 câu lịch sử. Do đó hiệu ghép cặp nội bộ có thể có CI đúng, nhưng việc chọn mô hình qua nhiều lần xem tập làm suy yếu khả năng suy rộng.

Cặp so công bằng cần cùng ảnh, ROI, câu hỏi, prompt, preprocessing, decoding, budget và checkpoint khởi tạo phù hợp. NB07 reset optimizer hai nhánh từ cùng NB06 no-PSU checkpoint. NB08 dùng các arm khởi tạo mới cùng 800 update. NB15 dùng letterbox fixed 288+288 token và prompt khác, nên không so tuyệt đối với adaptive của NB06/NB14. NB16 là BF16 adaptive với LoRA, cần đọc như protocol riêng.

Question_id không luôn là đơn vị độc lập nếu một ảnh có nhiều câu. NB14 dùng image-cluster CI. Khi báo CI từ notebook khác, giữ đúng nhãn phương pháp của nguồn. Annotation TextOCR không được giả định phủ hết mọi TextVQA image.

# 5. Độ đo và phép kiểm thống kê

Corpus CER bằng tổng khoảng cách sửa ký tự chia tổng độ dài transcript. Macro CER là trung bình CER từng crop; uncapped có thể vượt 1 khi prediction rất dài, capped chặn từng crop ở 1. Word accuracy yêu cầu khớp cả từ. Teacher-forced CE đo xác suất transcript với đúng prefix, không phải accuracy sinh tự do.

TextVQA soft accuracy tính theo source bằng leave-one-out agreement với 10 đáp án đã chuẩn hóa. Không thay bằng exact match hoặc một công thức xấp xỉ chưa kiểm chứng. Với hai nhánh cùng câu hỏi, lấy d_i=score_D−score_C rồi trung bình. CI95 bootstrap phải giữ pairing và đơn vị resampling thích hợp. CI có 0 là chưa xác nhận chiều tác động, không phải chứng minh hai phương pháp bằng nhau. Chọn nhiều arm rồi công bố arm tốt nhất có nguy cơ selection bias; Holm trong NB14 xử lý phần kiểm định nhiều giả thuyết được định trước.

# 6. Baseline và Notebook 00–05

Notebook 00 audit dữ liệu và source. Notebook 01 đặt mốc trên 1.000 câu: clean 78,72%, blur 66,43%, blur+ROI 66,44%; CI cho blur−clean [-14,67; -9,88] điểm. ROI mờ đơn thuần chưa thu hồi khoảng cách trong cấu hình ấy.

Notebook 02/02b train enhancer; checkpoint 02b_v2 best ở step 300, chọn bằng holdout 150 crop. Notebook 03 kiểm tra OCR độc lập 200 crop: corpus CER raw/enhanced/clean 1,1195/0,7211/0,5308; capped macro CER 0,6713/0,6144/0,4105; word accuracy 0,2631/0,2759/0,6501; teacher-forced CE 3,4226/3,1200/1,7447. Hiệu capped macro CER enhanced−raw −0,0569, CI [-0,0867; -0,0293]. VQA C 66,44%, D 67,33%, +0,89 điểm CI [-0,26; +2,09], cải thiện/xấu đi/không đổi 31/23/946. Có 261 chuỗi đáp án thay đổi nhưng đa số không đổi soft score.

Notebook 04 dùng cohort 1.000 khác: C 68,27%, D 68,85%, +0,58 điểm CI [-0,65; +1,78]. Notebook 04b tạo gallery 112 ca đổi điểm. Hai AI reviewer có kappa 0,016 trên 312 ca, nên nhãn AI không được dùng như ground truth. Notebook 05 chọn residual scale 0,75 ở dev, confirmation 828 đạt 67,79% so 1,0 đạt 68,01%; hiệu −0,22 điểm CI [-0,93; +0,50]. Việc giảm scale không được xác nhận là tốt hơn.

# 7. Notebook 06–10

NB06 so PSU và no-PSU. Raw 68,27%, PSU 68,86%, no-PSU 69,27%; hiệu PSU−no-PSU −0,41 điểm CI [-1,10; +0,24]. OCR capped CER PSU 0,6112 và no-PSU 0,6184, chênh CI bao 0. Cùng budget 800 update, checkpoint best ở step 700/300. SHA256 no-PSU best.pt là 57bdfe8c632ba5d86f7239986a56586e83a970b7b5959cc033f044c4207a1e54. PSU là train-only.

NB07 khởi tạo hai arm từ cùng no-PSU checkpoint, optimizer reset riêng, 300 update. OCR-only dùng 8 OCR mẫu/update, joint dùng 4 OCR+4 VQA; joint−OCR-only −0,04 điểm CI [-1,38; +1,31]. NB08 fresh-start 800 update: full 69,08%, single-level 69,06%, no-spatial 69,07%, không có ưu thế rõ của full. Full có 12.900.353 tham số trainable.

NB09 raw/enhanced theo r0–r4 là 78,79/79,57; 77,49/77,97; 68,02/69,20; 56,24/57,10; 43,36/44,30 phần trăm. Mean enhanced dương ở mọi r nhưng CI chỉ xác nhận dương ở r2 theo báo cáo. NB10 train một model mới trên hỗn hợp r0–r4 và đối chứng fixed-r2 fresh-start cùng 800 update. Ở r2, fixed 69,09%, mixed 68,66%, hiệu −0,43 điểm CI [-1,19; +0,31]. Mixed model không phải train thêm vào NB06.

# 8. Notebook 11–13b

NB11 control a800 68,99%, KD b800 68,69%, attention c800 68,60%, polygon d800 68,17%. Một bản ghi q37958 của d800 bị lặp hệt trong source; bảng mean tự kiểm bỏ bản sao. Không có lợi ích VQA từ các biến thể lấy cảm hứng KD-LTR trong cấu hình này.

NB12 control a800 68,99%; chín arm refinement khoảng 68,69–68,99%, không qua gate CI/Holm dương. Mask, glyph và attention/deformable latent loss không chuyển thành answer gain. Điều đó không chứng minh paper CAM gốc sai, vì backbone/vị trí/budget đã khác.

NB13 FiLM 68,54%, control 68,97%, historical baseline 69,20%, nhưng có confound OCR zero-condition. NB13b sửa thành VQA-only: FiLM 68,44%, control 68,42%, CI hiệu bao 0. Câu trả lời đúng là chưa có bằng chứng FiLM hơn đối chứng trong phép sửa, không phải conditioning luôn vô ích.

# 9. Điểm nghẽn Notebook 14 và tương tác Notebook 15

NB14 factorial trên 1.000 câu lịch sử: O00 global mờ/ROI mờ 68,02%; R1 global mờ/ROI enhanced 69,20%; O01 global mờ/ROI sạch 72,96%; O10 global sạch/ROI mờ 79,59%; O11 cả hai sạch 78,79%. R1−O00 +1,18 điểm, image-cluster CI [+0,04; +2,35], Holm p=0,0484. O01−R1 +3,76 điểm CI [+1,97; +5,61]. Oracle đo dư địa thông tin, không là phương pháp có thể deploy nếu chỉ có ảnh mờ. O10 cao hơn O11 chứng tỏ tương tác hai ảnh không đơn điệu trong phép thử ấy.

Q34803 hỏi chữ dưới ký tự Nhật: raw “HIGHERWAY BUS” score 0, enhanced “JR HIGHWAY BUS” score 1. Q35363 hỏi chữ cái thứ hai trên áo gấu: raw “R” score 1, enhanced “I” score 0,3. Q34603 giữ “COPENHAGEN” score 1. Mean dương không bảo đảm từng câu tốt hơn.

NB15 dùng letterbox fixed 288+288 token: global-only 61,95%, ROI-only 43,85%, raw fusion 63,78%, enhanced fusion 65,18%. Các số cho thấy global và ROI tương tác trong protocol này. Không trừ số NB15 khỏi NB14 để quy hiệu nhân quả cho letterbox vì prompt và preprocessing cũng khác.

# 10. Notebook 16: enhancer × LoRA

Sáu arm BF16 adaptive fixed-step 800 update trên 1.000 câu: A raw frozen 67,88%; B enhanced frozen 69,08%; C LoRA-train raw/eval raw 67,85%; D LoRA-train raw/eval enhanced 67,94%; E LoRA-train enhanced/eval raw 67,49%; F LoRA-train enhanced/eval enhanced 68,56%. Clean-side A–F lần lượt 78,53; 79,56; 78,48; 78,03; 77,75; 78,07 phần trăm. Qwen base frozen, LoRA adapter có 3.686.400 tham số trainable.

Tương tác LoRA×enhancer −0,49 điểm, CI [-2,01; +1,01]. Chưa có bằng chứng hiệp lực. Checkpoint chọn dev đôi khi cho điểm cao hơn, như D 69,61%, nhưng là phân tích phụ sau lựa chọn, không thay kết luận fixed-step chính. Supplementary confirmation chưa đủ kết quả được chứng nhận lúc chốt báo cáo.

# 11. Tổng hợp và giới hạn

Giả thuyết blur gây hại được NB01/NB09 ủng hộ. Enhancer cải thiện OCR được NB03 độc lập ủng hộ. Lợi ích VQA nhỏ: NB03/NB04 CI bao 0, NB14 historical matched comparison dương sát ngưỡng Holm. Các phép thêm PSU, joint supervision, kiến trúc, distillation, CAM, FiLM và LoRA chưa đem lại lợi ích rõ trong ngân sách tương ứng. ROI sạch oracle cho khoảng trống 3,76 điểm nhưng không chỉ ra cách thu hồi toàn bộ.

Giới hạn chính là cohort lịch sử 1.000 câu được xem nhiều lần. Gaussian blur không mô phỏng hết suy giảm thực địa. Annotation TextOCR không phủ mọi ảnh; overlap box không chứng minh ROI đúng q. OCR và VQA ở các tập khác nhau. Precision, token geometry, prompt và checkpoint khác nhau giữa một số notebook. Không xếp hạng xuyên protocol bằng một con số cao nhất.

Ưu tiên tiếp theo là confirmation chưa xem theo image_id, audit ROI/text coverage, giữ protocol ổn định và đánh giá objective bám nhiệm vụ với budget công bằng. Notebook 17 nghiên cứu visual–semantic alignment đang tiếp tục, không có matched VQA result đầy đủ trong kết luận này.

# 12. Demo, trình bày và bảo vệ

Demo offline trong demo_replay/ trình bày ba trường hợp prediction Notebook 14 đã lưu: cải thiện, xấu đi và không đổi. Nó không chạy Qwen trực tiếp và không tạo test mới. Khi bảo vệ, mở bằng clean–blur gap; giải thích PlugNet và điểm khác biệt Qwen; trình bày NB03 OCR và CI; dùng NB14 oracle xác định dư địa; kết thúc bằng giới hạn cohort.

Nếu hỏi “vì sao không dùng LoRA”, dùng bảng sáu arm NB16 và interaction CI. Nếu hỏi “vì sao có ca xấu đi”, chỉ Q35363: residual có thể đổi token khiến model đọc sai. Nếu hỏi “oracle có deploy được không”, trả lời không vì cần ảnh sạch. Dàn ý 21 slide và 45 câu hỏi đi kèm PDF hỗ trợ phần trình bày.

# Tài liệu tham khảo

[1] Singh et al., Towards VQA Models That Can Read, CVPR 2019. https://openaccess.thecvf.com/content_CVPR_2019/html/Singh_Towards_VQA_Models_That_Can_Read_CVPR_2019_paper.html

[2] Singh et al., TextOCR: Towards Large-Scale End-to-End Reasoning for Arbitrary-Shaped Scene Text, CVPR 2021. https://openaccess.thecvf.com/content/CVPR2021/html/Singh_TextOCR_Towards_Large-Scale_End-to-End_Reasoning_for_Arbitrary-Shaped_Scene_Text_CVPR_2021_paper.html

[3] PlugNet, ECCV 2020. https://www.ecva.net/papers/eccv_2020/papers_ECCV/papers/123600154.pdf

[4] Qwen2.5-VL Technical Report, 2025. https://arxiv.org/abs/2502.13923

[5] KD-LTR, 2023. https://arxiv.org/abs/2308.02770

[6] CAM-inspired paper, 2024. https://arxiv.org/abs/2402.13643

[7] FiLM, AAAI 2018. https://aaai.org/papers/11671-film-visual-reasoning-with-a-general-conditioning-layer/

[8] LoRA, ICLR 2022. https://openreview.net/pdf?id=nZeVKeeFYf9

[9] DocRobust. https://openreview.net/pdf?id=lGfnvZsE2F

[10] Uni-DocRobust. https://proceedings.mlr.press/v306/zhou26aw.html