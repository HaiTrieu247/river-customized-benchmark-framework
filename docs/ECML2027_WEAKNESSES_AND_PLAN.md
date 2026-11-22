# Điểm yếu của bài và kế hoạch nâng khả năng được nhận ở ECML PKDD 2027

Ngày 19/11/2026. Tài liệu này gồm hai phần: danh sách điểm yếu của bài `result/otb_full/new_paper_ecml/`
(main và supplementary) khi đặt cạnh kế hoạch chạy `conf_pipeline/campaigns/v2_all.json`, và kế hoạch giải
quyết chúng. Chưa có thay đổi nào về code hay về bài; mọi mục đánh dấu **[xác nhận]** là quyết định nghiên cứu
của tác giả, tài liệu chỉ nêu phương án được khuyên.

## 1. Nguồn của danh sách điểm yếu

- Bản review nội bộ 10 điểm (`Review - Kiên + Triều - ECML 2027.docx`) và đối chiếu của nó với kế hoạch v2
  (spec `docs/superpowers/specs/2026-11-12-full-run-v2-design.md`, mục 11).
- Ba bản phản biện giả lập, độc lập với nhau, đọc thẳng `main.tex` và `supplementary.tex` với vai: chuyên gia
  stream clustering, chuyên gia phương pháp thực nghiệm và thống kê, area chair. Cả ba được dặn coi số liệu đang
  ẩn trong bài là số của giao thức cũ.
- Số đo trên lần chạy cơ chế ngày 13/11 (`conf_pipeline/out/e3_mechanism`: đã chuẩn hoá luồng, không giới hạn
  thời gian chạy, 5 nguồn thật, một bản sinh).

Kết luận của ba bản phản biện, với giả định lần chạy mới lặp lại xu hướng cũ:

| Vai | Đánh giá sườn hiện tại | Thay đổi nâng điểm nhiều nhất (mỗi thay đổi khoảng một bậc) |
|---|---|---|
| Area chair | Reject | Đổi trục bài sang "tune liên tục thêm được gì và nhờ đâu"; khi đó borderline, lên weak accept nếu các so sánh cơ chế tách rõ |
| Phương pháp và thống kê | Weak reject | Viết lại nhận định kèm ba so sánh chính khai báo trước và ngưỡng theo thang điểm; chiến dịch cơ chế có đủ nhánh và còn dư địa; xử lý hiện tượng sàn |
| Stream clustering | Weak reject | Kiểm chéo cài đặt với thư viện khác; nhánh thừa kế trạng thái và bảng độ lệch so với confStream; viết lại theo đúng dữ liệu, với scaling cố định theo đoạn đầu làm cách đọc ngang hàng |

Các mức điểm và tỉ lệ trong tài liệu này là ước lượng chủ quan, không phải số đo.

## 2. Điểm yếu, xếp theo mức gây hại

Cột "Cách gỡ": **viết** là chỉ cần sửa bài; **đọc** là cần một phép phân tích trên các lần chạy đã có trong kế
hoạch, và phải khai báo trước khi chạy; **chạy** là cần thí nghiệm ngoài kế hoạch; **không gỡ được** là chỉ có
thể thu hẹp nhận định.

### Nhóm I. Thông điệp và đóng góp

| # | Điểm yếu | Bằng chứng | Cách gỡ |
|---|---|---|---|
| I.1 | Tiêu đề "Why the Tuning Regime Matters" bị chính phép kiểm quyết định của bài phủ nhận. | Chọn theo mặc định kém người thắng 0,139, chọn ngẫu nhiên kém 0,126; trên nguồn giữ riêng chọn theo tune liên tục chỉ hơn 0,006 [−0,039; 0,045]. Cả ba bản phản biện xếp điểm này đầu hoặc gần đầu. | viết |
| I.2 | Không có một thông điệp. Ba câu hỏi kép, bốn chế độ, hai loại regret, phép phát lại, hồi phục, chi phí, lặp lại; tóm tắt liệt kê bảy phát hiện ngang nhau. | `main.tex` dòng 203–209 và tóm tắt. | viết |
| I.3 | Phần mới so với confStream mỏng: confStream đã so mặc định, tune trực tuyến và cấu hình chọn bằng nhãn. Những thí nghiệm thật sự mới (cơ chế, tiêu chí, ngân sách, thiết kế nhân tố) lại được ghi là "không báo cáo ở đây". | `main.tex` dòng 253–258 và 1068–1081. | đọc, viết |
| I.4 | Bài không tự đứng được trong 16 trang: 26 lần trỏ sang supplementary 32 trang; "tunability criterion" (dòng 803) không được định nghĩa trong bài chính. | Đếm trên nguồn. | viết |
| I.5 | Bài còn dấu vết sổ tay: "retained record", "present protocol", nhãn E1–E10, "earlier draft's plotting files", ngày tháng, đường dẫn và lệnh trong supplementary (rủi ro ẩn danh), chữ toán in đậm khác mẫu LNCS, từ riêng như "reading", "seed-noise band". | `main.tex` dòng 103–116, 930, 1109; supplementary nhiều chỗ. | viết |

### Nhóm II. Phép đo không nhìn thấy hiệu ứng

| # | Điểm yếu | Bằng chứng | Cách gỡ |
|---|---|---|---|
| II.1 | Luồng thật nằm ở sàn. Ngưỡng tương đương 0,05 lớn hơn chính mức điểm, nên "tương đương" gần như tự động đạt và xếp hạng giữa các thuật toán gần bằng nhiễu. | Lần chạy 13/11: 21 trên 39 cặp (thuật toán, luồng) dưới tune liên tục có ARI dưới 0,05; Covertype 0,036, Electricity 0,039, INSECTS −0,005, KDD99 0,108, Shuttle 0,424. | đọc; thêm nguồn thì phải chạy |
| II.2 | Nhóm drift tham số chạm trần, nên các so sánh "tìm cấu hình mới có thêm gì" và "tiến hoá có hơn ngẫu nhiên không" bằng 0 vì không còn chỗ. | Cả 32 cặp dưới tune liên tục từ 0,90 trở lên, trung vị 0,988; nhánh dựng lại mô hình với cấu hình cố định cũng 0,988. | chạy |
| II.3 | Bảy đơn vị độc lập không gánh được số phép kiểm dự định. Với 7 khối, p nhỏ nhất của Wilcoxon là 0,0156, nên hiệu chỉnh Holm trên từ bốn phép kiểm trở lên không bao giờ bác bỏ được. Bài chưa khai báo phép kiểm nào là chính trong mười thí nghiệm, ba độ đo, hai loại đơn vị. Bootstrap phần trăm trên 5–7 khối đuôi nặng cho khoảng quá hẹp. | `main.tex` dòng 601–607; supplementary mục khoảng tin cậy. | đọc; số nguồn thì không gỡ được |
| II.4 | Kendall τ không có mức nhiễu đối chiếu. Với 8 thuật toán, độ lệch chuẩn của τ khi hai xếp hạng không liên quan là 0,29; τ đổi từ 0,07 sang 0,48 chỉ bằng việc bỏ các mặc định có ARI dưới 0,01. | `main.tex` dòng 706–713. | đọc |
| II.5 | Trung bình trên tám cài đặt khác nhau che dấu của hiệu ứng. Với thuật toán tốt nhất của từng luồng drift, giữ cố định sau đoạn đầu gần bằng tune liên tục ở ba trên bốn luồng; mức tăng 0,23 đến từ các thuật toán yếu hơn. | Lần chạy 13/11. | đọc |
| II.6 | "Dải nhiễu seed" không phải thước đo nhiễu của một hiệu ghép cặp: nó là độ lệch chuẩn của từng lần chạy, bằng 0 với ô tất định, và đo nhiễu của bộ tune trên luồng thật nhưng nhiễu của dữ liệu trên luồng tổng hợp. | `main.tex` dòng 595–601. | đọc |
| II.7 | Static reference không có nghĩa ổn định: với năm thuật toán tất định nó được chọn và đọc trên cùng một lần chạy, có ứng viên lấy từ chính tune liên tục, mà vẫn thấp hơn tune liên tục trên nhóm drift (0,800 so với 0,958). | `main.tex` dòng 475–483. | đọc |
| II.8 | Phép chọn thuật toán trên nguồn giữ riêng thực chất là một phép so hai thuật toán: các lần gập dùng chung phần lớn nguồn huấn luyện và chọn lặp lại (RepStream so với DenStream ở bốn trên năm lần). Trung bình ARI thô để nguồn có điểm cao nhất quyết định. Bài chính so với cách chọn theo mặc định, supplementary gọi cách chọn theo mặc định đã hiệu chỉnh là "chính". | `main.tex` dòng 564–582; supplementary dòng 1616–1622. | đọc |

### Nhóm III. Bộ tune và các cài đặt

| # | Điểm yếu | Bằng chứng | Cách gỡ |
|---|---|---|---|
| III.1 | Bộ tune lệch confStream ở đúng chỗ bài đang nghiên cứu. confStream đổi tham số ngay trên mô hình đang chạy, hoặc khởi tạo mô hình con bằng micro-cluster của cha; ở đây mô hình con bắt đầu trống và chỉ học lại một cửa sổ. Vì vậy "tune liên tục" có một phần là khởi động lại trượt, và lẫn lộn giữa "đổi tham số" với "làm mới trạng thái" là do thiết kế của bài tạo ra. Bài chính không có bảng độ lệch. | `main.tex` dòng 409–412; supplementary mục "Online Procedure" chỉ nói "not an exact reproduction". Khớp với ghi chú đối chiếu bản MOA ngày 07/10. | chạy, viết |
| III.2 | Lịch thu hẹp vùng lấy mẫu cần biết trước độ dài luồng; confStream giảm theo từng dòng cấu hình với λ = 0,05 và không cần độ dài luồng (theo bản phản biện giả lập đọc bài gốc; cần đối chiếu lại). | `protocol.half_life_frac = 0.1`, `lam = None` trong mọi campaign v2. | chạy |
| III.3 | Chiến dịch cơ chế chưa đủ nhánh để tách ba yếu tố. Nhánh dựng lại một cấu hình duy nhất còn trong chữ của supplementary (dòng 1573, 1706–1707) nhưng không có trong `e3_mechanism_v2`. Supplementary hứa so dưới tổng số lần cập nhật và tổng thời gian khớp nhau (dòng 1597, 1939) trong khi mục giao thức ghi ngân sách khớp theo thời gian là phần bỏ ngoài. Thiết kế nhân tố chỉ chạy ba chế độ, không có nhánh cơ chế. | `e3_mechanism_v2.json`, `e8_factorial.json`. | chạy, viết |
| III.4 | Độ trung thực của cài đặt chưa được kiểm, và giao thức loại hẳn phép so với thư viện khác. Bốn cài đặt tự viết; mọi thuật toán dẫn đầu dưới mặc định trong bản ghi cũ (RepStream, SOStream, BIRCH) đều thuộc nhóm tự viết. CluStream của River không có khung thời gian kim tự tháp. STREAMKMeans của River thay LSEARCH bằng k-means tăng dần (ghi trong docstring) nhưng bài trích nó như STREAM của O'Callaghan. | Supplementary mục "Implementation Audit": "a record of known behaviour, not a validation". | chạy, viết |
| III.5 | Độ mịn của đầu ra không đồng nhất: BIRCH trả về lá, SOStream trả về micro-cluster, các thuật toán khác trả về macro-cluster. ARI và silhouette đều phụ thuộc điều này; pha toàn cục của BIRCH chỉ chạy ở chế độ mặc định. | Supplementary bảng audit. | chạy, hoặc thu hẹp nhận định |
| III.6 | Tham số quên được tìm không đều: có trong không gian tìm kiếm của DBSTREAM, DenStream, HPStream, RepStream, STREAMKMeans; cố định ở CluStream và SOStream; không có ở BIRCH. Kết quả theo thuật toán trên luồng drift phản ánh cả điều này. | Supplementary bảng "Search Spaces". | chạy (đổi không gian tìm kiếm) |
| III.7 | Chuẩn hoá theo cửa sổ trượt làm toạ độ dưới các tóm tắt đã lưu thay đổi liên tục, có thể tự tạo ra tính không dừng có lợi cho việc làm mới mô hình. Nhóm drift tham số lại được miễn chuẩn hoá, trông như chọn tiền xử lý theo hiệu ứng. | `main.tex` mục 3.3. Trên lần chạy 13/11, nơi có chuẩn hoá thì làm mới mô hình không có lợi (thật −0,024; tổng hợp khác +0,006), nên mối lo thứ nhất chưa được số liệu ủng hộ. | đọc |
| III.8 | Bộ thuật toán ra đời từ 1996 đến 2016; không có phương pháp dựa trên lưới, không có ClusTree và BICO là hai thuật toán trong nghiên cứu của chính confStream. Một bộ tune, một tiêu chí trong phần chính. | `main.tex` mục 2. | thu hẹp nhận định về "các cài đặt trong River" |

### Nhóm IV. Chữ và tài liệu tham khảo

| # | Điểm yếu | Cách gỡ |
|---|---|---|
| IV.1 | Thiếu trích dẫn: Temporal Silhouette (Machine Learning 2024), chỉ số hợp lệ trực tuyến (Moshtaghi và cộng sự 2019), bài của Färber và cộng sự 2010 về dùng nhãn lớp để đánh giá phân cụm, tiền thân 2019 của confStream. CMM và năm bài online AutoML đã có trong `references.bib` nhưng chưa được trích. | viết |
| IV.2 | Chữ mâu thuẫn: supplementary dòng 675 còn ghi "one generated realisation" trong khi dòng 627 ghi mười bản sinh; các so sánh với nhánh "frozen renewal" không còn trong campaign; lời hứa ngân sách khớp. | viết |

### Ba giới hạn không gỡ được bằng viết lại hay bằng cách đọc

- Bài không đề xuất phương pháp mới.
- Số nguồn thật độc lập là bảy, và phần lớn là dữ liệu phân loại mà nhãn không trùng cấu trúc cụm.
- Một bộ tune duy nhất, cài lại chứ không dùng bản MOA.

Cả ba chỉ nâng được bằng thí nghiệm thêm; xem gói việc 6.

## 3. Điều kiện để bài lên được mức weak accept

Ba bản phản biện gặp nhau ở bốn điều kiện. Thiếu điều kiện nào thì mất khoảng một bậc ở người phản biện tương ứng.

1. **Một thông điệp, đúng với dữ liệu.** Trục được khuyên: tune liên tục thêm được gì so với tune trên đoạn đầu,
   và phần thêm đó đến từ đâu (chọn tiếp, làm mới trạng thái, hay tìm cấu hình mới). Chọn thuật toán trở thành
   một mục, trình bày như kết quả âm.
2. **Chiến dịch cơ chế tách được các yếu tố ở nơi còn dư địa.** Cần đủ nhánh và cần luồng không chạm trần.
3. **Cách đọc không bị sàn và trần chi phối,** khai báo trước khi chạy.
4. **Bộ tune và cài đặt được đặt đúng chỗ so với confStream và thư viện khác.**

## 4. Kế hoạch

Mốc thời gian: hội nghị diễn ra 20–24/9/2027 tại Eindhoven; hạn nộp chưa công bố, năm 2026 là 12/3. Kế hoạch
lấy 11/3/2027 làm hạn giả định, tức còn 16 tuần.

| Giai đoạn | Thời gian | Nội dung |
|---|---|---|
| A. Trước khi khoá code | 19/11 đến khoảng 10/12 | Chốt các quyết định ở mục 5; gói việc 1, 2, 4; phần "làm ngay" của gói việc 5 |
| B. Chạy | khoảng 10/12 đến cuối tháng 1 | Một lệnh `runall`; song song: gói việc 3, dựng sẵn bảng và hình trên dữ liệu preflight |
| C. Đọc kết quả và viết | cuối tháng 1 đến khoảng 25/2 | Áp quy tắc chọn trục; viết 16 trang |
| D. Phản biện nội bộ và nộp | 25/2 đến hạn | Chạy lại ba vai phản biện trên bản cuối; gói ẩn danh |

Giai đoạn B dài 42 ngày trên 24 worker với kế hoạch hiện tại, chưa kể phần thêm. Biên an toàn mỏng: xem gói việc 4.

### Gói việc 1. Khai báo trước cách đọc (không thêm lần chạy; phải xong trước khi khoá)

Mỗi mục là một bộ đọc kèm test, và một dòng trong file khai báo được commit cùng lúc khoá code.

| Mục | Việc | Gỡ điểm yếu |
|---|---|---|
| 1.1 | Khai báo tối đa ba so sánh chính ở mức khối nguồn cho mỗi nhóm luồng, hiệu chỉnh Holm chỉ trong ba so sánh đó; mọi phép đọc khác ghi là thăm dò. Báo cả bảy giá trị theo khối, p hoán vị dấu chính xác, khoảng t với 6 bậc tự do. **[xác nhận]** ba so sánh nào. | II.3 |
| 1.2 | Mốc k-means theo từng cửa sổ trên cả 13 luồng thật (mở rộng bước `label reach`, sửa đường dẫn mà `robustness` đang tìm). Khai báo ngưỡng để một nguồn được coi là đủ tín hiệu, và báo số nguồn đạt. **[xác nhận]** ngưỡng. | II.1 |
| 1.3 | Điểm chuẩn hoá trong từng khối, (Q − Q ngẫu nhiên) / (Q tốt nhất − Q ngẫu nhiên), với ngưỡng tương đương tương đối; ngưỡng tuyệt đối 0,05 giữ làm cách đọc phụ. **[xác nhận]** ngưỡng tương đối (bản phản biện đề xuất 0,25). | II.1, II.8 |
| 1.4 | Chỉ đọc các so sánh cơ chế ở những cặp có hiệu "tune liên tục trừ giữ cố định" trên 0,05 và không nhánh nào vượt 0,90; báo số cặp bị loại. | II.2 |
| 1.5 | τ giữa hai nửa seed trong cùng một chế độ, làm mức trần cho τ giữa hai chế độ. | II.4 |
| 1.6 | Hiệu ghép cặp theo từng seed kèm sai số chuẩn thay cho dải nhiễu; ô tất định ghi "không có lần lặp". Hiệu ứng theo từng thuật toán ở mức khối và phép bỏ lần lượt từng thuật toán, đặt ngang hàng với số gộp. | II.5, II.6 |
| 1.7 | Static reference chọn trên các khối năm cửa sổ xen kẽ và đọc trên phần còn lại; một biến thể không có ứng viên lấy từ tune liên tục. | II.7 |
| 1.8 | Thống nhất một cách chọn đối chứng cho phép chọn trên nguồn giữ riêng giữa bài chính và supplementary; in thuật toán được chọn ở từng lần gập. | II.8 |
| 1.9 | Viết bước đọc cho ba thư mục `fidelity_v2_*` và đưa `lag_ari_all_win` vào `report`. | review nội bộ điểm 9 |
| 1.10 | Quy tắc chọn trục bài theo kết quả, viết ra trước khi có số. **[xác nhận]** | I.1, I.2 |

### Gói việc 2. Bổ sung chiến dịch cơ chế (thí nghiệm mới; phải vào trước khi khoá)

| Mục | Việc | Chi phí ước lượng | Gỡ điểm yếu |
|---|---|---|---|
| 2.1 | Chạy ba nhánh cơ chế (giữ 20 mô hình và chọn tiếp, dựng lại mô hình với bộ cấu hình cố định, tìm ngẫu nhiên) trên một phần luồng nhân tố và các đối chứng tĩnh. Chọn luồng theo mức độ khó đã khai báo, không theo kết quả. | Khoảng 29 giờ máy cho mỗi cặp (luồng, bản sinh) với 8 thuật toán, CluStream chiếm 16 giờ. Tám luồng với 5 bản sinh: khoảng 1 200 giờ (500 nếu bỏ CluStream). Mười hai luồng với 10 bản sinh: khoảng 3 500 giờ (1 600 nếu bỏ CluStream). | II.2, III.3 |
| 2.2 | Đo trước dư địa: chạy tune liên tục và giữ cố định trên vài luồng nhân tố đủ độ dài, một bản sinh, để biết chúng có chạm trần không. Việc này phải làm trước 2.1. | Vài chục giờ máy. | II.2 |
| 2.3 | Đưa lại nhánh dựng lại một cấu hình duy nhất vào `e3_mechanism_v2` (code đã có), hoặc xoá nó khỏi chữ của supplementary. **[xác nhận]** | Nếu chạy đủ 20 luồng: khoảng 1 100 giờ. | III.3 |
| 2.4 | Nhánh thừa kế trạng thái: mô hình con sao chép mô hình cha rồi đặt tham số tại chỗ, như confStream. Bắt đầu bằng một thử nghiệm khả thi một đến hai ngày cho DBSTREAM, DenStream và CluStream; chỉ đưa vào kế hoạch những thuật toán làm được sạch. | 225 lần chạy trên 7 nguồn thật và 4 luồng drift: khoảng 580 giờ, hoặc 55 giờ nếu bỏ CluStream. | III.1 |
| 2.5 | Một nhóm chạy với lịch thu hẹp không cần độ dài luồng, trên các luồng có thay đổi muộn. Phương án được khuyên là giá trị đã công bố của confStream, λ = 0,05; cần đối chiếu lại với bài gốc trước khi chốt. **[xác nhận]** | Cỡ một nhánh tune liên tục trên các luồng được chọn. | III.2, review nội bộ điểm 8 |

Các con số giờ máy đo trên máy phát triển (Ryzen 5800H) với bảy luồng tổng hợp cũ; luồng nhân tố có thể khác, và
máy thuê cần nhân hệ số 1,5–1,8 như ước lượng trước đây. Toàn bộ kế hoạch hiện tại khoảng 22 800 giờ CPU.

### Gói việc 3. Độ trung thực của cài đặt (ngoài code bị khoá; làm song song khi máy chạy)

| Mục | Việc | Gỡ điểm yếu |
|---|---|---|
| 3.1 | Chạy cùng các cấu hình cố định (mặc định và năm cấu hình khác) qua MOA hoặc gói R `stream` cho CluStream, DenStream, DBSTREAM, BIRCH trên ba luồng tổng hợp tĩnh, Covertype và Sensor. Mục tiêu là hành vi khớp, không phải số khớp. | III.4 |
| 3.2 | Với RepStream, SOStream, HPStream: tái lập một kết quả đã công bố cho mỗi thuật toán. Một phần đã có trong repo (`sostream_figure1_overlapping_clusters.ipynb`, các ghi chú đối chiếu bài RepStream và Improved BIRCH), chỉ cần gom lại thành một bảng. | III.4 |
| 3.3 | Bảng độ lệch so với confStream (thừa kế trạng thái, lịch thu hẹp, chuẩn hoá, cách tính silhouette), đặt trong bài chính. | III.1 |
| 3.4 | Gọi đúng tên: "STREAMKMeans của River (biến thể k-means tăng dần)", không trích như STREAM gốc. | III.4 |
| 3.5 | **[xác nhận]** Thêm tham số quên của CluStream và SOStream vào không gian tìm kiếm. Việc này đổi giao thức nên phải vào trước khi khoá; không thêm lần chạy. | III.6 |
| 3.6 | Độ mịn đầu ra: hoặc thêm một bước gom lại dùng chung, hoặc giới hạn nhận định. Phương án được khuyên là giới hạn nhận định, vì khi trục bài là so sánh trong cùng một cài đặt thì điểm này nhẹ đi. **[xác nhận]** | III.5 |

### Gói việc 4. Thứ tự chạy và tài nguyên

| Mục | Việc | Lý do |
|---|---|---|
| 4.1 | Đổi thứ tự trong `build_v2.plan()`: `full_v2`, `e3_mechanism_v2`, `e8_factorial` (kèm phần thêm của 2.1), `freeze_v2`, rồi `full_v2_prefix`, `signals_v2`, `fidelity_v2`, và năm campaign ngân sách ở cuối. | Hiện thiết kế nhân tố đứng sau 18 225 job ngân sách. Nếu trễ hạn thì thứ bị cắt phải là phần ít quan trọng nhất. Các campaign không dùng kết quả của nhau nên đổi thứ tự không đổi kết quả. |
| 4.2 | **[xác nhận]** Nguồn máy cho phần thêm: tăng số worker, hoặc giảm năm ngân sách xuống ba. | Phần thêm làm kế hoạch dài hơn 4–25%. |
| 4.3 | Năm việc đã biết trước khi khoá: timeout cho CluStream trên KDD99, `OPEN_CONDITIONS` cũ, nạp đủ 13 luồng thật trước khi chạy, các bộ đọc còn thiếu, đường dẫn `label_reach`. | Job lỗi không được chạy lại; code bị khoá sau lượt 1. |
| 4.4 | Mốc muộn nhất: khoá code 10/12; kết quả của ba campaign đầu trước 20/1; toàn bộ trước 10/2. | Giữ bốn tuần để viết. |

### Gói việc 5. Bài viết

Làm ngay, không chờ kết quả:

- Bỏ dấu vết sổ tay: "retained record", "present protocol", nhãn E1–E10, ngày tháng, đường dẫn và lệnh; rà ẩn
  danh cả supplementary (I.5).
- Bỏ đoạn in đậm chữ toán để về đúng mẫu LNCS (I.5).
- Thay từ riêng bằng từ thông dụng; đưa các định nghĩa bài chính cần vào bài chính (I.4, I.5).
- Sửa các chỗ mâu thuẫn ở IV.2; thêm trích dẫn ở IV.1.
- Viết hai khung bài song song (trục hiện tại và trục cơ chế) với bảng và hình dựng sẵn trên dữ liệu preflight,
  để khi có số chỉ việc áp quy tắc 1.10.

Sau khi có kết quả:

- Một thông điệp trong tiêu đề và tóm tắt; tối đa ba phát hiện có số (I.1, I.2).
- Một hình chính cho phần cơ chế (mức điểm qua từng nhánh, theo nhóm luồng) thay cho việc chỉ có bảng.
- Kết quả theo từng thuật toán đặt cạnh số gộp (II.5).
- Chạy lại ba vai phản biện trên bản cuối và gửi người hướng dẫn trước hạn hai tuần.

### Gói việc 6. Nâng ba giới hạn (thí nghiệm thêm; tuỳ chọn, xếp theo tỉ lệ lợi trên chi phí)

| Mục | Giới hạn | Việc | Đã có sẵn | Cần thêm | Rủi ro |
|---|---|---|---|---|---|
| 6.1 | Không có phương pháp mới | Rút một thủ tục đơn giản từ kết quả cơ chế: giữ một bộ nhỏ cấu hình từ đoạn đầu, tiếp tục chọn giữa chúng, dựng lại mô hình định kỳ, không tìm cấu hình mới. Cho thấy nó ngang tune liên tục với chi phí thấp hơn. | Các nhánh `frozen_ensemble`, `portfolio_renewal`, `frozen_reinit` trong code; kích thước bộ là tham số `e_size`. | Thêm hai nhánh đầu vào hai mức ngân sách nhỏ (5 và 10 mô hình) của `budgets_v2`: chỉ đổi `build_v2.py`. Mỗi mức thêm 2 430 lần chạy rẻ hơn nhánh tune liên tục cùng mức. | Chỉ thành đóng góp nếu số ra đúng và đo ở nơi còn dư địa. Ở 20 mô hình nó chỉ rẻ hơn 1,5 lần, nên phải là bộ nhỏ mới có ý nghĩa. |
| 6.2 | Không có phương pháp mới | Nâng phát hiện về nhãn cụm bị dùng lại khi chấm tuần tự thành một đóng góp về cách đánh giá: mức lệch trên luồng thật với cấu hình đã tune, theo từng cài đặt. | Bước `partition identity on the run` đã nằm trong kế hoạch. | Không thêm lần chạy; chỉ đưa lên bài chính. | Thấp. |
| 6.3 | Bảy nguồn thật | Thêm nguồn, chọn bằng quy tắc không dùng kết quả của chế độ nào: đủ dài (từ 32 000 điểm) và mốc k-means theo cửa sổ vượt ngưỡng đã khai báo. **[xác nhận]** danh sách ứng viên và ngưỡng. | Bước đo mốc k-means (`label_reach`). Chưa có loader hay dữ liệu nào ngoài 13 luồng. | Loader và sàng lọc (rẻ), rồi chạy: mỗi nguồn thêm khoảng 1/13 phần luồng thật của `full_v2` và `e3_mechanism_v2`. | Phần lớn dữ liệu công khai là dữ liệu phân loại không có thứ tự thời gian; có thể ít nguồn qua được sàng. |
| 6.4 | Một bộ tune | Chạy confStream gốc trong MOA trên các thuật toán có ở cả hai thư viện. Một việc gỡ ba điểm: bộ tune thứ hai, thừa kế trạng thái (III.1), kiểm chéo cài đặt (III.4). | Bản MOA có sẵn lớp `moa.clusterers.meta.ConfStream`; ghi chú độ lệch ngày 07/10. | Công cụ ngoài (Java), và phần chấm lại đầu ra của MOA theo cùng quy tắc. Nằm ngoài code bị khoá nên làm được khi máy đang chạy. | Một đến hai tuần công; khó kịp hạn tháng 3 nếu làm một mình. |
| 6.5 | Một bộ tune | Phương án rẻ thay cho 6.4: giữ nhánh tìm ngẫu nhiên và các tiêu chí của `signals_v2` như các biến thể của bộ tune, và ghi rõ phạm vi trong tiêu đề. | Đã trong kế hoạch. | Không. | Người phản biện vẫn có thể coi đó là một khung duy nhất. |

## 5. Quyết định cần tác giả chốt

| # | Quyết định | Phương án được khuyên |
|---|---|---|
| Q1 | Trục bài | Chưa chọn bây giờ; viết quy tắc 1.10: giữ trục "chọn thuật toán" chỉ khi phép chọn trên nguồn giữ riêng cho hiệu ứng cùng dấu ở ít nhất sáu trên bảy nguồn; mọi trường hợp khác lấy trục cơ chế. |
| Q2 | Có thêm thí nghiệm ngoài kế hoạch không | Có, theo thứ tự ưu tiên 2.2, 2.1, 2.4, 2.5, 2.3. Nếu chỉ thêm được một thứ thì thêm 2.1. |
| Q3 | Nguồn máy cho phần thêm | Tăng worker; nếu không được thì giảm năm ngân sách xuống ba. |
| Q4 | Ba so sánh chính và các ngưỡng ở 1.1–1.3 | Chốt sau khi có số của 1.2 và 2.2, vì hai số đó không dùng kết quả của chế độ nào. |
| Q5 | Đổi không gian tìm kiếm (3.5) | Có, nếu chốt kịp trước khi khoá. |

## 5b. Trạng thái thực hiện

Cập nhật 20/11/2026. Tác giả đã bảo làm toàn bộ kế hoạch, bắt đầu từ bản thảo; phần so với MOA (3.1, 6.4)
tạm chưa làm.

| Gói việc | Trạng thái |
|---|---|
| 5 (bài viết), phần làm ngay | Bản thảo mới ở `result/otb_full/ecml2027_draft/` (`main.tex`, `supplementary.tex`, `draft_macros.tex`). Trục cơ chế; giao thức, các thủ tục, bảng độ lệch so với confStream, mục phân tích khai báo trước và các giới hạn đã viết. Kết quả và kết luận là các khung `\pending`. Mỗi điểm còn chờ quyết định hoặc chờ code là một `\authornote`. Bản cũ giữ nguyên ở `new_paper_ecml/`. |
| 5, số trang | Bài chính khoảng 14 trang khi ẩn `\authornote` (sang đầu trang 15), trong đó phần trước kết quả hơn 9 trang và tài liệu tham khảo 2,3 trang; còn khoảng 3,5 trang cho kết quả. Khung thuật toán đã chuyển sang supplementary. |
| 5, supplementary | Viết lại từ bản cũ: 37 trang, 17 mục, 18 khung `\pending`, 22 `\authornote`; không còn "retained record", nhãn E1–E10, ngày tháng. Cả hai file biên dịch sạch bằng `build.sh`, không tham chiếu hỏng. Các số thử nghiệm nhỏ của bản cũ (scaling 0,55→0,95; 760 challenger…) đã bỏ. Tám chỗ người viết lại chưa chắc còn đúng được liệt kê trong ghi chú bàn giao (KDD99 23/78 cửa sổ; k = 4,88; River 0.26.1; số điểm quét 9 207…): cần tác giả rà. |
| 1.4, 1.5 (kế hoạch 3 của pipeline) | Đã thực hiện 20/11, đã vào repo ở commit `c141be6`: `docs/superpowers/plans/2026-11-20-prelock-plan-3-v2-algorithms-headroom-tau.md`. Năm task: ba chỗ chữ kế hoạch 2 để lại; các bộ đọc cũ đọc `HPStreamStableLabels` ở chỗ của HPStream trên thư mục v2; các so sánh cơ chế trên những ô còn dư địa (`report --contrasts`, bước chặn mới `preflight e3 contrasts`); τ giữa hai nửa lần lặp của cùng một chế độ, lấy trung bình trên mọi cách chia đôi; bảng và báo cáo in `HPStream`. Mỗi task một lượt rà, rồi một lượt rà toàn bộ, một lượt sửa (F1–F5) và một lượt rà lại; cả bộ test 2 495 qua; kế hoạch chạy 64 bước. Lượt rà toàn bộ bắt được một lỗi sẽ vào bài: dữ liệu hình 1 lấy trung bình trên bảy thuật toán thay vì tám trên thư mục v2 (đã sửa). Chờ tác giả quyết định: cách tách `cross` của quy tắc dư địa đọc thấp vài phần nghìn đến khoảng 0,01 ARI (bản không chệch chưa viết); với ngưỡng tạm 0,05 và 0,90, dữ liệu cũ cho thấy tập con trên luồng thật chỉ có 5 ô thuộc 2 khối nguồn và không ô drift tham số nào còn dư địa. Mục 1.7 và 1.9 (static reference theo khối, bộ đọc biến thể) chuyển sang kế hoạch 3b (dòng dưới). |
| các việc lượt rà chuyển sang (kế hoạch 4 của pipeline) | Đã thực hiện 20/11, đã vào repo ở commit `235f6d0`: `docs/superpowers/plans/2026-11-20-prelock-plan-4-reader-gates-prelock-order.md`. Năm task, không task nào cần quyết định của tác giả: chi phí chọn của static reference đo ngay trong lượt quét (hoàn tất câu trả lời cho điểm yếu II.7, vì con số của kế hoạch 3b chỉ sạch với năm thuật toán không dùng seed); các phép đọc của kế hoạch chạy từ chối thư mục không mang file khai báo; kế hoạch chạy có hai pha và tự làm lại pha trước khi khoá dưới mã đã khoá (đổi tên thư mục cũ, không xoá), không chạy pha chính khi còn giá trị tạm; bước chạy thử đi qua ba chỗ còn sót; các câu chữ và tên còn sai, và runbook viết lại thứ tự trước khi khoá. Cả bộ test: 2 552 qua, 1 bỏ qua, 19 lỗi đã biết trước; kế hoạch chạy thành 73 bước. Người rà đã chạy thật 23 trong 26 bước của pha trước khi khoá trên một bản sao sạch, đều qua trong 53 phút. Sau các lượt rà, một bước của pha trước khi khoá trả lời cho cả mã lẫn file khai báo, và lệnh chạy dừng lại nếu mã đổi sau khi pha chính đã bắt đầu. Phần cần tác giả quyết định của hàng 4 trong bản thiết kế (các nhánh cơ chế mới, `OPEN_CONDITIONS`, timeout, sắp lại thứ tự bước) tách sang kế hoạch 4b, chưa viết. |
| lược đồ campaign, hai phép đo trước khi khoá, thứ tự chạy (kế hoạch 4b của pipeline) | Đã thực hiện 21/11, đã vào repo ở commit `19cbc98`: `docs/superpowers/plans/2026-11-21-prelock-plan-4b-campaign-schema-probes-order.md`. Mỗi task một lượt rà, năm task có vòng sửa, rồi một lượt rà toàn bộ, một lượt sửa và một lượt rà lại; cả bộ test 2 691 qua, 1 bỏ qua, 19 lỗi đã biết trước; kế hoạch chạy 83 bước trong ba pha. Sau các lượt rà: phép đo dư địa chạy hai seed của bộ tune (544 job); báo cáo so sánh của `e8_factorial` chỉ đọc mười luồng cơ chế và `readings_v2 factors` đọc cả 56 luồng trong ba bảng; gói phát hành chỉ được dựng khi mọi bước trước nó đã xong và đạt; bước kiểm đầu dừng khi các quyết định đã chốt mà số đo timeout chưa được ghi. Chờ tác giả: hệ số của timeout (phép đo chỉ có 18 job và không đo tải của máy chạy đủ worker), thứ tự hai nhóm của `e8_factorial`, và ba việc chuyển sang kế hoạch 5 (phép đọc ghép cặp của hai biến thể cùng danh tính, bước `prefix identity` trên `e8_factorial`, các bước chạy thử cho ba bộ đọc). Tám task trên 13 quyết định tác giả chốt ngày 21/11 (theo đề xuất, phần còn lại uỷ quyền): trạng thái của campaign nói rõ điều kiện nào mở, điều kiện nào đóng và bằng gì (hai điều kiện đóng, điều kiện về timeout mở tới khi có số đo); các thủ tục cơ chế chạy trên mười luồng của `e8_factorial` nơi kiểu thay đổi được biết từ cách dựng, và `frozen_reinit` chạy trong `e3_mechanism_v2` (thêm 3 915 job); đối chứng tĩnh đọc như luồng drift; file campaign và 13 luồng thật được kiểm trước khi chạy; timeout và hai ngưỡng dư địa được chốt từ hai phép đo chạy một lần trước khi khoá; mỗi bảng của bài có ngay khi campaign của nó xong; bảng chất lượng theo chi phí ghi máy đã chạy. Toàn bộ đã dựng thử trên bản sao (cả bộ test 2 630 qua); kế hoạch chạy thành 83 bước. Trong lúc dựng thử tìm ra và sửa hai lỗi của báo cáo so sánh: bảng độ phủ đếm một biến thể bị bỏ ra có chủ ý là thiếu, và bảng chi phí tính cả biến thể đó. |
| 1.7, 1.9 (kế hoạch 3b của pipeline) | Đã thực hiện 20/11, đã vào repo ở commit `a2f1f24`: `docs/superpowers/plans/2026-11-20-prelock-plan-3b-reference-variants-crossfit.md`. Bốn task: tập con dư địa đọc theo hai chiều rồi lấy trung bình (`crossfit`, giá trị khai báo mới: không trộn hai phần đọc trong một ô, nên việc chọn ô không gây chệch khi các lần lặp của một ô độc lập); phép đọc `readings_declared reference` đặt mọi chế độ cạnh static reference của 13 luồng thật dưới bốn cách dựng, trong đó cặp `current_on_reporting_blocks` và `blocked` đọc cùng cửa sổ và cùng ô, cho đúng con số điểm yếu II.7 cần (static reference mất bao nhiêu khi không được đọc ở chỗ nó được chọn); bộ đọc `readings_v2 variant` đặt ba thư mục `fidelity_v2_*` cạnh `full_v2`; bảng `all_windows.csv` trong `report`. Mỗi task một lượt rà (ba task có một vòng sửa), rồi một lượt rà toàn bộ, một lượt sửa và một lượt rà lại; cả bộ test 2 524 qua; kế hoạch chạy 70 bước. Giá trị tạm chờ tác giả: `static_reference.block_windows` = 5, `static_reference.min_blocks_per_half` = 2, `headroom.split` = `crossfit`. |
| 1.2, 1.3, 1.6, 1.8 (kế hoạch 2 của pipeline) | Đã thực hiện 20/11, đã vào repo ở commit `b2df472`: `docs/superpowers/plans/2026-11-19-prelock-plan-2-anchor-normalised-se.md`. Mốc k-means trên cả 13 luồng thật ghi vào `full_v2` (bước chặn) và phép đọc `readings_declared sources` theo quy tắc `informative_source`; thang của khối nguồn (`analysis_support.block_scales`) cho phép đọc tương đương và cho phép chọn trên nguồn giữ riêng, có đối chứng gọi tên; sai số chuẩn của hiệu ghép cặp theo lần lặp, hiệu ứng theo thuật toán, bỏ lần lượt từng thuật toán, thắng hoà thua theo hiệu ghép cặp. Mỗi task một lượt rà, rồi một lượt rà toàn bộ, một lượt sửa (F1–F8) và một lượt rà lại; cả bộ test 2 450 qua; kế hoạch chạy 63 bước. File khai báo thêm các khoá tạm `equivalence.scale_arm`, `equivalence.min_denominator`, `heldout_choice`, `replicates`. Còn treo (ghi ở cuối file kế hoạch 2): bước chạy thử không kiểm gì trên thư mục `_preflight` cũ và việc đọc lại mốc k-means sau commit khoá (kế hoạch 4); ba chỗ chữ trong file `.py` (task đầu kế hoạch 3); và một quyết định của tác giả: các bộ đọc cũ (`analyze`, `robustness`, `followup`) bỏ `HPStreamStableLabels` trên thư mục v2 nên chỉ đọc 7 trong 8 thuật toán. |
| 1.1, 1.10 (kế hoạch 1 của pipeline) | Đã thực hiện 19/11, đã vào repo ở commit `e01d8b8`: `conf_pipeline/inference.py`, `declared.py`, `readings_declared.py`, file sinh `campaigns/declared_v2.json` (mọi campaign ghi mã băm của nó), kiểm khi resume và khi campaign khởi động, gói phát hành chép file khai báo, bước `preflight primary contrasts`; kế hoạch chạy 59 bước. Mỗi task qua một lượt rà riêng, rồi một lượt rà toàn bộ, một lượt sửa và một lượt rà lại. Năm khoá trong file khai báo còn là giá trị tạm (`placeholders`): ba so sánh chính, ngưỡng tương đối, ngưỡng nguồn đủ tín hiệu, quy tắc dư địa, quy tắc chọn trục bài. Hai chỗ chữ còn phải sửa được ghi ở cuối kế hoạch 1. |
| 2.5, 6.1 và các việc kế hoạch 4b chuyển sang (kế hoạch 5 của pipeline) | Đã viết 21/11, thực hiện và commit 22/11 (`2591d2b`): `docs/superpowers/plans/2026-11-21-prelock-plan-5-kept-sets-fixed-schedule-readings.md`. Mỗi task một lượt rà, năm task có sửa, rồi một lượt sửa chung, một lượt rà toàn bộ (sẵn sàng) và một lượt rà lại; cả bộ test 2 755 qua. Bảy task: hai thủ tục giữ lại một bộ cấu hình chạy thêm ở hai ngân sách nhỏ, và phép đọc chất lượng theo chi phí đặt từng tổ hợp cạnh tune liên tục ở ngân sách của giao thức (mục 6.1; thêm 4 860 job); campaign `lam_v2` chạy tune liên tục và tune đoạn đầu dưới lịch lấy mẫu cố định λ = 0,05 trên 24 luồng có thay đổi muộn (mục 2.5, điểm yếu III.2; 3 840 job); hai biến thể cùng danh tính được đọc ghép cặp với thiết kế gốc; phép kiểm chung đoạn đầu có tiêu chí đạt và chạy cả trên `e8_factorial`; bộ đọc biến thể so đủ thiết lập; ba chỗ chữ kế hoạch 4b để lại. Kế hoạch chạy thành 96 bước. Theo lời tác giả, ngày 22/11 thêm bản sinh đôi trên luồng thật cho `lam_v2` (`lam_v2` đo độ nhạy theo giá trị λ trên luồng cùng độ dài, chưa trả lời có cần biết độ dài luồng): campaign `lam_real_v2`, hai thủ tục dưới λ = 0,05 trên mọi luồng thật mà độ dài của chính luồng đã đẩy quy tắc của giao thức ra khỏi giá trị 0,1 nó cho ở mức giới hạn: tám luồng kết thúc trước mức giới hạn (năm biến thể INSECTS balanced, Electricity, Shuttle, Rialto; bốn khối nguồn; quy tắc từ 0,125 đến 0,5; 640 job), đọc cạnh `e3_mechanism_v2`; kế hoạch chạy thành 100 bước (41 `prelock`, 4 `probe`, 55 `run`), chưa commit. Vì chỉ chạy một giá trị cố định, một khác biệt có thể chỉ do giá trị của λ; chỉ khi không có khác biệt nó mới cho thấy một lịch không biết độ dài làm tốt bằng quy tắc. Bản thu nhỏ của nó chỉ chạy covtype, nên bước chạy thử kiểm bộ đọc và việc ghép cặp, không kiểm tám luồng. Chờ tác giả trước khi khoá: việc ghi thời lượng vào dòng của job lỗi (trục chi phí của ngân sách có job quá thời gian đang bị đánh thấp), và so sánh bộ giữ lại nhỏ ở cùng ngân sách; chi phí thêm khoảng 1 600 và 2 500 giờ máy, chưa kể `lam_real_v2`. |
| 1 (phần còn lại), 2, 4, 6.1 (pipeline) | Chưa có dòng code nào trong repo cho các kế hoạch 6–7. Bản thiết kế 14 việc (A–N), tám lô không đụng chung file và bảy kế hoạch ở `docs/superpowers/specs/2026-11-19-prelock-design.md`; kế hoạch 1, 2, 3, 3b và 4 đã thực hiện và đã vào repo; kế hoạch 4b đã thực hiện ngày 21/11 và đã vào repo ở commit `19cbc98`; kế hoạch 5 đã thực hiện ngày 22/11, chưa commit; các kế hoạch 6–7 chưa viết. Ước 15 ngày công cộng 2 ngày tích hợp; mọi lựa chọn cộng lại thêm khoảng 11 160 job. |
| 3.3, 3.4 | Đã có trong bản thảo (bảng độ lệch; tên STREAMKMeans). |
| IV.1 | Bốn tài liệu tham khảo mới đã thêm vào `references.bib` của bản thảo; số tập và trang của bài Moshtaghi 2019 lấy theo trí nhớ, cần kiểm lại. |

Hai dữ kiện mới khi đối chiếu bài confStream gốc (đọc toàn văn):

- λ = 0,05 của bài gốc chính là giá trị mặc định của `EnsembleConfig.lam`; giao thức thay nó bằng
  `lambda_for` (nửa đời bằng 10% số cửa sổ). Vì vậy mục 2.5 chỉ là chạy với `--lam 0.05`.
- confStream báo cáo chính silhouette mà nó tối ưu; bài này chấm bằng ARI trễ trên nhãn mà bộ tune không thấy.
  Đây là một điểm khác biệt nên nêu trong bài, và đã nêu ở bảng độ lệch.

## 6. Mức cải thiện kỳ vọng

Ước lượng chủ quan, tính trên thang bảy bậc từ strong reject đến strong accept.

| Trạng thái | Đánh giá dự kiến | Khả năng được nhận |
|---|---|---|
| Sườn hiện tại, kế hoạch v2 nguyên trạng | reject đến weak reject | khoảng 10% |
| Đổi trục, kế hoạch v2 nguyên trạng | weak reject đến borderline | 15–25% |
| Đổi trục, thêm gói việc 1 và 2.1 | borderline | 25–35% nếu các so sánh cơ chế tách rõ |
| Thêm 2.4 và gói việc 3 | borderline đến weak accept | cao hơn mức trên, nhưng tôi không có cơ sở để đặt số |
| Thêm gói việc 6 (6.1, 6.3, và 6.4 nếu kịp) | khoảng nửa bậc trên mức liền trước | tuỳ số nguồn qua được sàng và thủ tục đơn giản có ngang tune liên tục không |

Hai rủi ro còn lại sau mọi gói việc: kết quả cơ chế có thể không tách rõ ngay cả khi còn dư địa, và người phản
biện vẫn có thể coi một bài không có phương pháp mới là chưa đủ cho research track. Nếu hội nghị năm 2027 giữ
journal track thì khối lượng này hợp với đường đó hơn.
