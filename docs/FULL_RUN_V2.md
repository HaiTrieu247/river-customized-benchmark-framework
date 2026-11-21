# Chạy full run v2

Spec: `docs/superpowers/specs/2026-11-12-full-run-v2-design.md`. Mọi thứ chạy trên một máy, bằng ba lệnh của mục 3 (pha `prelock`, pha `probe`, rồi toàn bộ).

## 1. Chuẩn bị

- Cài môi trường của repo (`.venv`) và River fork đúng commit.
- Dữ liệu: các luồng thật của `_common.REAL_FOLDS_V2`, gồm Rialto và Sensor (`benchmark/datasets/real/drift_streams.py`).
  Bước thứ hai của kế hoạch, `precheck data of the real streams`, nạp cả 13 luồng này như một lần chạy nạp, ghi số điểm, số chiều, số nhãn, cửa sổ cuối và mã băm của từng luồng vào `conf_pipeline/out/_runall/v2_all/data_check.json`, và dừng kế hoạch khi một luồng thiếu hoặc có cửa sổ cuối khác con số ghi trong `build_v2.STREAM_WINDOWS`. Sau đó bước `label reach of the real streams` đọc mốc k-means theo cửa sổ của cả 13 luồng (dưới `h`, giới hạn điểm và cách chuẩn hoá của giao thức) và ghi `conf_pipeline/out/full_v2/label_reach.jsonl`.
- Các file campaign được sinh từ `conf_pipeline/campaigns/build_v2.py`. Sửa giao thức thì sửa ở đó rồi chạy
  `python -m conf_pipeline.campaigns.build_v2`; test `tests/test_v2_campaign_files.py` kiểm file khớp bộ sinh.
  Bước đầu tiên của kế hoạch, `precheck campaign files`, làm cùng phép so đó (`build_v2 --check`) ở đầu MỌI lần `--execute`, kể cả khi lệnh có `--phase` hay `--only`, và dừng lệnh khi một file trên đĩa không phải thứ bộ sinh viết ra, khi số đo timeout đã ghi không còn khớp với thư mục của nó, hoặc khi danh sách `placeholders` đã rỗng mà số đo timeout chưa được ghi (mục 3, việc 3).

## 2. Xem trước

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json

In 83 bước, mỗi bước thuộc một trong ba pha:

- Pha `prelock` có 31 bước: hai phép kiểm đầu (file campaign và dữ liệu của các luồng thật), 12 giai đoạn của các campaign thu nhỏ (preflight), 12 phép đọc chạy thử trên các bản thu nhỏ đó, hai bước đọc mốc k-means của các luồng thật, và mẫu lặp lại (hai lần chạy và một phép so).
- Pha `probe` có bốn bước: hai campaign đo phục vụ hai quyết định của tác giả (timeout và hai ngưỡng dư địa) và phép đọc của từng campaign.
- Pha `run` có 48 bước: 18 giai đoạn campaign, hai phép kiểm trên chính lần chạy của `full_v2`, 27 phép đọc và báo cáo, và gói phát hành.

Lệnh không chạy gì: nó in số job còn thiếu của từng giai đoạn và trạng thái của từng bước. Tài liệu này dùng chữ "mốc" theo hai nghĩa. Mốc của một bước là file nhỏ mà `runall` ghi vào `conf_pipeline/out/_runall/v2_all/done/` khi bước đó xong. Mốc k-means của một luồng là số đọc của k-means trên từng cửa sổ của luồng đó, nằm trong `label_reach.jsonl`. Các trạng thái của một bước:

- `done`: bước đã xong; `todo`: bước chưa chạy.
- `stale` (đã cũ): một bước của pha `prelock` được làm dưới mã, các gói đã cài, file khai báo hay config campaign khác với hiện có; hoặc một campaign đo của pha `probe` còn thiếu job so với config hiện có, mà thư mục của nó được tạo dưới mã, các gói hay config khác với hiện có.
- `redo` (phải chạy lại): một bước lệnh của pha `prelock` mà một bước đứng trước nó đã được chạy lại sau nó.
- `reread` (phải đọc lại): một phép đọc của pha `probe` hay `run` mà mốc của nó không còn trả lời cho một thư mục nó đọc. Có bốn trường hợp: thư mục đó đã được làm lại sau lần đọc; thư mục đó đã bị dời đi và chưa được làm lại; lần đọc diễn ra khi một giai đoạn đứng trước nó trong kế hoạch, và ghi vào thư mục đó, chưa chạy xong; hoặc mốc là một mốc cũ không ghi thư mục nào.
- `always`: bước chạy ở đầu mọi lần `--execute`.

`--phase prelock`, `--phase probe` hoặc `--phase run` chỉ liệt kê một pha, cộng thêm bước `precheck campaign files`, là bước có mặt trong mọi cách chọn.

Mười hai phép đọc chạy thử đều chặn, để phép đọc hỏng hay bị từ chối thì lộ ra trước khi khoá. Trên bản thu nhỏ của `full_v2`: phép đọc tương đương, phép chọn trên khối nguồn giữ riêng, phép đọc static reference theo khối hai lần (một lần với khối một cửa sổ để phần chọn thật sự chạy, một lần đúng như bước thật để đi qua phép kiểm với file khai báo), và hai phép kiểm của lần chạy chính (thứ tự challenger, danh tính cụm). Trên bản thu nhỏ của `e3_mechanism_v2`: các so sánh chính đã khai báo và báo cáo so sánh. Trên bản thu nhỏ của `e8_factorial`: báo cáo so sánh. Trên bản thu nhỏ của cả ba campaign `fidelity_v2_*`: bộ đọc thư mục biến thể. Các bước kiểm giá trị với file khai báo nhận đúng danh sách đối số của bước thật, kể cả `--require-declared`: một thư mục không mang file khai báo bị từ chối, không được đọc mà không kiểm gì.
(Lệnh này ghi các config dẫn xuất vào `conf_pipeline/out/_runall/v2_all/configs/`.)

Số job (21/11/2026): `full_v2` 5 860, cộng sweep 9 207 điểm thiết kế và tối đa khoảng 7 560 incumbent, cộng
1 170 lần chạy lại reference; `e3_mechanism_v2` 8 505 (có `frozen_reinit`); `full_v2_prefix` 1 378; `fidelity_v2_birch_global5/20`
13 mỗi cái (chỉ arm default); `fidelity_v2_hpstream_init2000` 78; `signals_v2` 2 925; năm ngân sách
`budgets_v2_*` 3 645 mỗi cái; ba điểm dừng `freeze_v2_k10/k40/k60` 1 215, 1 080 và 990; `e8_factorial` 17 820
(46 luồng với ba thủ tục, mười luồng cơ chế với sáu thủ tục); hai campaign đo của pha `probe`: `timeout_probe_v2` 18 và `headroom_probe_v2` 544 (hai seed của bộ tune).

Ngân sách thứ sáu, đúng ngân sách của giao thức (20 thành viên, 10 challenger), không được chạy lại: trên ba arm
của campaign ngân sách (online, frozen prefix, frozen prefix khớp ngân sách), các job của nó trùng hoàn toàn với
job của `e3_mechanism_v2`, cùng giao thức, seed và luồng. Phép đọc chất lượng theo chi phí lấy điểm đó từ thư
mục `e3_mechanism_v2`; `tests/test_v2_campaign_files.py` kiểm hai danh sách job vẫn trùng. Trục chi phí là thời gian
trôi qua bên trong tiến trình của từng job, nên `e3_mechanism_v2` và năm campaign ngân sách phải chạy trên cùng một loại máy với cùng số worker. Phép đọc ghi loại CPU và số worker của từng thư mục và đánh dấu ngân sách nào không so được với ngân sách của giao thức (cột `comparable`); trong hình, một ngân sách không so được, hoặc không biết có so được hay không, được vẽ bằng điểm rỗng và không nối vào đường nào. Cùng số worker chưa phải là cùng tải: phép đọc không kiểm những thủ tục nào đã chạy chung nhóm worker với ngân sách đó.

Điểm dừng của frozen (cửa sổ 20) là điểm đã khai báo của giao thức và không được chọn lại từ kết quả. Ba campaign
`freeze_v2_k*` chỉ chạy lại arm frozen, dừng sau cửa sổ 10, 40 và 60, để đọc độ nhạy của kết luận theo điểm dừng.
Arm online không phụ thuộc điểm dừng (`run.arm_config`), nên phép đọc ghép mỗi điểm dừng với arm online của
`e3_mechanism_v2`, và lấy điểm dừng 20 cũng từ đó. Mỗi điểm dừng chỉ chạy trên các luồng có ít nhất 10 cửa sổ
chấm sau nó (`build_v2.STREAM_WINDOWS`, `freeze_folds`): điểm 10 cả 20 luồng, điểm 40 bỏ Electricity, Shuttle và
INSECTS gradual balanced, điểm 60 bỏ thêm INSECTS abrupt balanced và incremental balanced. Ước khoảng 1 400 giờ
CPU, 2,4 ngày trên 24 worker. Phép đọc kiểm rằng mỗi lần chạy frozen trùng dự đoán với lần chạy online tới hết
cửa sổ dừng; nếu `freeze_v2_k*` chạy trên máy khác `e3_mechanism_v2`, phép kiểm này cũng bắt được lệch giữa máy.

Giờ chạy được ước bằng `python -m conf_pipeline.cost --campaign CONFIG --from THƯ_MỤC_ĐÃ_ĐO` sau khi mẫu lặp
lại có số đo trên giao thức v2.

## 3. Chạy

Thứ tự gồm năm việc. Việc 1, 2 và 3 làm trước khi khoá mã, việc 4 và 5 làm sau đó.

**Việc 1: chạy pha `prelock`** (khoảng một giờ cho các bản thu nhỏ và các phép đọc thử; thời gian của mẫu lặp lại chưa được đo):

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers N --execute --phase prelock

- Hai phép kiểm đầu: các file campaign trên đĩa đúng là thứ `build_v2.py` sinh ra, và cả 13 luồng thật nạp được với đúng số cửa sổ kế hoạch ghi (khoảng mười giây).
- Preflight chạy mọi campaign ở dạng thu nhỏ (3 000 điểm, cửa sổ 300, một seed) và đòi mọi job thành công. Bản thu nhỏ của `e3_mechanism_v2` và của `e8_factorial` chạy hai seed (101 và 102): báo cáo so sánh của mỗi bản lọc các ô trên một nửa số seed rồi đọc trên nửa còn lại, và khoảng tin cậy của báo cáo đó cần ba khối nguồn. Bản của `e3_mechanism_v2` chạy trên ba luồng. Bản của `e8_factorial` chạy bốn luồng trong hai nhóm, theo thứ tự hai nhóm của chính campaign: trước là một luồng ngoài nhóm cơ chế với ba thủ tục `default`, `confstream` và `frozen_prefix`, sau là ba luồng cơ chế với cả sáu thủ tục (378 job); phép đọc thử của nó chỉ đọc ba luồng cơ chế, như bước thật chỉ đọc mười luồng cơ chế. Timeout của một job thu nhỏ là 3 600 giây. Một bản thu nhỏ đã đủ dòng kết quả mà có job không thành công làm lệnh dừng ở mọi lần chạy sau. Nếu nguyên nhân nằm ở mã thì sửa mã, và thư mục cũ tự được dời đi vì nó đã cũ; nếu không (hết bộ nhớ, tiến trình bị tắt) thì tự đổi tên thư mục đó rồi chạy lại, như lời dừng của lần chạy kế tiếp chỉ dẫn.
- `repeat check` dừng nếu hai lần chạy của mẫu 12 job không khớp tuyệt đối. Mẫu này chạy CluStream, DBSTREAM và STREAMKMeans trên Covertype và `scale_drift`, với hai thủ tục `default` và `confstream`, dưới giao thức của `full_v2` ở mọi khoá trừ giới hạn số điểm (30 000 điểm), và phép so đọc cả log của các mô hình bị loại. Nó là bằng chứng đóng điều kiện `real_stream_smoke` của mọi campaign. Nó không chạy các thuật toán, thủ tục và luồng còn lại của các campaign, và không chạy ensemble lớn hơn mà `frozen_prefix_matched` dựng trước điểm dừng: trước khi khoá, ensemble đó chỉ được chạy đủ độ dài trong `timeout probe` của việc 2.
- Bảng mốc k-means theo khối nguồn nằm ở `conf_pipeline/out/full_v2/report/exploratory/sources/sources.md`.

**Việc 2: chạy pha `probe`** (từ vài giờ tới vài ngày, tuỳ job dài nhất), trên chính máy của đợt chạy toàn bộ và với cùng `--workers N`. Hệ số của timeout do tác giả đặt và phải được đặt trước khi chạy lệnh dưới đây: nếu muốn một hệ số khác 3 thì sửa `build_v2.TIMEOUT_FACTOR` rồi sinh lại các file, vì bước đọc lấy hệ số từ đó và từ lúc lệnh bắt đầu thì không được sửa file `.py` nào nữa. Khoá `factor` của `TIMEOUT_MEASUREMENT` ở việc 3 phải ghi đúng hệ số đó; không có gì kiểm rằng hai con số này khớp nhau.

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers N --execute --phase probe

- `timeout probe`: 18 job đủ độ dài trên KDD99 (chín thuật toán, hai thủ tục `confstream` và `frozen_prefix_matched`) dưới giao thức của `full_v2`, với một giới hạn riêng là một tuần. Bước đọc in job dài nhất đã đo và timeout đề xuất: `build_v2.TIMEOUT_FACTOR` (3) lần job dài nhất, làm tròn lên một giờ. Nếu có job bị giới hạn một tuần dừng thì con số đề xuất chỉ là cận dưới, và dòng đề xuất có thêm `a lower bound: N jobs were stopped by their limit and did not finish`. Con số đề xuất chỉ được in ra màn hình, không được ghi vào file nào, và một bước đọc đã xong không chạy lại. Muốn in lại thì gọi lại lệnh của bước đó, đúng như bản xem trước của `--phase probe` liệt kê (`python -m conf_pipeline.cost --from conf_pipeline/out/timeout_probe_v2 ... --propose-timeout 3 ...`), với `PYTHONHASHSEED=0` đứng trước.
- Phép đo timeout không đo tải của đợt chạy toàn bộ. Nó chỉ có 18 job, nên nhiều nhất 18 tiến trình cùng chạy, trong khi đợt chạy toàn bộ giữ đủ N worker bận suốt; và khi các job ngắn đã xong thì các job dài nhất chạy tiếp trên một máy gần như rảnh. Hệ số `TIMEOUT_FACTOR` vì vậy phải gánh cả tải của một máy chạy đủ worker lẫn những thứ không được đo: các seed khác của bộ tune (phép đo chỉ chạy một seed), các luồng khác KDD99, các thủ tục khác, và các thiết lập bị ghim của ba campaign `fidelity_v2_*` (pha toàn cục của BIRCH, `n_samples_init` của HPStream). Hệ số lớn hơn cũng có giá của nó: mỗi job chạy tới timeout giữ một worker suốt chừng đó thời gian.
- `headroom probe`: 544 job trên bản sinh dùng để chọn (data seed 1000) của 17 luồng sinh, với hai thủ tục của cặp neo và hai seed của bộ tune (101 và 102). Bước đọc ghi, cho từng cặp ngưỡng của một lưới và cho cặp đang khai báo, số ô, số khối nguồn và số thuật toán được quy tắc dư địa cho qua. Bảng `cells` ghi cho từng ô số lần chạy (`n_replicates`) và mức chênh nhỏ nhất, lớn nhất giữa hai thủ tục của cặp neo qua các lần chạy đó (`gap_min`, `gap_max`), để thấy mức chênh của một ô đổi bao nhiêu giữa hai lần chạy của bộ tune. Phần ghi chú nói giao thức của thư mục có trùng giao thức của `e3_mechanism_v2` và `e8_factorial` hay không, và nhắc rằng hai ngưỡng còn áp cho các ô luồng thật của `e3_mechanism_v2` và `full_v2`, là những ô phép đo này không đọc. Bảng ở `conf_pipeline/out/headroom_probe_v2/report/exploratory/headroom-probe/`. Campaign này chạy dưới timeout tạm 48 giờ; phép đọc của nó không dùng timeout. Bảng `grid` đánh dấu (cột `declared`) cặp ngưỡng đang khai báo lúc bước đọc chạy, tức cặp giá trị tạm của trước quyết định. Bước đọc đã xong không chạy lại, nên bảng nằm trong gói phát hành vẫn đánh dấu cặp đó chứ không phải cặp đã chốt; phần ghi chú của bảng nêu mã băm của file khai báo mà nó đã đọc.
- Một phép đo đã xong (mọi job đều có dòng kết quả) không bao giờ bị coi là cũ, và `runall` không làm lại nó, kể cả sau khi khoá: nó là bằng chứng cho một quyết định, không phải kết quả. Một phép đo còn thiếu job so với danh sách job của config hiện có, mà thư mục của nó được tạo dưới mã, các gói hay config khác với hiện có (chẳng hạn nó bị ngắt rồi một file `.py` được sửa, hoặc đã xong rồi config của nó được thêm job), thì không chạy tiếp được; khi được gọi bằng `--phase probe` hoặc `--only`, lệnh đổi tên thư mục đó thành `<tên>.stale-<tám ký tự>` và chạy lại phép đo từ đầu. Một phép đo đã đủ dòng kết quả nhưng không job nào thành công làm lệnh dừng; muốn làm lại thì tự đổi tên thư mục của nó rồi chạy `--phase probe`.
- Lệnh `--execute` không kèm `--phase` hay `--only` không chạy pha này: nó đi qua từng bước `probe` chưa chạy hoặc chưa xong và in một dòng cho mỗi bước. Chừng nào một bước `probe` chưa xong, gói phát hành cũng chưa được dựng (việc 5).
- Từ lúc bắt đầu việc 2 tới khi cả hai phép đo xong, đừng sửa hay thêm file `.py` nào dưới `benchmark/` và `conf_pipeline/`: một phép đo bị ngắt sau một lần sửa như vậy bị dời đi và chạy lại từ đầu, mà phép đo timeout có thể dài nhiều ngày. Các chỗ sửa của việc 3 chỉ làm sau khi cả hai phép đo đã xong.

**Việc 3: chốt các giá trị còn tạm, rồi khoá.** Từ kết quả của việc 1 và 2:

- đặt `timeout_s` trong `build_v2.OPERATIONAL` theo con số bước `timeout probe reading` đề xuất (hiện là 48 giờ, giá trị tạm), ghi số đo vào `build_v2.TIMEOUT_MEASUREMENT` (ba khoá: `from` là thư mục đã đo, `longest_s` là thời gian của job dài nhất tính bằng giây, chép đúng con số mà bước đọc in ra, và `factor` là hệ số), và viết lại câu `timeout_source` trong `build_v2.OPERATIONAL` để nó nói timeout lấy từ đâu. Bộ sinh từ chối nếu số đo không cho ra đúng `timeout_s`, và từ chối chừng nào `timeout_source` còn mang chữ `to be replaced`. Khi số đo được ghi, điều kiện `timeout_measured` của các campaign đóng lại; chừng nào nó còn trống, các campaign đó vẫn ghi `not eligible`. Riêng `timeout_probe_v2` đóng điều kiện này bằng quyết định ngay từ đầu, vì nó chạy dưới giới hạn một tuần của riêng nó. Từ khi số đo được ghi, bước `precheck campaign files` còn mở thư mục đã đo ở đầu mọi lần `--execute`, và dừng lệnh nếu thư mục đó không còn, nếu giao thức ghi trong manifest của nó khác giao thức của `full_v2`, hoặc nếu job dài nhất đã đo của nó không đúng con số đã ghi; khi dừng vì vậy, lệnh in thêm mấy dòng `to go on: ...` nêu cách đi tiếp. Nếu thư mục đã đo bị dời, đổi tên hay sửa thì đặt nó về như cũ: không cần gì khác, và không sửa file nào. Hai cách còn lại (sửa số đo đã ghi cho đúng với thư mục, hoặc đặt số đo về `None`, cùng `timeout_s` và `timeout_source` như trước khi đo, rồi sinh lại và đo lại) đều sửa `build_v2.py`. Muốn đo lại khi danh sách `placeholders` đã rỗng thì làm theo đúng thứ tự này: ghi lại một mục vào danh sách đó (bước kiểm đầu dừng mọi lệnh khi danh sách rỗng mà số đo trống, và pha `run` bị từ chối chừng nào danh sách còn mục), sinh lại, tự đổi tên thư mục của phép đo, chạy `--phase probe`, ghi số đo mới, rồi mới làm rỗng danh sách. Vì hai cách này đều sửa `build_v2.py`, chúng chỉ được dùng trước khi khoá mã: một khi pha `run` đã bắt đầu, sửa file đó làm các campaign chưa xong từ chối chạy tiếp và làm cả pha `prelock` thành cũ. Vì vậy đừng dời hay xoá `conf_pipeline/out/timeout_probe_v2/` trong suốt đợt chạy;
- quyết định mọi giá trị còn liệt kê trong `placeholders` của `conf_pipeline/campaigns/declared_v2.json`: sửa giá trị trong `build_v2.DECLARED` và làm rỗng danh sách `placeholders`. Ngưỡng `informative_source.min_ari` được chốt từ bảng mốc k-means, vì bảng đó không dùng kết quả của thủ tục nào. Hai ngưỡng `headroom.gap` và `headroom.ceiling` được chốt từ bảng của bước `headroom probe reading`, vì bảng đó chỉ đọc bản sinh dùng để chọn. Khi chốt, nhìn cả hai cột `gap_min` và `gap_max`: quy tắc đã khai báo lọc trên trung bình của một nửa số lần lặp của một ô, nên một ô nằm sát ngưỡng ở bảng này có thể rơi sang phía bên kia ở lần chạy thật;
- chạy `python -m conf_pipeline.campaigns.build_v2`, rồi commit. **Từ đây không sửa code nữa** (xem mục 4).
- Khi danh sách `placeholders` đã rỗng, mười phép kiểm trong `tests/test_v2_campaign_files.py` và `tests/test_conf_campaign.py` báo hỏng: chúng kiểm rằng một giá trị vẫn còn nằm trong danh sách, và sẽ được viết lại ở một kế hoạch sau. Phép kiểm cần qua trong ngày khoá là `test_the_files_on_disk_are_what_the_builder_writes`, nằm trong file thứ nhất: nó xác nhận các file trên đĩa đúng là thứ `build_v2.py` sinh ra.

Chừng nào danh sách `placeholders` chưa rỗng, lệnh `--execute` dừng ở bước đầu tiên của pha `run` và in ra các giá trị còn thiếu; trước đó chỉ pha `prelock` chạy trong lệnh thường, và pha `probe` chạy với `--phase probe`. Ngược lại, khi danh sách đó đã rỗng mà `TIMEOUT_MEASUREMENT` còn là `None`, bước `precheck campaign files` dừng mọi lần `--execute` và nhắc ghi số đo: nếu đợt chạy bắt đầu khi số đo chưa được ghi, mọi campaign sẽ ghi `not eligible`, và điều đó không sửa được sau khi khoá.

**Việc 4: pha `prelock` được làm lại dưới mã đã khoá.** Việc 3 sửa `build_v2.py`, mà dấu vân tay của mã được tính từ nội dung mọi file `.py` dưới `benchmark/` và `conf_pipeline/` và của River, kể cả một file `.py` mới chưa được git theo dõi (riêng việc sinh lại các file JSON thì không đổi nó), nên mọi thứ pha `prelock` đã ghi đều thuộc mã cũ. Một bước của pha `prelock` còn trả lời cho các gói đã cài và cho file khai báo: mốc của một bước lệnh ghi mã băm của danh sách gói và của `declared_v2.json`, còn manifest của một campaign thu nhỏ ghi mã băm của danh sách gói và của config, mà config nêu file khai báo bằng mã băm. Vì vậy, sau một lần sinh lại hoặc một lần đổi gói, kết quả nào được tạo dưới file khai báo cũ, config cũ hoặc các gói cũ cũng thành cũ và được làm lại, kể cả khi không file `.py` nào đổi thêm. Không cần xoá gì bằng tay: lệnh ở việc 5 tự làm các điều sau, và không xoá file nào.

- Bước lệnh của pha `prelock` có mốc ghi dấu vân tay của mã cũ, các gói cũ, hoặc mã băm của một file khai báo khác, thì được coi là chưa xong và chạy lại.
- Thư mục của một campaign thu nhỏ hoặc của mẫu lặp lại được tạo dưới mã cũ, các gói cũ, hoặc dưới một config khác, thì được đổi tên thành `<tên>.stale-<tám ký tự đầu của dấu vân tay mã mà nó được tạo dưới>`, rồi campaign chạy lại từ đầu trong thư mục mới. Các thư mục campaign nằm trong `conf_pipeline/out/_preflight/` có từ ngày 12/11/2026 cũng được xử lý như vậy; một thư mục không có manifest thì không bị đổi tên, và manifest nào không ghi mã, hoặc không ghi mã băm config, thì không được so ở phần đó.
- File `conf_pipeline/out/full_v2/label_reach.jsonl` do mã cũ ghi được đổi tên thành `label_reach.<tám ký tự>.jsonl` và cả 13 luồng được đọc lại, để file mốc mang đúng mã của các lần chạy sau nó. Bước này gọi `label_reach` với `--fresh-on-code-change`; nó vẫn từ chối chạy tiếp một file đã đọc dưới `h`, giới hạn điểm hay cách chuẩn hoá khác.
- Các bước của pha `prelock` đứng sau thứ chúng đọc. Vì vậy mỗi khi một bước của pha này được chạy, mốc của các bước lệnh thuộc pha này đứng sau nó trong kế hoạch được đánh dấu `redo` và các bước đó chạy lại. Nhờ vậy một phép đọc chạy thử không được tính là xong trên một thư mục mà `runall` đã làm lại sau lần đọc đó, kể cả khi nó từng được chạy riêng bằng `--only`. Mốc của pha `prelock` không thấy những gì được làm ngoài `runall`: một thư mục được làm lại bằng cách gọi thẳng `conf_pipeline.campaign`, hay một lần chạy `label_reach` bằng tay, không đánh dấu gì.
- Lệnh ở việc 5 không chạy và không làm lại hai phép đo của pha `probe`, và không đổi tên thư mục của chúng (việc 2 nói khi nào một phép đo chưa xong được dời đi và làm lại).

**Việc 5: chạy toàn bộ**, một lệnh:

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers N --execute

Lệnh làm lại pha `prelock` như việc 4 mô tả, rồi tới pha `run`: `full_v2` giai đoạn chạy arm; hai phép kiểm trên chính lần chạy (thứ tự challenger, danh tính cụm); sweep; chạy lại reference; các phép đọc và báo cáo của `full_v2`; rồi `e3_mechanism_v2`, `e8_factorial`, ba điểm dừng, `full_v2_prefix`, `signals_v2`, ba campaign `fidelity_v2_*` và năm ngân sách, mỗi campaign được theo ngay bởi các phép đọc và báo cáo của nó; cuối cùng là gói phát hành, được dựng khi mọi bước đứng trước nó đã xong và đạt. Nếu đợt chạy bị cắt giữa chừng, các bảng của những campaign đã xong đều đã có.

- Dừng giữa chừng: chạy lại đúng lệnh trên. Bước và job đã xong được bỏ qua.
- Nếu mã đổi sau khi pha `run` đã bắt đầu (một bước của pha này đã để lại kết quả), lệnh trên không tự làm lại pha `prelock` nữa: nó dừng ở bước `prelock` đầu tiên đã cũ, không đổi tên gì, và in ra hai cách đi tiếp. `--phase prelock` làm lại pha này dưới mã hiện tại (kể cả đọc lại file mốc k-means nằm trong thư mục của `full_v2`); `--phase run` chỉ chạy tiếp pha `run`, và các campaign tự từ chối chạy tiếp nếu mã của chúng đã đổi (mục 4); bước `release` khi đó chờ các bước `prelock` đã cũ, nên gói chỉ được dựng sau khi `--phase prelock` làm lại pha đó, hoặc bằng `--only release`. Khi lệnh có `--phase run`, `--phase probe` hoặc `--only` mà pha `prelock` còn bước chưa xong, hoặc còn một giai đoạn campaign của pha này đã đủ dòng kết quả nhưng không đạt (một bản thu nhỏ có job không thành công, hoặc một lần chạy của mẫu lặp lại không có job nào thành công), nó in một dòng `note:` nói có bao nhiêu bước như vậy, nêu tên ba bước đầu, và không làm chúng.
- Mỗi giai đoạn in số job theo trạng thái (`ok 5800, timeout 60`). Giai đoạn không có job nào thành công thì dừng cả đợt. Với một giai đoạn của pha `prelock` hay `probe`, từ lần chạy kế tiếp lời dừng nói cách làm lại: tự đổi tên thư mục của nó rồi chạy lại. Với một giai đoạn của pha `run`, lời dừng đó nêu hai cách đi tiếp: gọi tên các bước đứng sau nó bằng `--only` (cách nhau bằng dấu phẩy), hoặc tự đổi tên thư mục của nó để campaign đó chạy lại từ đầu.
- Tiến độ: `--status` (JSON), hoặc `python -m conf_pipeline.campaign --config X.json --stage S --status`.
- Nhật ký các bước: `conf_pipeline/out/_runall/v2_all/runall.jsonl`. Một bước không chặn mà hỏng được in `[fail]` thay cho `[ok  ]` và được ghi `passed: false` trong nhật ký; đợt chạy đi tiếp. Bước `release` chỉ chạy khi mọi bước đứng trước nó đã xong và đạt: nếu còn bước chưa xong hoặc không đạt (chẳng hạn một phép đọc vừa hỏng), lệnh in `[wait] release: N steps before it are not done or did not pass (...)`, không dựng gói, và ghi một dòng `waited_for` vào nhật ký. Khi có bước hỏng hoặc bước phải chờ, dòng cuối của lệnh là `plan ended with ...` thay cho `plan complete`: nó nêu tên từng bước hỏng (`failed without blocking`) và từng bước phải chờ (`waited for the steps before it`). Mã thoát của lệnh vẫn là 0, nên phải đọc dòng cuối. Sau khi nguyên nhân được xử lý, chạy lại đúng lệnh trên: bước hỏng chạy lại, rồi gói được dựng.

## 4. Hai quy tắc của campaign cần biết trước

- **Job lỗi hoặc quá thời gian không được chạy lại.** Chúng có dòng kết quả, được đếm vào trạng thái, và giai
  đoạn sau vẫn chạy. Campaign không có `--retry-failed`: một timeout là một kết quả của giao thức.
- **Resume đòi cây code không đổi.** `campaign` từ chối chạy tiếp một thư mục khi bất kỳ file `.py` nào dưới
  `benchmark/` hay `conf_pipeline/` đã đổi. Sửa code giữa đợt chạy nghĩa là phải chạy lại thư mục đó từ đầu,
  vì vậy mới có preflight. Một file `.py` mới đặt vào hai thư mục đó cũng làm đổi dấu vân tay của mã, dù
  chưa được git theo dõi: trong những tuần chạy, đừng để script nháp ở đó.
- **Mốc của một phép đọc trả lời cho thư mục nó đã đọc.** Mốc của một bước lệnh thuộc pha `probe` hay `run`
  ghi danh tính của từng thư mục kết quả mà bước đó đọc: thời điểm campaign của thư mục ghi manifest lần đầu.
  Chạy tiếp, hay chạy thêm job trong cùng thư mục, không đổi danh tính đó. Ai tự tay dời một thư mục của pha
  `run` đi để chạy lại campaign của nó từ đầu thì không cần dời mốc nào: các phép đọc của thư mục đó tự chạy
  lại (`reread`), và không có gì bị đổi tên. Một phép đọc chạy khi một giai đoạn đứng trước nó trong kế hoạch,
  và ghi vào thư mục nó đọc, chưa chạy xong (chẳng hạn bằng `--only`) không trả lời cho thư mục đó: nó hiện
  `reread` ngay khi thư mục có manifest của campaign, và chạy lại. Riêng hai bước label reach thuộc pha `prelock` và không theo quy tắc này: file
  `label_reach.jsonl` nằm trong thư mục của `full_v2`, nên khi dời thư mục đó đi thì phải dời cả mốc của hai
  bước ấy trong `conf_pipeline/out/_runall/v2_all/done/`. Một mốc không đọc được làm lệnh dừng với một lời
  nêu tên file; dời file đó đi rồi chạy lại.
- Bước `label reach of the real streams` chặn: cả 13 luồng thật đều là đầu vào của `full_v2`, nên thiếu dữ liệu phải lộ ra ở pha `prelock`. Bước chạy lại được: luồng nào đã có dòng `fold` trong file thì được bỏ qua.

## 5. Những gì chưa nằm trong kế hoạch chạy

- Lịch lấy mẫu không phụ thuộc horizon (`lam` cố định): chưa có giá trị `lam` được chốt.
- BIRCH có pha toàn cục chỉ chạy arm default: pha này phân cụm lại ở mỗi lần dự đoán (khoảng 0,25 giây mỗi
  điểm), nên một arm online 20 thành viên không chạy xong trong timeout.
- Các campaign kèm theo không có static reference riêng: `sweep` chưa nhận prefix scaling và pin, và các so sánh
  của chúng không dùng reference.
- Việc lặp lại giữa hai máy không được kiểm và không được khẳng định (quyết định của tác giả ngày 21/11/2026):
  điều kiện `two_machines` của mọi campaign được đóng bằng quyết định đó. Tính lặp lại chỉ được khẳng định trên
  một máy, bằng phép so `repeat check`, và bài nêu đây là một giới hạn.

Ngưỡng tương đương (0,05 theo ARI và 0,25 trên thang của khối nguồn) không còn nằm ngoài kế hoạch: nó nằm trong file
khai báo, bước `full_v2 equivalence` nhận đúng các giá trị đó và phép đọc từ chối giá trị khác, trừ khi gọi với
`--exploratory`.

## 6. Các phép đọc

Các bước đọc của pha `run` chỉ đọc kết quả, không chặn, và chạy lại được: một bước đọc hỏng được in `[fail]`, đợt chạy đi tiếp nhưng gói phát hành chờ nó, và dòng cuối của lệnh nêu tên nó (mục 3). Mỗi bước đứng ngay sau campaign cuối cùng mà nó đọc, nên các bảng của một campaign có ngay khi campaign đó xong:

- `readings_declared sources` trên `full_v2`: theo quy tắc `informative_source` của file khai báo, mốc k-means của từng luồng thật, giá trị của từng khối nguồn và số khối đạt ngưỡng. Khối có luồng chưa đọc được ghi là chưa đủ, không tính là đạt hay không đạt.
- `readings_declared reference` trên `full_v2`: static reference của từng luồng thật được chọn trên các khối cửa sổ ở vị trí chẵn và đọc trên các khối ở vị trí lẻ (mỗi khối `static_reference.block_windows` cửa sổ, tính từ cửa sổ 22), có và không có các cấu hình lấy từ những lần chạy đã tune. Dưới hai cách dựng theo khối, mỗi chế độ được đọc trên đúng các khối dùng để đọc đó. Cách đọc đang có, là cách chọn và đọc trên cùng các cửa sổ, được ghi hai lần: một lần trên mọi cửa sổ của vùng chấm như các báo cáo khác (`current`), và một lần chỉ trên các khối dùng để đọc của những ô có static reference theo khối (`current_on_reporting_blocks`). Chỉ lần thứ hai mới đặt cạnh hai cách dựng theo khối được, vì nó đọc cùng cửa sổ và cùng ô; hiệu giữa nó và `blocked` chỉ còn do static reference và như nhau với mọi chế độ. Với thuật toán không dùng seed của mô hình, hiệu đó là phần static reference mất đi khi không được đọc ở chỗ nó được chọn. Với thuật toán có dùng seed của mô hình, hiệu đó còn gồm cả chênh lệch giữa lần chạy lại của cấu hình đang có và lần chạy của lượt quét, nên khác 0 ngay cả khi hai cách chọn cùng một cấu hình. `scaled_default` của thuật toán không có tham số khoảng cách đọc các cửa sổ của `default`, để mọi chế độ được đọc trên cùng các thuật toán. Luồng có vùng chấm quá ngắn được đếm và để ra ngoài. Luồng sinh không cần cách đọc này vì static reference của chúng được chọn trên một bản sinh riêng. Bảng ở `conf_pipeline/out/full_v2/report/readings_declared/reference/`. Trước khi khoá, bước chặn `preflight static reference on blocks` chạy phép đọc này trên bản thu nhỏ với khối một cửa sổ, vì vùng chấm của bản thu nhỏ chỉ dài năm cửa sổ. Bảng `reference.csv` còn có cột `selection_cost`: số đọc của chính lượt quét, trên các khối dùng để đọc, cho cấu hình mà static reference đang có, trừ đi số đọc của cấu hình được chọn theo khối. Cả hai số lấy từ các lần chạy của lượt quét trên cùng cửa sổ, nên hiệu này không lẫn chênh lệch giữa lần chạy lại và lần chạy của lượt quét; nó bằng 0 ở những ô mà hai cách chọn cùng một cấu hình, và `selection.csv` lấy trung bình của nó theo nhóm luồng.
- `followup survivors`, `lagged-validity`, `equivalence` (đọc theo ARI với ngưỡng 0,05 và trên thang của từng khối nguồn với ngưỡng tương đối đã khai báo; khối mà các thuật toán gần bằng nhau không có thang và được đếm riêng) và `recovery` trên `full_v2`;
- `followup prefix-identity` trên `e3_mechanism_v2`: các nhánh có thật sự chung prefix với arm online không;
- `readings_v2 replay`: online, phát lại bằng nhãn và static reference trên cùng tập cửa sổ; `shadow_gain` là
  phần phát lại được thêm khi tập ứng viên gồm cả các thành viên đã bị loại;
- `readings_v2 scaling`: mỗi nguồn thật đọc theo ba cách (không scale, thống kê của cửa sổ đầu, scaler theo
  cửa sổ);
- `readings_v2 criterion`: tiêu chí được chọn trên các khối nguồn khác rồi đọc trên khối giữ riêng;
- `readings_v2 factors`, trên cả 56 luồng của `e8_factorial`, trong ba bảng: mức tăng online so với frozen ở từng mức của từng yếu tố thiết kế (48 luồng của thiết kế), trên sáu đối chứng tĩnh, và trên hai biến thể cùng danh tính, mỗi biến thể một dòng kèm tên thiết kế gốc của nó (thiết kế gốc, `k_drift` hay `mixed_drift`, chạy trong `e3_mechanism_v2` và không được đọc ở đây); biến thể cài đặt `DenStreamPatchedFast` được để ra ngoài cả ba bảng;
- `readings_v2 freeze`: online trừ frozen ở điểm dừng 10, 20, 40, 60, trên vùng của từng điểm dừng, trên một vùng
  chung sau điểm dừng muộn nhất, và theo số cửa sổ kể từ điểm dừng; bảng ở
  `conf_pipeline/out/e3_mechanism_v2/report/readings_v2/freeze/`;
- `readings_declared primary` trên `e3_mechanism_v2`: các so sánh chính đã khai báo trong
  `conf_pipeline/campaigns/declared_v2.json`, một giá trị cho mỗi khối nguồn, kiểm đổi dấu chính xác và hiệu
  chỉnh Holm trong từng họ. Phép đọc từ chối thư mục không được tạo dưới đúng file khai báo đó; `--exploratory`
  đọc được nhưng ghi vào `report/exploratory/`.
- `readings_v2 variant` cho từng thư mục `fidelity_v2_*` đặt cạnh `full_v2`: mỗi lần chạy của thư mục biến thể được ghép với lần chạy cùng thuật toán, luồng, chế độ và seed của `full_v2`, và hiệu là thư mục biến thể trừ thư mục gốc. Cặp nào không khác nhau ở giá trị bị ghim, hoặc khác nhau ở một trường giao thức khác, được liệt kê trong `pairs.csv` kèm lý do và không vào trung bình nào; với `--strict`, bước báo lỗi khi không có cặp nào đọc được hoặc có cặp khác nhau ở trường khác. Bảng ở `conf_pipeline/out/fidelity_v2_*/report/readings_v2/variant/`. Trước khi khoá, ba bước chặn `preflight <campaign> beside full_v2` chạy phép đọc này trên bản thu nhỏ của từng campaign `fidelity_v2_*`, đặt cạnh bản thu nhỏ của `full_v2`.

Trong mọi bảng và báo cáo do các dòng lệnh ghi ra, `HPStreamStableLabels` được in là `HPStream` (quyết định của tác giả ngày 20/11/2026: các lần chạy v2 chỉ có HPStream ở bản nhãn ổn định này). Mỗi file `.md` có một dòng `Display names:` ở cuối nói rõ điều đó. `runs.jsonl`, `windows.jsonl`, log thành viên và manifest giữ tên lớp đã chạy; hình `.png` của `analyze` chưa được đổi tên. Các notebook gọi thẳng các hàm ghi bảng chứ không đi qua dòng lệnh, nên một notebook trỏ vào một thư mục v2 sẽ ghi lại các file này dưới tên lớp `HPStreamStableLabels`; muốn có lại tên in `HPStream` thì chạy lại dòng lệnh tương ứng sau khi notebook chạy xong.

Bảng kết quả nằm ở `<thư mục kết quả>/report/followup/…`, `…/report/readings_v2/…` và
`…/report/readings_declared/…`.

## 7. Các bước báo cáo và gói phát hành

Mười một bước báo cáo dựng các bảng và hình mà bài đọc: `report` (bảng chính, contrast, độ nhạy theo scaling),
`analyze`, `robustness`, `selection` (cả chọn trên khối nguồn giữ riêng), dữ liệu hình 1 (`followup figure`),
contrast của campaign cơ chế và của `e8_factorial`, và đường chất lượng theo chi phí của sáu ngân sách
(`readings_v2 budgets`; ngân sách của giao thức đọc từ `e3_mechanism_v2`, bảng và hình ở
`conf_pipeline/out/e3_mechanism_v2/report/readings_v2/budgets/`). Như các phép đọc, mỗi báo cáo đứng ngay sau campaign cuối cùng mà nó đọc.

Bước `e8 contrasts` chỉ đọc mười luồng cơ chế của `e8_factorial` (`report --contrasts --folds ...`): chỉ trên mười luồng đó mọi thủ tục mới cùng chạy, nên so sánh neo và các so sánh nhánh tách nó ra đứng trên cùng các ô. Mức tăng online so với frozen trên cả 56 luồng là phép đọc `readings_v2 factors`. Trong mười luồng đó, luồng sớm và luồng muộn của cùng một kiểu thay đổi còn khác nhau về độ khó, nên thời điểm thay đổi không tách được khỏi tương tác giữa kiểu thay đổi và độ khó; báo cáo gộp mười luồng, theo từng nhóm luồng và trên cả mười, và không phép đọc nào theo từng kiểu thay đổi hay từng thời điểm được khai báo.

Báo cáo contrast (`report --contrasts`, trên `full_v2`, `e3_mechanism_v2` và mười luồng cơ chế của `e8_factorial`) nay ghi thêm, cho từng cặp (thuật
toán, luồng), sai số chuẩn của hiệu ghép cặp qua các lần lặp và một kết luận (`above`, `below`, `undecided`, hoặc
`no replicate`), hiệu ứng của từng thuật toán và giá trị gộp khi bỏ từng thuật toán ra. Bước `analyze` ghi thêm
`paired_win_tie_loss_<arm>.csv`: thắng, hoà, thua so với default đọc trên chính các hiệu ghép cặp, bên cạnh bảng
theo dải nhiễu seed cũ. Mức của khoảng Student trong cả ba phép đọc này (và trong phép đọc tương đương) là
`replicates.level` của file khai báo, kế hoạch truyền nó qua `--level`. Bảng độ phủ của báo cáo contrast chỉ đếm
những job mà các so sánh đọc: thủ tục chẩn đoán, biến thể cài đặt và bản sao khác cách chuẩn hoá của một luồng
được để ra ngoài có chủ ý, và báo cáo nêu tên từng loại kèm số job của nó.

Mỗi so sánh, trừ `scaled_default-default`, còn được đọc trên tập con `headroom`: các ô (thuật toán, luồng) còn chỗ cho một cơ chế thể hiện, tức là những ô mà tune liên tục (`confstream`) hơn tune đoạn đầu (`frozen_prefix`) quá `headroom.gap` và không thủ tục nào thuộc các so sánh của báo cáo đọc được trên thư mục đó (cả hai thủ tục của so sánh đều có mặt) vượt `headroom.ceiling`. Trên mười luồng của `e8_factorial`, `default` vì vậy không được xét: so sánh duy nhất dùng nó cần `scaled_default`, mà campaign này không chạy. Hai thủ tục được so để chọn ô và thước đo dùng khi chọn (ARI ở phần đuôi, kể cả khi so sánh được đọc bằng NMI) cũng nằm trong file khai báo, ở `headroom.anchor` và `headroom.metric`, và hai giá trị này không phải giá trị tạm. Tập con này không phải bảng cùng tên mà bước `report` vẫn ghi ở `report/headroom.csv` (hàm `headroom_table`): bảng cũ cho biết mỗi chế độ đạt được bao nhiêu phần của mức tăng từ default lên cấu hình tĩnh tốt nhất (`oracle_static`, hoặc điểm tốt nhất của lượt quét khi chưa chạy lại), còn tập con mới được ghi ở `report/contrasts/headroom.csv` và `report/contrasts/headroom_cells.csv`. Với `headroom.split = crossfit` (giá trị tạm), mỗi nửa lần lặp lọc ô cho nửa kia, nhưng hai chiều đọc không bị trộn vào nhau trong một ô: mỗi chiều được tổng hợp riêng thành một tập con (`headroom_a`: ô do các vị trí chẵn chọn, đọc trên các vị trí lẻ; `headroom_b`: ngược lại), và `headroom` là trung bình của hai chiều (các cột `delta_a`, `delta_b`, `n_directions` trong `groups.csv`). Không lần lặp nào được đọc trên ô do chính nó chọn. Nếu các lần lặp của một ô là những lần rút độc lập thì mỗi chiều đọc hiệu trung bình trên các ô mà nửa lọc của nó cho qua mà không mang độ chệch của việc chọn; hai chiều đọc hai tập ô như vậy, và trung bình của chúng tính hai chiều ngang nhau dù số ô của hai chiều khác nhau. Khi một nửa không cho ô nào qua thì hàng `headroom` chỉ là số của chiều còn lại và cột `n_directions` ghi 1. Một ô chỉ được một nửa cho qua vẫn chỉ được đọc trên nửa kia. Khoảng tin cậy của nó rút lại các khối nguồn một lần cho cả hai chiều. Giá trị `cross` vẫn dùng được: nó gộp hai phần đọc ngay trong từng ô, nên một ô chỉ được một nửa cho qua được tính nặng ngang một ô được cả hai nửa cho qua, và trên so sánh dùng để chọn ô (`confstream` trừ `frozen_prefix`) con số gộp hơi thấp (ở đó nó là một cách đọc thận trọng, không phải một cách đọc không chệch); trên các so sánh khác nó có thể lệch về phía nào cũng được. Hai nửa là các vị trí chẵn và các vị trí lẻ của các seed lặp đã sắp xếp (seed của bộ tune trên luồng thật, lần sinh dữ liệu trên luồng sinh), nên chúng được cố định theo thứ tự seed trước mọi lần chạy chứ không theo một kết quả nào. Một cấu hình cố định chỉ chạy một lần thì đứng cạnh mọi lần lặp, nên nó nằm trong cả hai nửa. `headroom.csv` đếm số ô bị loại theo từng lý do, số ô được ít nhất một nửa cho qua, số ô được cả hai nửa cho qua (`n_eligible_every_half`) và số ô thực sự được đọc (`n_read`).

Ở bước `full_v2 held-out choice`: đối chứng của hiệu chính, cách tính điểm huấn luyện, mẫu số nhỏ nhất, các chế độ mà bảng huấn luyện của mọi bộ chọn phải có và dải chọn lấy từ khoá `heldout_choice` của file khai báo (đều còn là giá trị tạm). Ngoài các bảng theo ARI, bước này ghi `lobo_normalised*.csv`: cùng phép đọc trên thang của từng khối giữ riêng, kèm p đổi dấu chính xác trên các khối có thang.

Bước `full_v2 robustness` còn ghi `split_half_tau.csv` và `split_half_tau_summary.csv`: Kendall τ giữa hai nửa lần lặp của cùng một chế độ, lấy trung bình trên mọi cách chia đôi (cột `n_splits`), là mức để đặt cạnh τ giữa hai chế độ. Đây không phải cận trên: nó dựa trên một nửa số lần lặp nên thấp hơn độ ổn định của thứ hạng tính trên cả bộ, và trên luồng sinh hai chế độ dùng chung các lần sinh dữ liệu nên τ giữa hai chế độ có thể vượt nó. τ được tính trên mọi thuật toán, kể cả thuật toán có kết quả giống nhau ở mọi lần lặp; cột `n_varying` đếm số thuật toán có đổi. Chế độ không có lần lặp nào để so (một lần chạy cho mỗi ô, hoặc không thuật toán nào đổi giữa các lần lặp) được đếm ở cột `n_no_replicate`. Phép đọc này lấy trung bình trên mọi cách chia đôi các lần lặp, còn quy tắc `headroom` của `report --contrasts` chỉ dùng một cách chia, cố định từ trước theo thứ tự seed, vì ở đó hai nửa quyết định ô nào được đọc nên phải được đặt trước các lần chạy.

Bước `full_v2 report` còn ghi `all_windows.csv`: với mỗi (thuật toán, luồng, chế độ), ARI vùng chấm như mọi bảng vẫn đọc (bỏ các cửa sổ chỉ có một lớp thật) đặt cạnh ARI trên mọi cửa sổ có nhãn, và hiệu của hai số. Trên cửa sổ một lớp, ARI bằng 1 khi dự đoán cũng chỉ có một nhãn và bằng 0 nếu không, nên hiệu này cho biết các cửa sổ bị bỏ sẽ kéo số đọc đi bao nhiêu. Trong `report.md`, mục "Every labelled window" chỉ in các luồng có cửa sổ một lớp. Bộ đọc thư mục biến thể nhận cùng số đọc này qua `--metric lag_ari_all_win_tail_mean`, và khi đó ghi vào thư mục `variant_lag_ari_all_win_tail_mean/` cạnh thư mục `variant/` của phép đọc chính, không ghi đè lên nó.

Bước cuối ghi gói phát hành vào `conf_pipeline/out/release_v2/`:

    python -m conf_pipeline.release --plan conf_pipeline/campaigns/v2_all.json --into conf_pipeline/out/release_v2

- Gói gồm `MANIFEST.json` (mọi file với kích thước và SHA-256, commit của framework và River), danh sách gói
  Python, mã nguồn của cả hai repo (`git archive HEAD`), mọi file config (cả config gốc lẫn config dẫn xuất),
  kết quả và log của mọi thư mục của kế hoạch, mã băm dữ liệu, nhật ký của `runall`, `rebuild.sh` và `README.md`.
  Kết quả nằm ở `results/<đường dẫn dưới conf_pipeline/out>/`, nên bản preflight (`results/_preflight/full_v2/`)
  và bản thật (`results/full_v2/`) không đè nhau; thư mục của bước kiểm tra dữ liệu cũng có mặt nếu nó đã được ghi.
  Gói còn mang `data_check.json` (số đo của bước `precheck data of the real streams`) và
  `data_check_against_runs.json`: với từng luồng thật, mã băm mà các lần chạy ghi lại có trùng mã băm đo trước khi chạy hay không.
  Khi dựng xong, lệnh in một dòng `data check (...)` nêu tên những luồng có mã băm của lần chạy khác mã băm đo
  trước khi chạy, hoặc nói rằng mọi mã băm đều trùng, hoặc nói rằng không lần chạy nào trong gói đọc một luồng
  của phép kiểm ở đúng giới hạn điểm của nó (luồng nào không được lần chạy nào đọc ở giới hạn đó được nêu trong
  ngoặc), hoặc nói rằng file kiểm không có luồng nào. Một file `data_check.json` không đúng bố cục mà
  `conf_pipeline.data_check` ghi thì bị từ chối trước khi gói được ghi gì.
- Gói được ghi vào một thư mục ẩn cạnh đích rồi đổi tên ở cuối: lỗi giữa chừng không để lại gói dở. Gói chỉ ghi
  một lần, vào thư mục mới, mọi file chỉ đọc.
- Mã băm của `MANIFEST.json` được ghi ra ngoài gói, ở `conf_pipeline/out/release_v2.MANIFEST.sha256`, và in ra
  khi dựng xong. Giữ hoặc công bố mã băm đó riêng: chỉ nó bắt được trường hợp một file bị sửa cùng với manifest.
  Kiểm lại: `python -m conf_pipeline.release --verify conf_pipeline/out/release_v2` (hoặc thêm
  `--manifest-sha256 <mã băm đã công bố>`).
- Gói bị từ chối khi cây của framework hoặc của River có thay đổi chưa commit, hoặc khi một trong hai không phải
  repo git. Vì vậy phải commit ở việc 3 của mục 3, trước khi chạy toàn bộ. Phạm vi kiểm của framework là `benchmark/` và
  `conf_pipeline/`.
- Mỗi thư mục trong gói ghi `code_matches_release`: các lần chạy của nó có dùng đúng code của gói hay không, và
  `declared_matches_release`: campaign của nó có nêu đúng file khai báo nằm trong gói hay không. Các thư mục
  của pha `prelock` (preflight, mẫu lặp lại) được làm lại dưới mã đã khoá khi chạy toàn bộ (việc 4 và 5 của
  mục 3), nên chúng cũng ghi `true`. Hai thư mục của pha `probe` được tạo trước khi khoá, dưới mã và file khai
  báo của lúc đó, và không được làm lại, nên chúng ghi `false` ở cả hai mục: đó là đúng vai trò của chúng. Một
  thư mục khác ghi `false` nghĩa là nó được tạo dưới mã hoặc file khai báo khác với của gói; điều đó được ghi
  lại chứ không chặn.
- Gói chỉ được ghi vào một thư mục chưa có gì, và bước `release` chỉ chạy khi mọi bước đứng trước nó đã xong và đạt
  (dòng `[wait] release` ở mục 3; dòng đó nói thêm khi bước `release` còn phải đọc lại các thư mục của nó).
  Muốn dựng gói dù còn bước chưa xong hoặc không đạt thì gọi riêng nó bằng `--only release`: lệnh in một dòng
  `note:` nêu các bước đó rồi dựng gói từ những gì đang có. Gói dựng như vậy không được tính là xong (không mốc nào
  được ghi): khi các bước kia đã xong và đạt, lệnh thường chạy lại bước `release`, và vì `release_v2/` còn đó nên nó
  in `[fail] release`. Cũng vậy, khi mọi bước trước nó đã xong và đạt mà bước `release` hiện `reread` vì một thư mục
  nó đọc đã được làm lại, lệnh in `[reread] release` rồi `[fail] release`. Trong cả hai trường hợp, bước này
  được nêu tên ở dòng cuối chừng nào `conf_pipeline/out/release_v2/` còn đó. Muốn dựng lại gói thì dời thư
  mục đó đi, đổi tên file `conf_pipeline/out/release_v2.MANIFEST.sha256` theo nó (lần dựng sau ghi đè file
  này, và `--verify` của gói cũ tìm file mang tên của gói cũ), rồi chạy lại lệnh.
- Gói có cả log thành viên nên lớn bằng các thư mục kết quả cộng lại. Muốn bỏ log: `--logs none` (khi đó các
  bước đọc log thành viên trong `rebuild.sh` sẽ hỏng).
- `rebuild.sh` chép kết quả sang một thư mục làm việc cạnh gói (`<gói>.rebuilt/`) rồi chạy lại mọi bước đọc;
  bước nào hỏng được liệt kê ở cuối, các bước khác vẫn chạy. Không có gì được ghi vào trong gói. Cách giải nén mã
  nguồn và dựng River nằm trong `README.md` của gói.
- Đã thử ngày 13/11/2026 bằng `--out-dirs` trên các thư mục preflight: dựng, `--verify`, chạy `rebuild.sh` rồi
  `--verify` lại đều khớp. Chế độ `--plan` được kiểm bằng test, trên một kế hoạch có cả preflight lẫn bản thật.
