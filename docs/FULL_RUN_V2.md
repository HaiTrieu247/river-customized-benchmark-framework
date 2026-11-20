# Chạy full run v2

Spec: `docs/superpowers/specs/2026-11-12-full-run-v2-design.md`. Mọi thứ chạy trên một máy, bằng một lệnh.

## 1. Chuẩn bị

- Cài môi trường của repo (`.venv`) và River fork đúng commit.
- Dữ liệu: các luồng thật của `_common.REAL_FOLDS_V2`, gồm Rialto và Sensor (`benchmark/datasets/real/drift_streams.py`).
  Bước `label reach of the real streams` đọc cả 13 luồng này trước khi khoá (mốc k-means theo cửa sổ, dưới `h`, giới hạn điểm và cách chuẩn hoá của giao thức) và ghi `conf_pipeline/out/full_v2/label_reach.jsonl`; thiếu dữ liệu của luồng nào thì bước này dừng kế hoạch.
- Các file campaign được sinh từ `conf_pipeline/campaigns/build_v2.py`. Sửa giao thức thì sửa ở đó rồi chạy
  `python -m conf_pipeline.campaigns.build_v2`; test `tests/test_v2_campaign_files.py` kiểm file khớp bộ sinh.

## 2. Xem trước

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json

In 73 bước, mỗi bước thuộc một trong hai pha. Pha `prelock` có 26 bước: 12 giai đoạn của các campaign thu nhỏ (preflight), chín phép đọc chạy thử trên các bản thu nhỏ đó, hai bước đọc mốc k-means của các luồng thật, và mẫu lặp lại (hai lần chạy và một phép so). Pha `run` có 47 bước: 18 giai đoạn campaign, hai phép kiểm trên chính lần chạy của `full_v2`, 16 phép đọc, 10 bước báo cáo và gói phát hành. Lệnh in bước nào đã xong, bước nào đã cũ (`stale`: một bước của pha `prelock` được làm dưới mã khác với mã hiện tại, hoặc dưới một file khai báo hay một config campaign khác với file hiện có), bước nào phải chạy lại (`redo`: một bước lệnh của pha `prelock` mà một bước đứng trước nó đã được chạy lại sau nó) và số job còn thiếu của từng giai đoạn; nó không chạy gì. `--phase prelock` hoặc `--phase run` chỉ liệt kê một pha.

Chín phép đọc chạy thử đều chặn, để phép đọc hỏng hay bị từ chối thì lộ ra trước khi khoá. Trên bản thu nhỏ của `full_v2`: phép đọc tương đương, phép chọn trên khối nguồn giữ riêng, và phép đọc static reference theo khối hai lần (một lần với khối một cửa sổ để phần chọn thật sự chạy, một lần đúng như bước thật để đi qua phép kiểm với file khai báo). Trên bản thu nhỏ của `e3_mechanism_v2`: các so sánh chính đã khai báo và báo cáo so sánh. Trên bản thu nhỏ của cả ba campaign `fidelity_v2_*`: bộ đọc thư mục biến thể. Các bước kiểm giá trị với file khai báo nhận đúng danh sách đối số của bước thật, kể cả `--require-declared`: một thư mục không mang file khai báo bị từ chối, không được đọc mà không kiểm gì.
(Lệnh này ghi các config dẫn xuất vào `conf_pipeline/out/_runall/v2_all/configs/`.)

Số job (12/11/2026): `full_v2` 5 860, cộng sweep 9 207 điểm thiết kế và tối đa khoảng 7 560 incumbent, cộng
1 170 lần chạy lại reference; `e3_mechanism_v2` 7 290; `full_v2_prefix` 1 378; `fidelity_v2_birch_global5/20`
13 mỗi cái (chỉ arm default); `fidelity_v2_hpstream_init2000` 78; `signals_v2` 2 925; năm ngân sách
`budgets_v2_*` 3 645 mỗi cái; ba điểm dừng `freeze_v2_k10/k40/k60` 1 215, 1 080 và 990; `e8_factorial` 15 120.

Ngân sách thứ sáu, đúng ngân sách của giao thức (20 thành viên, 10 challenger), không được chạy lại: trên ba arm
của campaign ngân sách (online, frozen prefix, frozen prefix khớp ngân sách), các job của nó trùng hoàn toàn với
job của `e3_mechanism_v2`, cùng giao thức, seed và luồng. Phép đọc chất lượng theo chi phí lấy điểm đó từ thư
mục `e3_mechanism_v2`; `tests/test_v2_campaign_files.py` kiểm hai danh sách job vẫn trùng. Vì trục chi phí là
giờ tiến trình, `e3_mechanism_v2` và năm campaign ngân sách phải chạy trên cùng một loại máy.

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

Thứ tự gồm bốn việc. Việc 1 và 2 làm trước khi khoá mã, việc 3 và 4 làm sau đó.

**Việc 1: chạy pha `prelock`** (vài chục phút):

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers N --execute --phase prelock

- Preflight chạy mọi campaign ở dạng thu nhỏ (3 000 điểm, cửa sổ 300, một seed) và đòi mọi job thành công. Bản thu nhỏ của `e3_mechanism_v2` chạy hai seed (101 và 102) trên ba luồng: báo cáo so sánh của nó lọc các ô trên một nửa số seed rồi đọc trên nửa còn lại, và khoảng tin cậy của nó cần ba khối nguồn.
- `repeat check` dừng nếu hai lần chạy của mẫu 12 job không khớp tuyệt đối.
- Bảng mốc k-means theo khối nguồn nằm ở `conf_pipeline/out/full_v2/report/exploratory/sources/sources.md`.

**Việc 2: chốt các giá trị còn tạm, rồi khoá.** Từ kết quả của việc 1:

- đặt `timeout_s` trong `build_v2.OPERATIONAL` theo giờ đo được (`python -m conf_pipeline.cost`; hiện là 48 giờ, giá trị tạm);
- quyết định mọi giá trị còn liệt kê trong `placeholders` của `conf_pipeline/campaigns/declared_v2.json`: sửa giá trị trong `build_v2.DECLARED` và làm rỗng danh sách `placeholders`. Ngưỡng `informative_source.min_ari` được chốt từ bảng mốc k-means, vì bảng đó không dùng kết quả của thủ tục nào;
- chạy `python -m conf_pipeline.campaigns.build_v2`, rồi commit. **Từ đây không sửa code nữa** (xem mục 4).
- Khi danh sách `placeholders` đã rỗng, mười phép kiểm trong `tests/test_v2_campaign_files.py` và `tests/test_conf_campaign.py` báo hỏng: chúng kiểm rằng một giá trị vẫn còn nằm trong danh sách, và sẽ được viết lại ở một kế hoạch sau. Phép kiểm cần qua trong ngày khoá là `test_the_files_on_disk_are_what_the_builder_writes`, nằm trong file thứ nhất: nó xác nhận các file trên đĩa đúng là thứ `build_v2.py` sinh ra.

Chừng nào danh sách `placeholders` chưa rỗng, lệnh `--execute` dừng ở bước đầu tiên của pha `run` và in ra các giá trị còn thiếu; chỉ pha `prelock` chạy được.

**Việc 3: pha `prelock` được làm lại dưới mã đã khoá.** Việc 2 sửa `build_v2.py`, mà dấu vân tay của mã được tính từ nội dung mọi file `.py` dưới `benchmark/` và `conf_pipeline/` và của River, kể cả một file `.py` mới chưa được git theo dõi (riêng việc sinh lại các file JSON thì không đổi nó), nên mọi thứ pha `prelock` đã ghi đều thuộc mã cũ. Một bước của pha `prelock` còn trả lời cho file khai báo: mốc của một bước lệnh ghi mã băm của `declared_v2.json`, còn manifest của một campaign thu nhỏ ghi mã băm config của nó, mà config nêu file khai báo bằng mã băm. Vì vậy, sau một lần sinh lại, kết quả nào được tạo dưới file khai báo cũ hoặc dưới config cũ cũng thành cũ và được làm lại, kể cả khi không file `.py` nào đổi thêm. Không cần xoá gì bằng tay: lệnh ở việc 4 tự làm các điều sau, và không xoá file nào.

- Bước lệnh của pha `prelock` có mốc ghi dấu vân tay của mã cũ, hoặc mã băm của một file khai báo khác, thì được coi là chưa xong và chạy lại.
- Thư mục của một campaign thu nhỏ hoặc của mẫu lặp lại được tạo dưới mã cũ, hoặc dưới một config khác, thì được đổi tên thành `<tên>.stale-<tám ký tự đầu của dấu vân tay mã mà nó được tạo dưới>`, rồi campaign chạy lại từ đầu trong thư mục mới. Các thư mục campaign nằm trong `conf_pipeline/out/_preflight/` có từ ngày 12/11/2026 cũng được xử lý như vậy; một thư mục không có manifest thì không bị đổi tên, và manifest nào không ghi mã, hoặc không ghi mã băm config, thì không được so ở phần đó.
- File `conf_pipeline/out/full_v2/label_reach.jsonl` do mã cũ ghi được đổi tên thành `label_reach.<tám ký tự>.jsonl` và cả 13 luồng được đọc lại, để file mốc mang đúng mã của các lần chạy sau nó. Bước này gọi `label_reach` với `--fresh-on-code-change`; nó vẫn từ chối chạy tiếp một file đã đọc dưới `h`, giới hạn điểm hay cách chuẩn hoá khác.
- Các bước của pha `prelock` đứng sau thứ chúng đọc. Vì vậy mỗi khi một bước của pha này được chạy, mốc của các bước lệnh thuộc pha này đứng sau nó trong kế hoạch được đánh dấu `redo` và các bước đó chạy lại. Nhờ vậy một phép đọc chạy thử không được tính là xong trên một thư mục mà `runall` đã làm lại sau lần đọc đó, kể cả khi nó từng được chạy riêng bằng `--only`. Mốc không thấy những gì được làm ngoài `runall`: một thư mục được làm lại bằng cách gọi thẳng `conf_pipeline.campaign`, hay một lần chạy `label_reach` bằng tay, không đánh dấu gì.

**Việc 4: chạy toàn bộ**, một lệnh:

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers N --execute

Lệnh làm lại pha `prelock` như việc 3 mô tả, rồi tới pha `run`: `full_v2` giai đoạn chạy arm; hai phép kiểm trên chính lần chạy (thứ tự challenger, danh tính cụm); sweep; chạy lại reference; rồi các campaign kèm theo, các phép đọc, các báo cáo và gói phát hành.

- Dừng giữa chừng: chạy lại đúng lệnh trên. Bước và job đã xong được bỏ qua.
- Nếu mã đổi sau khi pha `run` đã bắt đầu (một bước của pha này đã để lại kết quả), lệnh trên không tự làm lại pha `prelock` nữa: nó dừng ở bước `prelock` đầu tiên đã cũ, không đổi tên gì, và in ra hai cách đi tiếp. `--phase prelock` làm lại pha này dưới mã hiện tại (kể cả đọc lại file mốc k-means nằm trong thư mục của `full_v2`); `--phase run` chỉ chạy tiếp pha `run`, và các campaign tự từ chối chạy tiếp nếu mã của chúng đã đổi (mục 4).
- Mỗi giai đoạn in số job theo trạng thái (`ok 5800, timeout 60`). Giai đoạn không có job nào thành công thì dừng cả đợt.
- Tiến độ: `--status` (JSON), hoặc `python -m conf_pipeline.campaign --config X.json --stage S --status`.
- Nhật ký các bước: `conf_pipeline/out/_runall/v2_all/runall.jsonl`.

## 4. Hai quy tắc của campaign cần biết trước

- **Job lỗi hoặc quá thời gian không được chạy lại.** Chúng có dòng kết quả, được đếm vào trạng thái, và giai
  đoạn sau vẫn chạy. Campaign không có `--retry-failed`: một timeout là một kết quả của giao thức.
- **Resume đòi cây code không đổi.** `campaign` từ chối chạy tiếp một thư mục khi bất kỳ file `.py` nào dưới
  `benchmark/` hay `conf_pipeline/` đã đổi. Sửa code giữa đợt chạy nghĩa là phải chạy lại thư mục đó từ đầu,
  vì vậy mới có preflight. Một file `.py` mới đặt vào hai thư mục đó cũng làm đổi dấu vân tay của mã, dù
  chưa được git theo dõi: trong những tuần chạy, đừng để script nháp ở đó.
- **Mốc của một bước lệnh không theo dõi thư mục mà bước đó đọc.** Ai tự tay dời một thư mục của pha `run` đi
  để chạy lại campaign của nó từ đầu thì cũng phải dời các mốc, trong `conf_pipeline/out/_runall/v2_all/done/`,
  của những bước lệnh đã đọc thư mục đó. Với `full_v2` còn phải dời mốc của hai bước label reach, vì file
  `label_reach.jsonl` nằm trong thư mục ấy. Nếu không, các bước đó được bỏ qua như đã xong trên một thư mục không còn kết
  quả của chúng.
- Bước `label reach of the real streams` chặn: cả 13 luồng thật đều là đầu vào của `full_v2`, nên thiếu dữ liệu phải lộ ra ở pha `prelock`. Bước chạy lại được: luồng nào đã có dòng `fold` trong file thì được bỏ qua.

## 5. Những gì chưa nằm trong kế hoạch chạy

- Lịch lấy mẫu không phụ thuộc horizon (`lam` cố định): chưa có giá trị `lam` được chốt.
- BIRCH có pha toàn cục chỉ chạy arm default: pha này phân cụm lại ở mỗi lần dự đoán (khoảng 0,25 giây mỗi
  điểm), nên một arm online 20 thành viên không chạy xong trong timeout.
- Các campaign kèm theo không có static reference riêng: `sweep` chưa nhận prefix scaling và pin, và các so sánh
  của chúng không dùng reference.

Ngưỡng tương đương (0,05 theo ARI và 0,25 trên thang của khối nguồn) không còn nằm ngoài kế hoạch: nó nằm trong file
khai báo, bước `full_v2 equivalence` nhận đúng các giá trị đó và phép đọc từ chối giá trị khác, trừ khi gọi với
`--exploratory`.

## 6. Các phép đọc ở cuối kế hoạch

Mười sáu bước đọc sau các campaign chỉ đọc kết quả, không chặn, và chạy lại được:

- `readings_declared sources` trên `full_v2`: theo quy tắc `informative_source` của file khai báo, mốc k-means của từng luồng thật, giá trị của từng khối nguồn và số khối đạt ngưỡng. Khối có luồng chưa đọc được ghi là chưa đủ, không tính là đạt hay không đạt.
- `readings_declared reference` trên `full_v2`: static reference của từng luồng thật được chọn trên các khối cửa sổ ở vị trí chẵn và đọc trên các khối ở vị trí lẻ (mỗi khối `static_reference.block_windows` cửa sổ, tính từ cửa sổ 22), có và không có các cấu hình lấy từ những lần chạy đã tune. Dưới hai cách dựng theo khối, mỗi chế độ được đọc trên đúng các khối dùng để đọc đó. Cách đọc đang có, là cách chọn và đọc trên cùng các cửa sổ, được ghi hai lần: một lần trên mọi cửa sổ của vùng chấm như các báo cáo khác (`current`), và một lần chỉ trên các khối dùng để đọc của những ô có static reference theo khối (`current_on_reporting_blocks`). Chỉ lần thứ hai mới đặt cạnh hai cách dựng theo khối được, vì nó đọc cùng cửa sổ và cùng ô; hiệu giữa nó và `blocked` chỉ còn do static reference và như nhau với mọi chế độ. Với thuật toán không dùng seed của mô hình, hiệu đó là phần static reference mất đi khi không được đọc ở chỗ nó được chọn. Với thuật toán có dùng seed của mô hình, hiệu đó còn gồm cả chênh lệch giữa lần chạy lại của cấu hình đang có và lần chạy của lượt quét, nên khác 0 ngay cả khi hai cách chọn cùng một cấu hình. `scaled_default` của thuật toán không có tham số khoảng cách đọc các cửa sổ của `default`, để mọi chế độ được đọc trên cùng các thuật toán. Luồng có vùng chấm quá ngắn được đếm và để ra ngoài. Luồng sinh không cần cách đọc này vì static reference của chúng được chọn trên một bản sinh riêng. Bảng ở `conf_pipeline/out/full_v2/report/readings_declared/reference/`. Trước khi khoá, bước chặn `preflight static reference on blocks` chạy phép đọc này trên bản thu nhỏ với khối một cửa sổ, vì vùng chấm của bản thu nhỏ chỉ dài năm cửa sổ. Bảng `reference.csv` còn có cột `selection_cost`: số đọc của chính lượt quét, trên các khối dùng để đọc, cho cấu hình mà static reference đang có, trừ đi số đọc của cấu hình được chọn theo khối. Cả hai số lấy từ các lần chạy của lượt quét trên cùng cửa sổ, nên hiệu này không lẫn chênh lệch giữa lần chạy lại và lần chạy của lượt quét; nó bằng 0 ở những ô mà hai cách chọn cùng một cấu hình, và `selection.csv` lấy trung bình của nó theo nhóm luồng.
- `followup survivors`, `lagged-validity`, `equivalence` (đọc theo ARI với ngưỡng 0,05 và trên thang của từng khối nguồn với ngưỡng tương đối đã khai báo; khối mà các thuật toán gần bằng nhau không có thang và được đếm riêng) và `recovery` trên `full_v2`;
- `followup prefix-identity` trên `e3_mechanism_v2`: các nhánh có thật sự chung prefix với arm online không;
- `readings_v2 replay`: online, phát lại bằng nhãn và static reference trên cùng tập cửa sổ; `shadow_gain` là
  phần phát lại được thêm khi tập ứng viên gồm cả các thành viên đã bị loại;
- `readings_v2 scaling`: mỗi nguồn thật đọc theo ba cách (không scale, thống kê của cửa sổ đầu, scaler theo
  cửa sổ);
- `readings_v2 criterion`: tiêu chí được chọn trên các khối nguồn khác rồi đọc trên khối giữ riêng;
- `readings_v2 factors`: mức tăng online so với frozen ở từng mức của từng yếu tố thiết kế, và trên đối chứng tĩnh;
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

Mười bước tiếp theo dựng các bảng và hình mà bài đọc: `report` (bảng chính, contrast, độ nhạy theo scaling),
`analyze`, `robustness`, `selection` (cả chọn trên khối nguồn giữ riêng), dữ liệu hình 1 (`followup figure`),
contrast của campaign cơ chế, và đường chất lượng theo chi phí của sáu ngân sách
(`readings_v2 budgets`; ngân sách của giao thức đọc từ `e3_mechanism_v2`, bảng và hình ở
`conf_pipeline/out/e3_mechanism_v2/report/readings_v2/budgets/`).

Báo cáo contrast (`report --contrasts`, trên `full_v2` và `e3_mechanism_v2`) nay ghi thêm, cho từng cặp (thuật
toán, luồng), sai số chuẩn của hiệu ghép cặp qua các lần lặp và một kết luận (`above`, `below`, `undecided`, hoặc
`no replicate`), hiệu ứng của từng thuật toán và giá trị gộp khi bỏ từng thuật toán ra. Bước `analyze` ghi thêm
`paired_win_tie_loss_<arm>.csv`: thắng, hoà, thua so với default đọc trên chính các hiệu ghép cặp, bên cạnh bảng
theo dải nhiễu seed cũ. Mức của khoảng Student trong cả ba phép đọc này (và trong phép đọc tương đương) là
`replicates.level` của file khai báo, kế hoạch truyền nó qua `--level`.

Mỗi so sánh, trừ `scaled_default-default`, còn được đọc trên tập con `headroom`: các ô (thuật toán, luồng) còn chỗ cho một cơ chế thể hiện, tức là những ô mà tune liên tục (`confstream`) hơn tune đoạn đầu (`frozen_prefix`) quá `headroom.gap` và không thủ tục nào trong các so sánh của báo cáo vượt `headroom.ceiling`. Hai thủ tục được so để chọn ô và thước đo dùng khi chọn (ARI ở phần đuôi, kể cả khi so sánh được đọc bằng NMI) cũng nằm trong file khai báo, ở `headroom.anchor` và `headroom.metric`, và hai giá trị này không phải giá trị tạm. Tập con này không phải bảng cùng tên mà bước `report` vẫn ghi ở `report/headroom.csv` (hàm `headroom_table`): bảng cũ cho biết mỗi chế độ đạt được bao nhiêu phần của mức tăng từ default lên cấu hình tĩnh tốt nhất (`oracle_static`, hoặc điểm tốt nhất của lượt quét khi chưa chạy lại), còn tập con mới được ghi ở `report/contrasts/headroom.csv` và `report/contrasts/headroom_cells.csv`. Với `headroom.split = crossfit` (giá trị tạm), mỗi nửa lần lặp lọc ô cho nửa kia, nhưng hai chiều đọc không bị trộn vào nhau trong một ô: mỗi chiều được tổng hợp riêng thành một tập con (`headroom_a`: ô do các vị trí chẵn chọn, đọc trên các vị trí lẻ; `headroom_b`: ngược lại), và `headroom` là trung bình của hai chiều (các cột `delta_a`, `delta_b`, `n_directions` trong `groups.csv`). Không lần lặp nào được đọc trên ô do chính nó chọn. Nếu các lần lặp của một ô là những lần rút độc lập thì mỗi chiều đọc hiệu trung bình trên các ô mà nửa lọc của nó cho qua mà không mang độ chệch của việc chọn; hai chiều đọc hai tập ô như vậy, và trung bình của chúng tính hai chiều ngang nhau dù số ô của hai chiều khác nhau. Khi một nửa không cho ô nào qua thì hàng `headroom` chỉ là số của chiều còn lại và cột `n_directions` ghi 1. Một ô chỉ được một nửa cho qua vẫn chỉ được đọc trên nửa kia. Khoảng tin cậy của nó rút lại các khối nguồn một lần cho cả hai chiều. Giá trị `cross` vẫn dùng được: nó gộp hai phần đọc ngay trong từng ô, nên một ô chỉ được một nửa cho qua được tính nặng ngang một ô được cả hai nửa cho qua, và trên so sánh dùng để chọn ô (`confstream` trừ `frozen_prefix`) con số gộp hơi thấp (ở đó nó là một cách đọc thận trọng, không phải một cách đọc không chệch); trên các so sánh khác nó có thể lệch về phía nào cũng được. Hai nửa là các vị trí chẵn và các vị trí lẻ của các seed lặp đã sắp xếp (seed của bộ tune trên luồng thật, lần sinh dữ liệu trên luồng sinh), nên chúng được cố định theo thứ tự seed trước mọi lần chạy chứ không theo một kết quả nào. Một cấu hình cố định chỉ chạy một lần thì đứng cạnh mọi lần lặp, nên nó nằm trong cả hai nửa. `headroom.csv` đếm số ô bị loại theo từng lý do, số ô được ít nhất một nửa cho qua, số ô được cả hai nửa cho qua (`n_eligible_every_half`) và số ô thực sự được đọc (`n_read`).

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
- Gói được ghi vào một thư mục ẩn cạnh đích rồi đổi tên ở cuối: lỗi giữa chừng không để lại gói dở. Gói chỉ ghi
  một lần, vào thư mục mới, mọi file chỉ đọc.
- Mã băm của `MANIFEST.json` được ghi ra ngoài gói, ở `conf_pipeline/out/release_v2.MANIFEST.sha256`, và in ra
  khi dựng xong. Giữ hoặc công bố mã băm đó riêng: chỉ nó bắt được trường hợp một file bị sửa cùng với manifest.
  Kiểm lại: `python -m conf_pipeline.release --verify conf_pipeline/out/release_v2` (hoặc thêm
  `--manifest-sha256 <mã băm đã công bố>`).
- Gói bị từ chối khi cây của framework hoặc của River có thay đổi chưa commit, hoặc khi một trong hai không phải
  repo git. Vì vậy phải commit ở việc 2 của mục 3, trước khi chạy toàn bộ. Phạm vi kiểm của framework là `benchmark/` và
  `conf_pipeline/`.
- Mỗi thư mục trong gói ghi `code_matches_release`: các lần chạy của nó có dùng đúng code của gói hay không. Các
  thư mục của pha `prelock` (preflight, mẫu lặp lại) được làm lại dưới mã đã khoá khi chạy toàn bộ (việc 3 và 4
  của mục 3), nên chúng cũng ghi `true`. Một thư mục ghi `false` nghĩa là nó được tạo dưới mã khác với mã của
  gói; điều đó được ghi lại chứ không chặn.
- Gói có cả log thành viên nên lớn bằng các thư mục kết quả cộng lại. Muốn bỏ log: `--logs none` (khi đó các
  bước đọc log thành viên trong `rebuild.sh` sẽ hỏng).
- `rebuild.sh` chép kết quả sang một thư mục làm việc cạnh gói (`<gói>.rebuilt/`) rồi chạy lại mọi bước đọc;
  bước nào hỏng được liệt kê ở cuối, các bước khác vẫn chạy. Không có gì được ghi vào trong gói. Cách giải nén mã
  nguồn và dựng River nằm trong `README.md` của gói.
- Đã thử ngày 13/11/2026 bằng `--out-dirs` trên các thư mục preflight: dựng, `--verify`, chạy `rebuild.sh` rồi
  `--verify` lại đều khớp. Chế độ `--plan` được kiểm bằng test, trên một kế hoạch có cả preflight lẫn bản thật.
