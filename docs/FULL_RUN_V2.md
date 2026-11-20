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

In 64 bước (16 bước preflight, 24 bước chạy, một lần đọc mốc k-means theo khối nguồn trước khi khoá, 12 phép đọc, 10 bước báo cáo và bước cuối là gói phát hành), bước nào đã xong và số job của từng giai đoạn. Không chạy gì.
Trong 16 bước preflight có 12 campaign thu nhỏ và bốn lần đọc thử: báo cáo so sánh trên bản thu nhỏ của
`e3_mechanism_v2` (`preflight e3 contrasts`), các so sánh chính đã khai báo trên bản thu nhỏ
của `e3_mechanism_v2` (`preflight primary contrasts`), phép đọc tương đương (`preflight equivalence`) và phép chọn
trên khối nguồn giữ riêng (`preflight held-out choice`) trên bản thu nhỏ của `full_v2`, hai bước sau (và báo cáo so sánh) nhận đúng các
tham số đã khai báo của bước thật. Cả bốn bước đều chặn, để phép đọc hỏng hay bị từ chối thì lộ ra trước khi khoá.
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

Chạy theo hai lượt, vì timeout phải được đặt từ số đo trước khi các campaign dài bắt đầu.

**Lượt 1: preflight và mẫu lặp lại** (vài chục phút):

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers N --execute \
        --only "$(python -c "import json;print(','.join(s['name'] for s in json.load(open('conf_pipeline/campaigns/v2_all.json'))['steps'] if s['name'].startswith(('preflight ','label reach','repeat '))))")"

- Preflight chạy mọi campaign ở dạng thu nhỏ (3 000 điểm, cửa sổ 300, một seed) và đòi mọi job thành công; riêng bản thu nhỏ của `e3_mechanism_v2` chạy hai seed (101 và 102), vì báo cáo so sánh của nó lọc các ô trên một nửa số seed rồi đọc trên nửa còn lại.
  Đã chạy trên máy phát triển ngày 12/11/2026: 11 bước đều qua.
- `repeat check` dừng nếu hai lần chạy của mẫu 12 job không khớp tuyệt đối.
- Bảng mốc k-means theo khối nguồn nằm ở `conf_pipeline/out/full_v2/report/exploratory/sources/sources.md`; ngưỡng `informative_source.min_ari` được chốt từ bảng này, vì nó không dùng kết quả của thủ tục nào.
- Sau lượt này: ước giờ bằng `cost`, đặt `timeout_s` trong `build_v2.OPERATIONAL` (đang là 48 giờ, giá trị tạm),
  chạy `python -m conf_pipeline.campaigns.build_v2`, rồi commit. **Từ đây không sửa code nữa** (xem mục 4).
  Trước lần commit này, mọi khoá còn liệt kê trong `placeholders` của `conf_pipeline/campaigns/declared_v2.json`
  phải đã được tác giả quyết định: sửa giá trị trong `build_v2.DECLARED`, làm rỗng danh sách `placeholders`, rồi
  sinh lại các file. Mỗi lần một campaign khởi động (chạy thử hay chạy thật), nó in ra các khoá còn chưa quyết
  định trong file đó, và từ chối chạy nếu file khai báo không còn đúng mã băm mà config của nó ghi.
- File `conf_pipeline/out/full_v2/label_reach.jsonl` chỉ được ghi một lần, ở lượt này. Nếu sau lượt 1 code dưới
  `benchmark/` hay `conf_pipeline/` thay đổi, hoặc thư mục `conf_pipeline/out/full_v2/` bị xoá, thì xoá file đó cùng
  hai marker của hai bước label reach (`label reach of the real streams` và `label reach by source block
  (pre-lock)`) trong `conf_pipeline/out/_runall/v2_all/done/`, để bước này đọc lại các luồng. Bước đó từ chối chạy
  tiếp một file đã đọc dưới `h`, giới hạn điểm hay cách chuẩn hoá khác; nó không tự phát hiện code đã đổi. Phép đọc
  `readings_declared sources` có khai báo in ra file và các lần chạy có cùng code hay không (`same code`,
  `DIFFERENT code` hoặc `not comparable`).

**Lượt 2: toàn bộ**, một lệnh:

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers N --execute

Các bước đã xong ở lượt 1 được bỏ qua. Thứ tự còn lại: `full_v2` giai đoạn chạy arm; hai phép đọc trên chính lần
chạy (thứ tự challenger, danh tính cụm); sweep; chạy lại reference; rồi các campaign kèm theo.

- Dừng giữa chừng: chạy lại đúng lệnh trên. Bước và job đã xong được bỏ qua.
- Mỗi giai đoạn in số job theo trạng thái (`ok 5800, timeout 60`). Giai đoạn không có job nào thành công thì
  dừng cả đợt.
- Tiến độ: `--status` (JSON), hoặc `python -m conf_pipeline.campaign --config X.json --stage S --status`.
- Nhật ký các bước: `conf_pipeline/out/_runall/v2_all/runall.jsonl`.

## 4. Hai quy tắc của campaign cần biết trước

- **Job lỗi hoặc quá thời gian không được chạy lại.** Chúng có dòng kết quả, được đếm vào trạng thái, và giai
  đoạn sau vẫn chạy. Campaign không có `--retry-failed`: một timeout là một kết quả của giao thức.
- **Resume đòi cây code không đổi.** `campaign` từ chối chạy tiếp một thư mục khi bất kỳ file `.py` nào dưới
  `benchmark/` hay `conf_pipeline/` đã đổi. Sửa code giữa đợt chạy nghĩa là phải chạy lại thư mục đó từ đầu,
  vì vậy mới có preflight.
- Bước `label reach of the real streams` chặn: cả 13 luồng thật đều là đầu vào của `full_v2`, nên thiếu dữ liệu phải lộ ra ở lượt 1. Bước chạy lại được: luồng nào đã có dòng `fold` trong file thì được bỏ qua.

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
- `readings_declared reference` trên `full_v2`: static reference của từng luồng thật được chọn trên các khối cửa sổ ở vị trí chẵn và đọc trên các khối ở vị trí lẻ (mỗi khối `static_reference.block_windows` cửa sổ, tính từ cửa sổ 22), có và không có các cấu hình lấy từ những lần chạy đã tune. Dưới hai cách dựng theo khối, mỗi chế độ được đọc trên đúng các khối dùng để đọc đó. Cách đọc đang có, là cách chọn và đọc trên cùng các cửa sổ, được ghi hai lần: một lần trên mọi cửa sổ của vùng chấm như các báo cáo khác (`current`), và một lần chỉ trên các khối dùng để đọc của những ô có static reference theo khối (`current_on_reporting_blocks`). Chỉ lần thứ hai mới đặt cạnh hai cách dựng theo khối được, vì nó đọc cùng cửa sổ và cùng ô; hiệu giữa nó và `blocked` chỉ còn do static reference và như nhau với mọi chế độ. Với thuật toán không dùng seed của mô hình, hiệu đó là phần static reference mất đi khi không được đọc ở chỗ nó được chọn. Với thuật toán có dùng seed của mô hình, hiệu đó còn gồm cả chênh lệch giữa lần chạy lại của cấu hình đang có và lần chạy của lượt quét, nên khác 0 ngay cả khi hai cách chọn cùng một cấu hình. `scaled_default` của thuật toán không có tham số khoảng cách đọc các cửa sổ của `default`, để mọi chế độ được đọc trên cùng các thuật toán. Luồng có vùng chấm quá ngắn được đếm và để ra ngoài. Luồng sinh không cần cách đọc này vì static reference của chúng được chọn trên một bản sinh riêng. Bảng ở `conf_pipeline/out/full_v2/report/readings_declared/reference/`. Trước khi khoá, bước chặn `preflight static reference on blocks` chạy phép đọc này trên bản thu nhỏ với khối một cửa sổ, vì vùng chấm của bản thu nhỏ chỉ dài năm cửa sổ.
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
- `readings_v2 variant` cho từng thư mục `fidelity_v2_*` đặt cạnh `full_v2`: mỗi lần chạy của thư mục biến thể được ghép với lần chạy cùng thuật toán, luồng, chế độ và seed của `full_v2`, và hiệu là thư mục biến thể trừ thư mục gốc. Cặp nào không khác nhau ở giá trị bị ghim, hoặc khác nhau ở một trường giao thức khác, được liệt kê trong `pairs.csv` kèm lý do và không vào trung bình nào; với `--strict`, bước báo lỗi khi không có cặp nào đọc được hoặc có cặp khác nhau ở trường khác. Bảng ở `conf_pipeline/out/fidelity_v2_*/report/readings_v2/variant/`. Trước khi khoá, bước chặn `preflight variant beside base` chạy phép đọc này trên hai bản thu nhỏ.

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

Mỗi so sánh còn được đọc trên tập con `headroom`: các ô (thuật toán, luồng) còn chỗ cho một cơ chế thể hiện, tức là những ô mà tune liên tục (`confstream`) hơn tune đoạn đầu (`frozen_prefix`) quá `headroom.gap` và không thủ tục nào trong các so sánh của báo cáo vượt `headroom.ceiling`. Hai thủ tục được so để chọn ô và thước đo dùng khi chọn (ARI ở phần đuôi, kể cả khi so sánh được đọc bằng NMI) cũng nằm trong file khai báo, ở `headroom.anchor` và `headroom.metric`, và hai giá trị này không phải giá trị tạm. Tập con này không phải bảng cùng tên mà bước `report` vẫn ghi ở `report/headroom.csv` (hàm `headroom_table`): bảng cũ cho biết mỗi chế độ đạt được bao nhiêu phần của mức tăng từ default lên cấu hình tĩnh tốt nhất (`oracle_static`, hoặc điểm tốt nhất của lượt quét khi chưa chạy lại), còn tập con mới được ghi ở `report/contrasts/headroom.csv` và `report/contrasts/headroom_cells.csv`. Với `headroom.split = crossfit` (giá trị tạm), mỗi nửa lần lặp lọc ô cho nửa kia, nhưng hai chiều đọc không bị trộn vào nhau trong một ô: mỗi chiều được tổng hợp riêng thành một tập con (`headroom_a`: ô do các vị trí chẵn chọn, đọc trên các vị trí lẻ; `headroom_b`: ngược lại), và `headroom` là trung bình của hai chiều (các cột `delta_a`, `delta_b`, `n_directions` trong `groups.csv`). Không lần lặp nào được đọc trên ô do chính nó chọn. Nếu các lần lặp của một ô là những lần rút độc lập thì mỗi chiều đọc hiệu trung bình trên các ô mà nửa lọc của nó cho qua mà không mang độ chệch của việc chọn; hai chiều đọc hai tập ô như vậy, và trung bình của chúng tính hai chiều ngang nhau dù số ô của hai chiều khác nhau. Khi một nửa không cho ô nào qua thì hàng `headroom` chỉ là số của chiều còn lại và cột `n_directions` ghi 1. Một ô chỉ được một nửa cho qua vẫn chỉ được đọc trên nửa kia. Khoảng tin cậy của nó rút lại các khối nguồn một lần cho cả hai chiều. Giá trị `cross` vẫn dùng được: nó gộp hai phần đọc ngay trong từng ô, nên một ô chỉ được một nửa cho qua được tính nặng ngang một ô được cả hai nửa cho qua, và con số gộp hơi thấp (một cách đọc thận trọng, không phải một cách đọc không chệch). Hai nửa là các vị trí chẵn và các vị trí lẻ của các seed lặp đã sắp xếp (seed của bộ tune trên luồng thật, lần sinh dữ liệu trên luồng sinh), nên chúng được cố định theo thứ tự seed trước mọi lần chạy chứ không theo một kết quả nào. Một cấu hình cố định chỉ chạy một lần thì đứng cạnh mọi lần lặp, nên nó nằm trong cả hai nửa. `headroom.csv` đếm số ô bị loại theo từng lý do, số ô được ít nhất một nửa cho qua, số ô được cả hai nửa cho qua (`n_eligible_every_half`) và số ô thực sự được đọc (`n_read`).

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
  repo git. Vì vậy phải commit trước lượt 2 (mục 3). Phạm vi kiểm của framework là `benchmark/` và
  `conf_pipeline/`.
- Mỗi thư mục trong gói ghi `code_matches_release`: các lần chạy của nó có dùng đúng code của gói hay không. Các
  thư mục của lượt 1 (preflight, mẫu lặp lại) sẽ ghi `false` nếu bạn commit lại sau lượt 1, ví dụ khi đổi
  timeout; điều đó được ghi lại chứ không chặn.
- Gói có cả log thành viên nên lớn bằng các thư mục kết quả cộng lại. Muốn bỏ log: `--logs none` (khi đó các
  bước đọc log thành viên trong `rebuild.sh` sẽ hỏng).
- `rebuild.sh` chép kết quả sang một thư mục làm việc cạnh gói (`<gói>.rebuilt/`) rồi chạy lại mọi bước đọc;
  bước nào hỏng được liệt kê ở cuối, các bước khác vẫn chạy. Không có gì được ghi vào trong gói. Cách giải nén mã
  nguồn và dựng River nằm trong `README.md` của gói.
- Đã thử ngày 13/11/2026 bằng `--out-dirs` trên các thư mục preflight: dựng, `--verify`, chạy `rebuild.sh` rồi
  `--verify` lại đều khớp. Chế độ `--plan` được kiểm bằng test, trên một kế hoạch có cả preflight lẫn bản thật.
