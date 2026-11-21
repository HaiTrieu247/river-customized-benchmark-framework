# Trước khi khoá, kế hoạch 4b/7: lược đồ campaign, hai phép đo trước khi khoá và thứ tự chạy

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Làm xong phần của hàng 4 trong bản thiết kế mà kế hoạch 4 để lại vì cần tác giả quyết định, cùng những việc lượt rà của kế hoạch 4 chuyển sang: (1) trạng thái của campaign nói rõ điều kiện nào còn mở và điều kiện nào đã đóng bằng gì; (2) các thủ tục cơ chế chạy trên một phần cân bằng của luồng nhân tố, `frozen_reinit` chạy trong campaign cơ chế, và đối chứng tĩnh được đọc như luồng drift; (3) file campaign và dữ liệu thật được kiểm trước khi bất cứ thứ gì chạy; (4) timeout và hai ngưỡng dư địa được chốt từ hai phép đo chạy một lần trước khi khoá; (5) mỗi phép đọc đứng ngay sau campaign của nó và mốc của nó trả lời cho thư mục nó đã đọc; (6) bảng chất lượng theo chi phí ghi máy đã chạy; (7) runbook theo đúng tất cả những điều trên.

**Architecture:** Một module mới (`conf_pipeline/data_check.py`); mọi thứ khác là sửa trong các module đang có. `campaign` nhận hai khoá config mới (`closed_conditions`, và `arms` của một nhóm). `runall` có pha thứ ba (`probe`) và ba quy tắc mới cho mốc (mốc của một phép đọc trả lời cho thư mục nó đọc; bước `prelock` trả lời cho cả các gói đã cài; một bước `always` chạy ở đầu mọi lần `--execute`). `build_v2` sinh thêm hai campaign đo, nhóm cơ chế của `e8_factorial`, mười bước mới, và sắp lại thứ tự của pha `run`. Kế hoạch chạy đi từ 73 bước lên 83 bước. Mọi thay đổi của kế hoạch chạy đi qua `build_v2.py`.

**Tech Stack:** Python 3 (venv của repo), pytest, numpy, pandas, scipy (đã có trong venv).

**Spec:** `docs/superpowers/specs/2026-11-19-prelock-design.md` (hàng 4b của bảng kế hoạch: việc J, việc N, phần còn lại của việc A, và các việc lượt rà của kế hoạch 4 chuyển sang), phần "Sửa sau các lượt rà" ở cuối kế hoạch 4, và lời của tác giả ngày 21/11/2026 (bảng "Các quyết định" dưới đây). Kế hoạch 1, 2, 3, 3b và 4 đã vào repo (`e01d8b8`, `b2df472`, `c141be6`, `a2f1f24`, `235f6d0`). Kế hoạch này viết trên commit `235f6d0`.

## Các quyết định mà kế hoạch này dựa vào

Ngày 21/11/2026 tôi đưa tác giả danh sách 13 quyết định, mỗi mục kèm đề xuất. Tác giả trả lời: dùng các giá trị được đề xuất; với những mục chưa có đề xuất thì xét đóng góp của mục đó cho bài rồi tự lên phương án, miễn đủ yêu cầu của một bài nộp hội nghị hạng A/A*. Bảng dưới ghi từng quyết định và ai chốt.

| # | Quyết định | Giá trị | Ai chốt |
|---|---|---|---|
| 1 | Phần luồng nhân tố chạy thêm thủ tục cơ chế | Tám luồng thay đổi đột ngột (bốn kiểu thay đổi, độ khó `overlap` và `imbalance`) và hai đối chứng tĩnh cùng độ khó; ba thủ tục `frozen_ensemble`, `portfolio_renewal`, `random_after_prefix` | Tác giả, theo đề xuất |
| 2 | Số bản sinh của nhóm đó | 10 | Tác giả, theo đề xuất |
| 3 | CluStream trong nhóm đó | Có | Tác giả, theo đề xuất |
| 4 | `frozen_reinit` trong `e3_mechanism_v2` | Có | Tác giả, theo đề xuất |
| 5 | Campaign thăm dò dư địa | Có, trước khi khoá, trên bản sinh dùng để chọn (data seed 1000) | Tác giả, theo đề xuất |
| 6 | Điều kiện "chưa kiểm lặp lại giữa hai máy" | Đóng bằng quyết định; bài nêu đây là một giới hạn | Tác giả, theo đề xuất |
| 7 | Điều kiện "chưa chạy thử trên luồng thật" | Đóng bằng bằng chứng: mẫu lặp lại của kế hoạch chạy, nay mang đủ giao thức của `full_v2` trừ giới hạn số điểm | Tôi, theo uỷ quyền |
| 8 | Điều kiện "timeout là ước tính" | Còn mở cho tới khi tác giả ghi số đo vào `build_v2.TIMEOUT_MEASUREMENT` | Theo đề xuất |
| 9 | Timeout | Đo trước khi khoá: 18 job đủ độ dài trên KDD99. Timeout đề xuất bằng 3 lần job dài nhất đã đo, làm tròn lên một giờ; hệ số 3 (`TIMEOUT_FACTOR`) thuộc quyền tác giả | Đo trước: tác giả. Hệ số và nội dung phép đo: tôi, theo uỷ quyền |
| 10 | Timeout của bản thu nhỏ | 3 600 giây | Tác giả, theo đề xuất |
| 11 | Chuẩn hoá của sáu đối chứng tĩnh | Toạ độ gốc, như các luồng drift | Tác giả, theo đề xuất |
| 12 | Thứ tự campaign | Như bản thiết kế. `partition identity on the run` không chặn; thay vào đó cả hai phép kiểm của lần chạy chính được thử, có chặn, trên bản thu nhỏ | Thứ tự: tác giả. Phép kiểm: tôi, theo uỷ quyền |
| 13 | Đổi gói đã cài làm cũ pha `prelock` | Có | Tác giả, theo đề xuất |

Về mục 7, 9 và 12, là ba mục tôi tự chốt:

- **Mục 7.** Điều kiện này là thứ đứng giữa các lần chạy và trạng thái "đủ điều kiện xác nhận cho bài". Bộ sinh đã mô tả mẫu lặp lại là "repeatability sample and pre-lock smoke ... at the protocol's h, E and C" trên Covertype: nó chính là lần chạy thử mà điều kiện đòi. Kế hoạch cho nó thêm hai khoá giao thức mà `full_v2` có (`shadow_size`, `snapshot_eval`), cho phép so đọc cả log của các mô hình bị loại, và viết lại câu của điều kiện để nó đúng với mọi campaign đóng nó.
- **Mục 9.** Một timeout là một quy tắc kiểm duyệt của giao thức: job quá thời gian được ghi lại và không chạy lại. Một bài hạng A/A* phải nêu giá trị đó, dùng một giá trị cho mọi job, và chọn nó từ một số đo có trước các lần chạy chứ không từ kết quả. Hệ số 3 bù cho các thủ tục và luồng không được đo và cho tải của một máy đầy worker.
- **Mục 12.** `identity_audit --read-run` không có tiêu chí đạt hay không đạt: nó ghi các bảng mô tả và luôn thoát với mã 0. Cho nó chặn thì chỉ chặn được một lần hỏng. Đóng góp của nó cho bài là bảng mô tả ở phần phép đo, nên điều cần là nó không hỏng sau campaign dài nhất; một lần thử có chặn trên bản thu nhỏ trước khi khoá làm đúng việc đó.

## Global Constraints

- Không sửa cây `river/` (`AGENTS.md`).
- File campaign là file sinh: sửa `conf_pipeline/campaigns/build_v2.py` rồi chạy `.venv/bin/python -m conf_pipeline.campaigns.build_v2`; không sửa tay file JSON.
- Mọi giá trị là quyết định nghiên cứu mà tác giả chưa chốt là giá trị tạm, phải có tên trong `DECLARED["placeholders"]`. Kế hoạch này không thêm giá trị tạm nào vào file khai báo; nó thêm hai chỗ tác giả sẽ điền trong `build_v2.py` (`TIMEOUT_MEASUREMENT`, và `TIMEOUT_FACTOR` nếu tác giả muốn đổi).
- Hành vi mặc định của các bộ đọc đang có không đổi: tham số mới có mặc định giữ kết quả cũ, bảng và cột mới được ghi cạnh cái cũ. Các chỗ đổi có chủ ý đều nêu ở task của chúng: trạng thái của campaign (Task 1); số job và cách chuẩn hoá đối chứng của `e8_factorial`, số job của `e3_mechanism_v2`, bảng độ phủ và bảng chi phí của `report --contrasts` (Task 2); thứ tự của pha `run` (Task 5); điều kiện để một bước lệnh được coi là xong (Task 6); ba cột mới của bảng chất lượng theo chi phí (Task 7).
- Không lệnh nào trong kế hoạch này xoá file: thứ gì đã cũ thì được đổi tên và để lại.
- Mọi chỉ dẫn sửa đều nằm TRONG một hàm hoặc một danh sách: khi thay một khối thì giữ nguyên mọi thứ kế hoạch không nhắc tới, nhất là dòng `if __name__ == "__main__":` ở cuối module.
- Mỗi đoạn "thay … bằng …" dưới đây chép nguyên văn từ mã đã chạy thử; đoạn cũ xuất hiện đúng một lần trong file ở thời điểm thay, trừ chỗ kế hoạch nói rõ số lần. Thay đúng phần chữ nằm giữa hai dòng rào của khung mã, không thêm bớt dòng trống hay khoảng trắng quanh nó. Nếu không tìm thấy đoạn cũ đúng số lần thì dừng và báo, không tự sửa theo ý mình.
- "Thêm vào cuối" một file test nghĩa là: để hai dòng trống sau dòng cuối của file rồi dán đoạn mới, và file kết thúc bằng đúng một dấu xuống dòng.
- Phép đọc mới hoặc cờ mới của một lệnh mà kế hoạch chạy gọi thì có test đi qua dòng lệnh (`main([...])`), và module hay lệnh con mới có ít nhất một test chạy qua `subprocess`.
- Chạy test bằng `PYTHONHASHSEED=0 .venv/bin/python -m pytest` từ gốc repo. Không chạy vòng chờ nền kiểu `while pgrep -f pytest`.
- KHÔNG BAO GIỜ chạy `python -m conf_pipeline.runall --execute` trên `conf_pipeline/campaigns/v2_all.json` trong repo, và không chạy `python -m conf_pipeline.label_reach` vào `conf_pipeline/out/`: cả hai đổi tên những thứ chúng thấy là đã cũ, và `conf_pipeline/out/` là kết quả của tác giả. Lệnh xem trước (không có `--execute`) thì được.
- Docstring và chú thích trong code viết bằng tiếng Anh. Đoạn của `docs/FULL_RUN_V2.md` viết bằng tiếng Việt, văn xuôi, câu đủ thành phần.
- Không commit, không stage, không stash: tác giả tự commit. Bước cuối của mỗi task chỉ ghi câu commit gợi ý vào báo cáo.

## Định nghĩa dùng trong kế hoạch này

- **Điều kiện của campaign:** một điều kiện chung cho cả campaign (`campaign.OPEN_CONDITIONS`) mà chừng nào còn mở thì manifest ghi `paper_confirmation: not eligible`. Một config đóng nó bằng `decision` (một quyết định của tác giả) hoặc `evidence` (một bằng chứng mà kế hoạch chạy tạo ra).
- **Luồng cơ chế:** mười luồng của `e8_factorial` chạy cả sáu thủ tục (`build_v2.e8_mechanism_folds()`).
- **Pha `prelock`:** các bước rẻ chạy trước khi khoá mã để tìm lỗi; chúng được làm lại khi mã, các gói đã cài, file khai báo hay config của chúng đổi. **Pha `probe`:** hai phép đo phục vụ một quyết định của tác giả; chúng chạy một lần và không bao giờ được làm lại. **Pha `run`:** mọi bước còn lại.
- **Bản sinh dùng để chọn:** bản dữ liệu sinh với data seed 1000 (`_common.SELECTION_DATA_SEED`). Mười bản đánh giá là data seed 1001 đến 1010.
- **Danh tính của một thư mục:** thời điểm của sự kiện đầu tiên trong lịch sử của manifest campaign. Nó giữ nguyên qua các giai đoạn của cùng một thư mục và qua một lần chạy tiếp, và đổi khi thư mục được làm lại.
- **Đọc lại (`reread`):** trạng thái của một bước lệnh thuộc pha `probe` hay `run` mà mốc của nó không còn khớp danh tính của các thư mục nó đọc; bước đó chạy lại, không có gì bị đổi tên.

## Dữ kiện đã kiểm trước khi viết (21/11/2026)

- Cả tám task đã được dựng thử trên các bản sao của repo (ở thư mục tạm, không đụng cây làm việc). Sau đó chính VĂN BẢN của kế hoạch này được áp, theo đúng thứ tự task, lên một bản sao mới của cây ở commit `235f6d0`, và trạng thái cuối trùng từng byte với bản đã thử. Trên bản đã thử, các file test nêu ở bước "Chạy lại" của từng task đều qua ngay sau task đó, và cả bộ test cho 2 630 test qua, không test nào hỏng (trước kế hoạch này là 2 552). Bản sao không có thư mục `conf_pipeline/out/`, nên bước cuối của Task 8 vẫn phải chạy cả bộ test trong repo thật.
- Phép kiểm dữ liệu đã chạy thật trên máy này: 970 647 điểm của 13 luồng thật trong 11,7 giây, không lỗi nào. Mọi số cửa sổ trong `build_v2.STREAM_WINDOWS` đều đúng, kể cả bốn số từng lấy từ một lần chạy cũ.
- Bản thu nhỏ của `e8_factorial` (324 job) đã chạy thật: mọi job thành công trong khoảng 340 giây với sáu worker, và `report --contrasts` đọc được nó (sáu so sánh rẽ nhánh, ba khối nguồn, khoảng tin cậy của hàng `all` và hàng `headroom`).
- Hai campaign đo đã chạy thật ở dạng thu nhỏ: `frozen_prefix_matched` chạy được dưới giao thức của `full_v2`, và phép đọc `headroom-probe` đọc được một thư mục thật.
- Hai phép kiểm của lần chạy chính đã chạy trên một bản sao của bản thu nhỏ `full_v2` ngày 13/11: phép kiểm thứ tự challenger làm 17 070 phép kiểm, không vi phạm nào; phép kiểm danh tính cụm đọc 1 548 cửa sổ.
- `frozen_prefix_matched` dựng, trước điểm dừng, 98 mô hình và 49 challenger trên một luồng 99 cửa sổ (`_common.matched_sizes`); mẫu lặp lại dài 30 cửa sổ chỉ cho 29 và 14. Vì vậy phép đo timeout chạy cả thủ tục này.
- Tìm thấy và sửa trong lúc dựng thử: bảng độ phủ của `report --contrasts` đếm biến thể cài đặt `DenStreamPatchedFast` là "thiếu" (trên bản thu nhỏ của `e8_factorial`: 6 "thiếu" ở mọi thủ tục), và bảng chi phí của nó lại tính cả biến thể đó vào trung bình (27 ô thay vì 24). Phép đọc `selection` đã được kiểm và không mắc lỗi này.
- Chưa được chạy thật: mẫu lặp lại dưới giao thức mới (có mô hình bị loại), hai campaign đo ở kích thước thật, và gói phát hành.

## Review Focus

Năm loại đầu vào dễ làm hỏng phần mới; mỗi dòng có test ở task giữ phần mã đó.

1. Một campaign mà nhóm này chạy sáu thủ tục còn nhóm kia chạy ba: mỗi so sánh chỉ được đọc ở nơi cả hai thủ tục của nó đã chạy, giai đoạn oracle vẫn chỉ chạy lại reference, và một thủ tục không nhóm nào chạy thì bị từ chối. Test: `test_a_dir_whose_branch_arm_ran_on_a_part_of_its_streams_reads_each_contrast_where_both_arms_ran`, `test_the_oracle_stage_reruns_the_reference_alone_for_a_group_that_runs_arms_of_its_own`, `test_a_group_arm_the_campaign_does_not_list_or_a_campaign_arm_no_group_runs_is_refused` (Task 2).
2. Một luồng thật ngắn hơn giới hạn, thiếu, hoặc có số cửa sổ khác con số kế hoạch ghi: được ghi thành một vấn đề, các luồng khác vẫn được đọc, lệnh thoát với mã 1 sau khi đã ghi file. Test: `test_a_stream_shorter_than_the_cap_is_read_whole`, `test_a_fold_that_cannot_be_loaded_is_a_recorded_problem_and_the_others_are_still_read`, `test_a_last_window_other_than_the_expected_one_is_a_problem_written_to_the_file` (Task 3).
3. Mã và file khai báo đổi sau khi một phép đo của pha `probe` đã chạy: phép đo vẫn được coi là xong, thư mục của nó không bị đổi tên theo một thư mục `prelock` cũ, và phép đọc của nó chạy lại được dưới file khai báo mới. Test: `test_phase_probe_runs_a_probe_step_while_placeholders_remain_and_it_is_never_made_again`, `test_a_stale_prelock_dir_that_holds_a_probe_dir_is_not_set_aside_and_the_probe_stage_is_never_stale`, `test_read_as_the_plan_reads_it_after_the_decision_the_probe_marks_the_decided_pair_and_names_its_own_file` (Task 4).
4. Một thư mục của pha `run` được chạy tiếp bởi một giai đoạn sau, hoặc bị dời đi và làm lại, hoặc được đọc khi chưa xong: phép đọc không chạy lại trong trường hợp đầu và chạy lại trong hai trường hợp sau. Test: `test_a_reading_is_not_made_again_by_the_later_stages_of_its_dir_nor_by_a_resume`, `test_a_reading_runs_again_once_a_dir_it_read_is_made_again_and_only_then`, `test_a_reading_made_by_only_before_its_dir_is_complete_runs_again_once_the_dir_is_complete` (Task 6).
5. Một file campaign bị sửa tay, hoặc `build_v2.py` được sửa mà chưa sinh lại, rồi lệnh được gọi với `--phase run` hay `--only`: bước kiểm vẫn chạy trước mọi bước khác và dừng lệnh. Test: `test_the_check_finds_a_decision_edited_in_the_builder_and_not_regenerated` (Task 3), `test_an_always_step_runs_first_at_every_execution_whatever_the_selection`, `test_a_failing_always_step_stops_the_command_before_anything_else_runs` (Task 6).

---

### Task 1: Điều kiện còn mở của campaign thành một bảng mà config đóng được

**Files:**
- Modify: `conf_pipeline/campaign.py`
- Modify: `conf_pipeline/campaigns/build_v2.py`
- Modify: `conf_pipeline/repeat.py`
- Sinh lại: các file JSON dưới `conf_pipeline/campaigns/` (không sửa tay)
- Test: `tests/test_conf_campaign.py`
- Test: `tests/test_v2_campaign_files.py`
- Test: `tests/test_conf_repeat.py`

**Vì sao.** Manifest của mọi campaign ghi `measurement_status`. Ngoài vấn đề của từng thuật toán, ba điều kiện chung (`campaign.OPEN_CONDITIONS`) làm mọi campaign mang trạng thái `not eligible`, và không gì đóng được chúng vì chúng là hằng số. Hai trong ba điều kiện đã có câu trả lời: việc lặp lại giữa hai máy được tác giả quyết định không khẳng định (ngày 21/11/2026), và lần chạy thử trên luồng thật chính là mẫu lặp lại mà kế hoạch chạy đã có. Điều kiện thứ ba (timeout là một ước tính) còn mở cho tới khi timeout được đặt từ một số đo (Task 4). Trạng thái phải nói rõ điều kiện nào đóng bằng gì, để gói phát hành nói đúng kết quả đại diện được cho điều gì.

**Điều task này làm.**

- `OPEN_CONDITIONS` thành một bảng id và câu; config của campaign có thể mang `closed_conditions` (id, đóng bằng `decision` hay `evidence`, và lời ghi chú). `measurement_status` ghi từng điều kiện mở hay đóng, và chỉ còn `not eligible` khi còn một lý do.
- Câu của điều kiện chạy thử được viết lại cho đúng với mọi campaign đóng nó: nó nói về h của giao thức và về một bộ mô hình (E, C) ít nhất bằng bộ của campaign. Một test kiểm điều đó trên mọi campaign v2 và mọi bước của pha `run` có ghi đè giao thức (năm ngân sách, ba điểm dừng).
- Mẫu lặp lại nhận đủ giao thức của `full_v2` trừ giới hạn số điểm (thêm `shadow_size` 10 và `snapshot_eval`), và `conf_pipeline.repeat` so cả log của các mô hình bị loại (`shadow/`), vì phép đọc `readings_v2 replay` dựa trên chúng.
- `build_v2.TIMEOUT_MEASUREMENT` (hiện là `None`) là chỗ tác giả ghi số đo của timeout; khi nó được điền thì điều kiện thứ ba đóng, và bộ sinh từ chối nếu số đo không cho ra đúng `timeout_s`.

**Interfaces:**
- Produces: `campaign.OPEN_CONDITIONS: dict[str, str]`, `campaign.CLOSED_BY`, khoá config `closed_conditions`, khoá `conditions` của `measurement_status`; `build_v2.TIMEOUT_MEASUREMENT`, `build_v2.closed_conditions()`. Task 4 dùng `TIMEOUT_MEASUREMENT` và quy tắc làm tròn lên giờ.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_conf_campaign.py`

```python
def test_a_config_closes_a_campaign_condition_and_only_the_open_ones_remain_reasons(cfg):
    note = "the author's decision, stated in the paper"
    one = {**cfg, "closed_conditions": {"two_machines": {"by": "decision", "note": note}}}
    K.check_config(one)
    ms = K.measurement_status(one)
    assert ms["reasons"] == [K.OPEN_CONDITIONS["real_stream_smoke"], K.OPEN_CONDITIONS["timeout_measured"]]
    assert list(ms["conditions"]) == ["two_machines", "real_stream_smoke", "timeout_measured"]
    assert ms["conditions"]["two_machines"] == {"text": K.OPEN_CONDITIONS["two_machines"], "status": "closed",
                                                "by": "decision", "note": note}
    assert ms["conditions"]["timeout_measured"] == {"text": K.OPEN_CONDITIONS["timeout_measured"], "status": "open"}
    assert ms["paper_confirmation"] == "not eligible"
    # all three closed: an inventory without an open issue is eligible, one with an algorithm never audited is not
    every = {c: {"by": "evidence", "note": f"what closes {c}"} for c in K.OPEN_CONDITIONS}
    groups = lambda *algos: [{"name": "g", "algos": list(algos), "tuner_seeds": [101]}]  # noqa: E731
    clean = {**cfg, "groups": groups("SOStream", "HPStreamStableLabels"), "closed_conditions": every}
    K.check_config(clean)
    assert K.measurement_status(clean)["reasons"] == []
    assert K.measurement_status(clean)["paper_confirmation"] == "eligible on the known measurement issues"
    unaudited = {**clean, "groups": groups("SOStream", "KMeans")}
    assert K.measurement_status(unaudited)["paper_confirmation"] == "not eligible"


def test_a_config_may_not_close_an_unknown_condition_in_an_unknown_way_or_without_a_note(cfg):
    for closed, match in (({"two_machine": {"by": "decision", "note": "x"}}, "'two_machine' is not a campaign"),
                          ({"two_machines": {"by": "vote", "note": "x"}}, "closed_conditions.two_machines: by must"),
                          ({"two_machines": {"by": "decision", "note": " "}}, "closed_conditions.two_machines: .*note"),
                          ({"timeout_measured": {"by": "evidence"}}, "closed_conditions.timeout_measured: .*note")):
        with pytest.raises(SystemExit, match=match):
            K.check_config({**cfg, "closed_conditions": closed})
    assert "closed_conditions" not in cfg          # a config without the key is valid and closes nothing
    K.check_config(cfg)
    assert {v["status"] for v in K.measurement_status(cfg)["conditions"].values()} == {"open"}


def test_the_dry_run_prints_each_campaign_condition_open_or_closed_with_its_note(tmp_path, capsys):
    # the v2 config with two conditions closed here, whatever the generated file closes
    cfg = json.loads(V2_E3_CONFIG.read_text(encoding="utf-8"))
    cfg["closed_conditions"] = {"two_machines": {"by": "decision", "note": "one machine, stated"},
                                "real_stream_smoke": {"by": "evidence", "note": "the repeat sample"}}
    path = tmp_path / "closed.json"
    path.write_text(json.dumps(cfg), encoding="utf-8")
    K.main(["--config", str(path), "--out-dir", str(tmp_path / "out")])
    lines = [ln.strip() for ln in capsys.readouterr().out.splitlines() if ln.strip().startswith("campaign: ")]
    assert lines == [f"campaign: closed by decision, {K.OPEN_CONDITIONS['two_machines']} (one machine, stated)",
                     f"campaign: closed by evidence, {K.OPEN_CONDITIONS['real_stream_smoke']} (the repeat sample)",
                     f"campaign: open, {K.OPEN_CONDITIONS['timeout_measured']}"]
```

Thêm vào cuối `tests/test_v2_campaign_files.py`

```python
def test_every_v2_campaign_closes_two_conditions_and_the_timeout_exactly_when_it_was_measured():
    measured = B.TIMEOUT_MEASUREMENT is not None
    assert ("timeout_measured" in B.closed_conditions()) == measured
    for name in B.campaigns():
        ms = K.measurement_status(K.load_config(DIR / f"{name}.json"))
        assert {c: (v["status"], v.get("by")) for c, v in ms["conditions"].items()} == {
            "two_machines": ("closed", "decision"), "real_stream_smoke": ("closed", "evidence"),
            "timeout_measured": ("closed", "evidence") if measured else ("open", None)}, name
        # no algorithm of a v2 campaign has an open issue: while the timeout is a projection, it alone keeps
        # the campaign not eligible
        assert ms["reasons"] == ([] if measured else [K.OPEN_CONDITIONS["timeout_measured"]]), name
        assert ms["paper_confirmation"] == (
            "eligible on the known measurement issues" if measured else "not eligible"), name


def test_a_filled_timeout_measurement_closes_the_third_condition_only_if_it_gives_the_timeout(monkeypatch):
    probe = "conf_pipeline/out/timeout_probe_v2"
    monkeypatch.setitem(B.OPERATIONAL, "timeout_s", 172800)
    # 3 x 57 000 s = 47.5 h, rounded up to 48 h
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": probe, "longest_s": 57000, "factor": 3})
    closed = B.closed_conditions()
    assert list(closed) == list(K.OPEN_CONDITIONS) and closed["timeout_measured"]["by"] == "evidence"
    assert probe in closed["timeout_measured"]["note"] and "57000 s" in closed["timeout_measured"]["note"]
    cfg = B.campaigns()["e3_mechanism_v2"]
    K.check_config(cfg)
    assert K.measurement_status(cfg)["paper_confirmation"] == "eligible on the known measurement issues"
    # a measurement that does not give OPERATIONAL's timeout would make the note false; the refusal names the
    # value the rule gives (3 x 50 000 s = 41.7 h, rounded up to 42 h)
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": probe, "longest_s": 50000, "factor": 3})
    with pytest.raises(SystemExit, match=r"set OPERATIONAL\['timeout_s'\] to 151200"):
        B.closed_conditions()


def test_the_smoke_that_closes_real_stream_smoke_is_in_the_plan_as_its_note_says():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    note = B.closed_conditions()["real_stream_smoke"]["note"]
    smoke = K.load_config(DIR / "full_v2_repeat.json")["protocol"]
    assert "12 jobs on covtype and scale_drift" in note and "30 000 observations" in note
    assert f"h {smoke['h']}, E {smoke['e_size']}, C {smoke['e_test']}" in note
    assert "shadow logs" in note and smoke["shadow_size"] > 0
    for name in ("repeat sample a", "repeat sample b", "repeat check"):
        assert f"'{name}'" in note and steps[name]["phase"] == "prelock", name
    check = steps["repeat check"]
    assert check.get("blocking", True) is True and {"--strict", "--require-members"} <= set(check["args"])
    for side in ("a", "b"):
        cfg = K.load_config(runall.step_config(plan, steps[f"repeat sample {side}"]))
        with contextlib.redirect_stdout(io.StringIO()):
            inv = K.inventory(cfg, Path(cfg["out_dir"]))
        assert (inv["n_runnable"], inv["n_skipped"]) == (12, 0)
        assert {j["fold"] for j in inv["jobs"]} == {"covtype", "scale_drift"} and "covtype" in C.REAL_FOLDS_V2
        assert cfg["protocol"] == smoke and smoke["n_samples"] == 30000
        assert check["args"][check["args"].index(f"--{side}") + 1] == cfg["out_dir"]


def test_every_campaign_that_closes_the_smoke_runs_its_h_and_no_larger_ensemble():
    """Every v2 campaign file and every campaign step of the run phase (the budgets and the freeze points
    included) closes real_stream_smoke, so each must run the smoke's h and an ensemble no larger than its own.
    The preflight miniatures (prelock trials at h 300 with 4 members) inherit the key; no claim rests on their
    status and they are left out."""
    plan = runall.load_plan(DIR / "v2_all.json")
    smoke = K.load_config(DIR / "full_v2_repeat.json")["protocol"]
    cfgs = {name: K.load_config(DIR / f"{name}.json") for name in B.campaigns()}
    cfgs.update({s["name"]: K.load_config(runall.step_config(plan, s)) for s in plan["steps"]
                 if "campaign" in s and s["phase"] == "run"})
    assert {"budgets_v2 ec5_2", "budgets_v2 ec20_2", "freeze_v2 k60", "full_v2 oracle"} <= set(cfgs)
    for name, cfg in cfgs.items():
        p = cfg["protocol"]
        assert "real_stream_smoke" in cfg["closed_conditions"], name
        assert p["h"] == smoke["h"] and p["e_size"] <= smoke["e_size"] and p["e_test"] <= smoke["e_test"], name


def test_the_repeat_sample_runs_full_v2s_protocol_in_every_key_but_the_cap():
    full = K.load_config(DIR / "full_v2.json")["protocol"]
    rep = K.load_config(DIR / "full_v2_repeat.json")
    assert sorted(full) == sorted(rep["protocol"])
    assert [k for k in full if full[k] != rep["protocol"][k]] == ["n_samples"]
    assert (full["n_samples"], rep["protocol"]["n_samples"]) == (C.N_SAMPLES_CAP, 30000)
    argv = K.run_argv(rep, rep["groups"][0], Path("x"), 1)
    assert argv[argv.index("--shadow-size") + 1] == "10" and "--snapshot-eval" in argv
```

Thêm vào cuối `tests/test_conf_repeat.py`

```python
def test_the_shadow_members_are_compared_as_the_members_are(tmp_path):
    ws, members = [_window(1, 0, "aa", 0.1)], [_member(1, 0, "aa", 0.5)]

    def side(name, sha):
        d = _dir(tmp_path / name, ws, members)
        (d / "shadow").mkdir()
        (d / "shadow" / "A__f__seed1__confstream.jsonl").write_text(
            json.dumps({**_member(1, 5, sha, 0.3), "is_shadow": True}) + "\n")
        return d

    a = side("a", "ee")
    (same,) = RP.compare(a, side("b", "ee"))[0].to_dict("records")
    assert same["identical"] and same["shadow_logged"] and same["shadow_first_divergence_window"] is None
    jobs, _ = RP.compare(a, side("c", "ff"))
    (row,) = jobs.to_dict("records")
    # the trajectory and the members agree: only the shadow member's predictions tell the two runs apart
    assert row["first_divergence_window"] is None and row["member_first_divergence_window"] is None
    assert not row["identical"] and row["cause"] == "model or scoring"
    assert (row["shadow_first_divergence_window"], row["shadow_first_divergence_field"]) == (1, "pred_sha")
    assert any("shadow window 1" in f for f in RP.strict_failures(jobs))


def test_the_strict_check_requires_shadow_logs_of_a_job_run_with_shadow_members_and_of_no_other(tmp_path):
    def side(name, shadow_size=None, shadow_log=True):
        d = _split_dir(tmp_path / name, None, None)
        if shadow_size is not None:
            summary = json.loads((d / "runs.jsonl").read_text())
            (d / "runs.jsonl").write_text(json.dumps({**summary, "shadow_size": shadow_size}) + "\n")
            if shadow_log:
                (d / "shadow").mkdir()
                # run creates the log at the start of the job: empty when no member was ever removed
                (d / "shadow" / "DenStream__f__seedx__default.jsonl").write_text("")
        return d

    plain, _ = RP.compare(side("a"), side("b"))         # no shadow members and no shadow/ dir: as before
    assert plain.iloc[0]["shadow_size"] == 0 and not plain.iloc[0]["shadow_logged"] and plain.iloc[0]["identical"]
    assert RP.strict_failures(plain, require_members=True) == []
    both, _ = RP.compare(side("c", 10), side("d", 10))
    assert both.iloc[0]["shadow_logged"] and RP.strict_failures(both, require_members=True) == []
    lacking, _ = RP.compare(side("e", 10), side("f", 10, shadow_log=False))
    assert lacking.iloc[0]["identical"] and RP.strict_failures(lacking) == []
    (failure,) = RP.strict_failures(lacking, require_members=True)
    assert "shadow logs missing on a side" in failure


def test_the_cli_strict_check_fails_on_shadow_rows_that_differ(tmp_path):
    ws, members = [_window(1, 0, "aa", 0.1)], [_member(1, 0, "aa", 0.5)]
    for name, sha in (("a", "ee"), ("b", "ee"), ("c", "ff")):
        d = _dir(tmp_path / name, ws, members)
        (d / "shadow").mkdir()
        (d / "shadow" / "A__f__seed1__confstream.jsonl").write_text(
            json.dumps({**_member(1, 5, sha, 0.3), "is_shadow": True}) + "\n")

    def check(b):
        return subprocess.run([sys.executable, "-m", "conf_pipeline.repeat", "--a", str(tmp_path / "a"), "--b",
                               str(tmp_path / b), "--out", str(tmp_path / f"rep_{b}"), "--strict", "--require-members"],
                              cwd=REPO, capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": "0"})

    same, other = check("b"), check("c")
    assert same.returncode == 0 and "reproduced: 1 jobs identical" in same.stdout, same.stderr
    assert other.returncode == 1 and "NOT REPRODUCED" in other.stdout and "shadow window 1" in other.stdout
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_conf_campaign.py tests/test_mechanism_costs.py tests/test_v2_campaign_files.py tests/test_v2_release.py tests/test_v2_runall.py tests/test_v2_declared.py tests/test_conf_repeat.py`
Expected: các test vừa thêm FAIL vì mã chưa có; các test cũ PASS.

- [ ] **Step 3: Sửa mã**

Áp các chỗ sửa theo đúng thứ tự dưới đây.

Trong `conf_pipeline/campaign.py`, thay

```python
#: Conditions on the campaign as a whole, open as of the code that carries this list (docs/MECHANISM_CAMPAIGN.md).
OPEN_CONDITIONS: tuple[str, ...] = (
    "repeatability across two machines not checked (one-machine smoke only)",
    "no smoke on a real stream at the campaign's h, E, C",
    "the timeout is a projection for CluStream on kdd99 without the gate (operational.timeout_source), not a "
    "measurement at the campaign's protocol",
)
```

bằng

```python
#: Conditions on the campaign as a whole (docs/MECHANISM_CAMPAIGN.md), id -> the condition. Each one is open
#: unless the campaign's config closes it (``closed_conditions``: id -> ``{"by": ..., "note": ...}``, checked by
#: ``check_config``); an open one keeps the campaign from confirming the paper (``measurement_status``).
OPEN_CONDITIONS: dict[str, str] = {
    "two_machines": "repeatability across two machines not checked (one-machine smoke only)",
    "real_stream_smoke": "no smoke on a real stream at the protocol's h and at an ensemble (E, C) at least as large "
                         "as the campaign's",
    "timeout_measured": "the timeout is a projection for CluStream on kdd99 without the gate "
                        "(operational.timeout_source), not a measurement at the campaign's protocol",
}
#: How a config closes a condition: by a decision of the paper's author, or by evidence the run plan produces.
CLOSED_BY: tuple[str, ...] = ("decision", "evidence")
```

Trong `conf_pipeline/campaign.py`, thay

```python
    """Per algorithm of the config, its known measurement issue or none; and whether the campaign's
    results may stand as confirmation for the paper: never while an algorithm in the inventory has an
    open issue or a condition of ``OPEN_CONDITIONS`` is open. Runs, dry runs and diagnostics go ahead."""
```

bằng

```python
    """Per algorithm of the config, its known measurement issue or none; per condition of
    ``OPEN_CONDITIONS``, open or closed by the config (``closed_conditions``) and how; and whether the
    campaign's results may stand as confirmation for the paper: never while an algorithm in the inventory
    has an open issue or a condition is open. ``reasons`` lists the blocked algorithms, then the open
    conditions. Runs, dry runs and diagnostics go ahead."""
```

Trong `conf_pipeline/campaign.py`, thay

```python
    reasons = [f"{a}: {per[a].get('issue', per[a]['status'])}" for a in blocked] + list(OPEN_CONDITIONS)
    return {"paper_confirmation": "not eligible" if reasons else "eligible on the known measurement issues",
            "reasons": reasons, "algorithms": per,
```

bằng

```python
    closed = cfg.get("closed_conditions") or {}
    conditions = {c: {"text": text, "status": "closed", "by": closed[c]["by"], "note": closed[c]["note"]}
                  if c in closed else {"text": text, "status": "open"} for c, text in OPEN_CONDITIONS.items()}
    reasons = [f"{a}: {per[a].get('issue', per[a]['status'])}" for a in blocked] + [
        v["text"] for v in conditions.values() if v["status"] == "open"]
    return {"paper_confirmation": "not eligible" if reasons else "eligible on the known measurement issues",
            "reasons": reasons, "algorithms": per, "conditions": conditions,
```

Trong `conf_pipeline/campaign.py`, thay

```python
    differs from them, a runtime gate (the campaign protocol runs gate-free only when it says so)."""
```

bằng

```python
    differs from them, a runtime gate (the campaign protocol runs gate-free only when it says so); and a
    closed condition (``closed_conditions``) that ``OPEN_CONDITIONS`` does not hold, is closed otherwise than
    ``CLOSED_BY`` says, or has no note."""
```

Trong `conf_pipeline/campaign.py`, thay

```python
        raise SystemExit("operational.timeout_s must be a positive integer of seconds")
```

bằng

```python
        raise SystemExit("operational.timeout_s must be a positive integer of seconds")
    for c, how in (cfg.get("closed_conditions") or {}).items():
        if c not in OPEN_CONDITIONS:
            raise SystemExit(f"closed_conditions: {c!r} is not a campaign condition (campaign.OPEN_CONDITIONS: "
                             f"{', '.join(OPEN_CONDITIONS)})")
        if not isinstance(how, dict) or how.get("by") not in CLOSED_BY:
            raise SystemExit(f"closed_conditions.{c}: by must be one of {', '.join(CLOSED_BY)}")
        if not isinstance(how.get("note"), str) or not how["note"].strip():
            raise SystemExit(f"closed_conditions.{c}: the note that says what closes it is missing or empty")
```

Trong `conf_pipeline/campaign.py`, thay

```python
    for c in OPEN_CONDITIONS:
        print(f"    campaign: open, {c}")
```

bằng

```python
    for c in ms["conditions"].values():
        if c["status"] == "closed":
            print(f"    campaign: closed by {c['by']}, {c['text']} ({c['note']})")
        else:
            print(f"    campaign: open, {c['text']}")
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
import json
from pathlib import Path
```

bằng

```python
import json
import math
from pathlib import Path
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                                 "the measurement of the pre-lock smoke (spec 2026-11-12, section 6.3)"}

#: The analysis declared before the runs (docs/ECML2027_WEAKNESSES_AND_PLAN.md, work package 1): the primary
```

bằng

```python
                                 "the measurement of the pre-lock smoke (spec 2026-11-12, section 6.3)"}
#: The measurement ``OPERATIONAL["timeout_s"]`` is set from, filled in by the author once the timeout probe has
#: run: ``from`` (the out dir measured), ``longest_s`` (its longest job, in seconds) and ``factor`` (timeout_s is
#: factor x longest_s, rounded up to an hour). While it is None the campaign condition ``timeout_measured``
#: stays open (``closed_conditions``).
TIMEOUT_MEASUREMENT: dict | None = None


def closed_conditions() -> dict:
    """The campaign conditions (``campaign.OPEN_CONDITIONS``) every v2 campaign closes: id -> how (``by``) and
    what closes it (``note``). ``timeout_measured`` is closed once ``TIMEOUT_MEASUREMENT`` is filled in, and
    refused unless it gives ``OPERATIONAL["timeout_s"]``: the note states how the timeout was derived."""
    # a preflight miniature inherits the key with the rest of its campaign's config; its status is not read
    out = {
        # the decision of the paper's author of 2026-11-21: repeatability is claimed on one machine only
        "two_machines": {"by": "decision", "note": (
            "repeatability is claimed on one machine: the plan's blocking repeat check compares two runs of the "
            "same jobs there. The paper states the hardware, reads cost on one kind of machine, and does not claim "
            "equal floating-point results across machines.")},
        # prelock steps of plan(); tests/test_v2_campaign_files.py checks the steps, the jobs and the protocol the
        # note names, and that every campaign closing the condition runs this h and no larger ensemble
        "real_stream_smoke": {"by": "evidence", "note": (
            "the plan's steps 'repeat sample a' and 'repeat sample b' run 12 jobs on covtype and scale_drift under "
            "full_v2's protocol in every key but the cap (30 000 observations): "
            f"h {PROTOCOL['h']}, E {PROTOCOL['e_size']}, C {PROTOCOL['e_test']}; its blocking step 'repeat check' "
            "requires every job ok and identical in the two runs (windows, member logs, shadow logs, lifecycle)")},
    }
    m = TIMEOUT_MEASUREMENT
    if m is not None:
        derived = math.ceil(m["factor"] * m["longest_s"] / 3600) * 3600
        if derived != OPERATIONAL["timeout_s"]:
            raise SystemExit(f"TIMEOUT_MEASUREMENT gives timeout_s = {derived} ({m['factor']} x {m['longest_s']} s, "
                             f"rounded up to an hour), but OPERATIONAL['timeout_s'] is {OPERATIONAL['timeout_s']}: "
                             f"set OPERATIONAL['timeout_s'] to {derived}, or correct TIMEOUT_MEASUREMENT")
        out["timeout_measured"] = {"by": "evidence", "note": (
            f"timeout_s is {m['factor']} x the longest job of {m['from']} ({m['longest_s']} s), rounded up to an hour")}
    return out


#: The analysis declared before the runs (docs/ECML2027_WEAKNESSES_AND_PLAN.md, work package 1): the primary
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
           "operational": dict(OPERATIONAL), "declared_analysis": dict(DECLARED_REF)}
```

bằng

```python
           "operational": dict(OPERATIONAL), "declared_analysis": dict(DECLARED_REF),
           "closed_conditions": closed_conditions()}
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        ["covtype"], ["scale_drift"], ["default", "confstream"], protocol={"n_samples": 30000},
```

bằng

```python
        ["covtype"], ["scale_drift"], ["default", "confstream"],
        # full_v2's protocol in every key but the cap (tests/test_v2_campaign_files.py checks it)
        protocol={"n_samples": 30000, "shadow_size": 10, "snapshot_eval": True},
```

Trong `conf_pipeline/repeat.py`, thay

```python
- the ensemble (member logs, when both runs wrote them): which members were alive, and each
  one's ``MEMBER_FIELDS``;
```

bằng

```python
- the ensemble (member logs, when both runs wrote them): which members were alive, and each
  one's ``MEMBER_FIELDS``;
- the shadow members (``shadow/``, when both runs wrote it: ``run --shadow-size``), evaluated and
  never selected by: which were kept, and each one's ``MEMBER_FIELDS``, as for the ensemble;
```

Trong `conf_pipeline/repeat.py`, thay

```python
is on both sides, ok, identical, with evaluation windows and (``--require-members``) member logs:
the check a reproducibility smoke runs.
```

bằng

```python
is on both sides, ok, identical, with evaluation windows and (``--require-members``) member logs,
and shadow logs for a job run with shadow members (``shadow_size`` on its summary): the check a
reproducibility smoke runs.
```

Trong `conf_pipeline/repeat.py`, thay

```python
            "a_share_over_factor", "b_share_over_factor"]
```

bằng

```python
            "a_share_over_factor", "b_share_over_factor", "shadow_size", "shadow_logged",
            "shadow_first_divergence_window", "shadow_first_divergence_field"]
```

Trong `conf_pipeline/repeat.py`, thay

```python
def _member_path(out_dir: Path, key: tuple) -> Path:
    return Path(out_dir) / C.MEMBERS_DIR.name / f"{_log_name(key)}.jsonl"
```

bằng

```python
def _member_path(out_dir: Path, key: tuple, log_dir: str = C.MEMBERS_DIR.name) -> Path:
    return Path(out_dir) / log_dir / f"{_log_name(key)}.jsonl"
```

Trong `conf_pipeline/repeat.py`, thay

```python
def _members(out_dir: Path, key: tuple) -> dict | None:
    path = _member_path(out_dir, key)
```

bằng

```python
def _members(out_dir: Path, key: tuple, log_dir: str = C.MEMBERS_DIR.name) -> dict | None:
    """Window -> member id -> row, from the job's member log, or from its shadow log (``log_dir`` the
    shadow dir: ``run`` writes the shadow members' rows as it writes the members'); None without the file."""
    path = _member_path(out_dir, key, log_dir)
```

Trong `conf_pipeline/repeat.py`, thay

```python
    """``(jobs, windows)``: one row per job of either dir, one per window where they differ."""
    sa, sb = _summaries(dir_a), _summaries(dir_b)
```

bằng

```python
    """``(jobs, windows)``: one row per job of either dir, one per window where they differ."""
    from .run import SHADOW_DIR

    sa, sb = _summaries(dir_a), _summaries(dir_b)
```

Trong `conf_pipeline/repeat.py`, thay

```python
                "none" if first_w is None else "not logged")
        la, lb = _lifecycle(dir_a, key), _lifecycle(dir_b, key)
```

bằng

```python
                "none" if first_w is None else "not logged")
        # the shadow members (run --shadow-size) are logged as the members are, and compared alike
        sh_a, sh_b = _members(dir_a, key, SHADOW_DIR.name), _members(dir_b, key, SHADOW_DIR.name)
        shadow_logged = sh_a is not None and sh_b is not None
        sw, sf, shadow_cause = _member_divergence(sh_a, sh_b) if shadow_logged else (None, None, None)
        if cause == "none" and shadow_cause is not None:
            cause = shadow_cause
        la, lb = _lifecycle(dir_a, key), _lifecycle(dir_b, key)
```

Trong `conf_pipeline/repeat.py`, thay

```python
            **row, "status": "both", "identical": first_w is None and mw is None and life_div is None,
```

bằng

```python
            **row, "status": "both", "identical": first_w is None and mw is None and life_div is None and sw is None,
```

Trong `conf_pipeline/repeat.py`, thay

```python
            "cause": cause, "a_share_over_factor": _share_over(ma, factor), "b_share_over_factor": _share_over(mb, factor),
        })
```

bằng

```python
            "cause": cause, "a_share_over_factor": _share_over(ma, factor), "b_share_over_factor": _share_over(mb, factor),
            # 0 for a job run without shadow members (its summary has no shadow_size)
            "shadow_size": int(a.get("shadow_size") or b.get("shadow_size") or 0), "shadow_logged": shadow_logged,
            "shadow_first_divergence_window": sw, "shadow_first_divergence_field": sf,
        })
```

Trong `conf_pipeline/repeat.py`, thay

```python
    without evaluation windows, or (``require_members``) without member logs on both sides. A job both
    sides skipped for the same reason is no failure; no job at all is one."""
```

bằng

```python
    without evaluation windows, or (``require_members``) without member logs on both sides, or without shadow
    logs on both sides when it ran with shadow members. A job both sides skipped for the same reason is no
    failure; no job at all is one."""
```

Trong `conf_pipeline/repeat.py`, thay

```python
            out.append(f"{name}: member logs missing on a side")
        if not r.get("identical"):
            out.append(f"{name}: differs (window {r.get('first_divergence_window')}, member window "
                       f"{r.get('member_first_divergence_window')}, lifecycle {r.get('lifecycle_first_divergence')})")
```

bằng

```python
            out.append(f"{name}: member logs missing on a side")
        if require_members and r.get("shadow_size") and not r.get("shadow_logged"):
            out.append(f"{name}: shadow logs missing on a side (run with {int(r['shadow_size'])} shadow members)")
        if not r.get("identical"):
            sw = r.get("shadow_first_divergence_window")
            out.append(f"{name}: differs (window {r.get('first_divergence_window')}, member window "
                       f"{r.get('member_first_divergence_window')}, lifecycle {r.get('lifecycle_first_divergence')}"
                       + (f", shadow window {int(sw)}" if pd.notna(sw) else "") + ")")
```

Trong `conf_pipeline/repeat.py`, thay

```python
        f"member logs on both sides every member's {', '.join(f'`{f}`' for f in MEMBER_FIELDS)}. Runtimes "
        "are expected to differ and are only reported.", "",
```

bằng

```python
        f"member logs on both sides every member's {', '.join(f'`{f}`' for f in MEMBER_FIELDS)}, and so every "
        "shadow member's with shadow logs on both sides. Runtimes are expected to differ and are only reported.", "",
```

Trong `conf_pipeline/repeat.py`, thay

```python
                        help="with --strict: also fail a job without member logs on both sides")
```

bằng

```python
                        help="with --strict: also fail a job without member logs on both sides, or one run "
                             "with shadow members without shadow logs on both sides")
```

- [ ] **Step 4: Các phép kiểm cũ đổi theo**

Trong `tests/test_conf_campaign.py`, thay

```python
    assert snap["paper_confirmation"] == "not eligible" and snap["reasons"] == list(K.OPEN_CONDITIONS)
```

bằng

```python
    assert snap["paper_confirmation"] == "not eligible" and snap["reasons"] == list(K.OPEN_CONDITIONS.values())
```

Trong `tests/test_conf_campaign.py`, thay

```python
        K.OPEN_CONDITIONS = ()
```

bằng

```python
        K.OPEN_CONDITIONS = {}
```

- [ ] **Step 5: Sinh lại các file campaign**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: mười hai file campaign đổi (khoá `closed_conditions`; `full_v2_repeat.json` đổi cả giao thức); `declared_v2.json` và `v2_all.json` không đổi.

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_conf_campaign.py tests/test_mechanism_costs.py tests/test_v2_campaign_files.py tests/test_v2_release.py tests/test_v2_runall.py tests/test_v2_declared.py tests/test_conf_repeat.py`
Expected: mọi test PASS (171 test trên bản đã thử).

- [ ] **Step 7: Câu commit gợi ý (không chạy git)**

`feat(prelock): campaign conditions as a table a config can close; the repeat sample runs full_v2's protocol and repeat compares the shadow logs`


---

### Task 2: Các thủ tục cơ chế trên một phần cân bằng của luồng nhân tố; `frozen_reinit` trong campaign cơ chế

**Files:**
- Modify: `conf_pipeline/campaign.py`
- Modify: `conf_pipeline/_common.py`
- Modify: `conf_pipeline/run.py`
- Modify: `conf_pipeline/report.py`
- Modify: `conf_pipeline/README.md`
- Modify: `conf_pipeline/campaigns/build_v2.py`
- Sinh lại: các file JSON dưới `conf_pipeline/campaigns/` (không sửa tay)
- Test: `tests/test_stream_scaling.py`
- Test: `tests/test_v2_campaign_files.py`
- Test: `tests/test_conf_report.py`
- Test: `tests/test_v2_campaign_groups.py`
- Test: `tests/test_v2_stages.py`

**Vì sao.** Luận điểm chính của bài là VÌ SAO tune liên tục có lợi: do cấu hình đổi, do mô hình được làm mới, hay do việc chọn vẫn tiếp tục. `e3_mechanism_v2` tách ba điều đó bằng các thủ tục rẽ nhánh trên 13 luồng thật và 7 luồng sinh. Còn thiếu ba điều một người phản biện sẽ hỏi:

1. Trên các luồng của `e8_factorial`, nơi kiểu thay đổi được biết từ cách dựng, chỉ có `default`, `confstream` và `frozen_prefix` chạy, nên chưa hỏi được câu về cơ chế ở đó.
2. `frozen_reinit` (giữ cấu hình đã đóng băng, mô hình vẫn được làm mới theo lịch) là thủ tục tách "làm mới mô hình" khỏi "đổi cấu hình". `report --contrasts` đã có hai so sánh đọc nó, nhưng chưa campaign v2 nào chạy nó.
3. Sáu luồng đối chứng tĩnh của `e8_factorial` được chuẩn hoá theo cửa sổ, trong khi 50 luồng drift sinh cùng thiết kế giữ toạ độ gốc. Đối chứng vì thế khác luồng drift ngay từ tiền xử lý.

**Điều task này làm.**

- Một nhóm của campaign có thể mang danh sách `arms` riêng. `arms` của campaign đúng bằng hợp các thủ tục mà các nhóm của nó chạy; giai đoạn oracle vẫn chỉ lên kế hoạch `oracle_static` cho mọi nhóm.
- `e8_factorial` có hai nhóm trên cùng chín thuật toán và mười bản sinh. Nhóm thứ nhất gồm 46 luồng với ba thủ tục cũ. Nhóm thứ hai gồm mười luồng cơ chế với cả sáu thủ tục: tám luồng thay đổi đột ngột (bốn kiểu thay đổi, độ khó `overlap` và `imbalance`, mỗi kiểu thay đổi có một luồng sớm và một luồng muộn) và hai đối chứng tĩnh cùng độ khó. Với cặp `overlap` và `noise` thì `location` và `density` chỉ có luồng sớm, `scale` và `count` chỉ có luồng muộn. Số job: 15 120 thành 17 820.
- `e3_mechanism_v2` chạy thêm `frozen_reinit`: 7 290 thành 8 505 job.
- Sáu đối chứng tĩnh được đọc trên toạ độ gốc như các luồng drift (`_common.stream_scaling_of`); nhóm luồng của chúng không đổi.
- Hai bước mới: `preflight e8 contrasts` (chặn, trên bản thu nhỏ của `e8_factorial`, nay có hai seed và ba luồng) và `e8 contrasts` (báo cáo so sánh trên `e8_factorial`). Kế hoạch chạy: 73 thành 75 bước.
- Bảng độ phủ của `report --contrasts` không còn tính các thuật toán bị bỏ ra có chủ ý là "thiếu".

**Lưu ý cho người rà.** Trong `e8_factorial`, phép kiểm trần của quy tắc dư địa đọc trên các thủ tục mà ô đó đã chạy: ba thủ tục ở 46 luồng, sáu ở mười luồng cơ chế. Các so sánh rẽ nhánh chỉ được đọc trên mười luồng cơ chế, nên mỗi so sánh vẫn được kiểm trần trên đúng các thủ tục nó so.

**Interfaces:**
- Consumes: `closed_conditions` trong mọi config (Task 1).
- Produces: khoá `arms` của một nhóm; `campaign.oracle_config`; `build_v2.E8_BASE_ARMS`, `E8_BRANCH_ARMS`, `e8_mechanism_folds()`, `CONTRAST_CAMPAIGNS`. Task 4 dùng `e8_mechanism_folds()`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_conf_report.py`

```python
def test_a_dir_whose_branch_arm_ran_on_a_part_of_its_streams_reads_each_contrast_where_both_arms_ran(tmp_path):
    """e8_factorial's layout: a branch arm (here frozen_ensemble, on covtype and kdd99) runs on a part of the
    streams, the online and the frozen-prefix arms on every one (electricity too)."""
    seeds = (101, 102, 103, 104)
    out = _headroom_dir(tmp_path, extra={"electricity": {"confstream": dict.fromkeys(seeds, 0.70),
                                                         "frozen_prefix": dict.fromkeys(seeds, 0.50)}})
    t = report.contrast_tables(out, n_boot=50, headroom={**RULE, "split": "crossfit"})
    cells = t["cells"][t["cells"]["metric"] == "ari"]
    folds = lambda contrast, subsets: set(cells[(cells["contrast"] == contrast)  # noqa: E731
                                                & cells["subset"].isin(subsets)]["fold"])
    assert folds("frozen_ensemble-frozen_prefix", ["all"]) == {"covtype", "kdd99"}
    assert folds("confstream-frozen_prefix", ["all"]) == {"covtype", "kdd99", "electricity"}
    # a cell's ceiling check is over the arms it ran, and the headroom subset of a branch contrast holds only the
    # cells the branch ran on
    h = t["headroom_cells"][t["headroom_cells"]["fold"] == "electricity"]
    assert h["eligible"].all() and set(h["top_arm"]) == {"confstream"}
    assert "electricity" in folds("confstream-frozen_prefix", ["headroom_a", "headroom_b"])
    assert folds("frozen_ensemble-frozen_prefix", ["headroom_a", "headroom_b"]) <= {"covtype", "kdd99"}
    paths = report.write_contrasts(out, headroom={**RULE, "split": "crossfit"})
    md = next(p for p in paths if p.name == "contrasts.md").read_text(encoding="utf-8")
    assert "## `frozen_ensemble-frozen_prefix`" in md


def test_the_coverage_expects_only_what_the_contrasts_read_and_names_once_what_they_leave_out_by_design(tmp_path):
    import os
    import subprocess
    import sys

    from conf_pipeline import _common as C
    from tests._split_fixture import make_out_dir

    out = make_out_dir(tmp_path / "o", arms=("default", "confstream", "frozen_prefix"),
                       algos=("DenStream", "SOStream", "DenStreamPatchedFast"))
    # the campaign planned every run on file and one more, which the dir lacks: SOStream online on covtype, seed 103
    jobs = [{k: r[k] for k in ("algo", "fold", "arm", "seed")} for r in C.read_jsonl(out / "runs.jsonl")]
    jobs.append({"algo": "SOStream", "fold": "covtype", "arm": "confstream", "seed": 103})
    (out / "campaign").mkdir()
    (out / "campaign" / "manifest.json").write_text(json.dumps({"config": {}, "inventory": {"jobs": jobs}}))
    # the windows carry the ensemble's seconds, so that the cost table is read too
    windows = [{**w, "ensemble_runtime_s": 1.0} for w in C.read_jsonl(out / "windows.jsonl")]
    (out / "windows.jsonl").write_text("\n".join(json.dumps(w) for w in windows) + "\n")
    done = subprocess.run([sys.executable, "-m", "conf_pipeline.report", "--out-dir", str(out), "--contrasts"],
                          cwd=C.REPO_ROOT, capture_output=True, text=True, env={**os.environ, "PYTHONHASHSEED": "0"})
    assert done.returncode == 0, done.stderr
    rep = out / "report" / "contrasts"
    cov = pd.read_csv(rep / "coverage.csv").set_index("arm")
    # 7 streams: 14 fixed runs and 28 online runs per arm of DenStream and SOStream; the variant's 35 are in no count
    assert cov.loc["default", ["n_jobs_expected", "n_jobs_on_file", "n_missing"]].tolist() == [14, 14, 0]
    assert cov.loc["frozen_prefix", ["n_jobs_expected", "n_jobs_on_file", "n_missing"]].tolist() == [28, 28, 0]
    assert cov.loc["confstream", ["n_jobs_expected", "n_jobs_on_file", "n_missing"]].tolist() == [29, 28, 1]
    costs = pd.read_csv(rep / "costs.csv")
    assert costs.query("contrast == 'confstream-frozen_prefix' and group == 'all'")["n_cells"].tolist() == [14]
    md = (rep / "contrasts.md").read_text(encoding="utf-8")
    assert md.count("DenStreamPatchedFast") == 1
    assert ("**Left out by design.** `DenStreamPatchedFast`, the implementation variant of `DenStream` (35 jobs in "
            "the campaign's inventory, 35 on file).") in md
    assert md.index("**Left out by design.**") > md.index("## Coverage per arm")
```

Thêm vào cuối `tests/test_v2_campaign_groups.py`

```python
def test_a_group_may_run_a_part_of_the_arms_and_the_inventory_holds_exactly_the_pairs_each_group_runs():
    cfg = _cfg(arms=["default", "confstream", "frozen_prefix"])
    cfg["groups"][0]["arms"] = ["default", "confstream"]
    K.check_config(cfg)
    inv = K.inventory(cfg, Path("x"))
    assert {(j["group"], j["arm"]) for j in inv["jobs"]} == {
        ("real", "default"), ("real", "confstream"),
        ("synth", "default"), ("synth", "confstream"), ("synth", "frozen_prefix")}
    assert inv["by_arm"]["frozen_prefix"] == 3                      # the synthetic group's three tuner seeds alone
    commands = [K.run_argv(cfg, g, Path("x"), 1) for g in cfg["groups"]]
    assert [a[a.index("--arms") + 1] for a in commands] == ["default,confstream", "default,confstream,frozen_prefix"]


def test_a_group_arm_the_campaign_does_not_list_or_a_campaign_arm_no_group_runs_is_refused():
    cfg = _cfg()
    cfg["groups"][0]["arms"] = ["confstream", "frozen_prefix"]
    with pytest.raises(SystemExit, match="group real runs the arm frozen_prefix"):
        K.check_config(cfg)
    cfg = _cfg()
    for g in cfg["groups"]:
        g["arms"] = ["default"]
    with pytest.raises(SystemExit, match="no group runs the campaign's arms \\['confstream'\\]") as refused:
        K.check_config(cfg)
    assert "group real runs default" in str(refused.value) and "group synth runs default" in str(refused.value)
    cfg = _cfg()
    cfg["groups"][1]["arms"] = []
    with pytest.raises(SystemExit, match="group synth: arms must be a non-empty list"):
        K.check_config(cfg)
```

Thêm vào cuối `tests/test_v2_stages.py`

```python
def test_the_oracle_stage_reruns_the_reference_alone_for_a_group_that_runs_arms_of_its_own(tmp_path, monkeypatch):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    path, cfg = _cfg(tmp_path, folds=["scale_drift", "k_drift"],
                     groups=[{"name": "g", "algos": ["DBSTREAM"], "folds": ["scale_drift"], "tuner_seeds": [101, 102],
                              "arms": ["confstream"]},
                             {"name": "h", "algos": ["DBSTREAM"], "folds": ["k_drift"], "tuner_seeds": [101]}])
    for g in cfg["groups"]:
        o = K.oracle_argv(cfg, g, tmp_path / "out", 1)
        assert o[o.index("--arms") + 1] == "oracle_static", g["name"]
    out = Path(cfg["out_dir"])
    for stage in ("runs", "sweep"):
        K.main(["--config", str(path), "--stage", stage, "--execute"])
    missing = K.stage_missing(cfg, out, "oracle")
    assert sorted(missing) == ["DBSTREAM/k_drift/oracle_static/seed=101", "DBSTREAM/scale_drift/oracle_static/seed=101",
                               "DBSTREAM/scale_drift/oracle_static/seed=102"]
    K.main(["--config", str(path), "--stage", "oracle", "--execute"])
    ref = [r for r in C.read_jsonl(out / "runs.jsonl") if r["arm"] == "oracle_static"]
    assert sorted((r["fold"], r["seed"]) for r in ref) == [("k_drift", 101), ("scale_drift", 101), ("scale_drift", 102)]
    assert K.stage_missing(cfg, out, "oracle") == [] and K.stage_counts(cfg, out, "oracle") == {"ok": 3}
```

Thêm vào cuối `tests/test_stream_scaling.py`

```python
def test_the_protocol_reads_e8s_six_stationary_controls_raw_like_the_drift_streams_they_control_for(tmp_path):
    from benchmark.datasets.synthetic.param_drift import E8_STATIONARY_SCENARIOS

    from conf_pipeline import _common as C
    from conf_pipeline.run import build_parser, plan_jobs

    controls = ("stationary_k4", "stationary_k10", "fd_stationary_overlap", "fd_stationary_imbalance",
                "fd_stationary_noise", "fd_stationary_irrelevant")
    assert set(E8_STATIONARY_SCENARIOS) == set(controls)
    for f in controls:
        # the group decides how the readings are averaged and stays; only the preprocessing follows the drift streams
        assert C.stream_group(f) == "other_synth" and C.stream_scaling_of(f) == "none", f
        assert C.stream_scaling_of(f, "rolling_standard") == "rolling_standard"
    assert C.stream_scaling_of("fd_abrupt_scale_overlap_late") == "none"
    assert {C.stream_scaling_of(f) for f in ("static_overlap", "incremental_drift", "evolving")} == {"rolling_standard"}
    args = ["--algos", "DBSTREAM", "--folds", "fd_stationary_noise,fd_abrupt_count_noise_late,static_overlap",
            "--arms", "default", "--out-dir", str(tmp_path / "o"), "--h", "500"]
    jobs = plan_jobs(build_parser().parse_args(args))[0]
    assert {j["fold"]: j["stream_scaling"] for j in jobs} == {
        "fd_stationary_noise": "none", "fd_abrupt_count_noise_late": "none", "static_overlap": "rolling_standard"}
```

Thêm vào cuối `tests/test_v2_campaign_files.py`

```python
def test_e8_runs_the_mechanism_branches_on_ten_streams_that_see_each_kind_of_change_once_early_and_once_late():
    from collections import Counter

    cfg = K.load_config(DIR / "e8_factorial.json")
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    mech = B.e8_mechanism_folds()
    assert mech == ["fd_abrupt_location_overlap_early", "fd_abrupt_location_imbalance_late",
                    "fd_abrupt_scale_overlap_late", "fd_abrupt_scale_imbalance_early",
                    "fd_abrupt_density_overlap_early", "fd_abrupt_density_imbalance_late",
                    "fd_abrupt_count_overlap_late", "fd_abrupt_count_imbalance_early",
                    "fd_stationary_overlap", "fd_stationary_imbalance"]
    drift = [RV.design_of(f) for f in mech[:8]]
    assert {d["type"] for d in drift} == {"abrupt"} and {d["difficulty"] for d in drift} == {"overlap", "imbalance"}
    timings = {}
    for d in drift:
        timings.setdefault(d["mechanism"], Counter())[d["timing"]] += 1
    assert timings == {m: Counter(early=1, late=1) for m in ("location", "scale", "density", "count")}
    assert [RV.design_of(f) for f in mech[8:]] == [None, None]
    # why this pair (the builder's comment): under overlap and noise each mechanism would be seen at one timing only
    half = [d for d in map(RV.design_of, B.e8_folds()) if d is not None and d["type"] == "abrupt"]
    timing = lambda diff: {d["mechanism"]: d["timing"] for d in half if d["difficulty"] == diff}  # noqa: E731
    assert timing("overlap") == timing("noise") != timing("imbalance")
    assert cfg["arms"] == [*B.E8_BASE_ARMS, *B.E8_BRANCH_ARMS] == [
        "default", "confstream", "frozen_prefix", "frozen_ensemble", "portfolio_renewal", "random_after_prefix"]
    assert B.E8_BRANCH_ARMS == list(C.BRANCH_ARMS) and set(B.E8_BRANCH_ARMS) <= set(B.E3_ARMS)
    groups = {g["name"]: g for g in cfg["groups"]}
    assert groups["other_streams_three_arms"]["arms"] == B.E8_BASE_ARMS
    assert "arms" not in groups["mechanism_streams_six_arms"] and groups["mechanism_streams_six_arms"]["folds"] == mech
    arms = {}
    for j in inv["jobs"]:
        arms.setdefault(j["fold"], set()).add(j["arm"])
    assert len(arms) == len(B.e8_folds()) == 56
    assert {f for f, a in arms.items() if a == set(cfg["arms"])} == set(mech)
    assert {f for f, a in arms.items() if a == set(B.E8_BASE_ARMS)} == set(B.e8_folds()) - set(mech)
    assert (inv["n_runnable"], inv["n_skipped"]) == (17820, 0)
    assert inv["by_group"] == {"other_streams_three_arms": 46 * 3 * 90, "mechanism_streams_six_arms": 10 * 6 * 90}
    # nine algorithms x ten realisations on every stream and arm a group runs
    cells = Counter((j["fold"], j["arm"]) for j in inv["jobs"])
    assert set(cells.values()) == {90}


def test_e3_runs_frozen_reinit_beside_frozen_prefix_on_every_algorithm_stream_and_seed():
    from conf_pipeline import report

    cfg = K.load_config(DIR / "e3_mechanism_v2.json")
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    assert cfg["arms"][cfg["arms"].index("frozen_prefix") + 1] == "frozen_reinit" and cfg["arms"] == B.E3_ARMS
    assert (inv["n_runnable"], inv["by_arm"]["frozen_reinit"]) == (8505, 1215)
    cells = lambda arm: {(j["algo"], j["fold"], j["seed"]) for j in inv["jobs"] if j["arm"] == arm}  # noqa: E731
    assert cells("frozen_reinit") == cells("frozen_prefix") == cells("confstream")
    assert len(cells("frozen_reinit")) == 9 * (13 * 5 + 7 * 10)
    # the contrast report reads it against the frozen single model and against the online arm
    pairs = {(a, b) for a, b, _ in report.CONTRASTS}
    assert {("frozen_reinit", "frozen_prefix"), ("confstream", "frozen_reinit")} <= pairs


def test_the_e8_contrasts_follow_e3s_and_run_once_on_a_miniature_that_holds_what_the_reading_needs():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    assert names.index("e8 contrasts") == names.index("e3 contrasts") + 1
    assert steps["e8 contrasts"] == {"name": "e8 contrasts", "module": "conf_pipeline.report", "blocking": False,
                                     "args": ["--out-dir", f"{B.OUT}/e8_factorial", *B.CONTRAST_ARGS], "phase": "run"}
    assert names.index("preflight e8 contrasts") == names.index("preflight e8_factorial runs") + 1
    # blocking: no "blocking" key, as every preflight command
    assert steps["preflight e8 contrasts"] == {
        "name": "preflight e8 contrasts", "module": "conf_pipeline.report",
        "args": ["--out-dir", f"{B.OUT}/_preflight/e8_factorial", *B.CONTRAST_ARGS], "phase": "prelock"}
    cfg = K.load_config(runall.step_config(plan, steps["preflight e8_factorial runs"]))
    assert cfg["folds"] == [*B.e8_mechanism_folds()[:2], "fd_stationary_overlap"]
    assert len({C.source_block(f) for f in cfg["folds"]}) == 3          # the interval over blocks is computed
    (group,) = cfg["groups"]
    assert "arms" not in group and group["tuner_seeds"] == [101, 102]   # two halves for the declared split
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    assert {(j["fold"], j["arm"]) for j in inv["jobs"]} == {(f, a) for f in cfg["folds"] for a in cfg["arms"]}
    assert len(cfg["arms"]) == 6 and inv["n_runnable"] == 9 * 3 * 6 * 2
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_conf_campaign.py tests/test_stream_scaling.py tests/test_v2_campaign_files.py tests/test_v2_campaign_groups.py tests/test_v2_stages.py tests/test_v2_runall.py tests/test_conf_report.py tests/test_conf_selection.py tests/test_v2_release.py`
Expected: các test vừa thêm FAIL vì mã chưa có; các test cũ PASS.

- [ ] **Step 3: Sửa mã**

Áp các chỗ sửa theo đúng thứ tự dưới đây.

Trong `conf_pipeline/campaign.py`, thay

```python
    """Refuse a config that ``run`` would not run as written: an unknown arm, algorithm or stream, an
    algorithm in two groups, a protocol key missing, a value locked to the repo's constants that
```

bằng

```python
    """Refuse a config that ``run`` would not run as written: an unknown arm, algorithm or stream, an
    algorithm in two groups, a group's own arms (``arms``) empty or outside the campaign's, an arm of the
    campaign that no group runs, a protocol key missing, a value locked to the repo's constants that
```

Trong `conf_pipeline/campaign.py`, thay

```python
            raise SystemExit(f"group {g['name']} names folds outside the campaign's: {outside}")
```

bằng

```python
            raise SystemExit(f"group {g['name']} names folds outside the campaign's: {outside}")
        # a group may run a part of the campaign's arms (e8_factorial runs the mechanism branches on a part of its
        # streams); a group without the key runs them all
        if "arms" in g:
            if not isinstance(g["arms"], list) or not g["arms"]:
                raise SystemExit(f"group {g['name']}: arms must be a non-empty list (leave the key out to run every "
                                 "arm of the campaign)")
            for a in g["arms"]:
                if a not in cfg["arms"]:
                    raise SystemExit(f"group {g['name']} runs the arm {a}, which is not one of the campaign's arms")
```

Trong `conf_pipeline/campaign.py`, thay

```python
        if not g.get("tuner_seeds"):
            raise SystemExit(f"group {g['name']} names no tuner seed")
```

bằng

```python
        if not g.get("tuner_seeds"):
            raise SystemExit(f"group {g['name']} names no tuner seed")
    # the campaign's arms are exactly the union of what its groups run (its manifest lists them as its arms)
    idle = [a for a in cfg["arms"] if not any(a in g.get("arms", cfg["arms"]) for g in cfg["groups"])]
    if idle:
        raise SystemExit(f"no group runs the campaign's arms {idle} ("
                         + "; ".join(f"group {g['name']} runs {', '.join(g['arms'])}" for g in cfg["groups"]) + ")")
```

Trong `conf_pipeline/campaign.py`, thay

```python
    """The ``conf_pipeline.run`` arguments of one group, exactly as the campaign passes them."""
```

bằng

```python
    """The ``conf_pipeline.run`` arguments of one group, exactly as the campaign passes them: the group's own
    streams and arms where it names them, the campaign's otherwise."""
```

Trong `conf_pipeline/campaign.py`, thay

```python
            "--arms", ",".join(cfg["arms"]),
```

bằng

```python
            "--arms", ",".join(group.get("arms", cfg["arms"])),
```

Trong `conf_pipeline/campaign.py`, thay

```python
def oracle_argv(cfg: dict, group: dict, out_dir: Path, workers: int, dry_run: bool = False) -> list[str]:
    """The ``conf_pipeline.run`` arguments that rerun the selected reference for one group."""
    return run_argv({**cfg, "arms": ["oracle_static"]}, group, out_dir, workers, dry_run=dry_run)
```

bằng

```python
def oracle_config(cfg: dict) -> dict:
    """``cfg`` as its oracle stage runs it: ``oracle_static`` is the one arm of the campaign and of every group
    (the arms a group names of its own are those of the runs stage)."""
    return {**cfg, "arms": ["oracle_static"], "groups": [{**g, "arms": ["oracle_static"]} for g in cfg["groups"]]}


def oracle_argv(cfg: dict, group: dict, out_dir: Path, workers: int, dry_run: bool = False) -> list[str]:
    """The ``conf_pipeline.run`` arguments that rerun the selected reference for one group."""
    return run_argv(oracle_config(cfg), {**group, "arms": ["oracle_static"]}, out_dir, workers, dry_run=dry_run)
```

Trong `conf_pipeline/campaign.py`, thay (đoạn này có 2 lần trong file: thay cả 2 lần)

```python
    inv = inventory(cfg if stage == "runs" else {**cfg, "arms": ["oracle_static"]}, out_dir)
```

bằng

```python
    inv = inventory(cfg if stage == "runs" else oracle_config(cfg), out_dir)
```

Trong `conf_pipeline/_common.py`, thay

```python
#: sensitivity check, and the unscaled twins of the real streams (``UNSCALED_TWIN_FOLDS``) the reverse one.
```

bằng

```python
#: sensitivity check, and the unscaled twins of the real streams (``UNSCALED_TWIN_FOLDS``) the reverse one.
#: E8's stationary controls (``_e8_folds``; their group is ``other_synth``) keep their supplied coordinates as
#: well, so that each is read as the drift streams it controls for.
```

Trong `conf_pipeline/_common.py`, thay

```python
    """The scaling ``rule`` gives ``fold`` (``none`` or ``rolling_standard``): under ``protocol``, the
    parameter-drift group and the unscaled twins of the real streams read their supplied coordinates;
    the scaled twins and every other stream, a stream outside the protocol's lists included, are
    standardised. A rule other than ``protocol`` applies to every fold, twins included."""
```

bằng

```python
    """The scaling ``rule`` gives ``fold`` (``none`` or ``rolling_standard``): under ``protocol``, the
    parameter-drift group, E8's stationary controls and the unscaled twins of the real streams read their
    supplied coordinates; the scaled twins and every other stream, a stream outside the protocol's lists
    included, are standardised. A rule other than ``protocol`` applies to every fold, twins included."""
```

Trong `conf_pipeline/_common.py`, thay

```python
    return "none" if group == "param_drift" else "rolling_standard"
```

bằng

```python
    # E8's stationary controls report in other_synth and are read as the drift streams generated beside them
    if group == "other_synth" and fold in _e8_folds()[1]:
        return "none"
    return "none" if group == "param_drift" else "rolling_standard"
```

Trong `conf_pipeline/run.py`, thay

```python
                             "learned then transformed, on every stream but the parameter-drift group, which keeps its "
                             "coordinates; _common.stream_scaling_of), rolling_standard or none on every stream (none: "
                             "the supplied coordinates, as out/full)")
```

bằng

```python
                             "learned then transformed, on every stream but the parameter-drift group and E8's "
                             "stationary controls, which keep their coordinates; _common.stream_scaling_of), "
                             "rolling_standard or none on every stream (none: the supplied coordinates, as out/full)")
```

Trong `conf_pipeline/report.py`, thay

```python
        " The groups were read under different scalings (the protocol's rule: the parameter-drift streams keep "
        "their coordinates), so a figure pooled over groups (`all`) mixes two preprocessings and is not a "
        "result of either; read the groups apart, and the parameter-drift group beside its scaled twins "
```

bằng

```python
        " The groups were read under different scalings (the protocol's rule: the parameter-drift streams and "
        "E8's stationary controls keep their coordinates), so a figure pooled over groups (`all`) mixes two "
        "preprocessings and is not a result of either; read the groups apart, and the parameter-drift group "
        "beside its scaled twins "
```

Trong `conf_pipeline/README.md`, thay

```text
the parameter-drift group keeps its supplied coordinates and every other stream is standardised.
```

bằng

```text
the parameter-drift group and E8's stationary controls (`stationary_k4`, `stationary_k10`, `fd_stationary_<difficulty>`, reported in `other_synth`) keep their supplied coordinates and every other stream is standardised.
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
E3_ARMS = ["frozen_prefix", "frozen_ensemble", "portfolio_renewal", "random_after_prefix", "confstream",
           "frozen_prefix_matched"]
```

bằng

```python
E3_ARMS = ["frozen_prefix", "frozen_reinit", "frozen_ensemble", "portfolio_renewal", "random_after_prefix",
           "confstream", "frozen_prefix_matched"]
#: The factorial's arms on every stream of its design, and the mechanism branches (those of ``E3_ARMS``, the keys
#: of ``_common.BRANCH_ARMS``) it runs on a part of the design besides (``e8_mechanism_folds``).
E8_BASE_ARMS = ["default", "confstream", "frozen_prefix"]
E8_BRANCH_ARMS = ["frozen_ensemble", "portfolio_renewal", "random_after_prefix"]
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    return [*factorial_scenarios(fraction="half"), "stationary_k4", "stationary_k10", "k_drift_same_ids",
            "mixed_drift_same_ids"]
```

bằng

```python
    return [*factorial_scenarios(fraction="half"), "stationary_k4", "stationary_k10", "k_drift_same_ids",
            "mixed_drift_same_ids"]


def e8_mechanism_folds() -> list[str]:
    """The streams of e8_factorial that also run the mechanism branches: of the half fraction, the abrupt
    streams of the difficulties overlap and imbalance (eight: each of the four mechanisms of change once early
    and once late), then the stationary controls of those two difficulties."""
    from benchmark.datasets.synthetic.param_drift import factorial_scenarios

    # the half fraction gives each (mechanism, difficulty) one timing: under overlap and imbalance each mechanism
    # of change is seen once early and once late, where under overlap and noise (the other natural pair) location
    # and density would only be seen early and scale and count only late
    pair = ("overlap", "imbalance")
    drift = [f for f in factorial_scenarios(fraction="half", controls=False)
             if f.startswith("fd_abrupt_") and f.split("_")[3] in pair]
    return [*drift, *(f"fd_stationary_{d}" for d in pair)]
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    out["e8_factorial"] = _campaign(
        "e8_factorial", "Review point 8: the half-fraction factorial of drift type, mechanism, difficulty and "
        "timing, its stationary controls and the same-identity variants, ten realisations each.",
        [], e8_folds(), ["default", "confstream", "frozen_prefix"])
```

bằng

```python
    mechanism = e8_mechanism_folds()
    out["e8_factorial"] = _campaign(
        "e8_factorial", "Review point 8: the half-fraction factorial of drift type, mechanism, difficulty and "
        "timing, its stationary controls and the same-identity variants, ten realisations each. The default, "
        "online and frozen-prefix arms run on every stream; the mechanism branches also run on ten of them "
        "(build_v2.e8_mechanism_folds): the abrupt streams of the difficulties overlap and imbalance, each "
        "mechanism of change once early and once late, and the stationary controls of those two difficulties.",
        [], e8_folds(), [*E8_BASE_ARMS, *E8_BRANCH_ARMS],
        groups=[{"name": "other_streams_three_arms", "algos": ALGOS,
                 "folds": [f for f in e8_folds() if f not in mechanism], "tuner_seeds": SYNTH_SEEDS,
                 "arms": list(E8_BASE_ARMS)},
                {"name": "mechanism_streams_six_arms", "algos": ALGOS, "folds": mechanism,
                 "tuner_seeds": SYNTH_SEEDS}])
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
#: The tuner seeds of a preflight miniature: one, except for ``e3_mechanism_v2``, whose contrast report splits the
#: replicates of a cell into two halves (filter / read) under the declared ``headroom.split``: with one seed there
#: is nothing to read, so its miniature runs two.
```

bằng

```python
#: The campaigns that run the mechanism branches, by the short name their steps carry: the plan reads their paired
#: contrasts (``report --contrasts``) once on the miniature before the lock (``preflight <name> contrasts``) and
#: once on the runs (``<name> contrasts``). full_v2's contrasts are read on its runs only.
CONTRAST_CAMPAIGNS = {"e3_mechanism_v2": "e3", "e8_factorial": "e8"}
#: The tuner seeds of a preflight miniature: one, except for the campaigns of ``CONTRAST_CAMPAIGNS``, whose
#: contrast report splits the replicates of a cell into two halves (filter / read) under the declared
#: ``headroom.split``: with one seed there is nothing to read, so their miniatures run two.
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    wanted = PREFLIGHT_FOLDS_E3 if name == "e3_mechanism_v2" else PREFLIGHT_FOLDS
    folds = [f for f in cfg["folds"] if f in wanted] or cfg["folds"][:2]
```

bằng

```python
    if name == "e8_factorial":
        # what its contrast report reads: two streams the mechanism branches run on and the stationary control of
        # the first one's difficulty, three source blocks, so that the interval over blocks is computed
        folds = [*e8_mechanism_folds()[:2], "fd_stationary_overlap"]
    else:
        wanted = PREFLIGHT_FOLDS_E3 if name == "e3_mechanism_v2" else PREFLIGHT_FOLDS
        folds = [f for f in cfg["folds"] if f in wanted] or cfg["folds"][:2]
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
            "groups": [{"name": "preflight", "algos": algos, "tuner_seeds": list(PREFLIGHT_SEEDS_E3 if name == "e3_mechanism_v2" else PREFLIGHT_SEEDS)}],
```

bằng

```python
            "groups": [{"name": "preflight", "algos": algos,
                        "tuner_seeds": list(PREFLIGHT_SEEDS_E3 if name in CONTRAST_CAMPAIGNS else PREFLIGHT_SEEDS)}],
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        if name == "e3_mechanism_v2":
```

bằng

```python
        if name in CONTRAST_CAMPAIGNS:
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
            steps.append({"name": "preflight e3 contrasts", "module": "conf_pipeline.report",
                          "args": ["--out-dir", f"{OUT}/_preflight/e3_mechanism_v2", *CONTRAST_ARGS]})
```

bằng

```python
            steps.append({"name": f"preflight {CONTRAST_CAMPAIGNS[name]} contrasts", "module": "conf_pipeline.report",
                          "args": ["--out-dir", f"{OUT}/_preflight/{name}", *CONTRAST_ARGS]})
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
            ("e3 contrasts", "conf_pipeline.report",
             ["--out-dir", f"{OUT}/e3_mechanism_v2", *CONTRAST_ARGS]),
```

bằng

```python
            *((f"{tag} contrasts", "conf_pipeline.report", ["--out-dir", f"{OUT}/{name}", *CONTRAST_ARGS])
              for name, tag in CONTRAST_CAMPAIGNS.items()),
```

Trong `conf_pipeline/report.py`, thay

```python
    ok = runs[runs["status"] == "ok"]
    ids = [c for c in _RUN_ID if c in win and c in ok]
```

bằng

```python
    # the cells the contrasts read: an implementation variant is left out by design (analysis_support.run_table)
    ok = runs[(runs["status"] == "ok") & ~runs["algo"].isin(list(C.IMPL_VARIANTS))]
    ids = [c for c in _RUN_ID if c in win and c in ok]
```

Trong `conf_pipeline/report.py`, thay

```python
        for j in inv.get("jobs", []):
            expected[j["arm"]] = expected.get(j["arm"], 0) + 1
```

bằng

```python
        for j in inv.get("jobs", []):
            # an implementation variant is left out of every contrast by design (analysis_support.run_table), so
            # it is not expected either; contrasts.md names it once (left_out_lines)
            if j.get("algo") in C.IMPL_VARIANTS:
                continue
            expected[j["arm"]] = expected.get(j["arm"], 0) + 1
```

Trong `conf_pipeline/report.py`, thay

```python
def write_contrasts(out_dir: Path, rep_dir: Path | None = None, threshold: float = C.MIN_CEILING_GAIN,
```

bằng

```python
def left_out_lines(out_dir: Path) -> list[str]:
    """The note of ``contrasts.md`` on the algorithms its contrasts leave out by design, or nothing: the
    implementation variants (``_common.IMPL_VARIANTS``) that ``out_dir``'s run rows or its campaign's inventory
    hold, each with its jobs in the inventory and its runs on file (latest attempts, skips aside).
    ``analysis_support.run_table`` drops them, as each is read against the River class it re-implements
    (``analyze.impl_table``), never beside the protocol algorithms; ``coverage.csv`` and ``costs.csv`` leave them
    out too, so a job counted missing is one a contrast should have read."""
    from .analysis_support import latest_attempts

    out_dir = Path(out_dir)
    on_file: dict[str, int] = {}
    if (out_dir / "runs.jsonl").exists():
        for r in latest_attempts(C.read_jsonl(out_dir / "runs.jsonl")).values():
            if r.get("algo") in C.IMPL_VARIANTS and r.get("status") != "skipped":
                on_file[r["algo"]] = on_file.get(r["algo"], 0) + 1
    camp = out_dir / "campaign" / "manifest.json"
    jobs = json.loads(camp.read_text(encoding="utf-8")).get("inventory", {}).get("jobs") if camp.exists() else None
    planned = {a: sum(1 for j in jobs if j.get("algo") == a) for a in C.IMPL_VARIANTS} if jobs is not None else {}
    left = [a for a in sorted(C.IMPL_VARIANTS) if on_file.get(a) or planned.get(a)]
    if not left:
        return []
    named = "; ".join(f"`{a}`, the implementation variant of `{C.IMPL_VARIANTS[a]}` ("
                      + (f"{planned[a]} jobs in the campaign's inventory, " if jobs is not None else "")
                      + f"{on_file.get(a, 0)} on file)" for a in left)
    return [f"**Left out by design.** {named}. An implementation variant (`_common.IMPL_VARIANTS`) is read against "
            "the River class it re-implements, never beside the protocol algorithms: no contrast here reads it, "
            "and the table below neither expects nor counts its jobs (nor does `costs.csv`). A job the table counts "
            "as missing is one a contrast should have read.", ""]


def write_contrasts(out_dir: Path, rep_dir: Path | None = None, threshold: float = C.MIN_CEILING_GAIN,
```

Trong `conf_pipeline/report.py`, thay

```python
    lines += ["## Coverage per arm", "",
```

bằng

```python
    lines += ["## Coverage per arm", "", *left_out_lines(out_dir),
```

- [ ] **Step 4: Các phép kiểm cũ đổi theo**

Trong `tests/test_stream_scaling.py`, thay

```python
def test_the_protocol_keeps_the_parameter_drift_group_raw_and_scales_its_twins_and_everything_else():
```

bằng

```python
def test_the_protocol_keeps_the_parameter_drift_group_raw_and_scales_its_twins_and_the_other_groups_but_e8s_controls():
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
        "preflight static reference (declared path)", "preflight primary contrasts", "preflight e3 contrasts",
        "preflight fidelity_v2_birch_global5 beside full_v2", "preflight fidelity_v2_birch_global20 beside full_v2",
```

bằng

```python
        "preflight static reference (declared path)", "preflight primary contrasts", "preflight e3 contrasts",
        "preflight e8 contrasts", "preflight fidelity_v2_birch_global5 beside full_v2",
        "preflight fidelity_v2_birch_global20 beside full_v2",
```

Trong `tests/test_v2_campaign_files.py`, thay (đoạn này có 2 lần trong file: thay cả 2 lần)

```python
    assert len(plan["steps"]) == 73
```

bằng

```python
    assert len(plan["steps"]) == 75
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert set(steps) == {"preflight e3 contrasts", "full_v2 contrasts", "e3 contrasts"}
```

bằng

```python
    assert set(steps) == {"preflight e3 contrasts", "preflight e8 contrasts", "full_v2 contrasts", "e3 contrasts",
                          "e8 contrasts"}
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
def test_only_the_miniature_of_the_mechanism_campaign_runs_two_tuner_seeds_so_that_the_headroom_split_has_a_half_to_read():
```

bằng

```python
def test_only_the_miniatures_the_contrast_report_reads_run_two_tuner_seeds_so_that_the_headroom_split_has_a_half():
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert seeds["preflight e3_mechanism_v2 runs"] == {(101, 102)}
    assert all(v == {(101,)} for k, v in seeds.items() if k != "preflight e3_mechanism_v2 runs"), seeds
```

bằng

```python
    two = {"preflight e3_mechanism_v2 runs", "preflight e8_factorial runs"}
    assert all(seeds[k] == {(101, 102)} for k in two), seeds
    assert all(v == {(101,)} for k, v in seeds.items() if k not in two), seeds
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert [s["phase"] for s in plan["steps"]] == ["prelock"] * 26 + ["run"] * 47      # counted here, not derived
```

bằng

```python
    assert [s["phase"] for s in plan["steps"]] == ["prelock"] * 27 + ["run"] * 48      # counted here, not derived
```

- [ ] **Step 5: Sinh lại các file campaign**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: các file của `e3_mechanism_v2` và `e8_factorial` và `v2_all.json` đổi; kế hoạch có 75 bước (27 `prelock`, 48 `run`).

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_conf_campaign.py tests/test_stream_scaling.py tests/test_v2_campaign_files.py tests/test_v2_campaign_groups.py tests/test_v2_stages.py tests/test_v2_runall.py tests/test_conf_report.py tests/test_conf_selection.py tests/test_v2_release.py`
Expected: mọi test PASS (310 test trên bản đã thử).

- [ ] **Step 7: Câu commit gợi ý (không chạy git)**

`feat(prelock): the mechanism branches on a balanced part of the factorial, frozen_reinit in the mechanism campaign, the stationary controls read raw; the contrasts' coverage counts what they read`


---

### Task 3: Những gì được kiểm trước khi bất cứ thứ gì chạy

**Files:**
- Create: `conf_pipeline/data_check.py`
- Modify: `conf_pipeline/campaigns/build_v2.py`
- Modify: `conf_pipeline/release.py`
- Sinh lại: các file JSON dưới `conf_pipeline/campaigns/` (không sửa tay)
- Test: `tests/test_v2_campaign_files.py`
- Test: `tests/test_data_check.py`
- Test: `tests/test_v2_release.py`

**Vì sao.** Ba hỏng hóc dưới đây chỉ lộ ra sau khi khoá, lúc không sửa được gì nữa mà không chạy lại từ đầu:

1. Tác giả sửa `build_v2.py` (một quyết định) rồi quên sinh lại các file campaign. Kế hoạch khi đó vẫn chạy, nhất quán, dưới các file của quyết định cũ. Lúc khởi động không có gì so file trên đĩa với thứ bộ sinh viết ra; chỉ một test làm việc đó, và test không thuộc về một lần khởi động.
2. Những gì kế hoạch biết về 13 luồng thật (`build_v2.STREAM_WINDOWS`: nó quyết định điểm dừng nào chạy trên luồng nào, và các phép đọc đếm cửa sổ ra sao) với bốn luồng được lấy từ một lần chạy cũ, không phải từ dữ liệu trên máy này. Một luồng ngắn hơn, hoặc thiếu, chỉ lộ ra khi một campaign chạm tới nó.
3. Hai phép đọc của lần chạy chính chưa từng được thử trước khi khoá: `challenger timing audit` (chặn) và `partition identity on the run`. Nếu phép thứ nhất hỏng thì kế hoạch dừng ngay sau campaign dài nhất.

**Điều task này làm.**

- `python -m conf_pipeline.campaigns.build_v2 --check` so từng file mà bộ sinh viết ra với file trên đĩa và không ghi gì. Nó là bước đầu tiên của kế hoạch: `precheck campaign files` (chặn, pha `prelock`).
- Module mới `conf_pipeline.data_check` nạp từng luồng như một lần chạy nạp, ghi số điểm đọc được, số chiều, số nhãn, cửa sổ cuối và mã băm của dãy điểm (đúng mã băm mà một lần chạy ghi lại), và báo lỗi khi cửa sổ cuối khác con số kế hoạch đã ghi. Bước thứ hai của kế hoạch: `precheck data of the real streams` (chặn).
- Hai phép kiểm của lần chạy chính được thử trên bản thu nhỏ của `full_v2`: `preflight challenger timing audit` và `preflight partition identity` (đều chặn). Bước thật `partition identity on the run` vẫn không chặn: phép đọc này không có tiêu chí đạt hay không đạt (nó ghi các bảng mô tả), nên thứ duy nhất có thể chặn là một lần hỏng, và lần thử trên bản thu nhỏ là nơi một lần hỏng được tìm ra.
- Timeout của bản thu nhỏ từ 1 800 lên 3 600 giây: ngày 20/11/2026 mỗi job của hai bản thu nhỏ BIRCH mất khoảng 750 giây.

**Interfaces:**
- Consumes: kế hoạch 75 bước của Task 2.
- Produces: `build_v2 --check`; `conf_pipeline.data_check` (`--folds`, `--n-samples`, `--h`, `--expect`, `--out`); tiền tố tên bước `precheck ` thuộc pha `prelock`.

- [ ] **Step 1: Viết test**

Tạo file `tests/test_data_check.py` với nội dung

```python
"""The data check before a plan runs (conf_pipeline.data_check): each fold read as a run reads it, on generated
streams, so that no test needs the real data files."""
import json
import os
import subprocess
import sys
from itertools import islice

from conf_pipeline import _common as C
from conf_pipeline import data_check as DC
from conf_pipeline import manifest as M
from conf_pipeline.campaigns import build_v2 as B


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_each_fold_is_counted_and_digested_over_the_capped_stream_a_run_reads(tmp_path, capsys):
    out = tmp_path / "check" / "data_check.json"
    assert DC.main(["--folds", "static_easy,scale_drift", "--n-samples", "1000", "--h", "300",
                    "--out", str(out)]) == 0
    got = _read(out)
    assert got["request"] == {"folds": ["static_easy", "scale_drift"], "n_samples": 1000, "h": 300, "expect": None}
    assert got["code_sha256"] == M.code_fingerprint() and got["problems"] == []
    for fold in ("static_easy", "scale_drift"):
        points = list(islice(C.load_fold(fold, n_samples=1000), 1000))
        digest = M.StreamDigest()
        for x, y in points:
            digest.update(x, y)
        entry = got["streams"][fold]
        assert entry["stream_sha256"] == digest.hexdigest() and entry["error"] is None
        # 1000 observations under h 300: three whole windows, numbered 0, 1 and 2
        assert (entry["n_samples"], entry["last_window"]) == (1000, 2)
        assert entry["n_features"] == len(points[0][0]) and entry["n_labels"] == len({y for _, y in points})
        assert entry["source"] == C.fold_source(fold) and entry["data_seed"] == C.DATA_SEED
    assert "static_easy: 1000 observations" in capsys.readouterr().out
    assert not list(out.parent.glob("*.tmp"))


def test_the_last_window_is_counted_as_the_plan_counts_it():
    # build_v2.STREAM_WINDOWS: a generated stream at the cap, 100 000 observations under h 1000, ends at window 99
    assert all(DC.last_window(C.N_SAMPLES_CAP, C.H) == B.STREAM_WINDOWS[f] == 99 for f in C.SYNTH_FOLDS)
    assert (DC.last_window(52_999, 1000), DC.last_window(999, 1000)) == (51, None)


def test_a_stream_shorter_than_the_cap_is_read_whole(tmp_path, monkeypatch):
    points = [({"a": float(i), "b": 1.0}, i % 3) for i in range(1300)]
    monkeypatch.setattr(C, "load_fold", lambda name, n_samples=None, data_seed=C.DATA_SEED: iter(points))
    out = tmp_path / "c.json"
    assert DC.main(["--folds", "short", "--n-samples", "5000", "--h", "500", "--out", str(out)]) == 0
    entry = _read(out)["streams"]["short"]
    assert (entry["n_samples"], entry["last_window"], entry["n_features"], entry["n_labels"]) == (1300, 1, 2, 3)


def test_a_last_window_other_than_the_expected_one_is_a_problem_written_to_the_file(tmp_path, capsys):
    out = tmp_path / "c.json"
    assert DC.main(["--folds", "static_easy,scale_drift", "--n-samples", "1000", "--h", "300",
                    "--expect", "static_easy=5,scale_drift=2", "--out", str(out)]) == 1
    got = _read(out)
    assert got["request"]["expect"] == {"static_easy": 5, "scale_drift": 2}
    (problem,) = got["problems"]
    assert problem.startswith("static_easy:") and "last window 2" in problem and "expected 5" in problem
    assert problem in capsys.readouterr().out


def test_a_fold_that_cannot_be_loaded_is_a_recorded_problem_and_the_others_are_still_read(tmp_path):
    out = tmp_path / "c.json"
    assert DC.main(["--folds", "no_such_stream,static_easy", "--n-samples", "1000", "--h", "300",
                    "--out", str(out)]) == 1
    got = _read(out)
    bad = got["streams"]["no_such_stream"]
    assert "unknown fold" in bad["error"] and bad["stream_sha256"] is None and bad["source"] is None
    assert got["streams"]["static_easy"]["error"] is None and got["streams"]["static_easy"]["n_samples"] == 1000
    (problem,) = got["problems"]
    assert problem.startswith("no_such_stream:") and "unknown fold" in problem


def test_the_digest_and_the_last_window_are_those_a_run_of_the_fold_records(tmp_path):
    """Both commands through their command line: a run of the fold at the cap, under the protocol's scaling,
    records on its run row the digest the check took and numbers its last window as the check counts it."""
    env = {**os.environ, "PYTHONHASHSEED": "0"}
    run = subprocess.run(
        [sys.executable, "-m", "conf_pipeline.run", "--algos", "DenStream", "--folds", "static_easy", "--seeds", "1",
         "--seed-policy", "shared", "--arms", "default", "--n-samples", "1000", "--h", "300", "--stream-scaling",
         "protocol", "--workers", "1", "--out-dir", str(tmp_path / "run")],
        capture_output=True, text=True, cwd=str(C.REPO_ROOT), env=env)
    assert run.returncode == 0, run.stderr
    check = subprocess.run(
        [sys.executable, "-m", "conf_pipeline.data_check", "--folds", "static_easy", "--n-samples", "1000",
         "--h", "300", "--expect", "static_easy=2", "--out", str(tmp_path / "c.json")],
        capture_output=True, text=True, cwd=str(C.REPO_ROOT), env=env)
    assert check.returncode == 0, check.stderr
    entry = _read(tmp_path / "c.json")["streams"]["static_easy"]
    (row,) = [json.loads(line) for line in (tmp_path / "run" / "runs.jsonl").read_text().splitlines()]
    assert row["status"] == "ok" and row["stream_sha256"] == entry["stream_sha256"]
    assert row["stream_n_samples"] == entry["n_samples"] == 1000
    windows = [json.loads(line)["window"] for line in (tmp_path / "run" / "windows.jsonl").read_text().splitlines()]
    assert max(windows) == entry["last_window"] == 2
```

Thêm vào cuối `tests/test_v2_campaign_files.py`

```python
def _copy_of_the_campaign_files(tmp_path, monkeypatch):
    """A copy of the generated files in ``tmp_path``, which the builder then reads as its own dir."""
    for name in B.files():
        (tmp_path / name).write_bytes((DIR / name).read_bytes())
    monkeypatch.setattr(B, "HERE", tmp_path)


def test_the_check_of_the_campaign_files_passes_on_what_the_generator_writes_and_writes_nothing(
        tmp_path, monkeypatch, capsys):
    _copy_of_the_campaign_files(tmp_path, monkeypatch)
    before = {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()}
    assert B.main(["--check"]) == 0
    assert capsys.readouterr().out == f"the {len(B.files())} files in {tmp_path} are what the generator writes\n"
    assert {p.name: p.stat().st_mtime_ns for p in tmp_path.iterdir()} == before


def test_the_check_names_a_campaign_file_that_differs_or_is_missing_and_exits_1(tmp_path, monkeypatch, capsys):
    _copy_of_the_campaign_files(tmp_path, monkeypatch)
    changed = tmp_path / "e8_factorial.json"
    changed.write_text(changed.read_text(encoding="utf-8").replace('"default"', '"scaled_default"', 1),
                       encoding="utf-8")
    assert B.main(["--check"]) == 1
    out = capsys.readouterr().out.splitlines()
    assert out[0] == f"differs: {changed}" and len(out) == 2 and out[1].startswith(f"1 of the {len(B.files())} files")
    assert changed.read_text(encoding="utf-8") != B.files()["e8_factorial.json"]           # it wrote nothing
    (tmp_path / B.DECLARED_FILE).unlink()
    assert B.main(["--check"]) == 1
    assert f"missing: {tmp_path / B.DECLARED_FILE}" in capsys.readouterr().out.splitlines()
    assert not (tmp_path / B.DECLARED_FILE).exists()


def test_the_check_finds_a_decision_edited_in_the_builder_and_not_regenerated(tmp_path, monkeypatch, capsys):
    _copy_of_the_campaign_files(tmp_path, monkeypatch)
    monkeypatch.setitem(B.OPERATIONAL, "timeout_s", B.OPERATIONAL["timeout_s"] + 3600)
    assert B.main(["--check"]) == 1
    out = capsys.readouterr().out
    assert f"differs: {tmp_path / 'full_v2.json'}" in out and B.DECLARED_FILE not in out


def test_the_check_of_the_campaign_files_runs_through_its_command_line():
    import os
    import subprocess
    import sys

    proc = subprocess.run([sys.executable, "-m", "conf_pipeline.campaigns.build_v2", "--check"], capture_output=True,
                          text=True, cwd=str(C.REPO_ROOT), env={**os.environ, "PYTHONHASHSEED": "0"})
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert proc.stdout == f"the {len(B.files())} files in {B.HERE} are what the generator writes\n"


def test_the_plan_opens_with_the_check_of_the_campaign_files_and_of_the_real_streams():
    from conf_pipeline import data_check as DC

    plan = runall.load_plan(DIR / "v2_all.json")
    first, second = plan["steps"][:2]
    # blocking (no "blocking" key, as every prelock command) and of the prelock phase
    assert first == {"name": "precheck campaign files", "module": "conf_pipeline.campaigns.build_v2",
                     "args": ["--check"], "phase": "prelock"}
    assert second["name"] == "precheck data of the real streams" and second["module"] == "conf_pipeline.data_check"
    assert "blocking" not in second and second["phase"] == "prelock" and "precheck " in B.PRELOCK_STEPS
    args = DC.build_parser().parse_args(second["args"])
    assert args.folds == list(C.REAL_FOLDS_V2) == B.REAL
    assert (args.n_samples, args.h) == (B.PROTOCOL["n_samples"], B.PROTOCOL["h"]) == (C.N_SAMPLES_CAP, C.H)
    assert args.expect == {f: B.STREAM_WINDOWS[f] for f in B.REAL}
    assert args.out == Path(plan["state_dir"]) / "data_check.json"


def test_the_two_readings_of_the_main_run_are_tried_on_full_v2s_miniature_with_the_real_steps_arguments():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    full, mini = f"{B.OUT}/full_v2", f"{B.OUT}/_preflight/full_v2"
    for pre, real in (("preflight challenger timing audit", "challenger timing audit"),
                      ("preflight partition identity", "partition identity on the run")):
        p, r = steps[pre], steps[real]
        assert "blocking" not in p and p["phase"] == "prelock" and p["module"] == r["module"]
        assert p["args"] == [mini if a == full else a for a in r["args"]] and mini in p["args"]
        assert names.index("preflight full_v2 oracle") < names.index(pre) < names.index("full_v2 runs")
    # the real timing audit stops the plan; the identity reading has no pass criterion and does not
    assert "blocking" not in steps["challenger timing audit"] and "--strict" in steps["challenger timing audit"]["args"]
    assert steps["partition identity on the run"]["blocking"] is False
    # what both read is what the miniature writes: snapshot readings, member logs, and the arms the audit checks
    cfg = K.load_config(runall.step_config(plan, steps["preflight full_v2 runs"]))
    assert cfg["out_dir"] == mini and {"confstream", "frozen_prefix"} <= set(cfg["arms"])
    argv = K.run_argv(cfg, cfg["groups"][0], Path(mini), 1)
    assert {"--snapshot-eval", "--log-members"} <= set(argv)


def test_every_miniature_job_has_an_hour():
    plan = runall.load_plan(DIR / "v2_all.json")
    minis = [s for s in plan["steps"] if s["name"].startswith("preflight ") and "campaign" in s]
    assert {"preflight fidelity_v2_birch_global5 runs", "preflight fidelity_v2_birch_global20 runs"} <= {
        s["name"] for s in minis}
    for s in minis:
        cfg = K.load_config(runall.step_config(plan, s))
        argv = K.run_argv(cfg, cfg["groups"][0], Path(cfg["out_dir"]), 1)
        assert cfg["operational"]["timeout_s"] == 3600 and argv[argv.index("--timeout") + 1] == "3600", s["name"]
```

Thêm vào cuối `tests/test_v2_release.py`

```python
def _checked_plan(tmp_path):
    """A plan with the data check before the runs, its file, and two out dirs: the run (cap 100 000) and a
    preflight (cap 3 000), whose manifests recorded the digests of the streams they read."""
    def manifest(name, streams):
        d = _out_dir(tmp_path, name)
        (d / "manifest.json").write_text(json.dumps({"streams": {
            key: {"fold": key.split("/")[0], "n_samples_cap": cap, "data_seed": seed, "content_sha256": sha}
            for key, (cap, seed, sha) in streams.items()}}))

    manifest("full_v2", {"covtype": (100000, None, "aa"), "covtype_raw": (100000, None, "aa"),
                         "kdd99": (100000, None, "k-other"), "scale_drift/data_seed=1001": (100000, 1001, "bb")})
    manifest("_preflight/full_v2", {"covtype": (3000, None, "a-at-3000"), "rialto": (3000, None, "r-at-3000")})
    check = {"request": {"folds": ["covtype", "kdd99", "rialto"], "n_samples": 100000, "h": 1000, "expect": None},
             "code_sha256": "c0de", "problems": [],
             "streams": {"covtype": {"stream_sha256": "aa", "data_seed": None},
                         "kdd99": {"stream_sha256": "kk", "data_seed": None},
                         "rialto": {"stream_sha256": "rr", "data_seed": None}}}
    (tmp_path / "state").mkdir()
    (tmp_path / "state" / "data_check.json").write_text(json.dumps(check))
    plan = {"name": "p", "state_dir": str(tmp_path / "state"), "steps": [
        {"name": "precheck data", "module": "conf_pipeline.data_check",
         "args": ["--folds", "covtype,kdd99,rialto", "--out", str(tmp_path / "state" / "data_check.json")]},
        {"name": "rep", "module": "conf_pipeline.report", "args": ["--out-dir", "conf_pipeline/out/full_v2"]}]}
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan))
    return path


def test_the_bundle_carries_the_pre_run_digests_and_says_whether_the_runs_recorded_the_same(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = _checked_plan(tmp_path)
    dirs = [Path("conf_pipeline/out/_preflight/full_v2"), Path("conf_pipeline/out/full_v2")]
    bundle = RL.build(dirs, tmp_path / "bundle", plan_path=path, provenance=PROV, code_archives=False)
    assert (bundle / "data_check.json").read_bytes() == (tmp_path / "state" / "data_check.json").read_bytes()
    got = json.loads((bundle / "data_check_against_runs.json").read_text())
    assert got["n_samples"] == 100000
    # the twin reads the points of the fold it copies; the preflight read covtype at another cap and is left out
    assert got["streams"]["covtype"] == {"pre_run": "aa", "recorded": {"full_v2/covtype": "aa",
                                                                       "full_v2/covtype_raw": "aa"}, "matches": True}
    assert got["streams"]["kdd99"]["matches"] is False
    assert got["streams"]["rialto"] == {"pre_run": "rr", "recorded": {}, "matches": None}
    files = json.loads((bundle / "MANIFEST.json").read_text())["files"]
    assert {"data_check.json", "data_check_against_runs.json", "data_checksums.json"} <= set(files)
    assert RL.verify(bundle) == []


def test_a_plan_whose_data_check_has_not_written_its_file_is_released_without_it(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = _checked_plan(tmp_path)
    (tmp_path / "state" / "data_check.json").unlink()
    bundle = RL.build([Path("conf_pipeline/out/full_v2")], tmp_path / "bundle", plan_path=path, provenance=PROV,
                      code_archives=False)
    assert not (bundle / "data_check.json").exists() and not (bundle / "data_check_against_runs.json").exists()
    assert RL.verify(bundle) == []
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_campaign_files.py tests/test_v2_runall.py tests/test_v2_release.py tests/test_data_check.py`
Expected: các test vừa thêm FAIL vì mã chưa có; các test cũ PASS.

- [ ] **Step 3: Sửa mã**

Áp các chỗ sửa theo đúng thứ tự dưới đây.

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    python -m conf_pipeline.campaigns.build_v2          # rewrites conf_pipeline/campaigns/*_v2*.json, v2_all.json

The files are generated so that the stream lists, the seeds and the protocol are stated once.
``tests/test_v2_campaign_files.py`` checks that the files on disk are what this module writes.
"""
from __future__ import annotations

import hashlib
```

bằng

```python
    python -m conf_pipeline.campaigns.build_v2          # rewrites conf_pipeline/campaigns/*_v2*.json, v2_all.json
    python -m conf_pipeline.campaigns.build_v2 --check  # writes nothing; exit 1 if a file on disk is not what it writes

The files are generated so that the stream lists, the seeds and the protocol are stated once.
``tests/test_v2_campaign_files.py`` checks that the files on disk are what this module writes, and so does the
plan's first step (``--check``), before anything runs.
"""
from __future__ import annotations

import argparse
import hashlib
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
            "operational": {"timeout_s": 1800, "workers": 16, "timeout_source": "preflight: a miniature"}}
```

bằng

```python
            # each job of the two BIRCH miniatures (fidelity_v2_birch_global5, _global20) took about 750 s on
            # 2026-11-20, and a miniature requires every job ok: an hour leaves them almost five times that
            "operational": {"timeout_s": 3600, "workers": 16, "timeout_source": "preflight: a miniature"}}
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
#: the preflight, the reference of the sources, the repeat sample and its check.
PRELOCK_STEPS = ("preflight ", "label reach", "repeat ")
```

bằng

```python
#: the checks of the campaign files and of the real streams, the preflight, the reference of the sources, the
#: repeat sample and its check.
PRELOCK_STEPS = ("precheck ", "preflight ", "label reach", "repeat ")
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    cfg = lambda n: f"conf_pipeline/campaigns/{n}.json"  # noqa: E731
    steps = []
```

bằng

```python
    cfg = lambda n: f"conf_pipeline/campaigns/{n}.json"  # noqa: E731
    state = f"{OUT}/_runall/v2_all"
    steps = [
        # blocking, first: a decision edited here and not regenerated would otherwise run, consistently, under the
        # campaign files of the previous one
        {"name": "precheck campaign files", "module": "conf_pipeline.campaigns.build_v2", "args": ["--check"]},
        # blocking: every real stream loads as a run loads it and reaches the last window STREAM_WINDOWS states
        # (which decides the streams of a freeze point and how the readings count windows); the digests are kept
        # in the plan's state dir, where the release compares them with those the runs record
        {"name": "precheck data of the real streams", "module": "conf_pipeline.data_check",
         "args": ["--folds", ",".join(REAL), "--n-samples", str(PROTOCOL["n_samples"]), "--h", str(PROTOCOL["h"]),
                  "--expect", ",".join(f"{f}={STREAM_WINDOWS[f]}" for f in REAL),
                  "--out", f"{state}/data_check.json"]},
    ]
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                       "args": ["reference", "--out-dir", mini]}]
```

bằng

```python
                       "args": ["reference", "--out-dir", mini]},
                      # the two readings of the main run, with the arguments of their real steps: the miniature
                      # runs full_v2's protocol, whose snapshot readings and member and lifecycle logs they read
                      {"name": "preflight challenger timing audit", "module": "conf_pipeline.followup",
                       "args": ["post-freeze", "--out-dir", mini, "--workers", "{workers}", "--strict"]},
                      {"name": "preflight partition identity", "module": "conf_pipeline.identity_audit",
                       "args": ["--read-run", mini]}]
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    # blocking: a challenger scored on a window it had learned would void every later stage (spec 12.1)
    steps.append({"name": "challenger timing audit", "module": "conf_pipeline.followup",
                  "args": ["post-freeze", "--out-dir", f"{OUT}/full_v2", "--workers", "{workers}", "--strict"]})
```

bằng

```python
    # blocking: a challenger scored on a window it had learned would void every later stage (spec 12.1); tried on
    # full_v2's miniature before the lock (preflight challenger timing audit)
    steps.append({"name": "challenger timing audit", "module": "conf_pipeline.followup",
                  "args": ["post-freeze", "--out-dir", f"{OUT}/full_v2", "--workers", "{workers}", "--strict"]})
    # not blocking: the reading has no pass criterion (it writes descriptive tables), so only a crash could stop
    # the plan here, and a crash is found before the lock by its trial on the miniature (preflight partition
    # identity)
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    return {"name": "v2_all", "state_dir": f"{OUT}/_runall/v2_all",
```

bằng

```python
    return {"name": "v2_all", "state_dir": state,
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
def main() -> None:
    for name, text in files().items():
        (HERE / name).write_text(text, encoding="utf-8")
        print(f"wrote {HERE / name}")


if __name__ == "__main__":
    main()
```

bằng

```python
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="python -m conf_pipeline.campaigns.build_v2",
                                     description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="write nothing: name every file on disk that differs from what this module writes or "
                             "is missing, and exit 1 if there is one")
    args = parser.parse_args(argv)
    texts = files()
    if args.check:
        bad = []
        for name, text in texts.items():
            path = HERE / name
            if not path.exists():
                bad.append(f"missing: {path}")
            elif path.read_bytes() != text.encode("utf-8"):
                bad.append(f"differs: {path}")
        for line in bad:
            print(line)
        if bad:
            print(f"{len(bad)} of the {len(texts)} files in {HERE} are not what the generator writes: run "
                  "python -m conf_pipeline.campaigns.build_v2")
            return 1
        print(f"the {len(texts)} files in {HERE} are what the generator writes")
        return 0
    for name, text in texts.items():
        (HERE / name).write_text(text, encoding="utf-8")
        print(f"wrote {HERE / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Tạo file `conf_pipeline/data_check.py` với nội dung

```python
"""The streams a plan reads, checked before anything runs: each fold loaded as a run loads it.

    python -m conf_pipeline.data_check --folds covtype --n-samples 100000 --h 1000 --expect covtype=99 --out FILE

Each fold is loaded by ``_common.load_fold`` and cut at the cap by ``manifest.CappedStream``, as
``run._run_one_child`` does (a generated fold is drawn from ``_common.DATA_SEED``, the data seed ``run``
defaults to), and read once. Its entry holds the number of observations read (at most the cap), of features
(distinct feature names) and of distinct labels, the number of the last window under ``h`` (``last_window``: the
count ``build_v2.STREAM_WINDOWS`` states), the digest a run of the fold at that cap records (``stream_sha256`` on
its run row, ``streams.<fold>.content_sha256`` in its manifest: the same hash over the same samples, taken before
any scaling) and where the data came from (``_common.fold_source``). A fold that cannot be loaded or read is a
problem: its error is recorded and the other folds are still read. With ``--expect``, a fold whose last window
is not the expected one is a problem too.

The JSON file holds the request, the code fingerprint (``manifest.code_fingerprint``), one entry per fold and
the problems, and is written through a temporary file. Every problem is printed; the exit status is 1 when
there is one, once the file is written, and 0 otherwise.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from . import _common as C
from . import manifest as M


def last_window(n: int, h: int) -> int | None:
    """The number of the last window a run of ``n`` observations reads under ``h``: the windows are numbered
    from 0, one per ``h`` observations, and a partial window at the end is not read. None below one window."""
    return n // h - 1 if n >= h else None


def read_fold(fold: str, cap: int | None, h: int) -> dict:
    """The entry of one fold; an error of the loader or of the stream is recorded, never raised."""
    try:
        source = C.fold_source(fold)
    except KeyError:
        source = None
    entry = {"source": source, "data_seed": C.DATA_SEED if C.is_synthetic(fold) else None, "n_samples": None,
             "n_features": None, "n_labels": None, "last_window": None, "stream_sha256": None, "error": None}
    try:
        stream = M.CappedStream(C.load_fold(fold, n_samples=cap, data_seed=C.DATA_SEED), cap)
        names, labels = set(), set()
        for x, y in stream:
            names.update(x)
            labels.add(y)
    except Exception as e:  # noqa: BLE001 -- a fold that cannot be read is reported, and the others still are
        entry["error"] = f"{type(e).__name__}: {e}"
        return entry
    n = stream.digest.n
    entry.update(n_samples=n, n_features=len(names), n_labels=len(labels), last_window=last_window(n, h),
                 stream_sha256=stream.digest.hexdigest())
    return entry


def _expect(text: str) -> dict[str, int]:
    try:
        return {k.strip(): int(v) for k, v in (part.split("=") for part in text.split(",") if part.strip())}
    except ValueError:
        raise argparse.ArgumentTypeError(f"--expect takes FOLD=WINDOW,..., got {text!r}") from None


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m conf_pipeline.data_check", description=__doc__.splitlines()[0])
    p.add_argument("--folds", required=True, type=lambda v: [f.strip() for f in v.split(",") if f.strip()],
                   help="comma-separated folds")
    p.add_argument("--n-samples", type=int, required=True, help="the cap a run reads the folds at (0: whole stream)")
    p.add_argument("--h", type=int, required=True, help="the window length the last window is counted under")
    p.add_argument("--expect", type=_expect, default=None, metavar="FOLD=WINDOW,...",
                   help="the last window each named fold must reach")
    p.add_argument("--out", type=Path, required=True, help="the JSON file to write")
    return p


def main(argv=None) -> int:
    a = build_parser().parse_args(argv)
    cap = a.n_samples or None
    streams, problems = {}, []
    for fold in a.folds:
        entry = streams[fold] = read_fold(fold, cap, a.h)
        if entry["error"] is not None:
            problems.append(f"{fold}: cannot be read ({entry['error']})")
            print(f"{fold}: cannot be read", flush=True)
            continue
        print(f"{fold}: {entry['n_samples']} observations, {entry['n_features']} features, {entry['n_labels']} "
              f"labels, last window {entry['last_window']}, sha256 {entry['stream_sha256'][:12]}", flush=True)
        want = (a.expect or {}).get(fold)
        if want is not None and entry["last_window"] != want:
            problems.append(f"{fold}: last window {entry['last_window']} ({entry['n_samples']} observations under "
                            f"h {a.h}, cap {cap}), expected {want}")
    out = {"request": {"folds": a.folds, "n_samples": cap, "h": a.h, "expect": a.expect},
           "code_sha256": M.code_fingerprint(), "streams": streams, "problems": problems}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + ".tmp")
    tmp.write_text(json.dumps(out, indent=2, default=C._json_default) + "\n", encoding="utf-8")
    os.replace(tmp, a.out)
    for problem in problems:
        print(f"PROBLEM {problem}")
    print(f"wrote {a.out}: {len(streams)} folds, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Trong `conf_pipeline/release.py`, thay

```python
- ``data_checksums.json``: the content hash of every stream each out dir read, from its run manifest;
```

bằng

```python
- ``data_checksums.json``: the content hash of every stream each out dir read, from its run manifest;
- ``data_check.json`` and ``data_check_against_runs.json``, when the plan's data check (``conf_pipeline.data_check``)
  has written its file: the digests of the streams taken before the runs, and for each stream whether the
  digests the out dirs recorded for it at that cap equal them;
```

Trong `conf_pipeline/release.py`, thay

```python
def result_key(d: Path) -> str:
```

bằng

```python
def data_check_files(plan: dict) -> list[Path]:
    """The files the plan's data checks write (the ``--out`` of each ``conf_pipeline.data_check`` step)."""
    return [Path(s["args"][s["args"].index("--out") + 1]) for s in plan["steps"]
            if s.get("module") == "conf_pipeline.data_check" and "--out" in s.get("args", [])]


def against_data_check(check: dict, out_dirs) -> dict:
    """Each stream of a data check beside the digests the run manifests of ``out_dirs`` recorded for it at the
    check's cap, under ``<out dir>/<stream>`` (a scaling twin reads the points of the fold it copies, so it is
    compared too; a dir that read the stream at another cap, as a preflight does, is not). ``matches``: every
    recorded digest equals the one taken before the runs; None when none was recorded or the check had none."""
    cap = check["request"]["n_samples"]
    recorded = []
    for d in out_dirs:
        mf = Path(d) / "manifest.json"
        streams = json.loads(mf.read_text(encoding="utf-8")).get("streams", {}) if mf.exists() else {}
        recorded += [(f"{result_key(d)}/{name}", s) for name, s in sorted(streams.items())
                     if s.get("content_sha256") and s.get("n_samples_cap") == cap]
    out = {}
    for fold, entry in check["streams"].items():
        mine = {where: s["content_sha256"] for where, s in recorded
                if C.twin_base(s.get("fold", "")) == fold and s.get("data_seed") == entry.get("data_seed")}
        pre = entry.get("stream_sha256")
        out[fold] = {"pre_run": pre, "recorded": mine,
                     "matches": None if not (pre and mine) else all(v == pre for v in mine.values())}
    return {"n_samples": cap, "streams": out}


def result_key(d: Path) -> str:
```

Trong `conf_pipeline/release.py`, thay

```python
        if log.exists():
            _copy(log, into / "runall.jsonl")
```

bằng

```python
        if log.exists():
            _copy(log, into / "runall.jsonl")
        for check in data_check_files(plan):
            if check.is_file():
                _copy(check, into / check.name)
                compared = against_data_check(json.loads(check.read_text(encoding="utf-8")), out_dirs)
                (into / f"{check.stem}_against_runs.json").write_text(json.dumps(compared, indent=2), encoding="utf-8")
```

- [ ] **Step 4: Các phép kiểm cũ đổi theo**

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert plan["steps"][:len(pre)] == pre
```

bằng

```python
    assert plan["steps"][2:2 + len(pre)] == pre                 # after the two prechecks
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
        "preflight static reference (declared path)", "preflight primary contrasts", "preflight e3 contrasts",
```

bằng

```python
        "preflight static reference (declared path)", "preflight challenger timing audit",
        "preflight partition identity", "preflight primary contrasts", "preflight e3 contrasts",
```

Trong `tests/test_v2_campaign_files.py`, thay (đoạn này có 2 lần trong file: thay cả 2 lần)

```python
    assert len(plan["steps"]) == 75
```

bằng

```python
    assert len(plan["steps"]) == 79
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert all(n.startswith(("preflight ", "label reach", "repeat ")) for n in prelock)
```

bằng

```python
    assert all(n.startswith(("precheck ", "preflight ", "label reach", "repeat ")) for n in prelock)
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
["prelock"] * 27 + ["run"] * 48
```

bằng

```python
["prelock"] * 31 + ["run"] * 48
```

- [ ] **Step 5: Sinh lại các file campaign**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: chỉ `v2_all.json` đổi; kế hoạch có 79 bước (31 `prelock`, 48 `run`).

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_campaign_files.py tests/test_v2_runall.py tests/test_v2_release.py tests/test_data_check.py`
Expected: mọi test PASS (110 test trên bản đã thử).

- [ ] **Step 7: Câu commit gợi ý (không chạy git)**

`feat(prelock): the campaign files and the real streams are checked before anything runs; the two audits of the main run are tried on the miniature`


---

### Task 4: Hai phép đo phục vụ một quyết định được chạy một lần, trước khi khoá, và không bao giờ làm lại

**Files:**
- Modify: `conf_pipeline/runall.py`
- Modify: `conf_pipeline/campaigns/build_v2.py`
- Modify: `conf_pipeline/cost.py`
- Modify: `conf_pipeline/readings_declared.py`
- Sinh lại: các file JSON dưới `conf_pipeline/campaigns/` (không sửa tay)
- Test: `tests/test_v2_runall.py`
- Test: `tests/test_v2_campaign_files.py`
- Test: `tests/test_v2_release.py`
- Test: `tests/test_conf_cost.py`
- Test: `tests/test_v2_readings_declared.py`

**Vì sao.** Hai giá trị tác giả phải chốt TRƯỚC khi khoá hiện chưa có số đo nào đứng sau:

- `operational.timeout_s` (48 giờ, một ước tính). Một timeout là một kết quả của giao thức (job quá thời gian không bao giờ được chạy lại), nên giá trị này phải đến từ một số đo ở đúng giao thức của campaign. Điều kiện `timeout_measured` của Task 1 còn mở cho tới lúc đó.
- Hai ngưỡng của quy tắc dư địa (`headroom.gap`, `headroom.ceiling`), quyết định các so sánh cơ chế được đọc trên những ô (thuật toán, luồng) nào. Chúng phải được chọn mà không nhìn vào dữ liệu các so sánh sẽ đọc. Các luồng sinh có một bản sinh dành riêng cho việc chọn (`_common.SELECTION_DATA_SEED` = 1000; mười bản đánh giá là data seed 1001 đến 1010).

Cả hai phép đo là campaign mất nhiều giờ, cho ra một quyết định làm đổi `build_v2.py` (tức đổi dấu vân tay của mã và file khai báo), và KHÔNG được làm lại sau đó: chúng là bằng chứng cho một quyết định, không phải kết quả. Hai pha hiện có đều không hợp: một bước `prelock` bị làm lại khi mã đổi, một bước `run` thì chờ các quyết định. Chúng có một pha riêng.

**Điều task này làm.**

- `runall` có pha `probe`. Một bước `probe` không bao giờ cũ và không bao giờ bị đánh dấu `redo`. Lệnh `--execute` không kèm `--phase` hay `--only` không chạy một bước `probe` chưa xong: nó in một dòng và đi tiếp. `--phase probe` hoặc `--only` thì chạy, kể cả khi file khai báo còn giá trị tạm. Thư mục của một campaign `probe` được bảo vệ như thư mục của pha `run`: không bao giờ bị đổi tên theo một thư mục `prelock` cũ.
- Campaign `timeout_probe_v2` (18 job): KDD99, chín thuật toán, hai thủ tục `confstream` và `frozen_prefix_matched`, giao thức của `full_v2`. Thủ tục thứ hai dựng, trước điểm dừng, bộ mô hình lớn nhất trong mọi thủ tục (98 mô hình và 49 challenger trên luồng 99 cửa sổ), nên đây cũng là lần chạy đủ độ dài duy nhất của bộ mô hình đó trước khi khoá. Campaign này chạy dưới một giới hạn riêng là một tuần (`build_v2.TIMEOUT_PROBE_LIMIT_S`), không phải dưới con số 48 giờ mà nó có nhiệm vụ thay thế; một job bị chính giới hạn đó dừng thì con số đề xuất chỉ là cận dưới, và phép đọc nói ra điều đó.
- Campaign `headroom_probe_v2` (272 job): bảy luồng sinh của campaign cơ chế và mười luồng cơ chế của `e8_factorial`, hai thủ tục của cặp neo đã khai báo, tám thuật toán mà các phép đọc so sánh thật sự đọc (không có biến thể cài đặt `DenStreamPatchedFast`), data seed cố định 1000. Lượt quét của `full_v2` cũng chọn static reference của các luồng sinh trên bản sinh này; các phép đọc của mười bản đánh giá thì không đọc nó.
- `conf_pipeline.cost` in thêm job dài nhất, và với `--propose-timeout HỆ_SỐ` in timeout đề xuất: hệ số nhân với job dài nhất đã ĐO, làm tròn lên một giờ. `build_v2.TIMEOUT_FACTOR` (3) là hệ số của bước đọc; nó thuộc quyền tác giả.
- `readings_declared headroom-probe` ghi, cho từng cặp ngưỡng của một lưới và cho cặp đã khai báo, số ô, số khối nguồn và số thuật toán được quy tắc cho qua. Nó không kiểm định gì. Bước của kế hoạch gọi nó với `--exploratory`: thư mục thăm dò được tạo dưới file khai báo TRƯỚC khi tác giả chốt hai ngưỡng, nên sau quyết định thư mục không còn mang đúng file khai báo trên đĩa, mà `rebuild.sh` của gói phát hành thì chạy lại mọi phép đọc. Chạy lại sau quyết định, bảng đánh dấu cặp ngưỡng ĐÃ CHỐT.
- Bốn bước của pha `probe` đứng sau `repeat check` và trước `full_v2 runs`.

**Interfaces:**
- Consumes: `build_v2.TIMEOUT_MEASUREMENT` và quy tắc làm tròn của Task 1; `e8_mechanism_folds()` của Task 2; hằng tiền tố tên bước của Task 3.
- Produces: `runall.PROBE`; tiền tố tên bước của pha `probe`; hai campaign và bốn bước; `cost --propose-timeout`; `readings_declared headroom-probe`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_v2_runall.py`

```python
# --- the phase probe: a measurement for a decision of the author's, run once and never made again (plan 4b) ----

def _probe_plan(tmp_path, placeholders=()):
    """alpha (prelock), probe (probe) and beta (run), and a declared file that lists ``placeholders``."""
    declared = tmp_path / "declared.json"
    declared.write_text(json.dumps({"schema": 1, "placeholders": list(placeholders), "headroom": {"gap": 0.05}}))
    plan_path = _command_plan(tmp_path, [{"name": "alpha", **_py("pass"), "phase": "prelock"},
                                         {"name": "probe", **_py("pass"), "phase": "probe"},
                                         {"name": "beta", **_py("pass")}], declared=str(declared))
    return plan_path, declared


def test_the_plain_command_passes_a_probe_step_by_and_the_plan_goes_on_to_the_run_phase(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, _ = _probe_plan(tmp_path)
    assert runall.main(["--plan", str(plan_path)]) == 0
    assert "[todo] probe" in capsys.readouterr().out                                   # listed like the others
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0                    # the exit code is not affected
    printed = capsys.readouterr().out
    assert ("[probe] probe: not run; it informs a decision of the author's and runs with --phase probe\n"
            in printed)
    assert "[ok  ] alpha" in printed and "[ok  ] beta" in printed and "plan complete" in printed
    assert "[run ] probe" not in printed and not (tmp_path / "state" / "done" / "probe.json").exists()
    assert printed.index("[probe] probe") < printed.index("[run ] beta")
    status = json.loads((runall.main(["--plan", str(plan_path), "--status"]), capsys.readouterr().out)[1])
    assert not status["steps"]["probe"]["done"] and status["steps"]["beta"]["done"]


def test_phase_probe_runs_a_probe_step_while_placeholders_remain_and_it_is_never_made_again(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, declared = _probe_plan(tmp_path, placeholders=["headroom.gap"])
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "probe"]) == 0   # the gate holds run only
    printed = capsys.readouterr().out
    assert "[run ] probe" in printed and "[ok  ] probe" in printed and "alpha" not in printed and "beta" not in printed
    marker = tmp_path / "state" / "done" / "probe.json"
    made = marker.read_text()
    plan = runall.load_plan(plan_path)
    assert runall.begun(plan) is None                                  # a probe's result does not begin the run phase
    # the decision the probe informed: the declared file regenerated, and the code changed with it
    declared.write_text(json.dumps({"schema": 1, "placeholders": [], "headroom": {"gap": 0.07}}))
    monkeypatch.setattr(runall, "_code", lambda: "other code")
    state = runall.step_state(plan, plan["steps"][1])
    assert state["done"] and "stale" not in state and "redo" not in state
    assert runall.main(["--plan", str(plan_path)]) == 0
    assert "[done] probe" in capsys.readouterr().out
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    # alpha is made again as the code now stands (the run phase had not begun), the probe is not
    assert "[run ] alpha" in printed and "[skip] probe: done" in printed and "[ok  ] beta" in printed
    assert marker.read_text() == made
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "probe"]) == 0   # named: still done
    assert "[skip] probe: done" in capsys.readouterr().out and marker.read_text() == made


def test_a_probe_step_named_by_only_runs_and_running_a_prelock_step_before_it_does_not_mark_it(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path = _command_plan(tmp_path, [{"name": "make", **_py("pass"), "phase": "prelock"},
                                         {"name": "probe", **_py("pass"), "phase": "probe"},
                                         {"name": "reader", **_py("pass"), "phase": "prelock"}])
    done = tmp_path / "state" / "done"
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "reader"]) == 0
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "probe"]) == 0
    assert "[run ] probe" in capsys.readouterr().out
    assert "redo" not in json.loads((done / "reader.json").read_text())               # running it marks nothing
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "prelock"]) == 0
    printed = capsys.readouterr().out
    assert "[redo ] make: the prelock commands after it run again (reader)" in printed      # the probe is not one
    assert "[run ] make" in printed and "[run ] reader" in printed and "probe" not in printed
    plan = runall.load_plan(plan_path)
    assert "redo" not in json.loads((done / "probe.json").read_text())
    assert runall.step_state(plan, plan["steps"][1])["done"]


def test_a_stale_prelock_dir_that_holds_a_probe_dir_is_not_set_aside_and_the_probe_stage_is_never_stale(
        tmp_path, monkeypatch, capsys):
    plan_path, cfg = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    out = Path(cfg["out_dir"])
    raw["steps"] = [{**raw["steps"][0], "phase": "prelock"},
                    {**raw["steps"][0], "name": "probe runs", "phase": "probe", "config_name": "probe",
                     "override": {"out_dir": str(out / "probe")}}]
    plan_path.write_text(json.dumps(raw))
    plan = runall.load_plan(plan_path)
    for d in (out, out / "probe"):                                  # both made under other code and another config
        (d / "campaign").mkdir(parents=True)
        (d / "campaign" / "manifest.json").write_text(json.dumps(
            {"code": {"code_sha256": "0123456789abcdef"}, "config_sha256": "another config"}))
    assert runall.step_state(plan, plan["steps"][0])["stale"]
    assert "stale" not in runall.step_state(plan, plan["steps"][1])
    assert runall.protected_steps_under(plan, out) == ["probe runs"]
    assert runall.protected_steps_under(plan, out / "probe") == ["probe runs"]
    ran = []
    monkeypatch.setattr(runall, "run_step", lambda plan, step, workers: (ran.append(step["name"]), (True, "stub"))[1])
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "prelock"]) == 1
    printed = capsys.readouterr().out
    assert "[STOP] tiny runs" in printed and "holds the results of phase probe (probe runs)" in printed
    assert ran == [] and (out / "probe" / "campaign" / "manifest.json").exists()
    assert [p.name for p in tmp_path.iterdir() if "stale" in p.name] == []


def test_the_phases_are_prelock_probe_and_run_and_an_unknown_phase_is_still_refused(tmp_path):
    assert runall.PHASES == ("prelock", "probe", "run")
    bad = _command_plan(tmp_path, [{"name": "x", **_py("pass"), "phase": "probes"}])
    with pytest.raises(SystemExit, match="phase must be one of"):
        runall.load_plan(bad)
    with pytest.raises(SystemExit):
        runall.main(["--plan", str(_command_plan(tmp_path, [{"name": "x", **_py("pass")}])), "--phase", "probes"])
```

Thêm vào cuối `tests/test_v2_campaign_files.py`

```python
# --- the two probes: measurements for decisions of the author's, run once before the lock (plan 4b) ------------

def test_the_timeout_probe_runs_every_algorithm_on_kdd99_under_full_v2s_protocol_on_the_two_longest_arms():
    cfg = K.load_config(DIR / "timeout_probe_v2.json")
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    assert (inv["n_runnable"], inv["n_skipped"]) == (18, 0)
    assert {(j["fold"], j["seed"]) for j in inv["jobs"]} == {("kdd99", 101)}
    assert {j["algo"] for j in inv["jobs"]} == set(B.ALGOS) and len(B.ALGOS) == 9
    assert inv["by_arm"] == {"confstream": 9, "frozen_prefix_matched": 9}
    assert cfg["protocol"] == K.load_config(DIR / "full_v2.json")["protocol"]           # shadows, snapshots, the cap
    argv = K.run_argv(cfg, cfg["groups"][0], Path(cfg["out_dir"]), 1)
    assert argv[argv.index("--shadow-size") + 1] == "10" and "--snapshot-eval" in argv
    # the matched arm's ensemble before the freeze on kdd99's 99 scored windows: the largest any arm builds
    p = B.PROTOCOL
    sizes = C.matched_sizes(B.STREAM_WINDOWS["kdd99"], p["freeze_after_window"], p["e_size"], p["e_test"])
    assert sizes[:2] == (98, 49)
    assert "98 members and 49 challengers" in cfg["description"] and "once before the lock" in cfg["description"]
    assert cfg["out_dir"] == f"{B.OUT}/timeout_probe_v2"


def test_the_timeout_probe_runs_under_a_week_of_its_own_and_every_other_campaign_under_the_operational_timeout(
        monkeypatch):
    cfg = K.load_config(DIR / "timeout_probe_v2.json")
    assert cfg["operational"]["timeout_s"] == B.TIMEOUT_PROBE_LIMIT_S == 604800 != B.OPERATIONAL["timeout_s"]
    source = cfg["operational"]["timeout_source"]
    assert "one week" in source and "lower bound" in source and "would not finish in a week" in source
    assert {k: v for k, v in cfg["operational"].items() if k not in ("timeout_s", "timeout_source")} == {
        k: v for k, v in B.OPERATIONAL.items() if k not in ("timeout_s", "timeout_source")}
    argv = K.run_argv(cfg, cfg["groups"][0], Path(cfg["out_dir"]), 1)
    assert argv[argv.index("--timeout") + 1] == "604800"                 # the limit its jobs are run under
    for name in B.campaigns():
        if name != "timeout_probe_v2":
            assert K.load_config(DIR / f"{name}.json")["operational"] == B.OPERATIONAL, name
    # once the timeout is measured, every campaign closes timeout_measured but the probe, whose timeout_s is not
    # the measured one; the guard compares the measurement with OPERATIONAL and is not tripped by the probe's limit
    monkeypatch.setitem(B.OPERATIONAL, "timeout_s", 172800)
    monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": f"{B.OUT}/timeout_probe_v2", "longest_s": 57000,
                                                   "factor": B.TIMEOUT_FACTOR})
    camps = B.campaigns()
    for name, c in camps.items():
        K.check_config(c)
        status = K.measurement_status(c)["conditions"]["timeout_measured"]["status"]
        assert status == ("open" if name == "timeout_probe_v2" else "closed"), name
    assert camps["timeout_probe_v2"]["operational"]["timeout_s"] == 604800
    assert camps["e3_mechanism_v2"]["operational"]["timeout_s"] == 172800


def test_the_headroom_probe_reads_the_realisation_set_aside_for_choosing_of_what_the_contrasts_read():
    from conf_pipeline import run as R

    cfg = K.load_config(DIR / "headroom_probe_v2.json")
    with contextlib.redirect_stdout(io.StringIO()):
        inv = K.inventory(cfg, Path(cfg["out_dir"]))
    assert (inv["n_runnable"], inv["n_skipped"]) == (272, 0)                            # 17 streams x 2 arms x 8
    assert cfg["folds"] == [*C.SYNTH_FOLDS, *B.e8_mechanism_folds()] and len(cfg["folds"]) == 17
    assert cfg["arms"] == B.DECLARED["headroom"]["anchor"] == ["confstream", "frozen_prefix"]
    assert {j["seed"] for j in inv["jobs"]} == {101}
    # the algorithms the contrast readings read: the implementation variants are left out of them (run_table)
    algos = {j["algo"] for j in inv["jobs"]}
    assert algos == set(B.ALGOS) - set(C.IMPL_VARIANTS) and len(algos) == 8 and "DenStreamPatchedFast" not in algos
    assert "implementation variants" in cfg["description"]
    assert "the readings of the evaluation realisations (data seeds 1001 to 1010) do not read it" in cfg["description"]
    # the generated streams of e3 and the streams on which e8 runs the mechanism branches
    e3, e8 = (K.load_config(DIR / f"{n}.json") for n in ("e3_mechanism_v2", "e8_factorial"))
    assert [f for f in e3["folds"] if C.is_synthetic(f)] == list(C.SYNTH_FOLDS)
    assert next(g for g in e8["groups"] if "arms" not in g)["folds"] == B.e8_mechanism_folds()
    assert cfg["protocol"] == {**B.PROTOCOL, "data_seed": C.SELECTION_DATA_SEED} and C.SELECTION_DATA_SEED == 1000
    planned = []
    for g in cfg["groups"]:
        with contextlib.redirect_stdout(io.StringIO()):
            planned += R.plan_jobs(R.build_parser().parse_args(K.run_argv(cfg, g, Path(cfg["out_dir"]), 1,
                                                                          dry_run=True)))[0]
    assert len(planned) == 272 and {j["data_seed"] for j in planned} == {1000}
    # and the campaigns the contrasts are read on never draw it: their realisations are 1001-1010
    for other in (e3, e8):
        jobs = []
        for g in other["groups"]:
            with contextlib.redirect_stdout(io.StringIO()):
                jobs += R.plan_jobs(R.build_parser().parse_args(K.run_argv(other, g, Path(other["out_dir"]), 1,
                                                                           dry_run=True)))[0]
        assert {j["data_seed"] for j in jobs} - {None} == set(range(1001, 1011)), other["name"]


def test_the_four_probe_steps_stand_between_the_repeat_check_and_the_run_and_no_probe_has_a_miniature():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    probe = [s["name"] for s in plan["steps"] if s["phase"] == "probe"]
    assert probe == ["timeout probe runs", "timeout probe reading", "headroom probe runs", "headroom probe reading"]
    assert all(n.startswith(B.PROBE_STEPS) for n in probe) and B.PROBE_STEPS == ("timeout probe ", "headroom probe ")
    assert names.index("repeat check") + 1 == names.index(probe[0])
    assert names.index(probe[-1]) + 1 == names.index("full_v2 runs")
    timeout, headroom = f"{B.OUT}/timeout_probe_v2", f"{B.OUT}/headroom_probe_v2"
    for name in ("timeout probe runs", "headroom probe runs"):
        campaign = f"conf_pipeline/campaigns/{name.split()[0]}_probe_v2.json"
        assert steps[name] == {"name": name, "campaign": campaign, "stage": "runs", "phase": "probe"}
    reading = steps["timeout probe reading"]
    assert reading["module"] == "conf_pipeline.cost" and reading["blocking"] is False
    assert reading["args"] == ["--from", timeout, "--campaign", "conf_pipeline/campaigns/timeout_probe_v2.json",
                               "--stat", "max", "--propose-timeout", "3", "--out", f"{timeout}/report/cost.csv"]
    assert float(reading["args"][reading["args"].index("--propose-timeout") + 1]) == B.TIMEOUT_FACTOR == 3
    assert steps["headroom probe reading"] == {"name": "headroom probe reading",
                                               "module": "conf_pipeline.readings_declared", "blocking": False,
                                               "args": ["headroom-probe", "--out-dir", headroom, "--exploratory"],
                                               "phase": "probe"}
    for name, d in (("timeout probe runs", timeout), ("headroom probe runs", headroom)):
        assert K.load_config(runall.step_config(plan, steps[name]))["out_dir"] == d
    # no miniature: no step of the plan runs either campaign but its own
    assert [s["name"] for s in plan["steps"] if "campaign" in s and "probe_v2" in s["campaign"]] == [
        "timeout probe runs", "headroom probe runs"]


def test_no_prelock_dir_holds_a_probe_dir_and_no_run_stage_writes_under_one():
    plan = runall.load_plan(DIR / "v2_all.json")
    dirs = {}
    for s in plan["steps"]:
        if "campaign" in s:
            dirs.setdefault(s["phase"], set()).add(
                (C.REPO_ROOT / K.load_config(runall.step_config(plan, s))["out_dir"]).resolve())
    assert len(dirs["probe"]) == 2
    for p in dirs["probe"]:
        assert not [str(q) for q in dirs["prelock"] | dirs["run"] if q == p or p in q.parents or q in p.parents]
```

Thêm vào cuối `tests/test_v2_release.py`

```python
def test_the_release_of_the_run_plan_takes_the_two_probe_dirs_as_evidence_and_rebuilds_the_headroom_reading(
        monkeypatch):
    from conf_pipeline import _common as C
    from conf_pipeline import runall

    monkeypatch.chdir(C.REPO_ROOT)
    path = C.REPO_ROOT / "conf_pipeline" / "campaigns" / "v2_all.json"
    dirs, configs = RL.plan_out_dirs(path)
    probes = [Path("conf_pipeline/out/timeout_probe_v2"), Path("conf_pipeline/out/headroom_probe_v2")]
    assert [d for d in dirs if d in probes] == probes
    assert {"timeout_probe_v2.json", "headroom_probe_v2.json"} <= {p.name for p in configs}
    sh = RL.rebuild_script(runall.load_plan(path), {str(d): RL.result_key(d) for d in dirs})
    assert 'conf_pipeline.readings_declared headroom-probe --out-dir "$WORK/headroom_probe_v2" --exploratory' in sh
    assert "conf_pipeline.cost" not in sh                     # a projection of cost, not a reading of the results
```

Thêm vào cuối `tests/test_conf_cost.py`

```python
# --- the longest job and the proposed timeout (plan 4b) --------------------------------------------------------

def _probe_rows(tmp_path):
    """Measured at the cap the plan projects to: A's job is the longest ok one (10 000 s); C's error and D's
    timeout ran longer and are no measurement of a whole job; E's row has no wall time."""
    return _runs(tmp_path, [{"algo": "A", "fold": "f", "arm": "confstream", "seed": 101, "wall_s": 10000.0},
                            {"algo": "B", "fold": "f", "arm": "confstream", "seed": 101, "wall_s": 2000.0},
                            {"algo": "C", "fold": "f", "arm": "confstream", "seed": 101, "wall_s": 50000.0,
                             "status": "error"},
                            {"algo": "D", "fold": "f", "arm": "confstream", "seed": 101, "wall_s": 60000.0,
                             "status": "timeout"},
                            {"algo": "E", "fold": "f", "arm": "confstream", "seed": 101, "wall_s": None}])


def test_every_projection_names_its_longest_job(tmp_path, capsys):
    src = _probe_rows(tmp_path)
    argv = ["--from", str(src), "--algos", "A,B,Z", "--folds", "f", "--arms", "confstream", "--seeds", "101"]
    assert K.main([*argv, "--n-samples", "2000"]) == 0
    # projected to twice the measured cap: 10 000 s x 2 = 5.56 h
    assert "longest projected job: A f confstream seed=101: 5.56 h\n" in capsys.readouterr().out
    assert K.main([*argv[:3], "Z", *argv[4:]]) == 0
    assert "longest projected job: none (no job of the projection was measured)\n" in capsys.readouterr().out


def test_the_proposed_timeout_is_the_factor_times_the_longest_measured_job_rounded_up_to_an_hour(tmp_path, capsys):
    src = _probe_rows(tmp_path)
    # the projection is scaled to another cap; the proposal reads the measured job itself
    assert K.main(["--from", str(src), "--algos", "A,B", "--folds", "f", "--arms", "confstream", "--seeds", "101",
                   "--n-samples", "2000", "--propose-timeout", "3"]) == 0
    out = capsys.readouterr().out
    # 3 x 10 000 s = 8.33 h, rounded up to 9 h
    assert ("proposed timeout_s: 32400 (= 3 x the longest measured job, 10000.0 s, rounded up to a whole hour)\n"
            in out)
    assert "the longest measured job: A f confstream seed=101" in out
    assert "2 jobs of" in out and "error 1, timeout 1" in out                 # what the proposal could not read
    assert K.proposed_timeout(10000.0, 3) == 32400 and K.proposed_timeout(4 * 3600.0, 3) == 12 * 3600
    assert K.proposed_timeout(1200.0, 3) == 3600 and K.proposed_timeout(1201.0, 3) == 7200
    assert (K.longest_measured(src)["algo"], K.longest_measured(src)["wall_s"]) == ("A", 10000.0)


def test_the_proposed_timeout_is_the_one_the_plans_rule_accepts(tmp_path, monkeypatch):
    from conf_pipeline.campaigns import build_v2 as B

    for longest in (10000.0, 57000.0, 4 * 3600.0):
        monkeypatch.setitem(B.OPERATIONAL, "timeout_s", K.proposed_timeout(longest, B.TIMEOUT_FACTOR))
        monkeypatch.setattr(B, "TIMEOUT_MEASUREMENT", {"from": "x", "longest_s": longest, "factor": B.TIMEOUT_FACTOR})
        assert "timeout_measured" in B.closed_conditions()                    # refused when the two disagree


def test_with_no_ok_job_measured_the_proposal_says_why_and_exits_1(tmp_path, capsys):
    src = _runs(tmp_path, [{"algo": "A", "fold": "f", "arm": "confstream", "seed": 101, "wall_s": 9.0,
                            "status": "timeout"}])
    assert K.main(["--from", str(src), "--arms", "confstream", "--algos", "A", "--folds", "f", "--seeds", "101",
                   "--propose-timeout", "3"]) == 1
    assert f"no timeout proposed: no ok job of {src} has a measured wall_s" in capsys.readouterr().out
    assert K.longest_measured(tmp_path / "nothing_here") is None


def test_the_cli_proposes_a_timeout_and_exits_1_when_nothing_was_measured(tmp_path):
    ok, bad = tmp_path / "ok", tmp_path / "bad"
    ok.mkdir()
    bad.mkdir()
    _probe_rows(ok)
    _runs(bad, [{"algo": "A", "fold": "f", "arm": "confstream", "seed": 101, "status": "error"}])
    runs = {}
    for name, d in (("ok", ok), ("bad", bad)):
        runs[name] = subprocess.run([sys.executable, "-m", "conf_pipeline.cost", "--from", str(d), "--algos", "A",
                                     "--folds", "f", "--arms", "confstream", "--seeds", "101", "--n-samples", "1000",
                                     "--propose-timeout", "3"], cwd=REPO, capture_output=True, text=True,
                                    env={**os.environ, "PYTHONHASHSEED": "0"})
    assert runs["ok"].returncode == 0, runs["ok"].stderr
    assert "proposed timeout_s: 32400 (= 3 x the longest measured job, 10000.0 s" in runs["ok"].stdout
    assert "longest projected job: A f confstream seed=101: 2.78 h" in runs["ok"].stdout
    assert runs["bad"].returncode == 1 and "no timeout proposed" in runs["bad"].stdout
```

Thêm vào cuối `tests/test_v2_readings_declared.py`

```python
# --- the headroom probe: the rule's cells on the realisation set aside for choosing (plan 4b) -------------------

HEADROOM_RULE = {"gap": 0.05, "ceiling": 0.90, "split": "crossfit", "anchor": ["confstream", "frozen_prefix"],
                 "metric": "ari"}
#: (algo, fold) -> (confstream, frozen_prefix) on every tail window of the one replicate; None: the arm did not run.
#: k_drift and k_drift_same_ids are one source block; scale_drift another (both param_drift); static_overlap
#: (other_synth) a third.
PROBE_CELLS = {("DBSTREAM", "scale_drift"): (0.60, 0.40), ("DBSTREAM", "k_drift"): (0.97, 0.90),
               ("DBSTREAM", "k_drift_same_ids"): (0.43, 0.40), ("DBSTREAM", "static_overlap"): (0.50, 0.50),
               ("STREAMKMeans", "scale_drift"): (0.85, 0.70), ("STREAMKMeans", "static_overlap"): (0.70, 0.62),
               ("STREAMKMeans", "k_drift"): (0.55, None)}


def _probe_dir(tmp_path, sha=None):
    from conf_pipeline import declared as D
    from tests.test_conf_report import _run, _window, _write_jsonl

    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": ["headroom.gap", "headroom.ceiling"], "families": [FAM],
                                "headroom": HEADROOM_RULE}), encoding="utf-8")
    out = tmp_path / "headroom_probe_v2"
    runs, windows = [], []
    for (algo, fold), values in PROBE_CELLS.items():
        for arm, v in zip(HEADROOM_RULE["anchor"], values):
            if v is None:
                continue
            runs.append(_run(algo, arm, 101, fold=fold, model_seed=None, tail_from=22, data_seed=1000))
            # window 21 is before the tail and must not be read
            windows += [_window(algo, arm, 101, w, fold=fold, model_seed=None, lag_ari_win=0.0 if w == 21 else v)
                        for w in (21, 22, 23)]
    _write_jsonl(out / "runs.jsonl", runs)
    _write_jsonl(out / "windows.jsonl", windows)
    (out / "campaign").mkdir()
    (out / "campaign" / "manifest.json").write_text(json.dumps(
        {"config": {"declared_analysis": {"file": "declared.json", "sha256": sha or D.sha256_of(path)}}}),
        encoding="utf-8")
    return out, path


def _grid_counts(grid, gap, ceiling, group):
    row = grid[(grid["gap"] == gap) & (grid["ceiling"] == ceiling) & (grid["group"] == group)]
    assert len(row) == 1, (gap, ceiling, group)
    return tuple(int(row.iloc[0][c]) for c in ("n_cells", "n_cells_in", "n_blocks", "n_blocks_in", "n_algorithms_in"))


def test_the_headroom_probe_counts_what_each_pair_of_thresholds_lets_in_and_marks_the_declared_pair(tmp_path):
    out, path = _probe_dir(tmp_path)
    RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(path), "--gaps", "0.02,0.25",
             "--ceilings", "0.95"])
    rep = out / "report" / "readings_declared" / "headroom-probe"
    assert {p.name for p in rep.iterdir()} == {"cells.csv", "grid.csv", "headroom-probe.md"}
    cells = pd.read_csv(rep / "cells.csv").set_index(["algo", "fold"])
    assert list(cells.columns) == ["group", "block", "gap", "top_arm", "top_value"] and len(cells) == 7
    assert cells.loc[("DBSTREAM", "k_drift"), "gap"] == pytest.approx(0.07)
    assert cells.loc[("DBSTREAM", "k_drift"), "top_value"] == pytest.approx(0.97)
    assert cells.loc[("DBSTREAM", "k_drift_same_ids"), "block"] == "k_drift"
    assert pd.isna(cells.loc[("STREAMKMeans", "k_drift"), "gap"])          # no reading of frozen_prefix: never let in
    grid = pd.read_csv(rep / "grid.csv")
    # the two pairs of the flags and the declared one, each per group and over all streams
    assert sorted({(g, c) for g, c in zip(grid["gap"], grid["ceiling"])}) == [(0.02, 0.95), (0.05, 0.90), (0.25, 0.95)]
    assert set(grid.loc[grid["declared"], "gap"]) == {0.05} and set(grid.loc[grid["declared"], "ceiling"]) == {0.90}
    assert list(grid["group"].unique()) == ["param_drift", "other_synth", "all"]
    # cells, let in, source blocks, blocks with a cell let in, algorithms with a cell let in
    assert _grid_counts(grid, 0.05, 0.90, "all") == (7, 3, 3, 2, 2)       # DB and SK scale_drift, SK static_overlap
    assert _grid_counts(grid, 0.05, 0.90, "param_drift") == (5, 2, 2, 1, 2)
    assert _grid_counts(grid, 0.05, 0.90, "other_synth") == (2, 1, 1, 1, 1)
    # a lower gap lets in DB k_drift_same_ids (0.03), so the block k_drift; DB k_drift (0.97) stays above 0.95
    assert _grid_counts(grid, 0.02, 0.95, "all") == (7, 4, 3, 3, 2)
    assert _grid_counts(grid, 0.25, 0.95, "all") == (7, 0, 3, 0, 0)       # no cell has a gap above 0.25
    md = (rep / "headroom-probe.md").read_text(encoding="utf-8")
    assert "PLACEHOLDERS NOT DECIDED: headroom.gap, headroom.ceiling" in md and "EXPLORATORY" not in md
    assert "tests nothing" in md and "The dir was made under the declared file read here" in md
    assert ("data seed 1000 (`_common.SELECTION_DATA_SEED`), the realisation of every generated stream set aside for "
            "choosing: the sweep chooses the static reference of the generated streams on it too, and the readings of "
            "the evaluation realisations (data seeds 1001 to 1010) do not read it.") in md
    assert "The ceiling is checked on confstream, frozen_prefix" in md and "every arm a contrast compares" in md
    assert ("The declared pair (gap 0.05, ceiling 0.9): over every stream, 3 of 7 cells let in; source blocks with a "
            "cell let in: 2 of 3; algorithms with a cell let in: 2.") in md


def test_by_default_the_grid_holds_the_declared_pair_once_among_nine(tmp_path):
    out, path = _probe_dir(tmp_path)
    t = RD.cmd_headroom_probe(out, HEADROOM_RULE, RD.PROBE_GAPS, RD.PROBE_CEILINGS)[0]
    every = t["grid"].query("group == 'all'")
    assert len(every) == 9 and int(every["declared"].sum()) == 1
    assert (every.loc[every["declared"], ["gap", "ceiling"]].values.tolist()) == [[0.05, 0.90]]
    assert _grid_counts(t["grid"], 0.10, 0.80, "all") == (7, 1, 3, 1, 1)        # DB scale_drift only (SK's is at 0.85)
    assert _grid_counts(t["grid"], 0.10, 0.80, "other_synth") == (2, 0, 1, 0, 0)


def test_the_headroom_probe_refuses_a_dir_made_under_another_declared_file_unless_exploratory(tmp_path):
    out, path = _probe_dir(tmp_path, sha="0" * 64)
    with pytest.raises(SystemExit, match="changed since"):
        RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(path)])
    assert not (out / "report").exists()
    RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(path), "--exploratory"])
    rep = out / "report" / "exploratory" / "headroom-probe"
    assert (rep / "headroom-probe.md").read_text(encoding="utf-8").startswith("# headroom-probe\n\nEXPLORATORY")
    assert len(pd.read_csv(rep / "grid.csv").query("group == 'all'")) == 9
    assert not (out / "report" / "readings_declared").exists()
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [FAM]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="no headroom rule"):
        RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(bare), "--exploratory"])


def test_read_as_the_plan_reads_it_after_the_decision_the_probe_marks_the_decided_pair_and_names_its_own_file(
        tmp_path):
    """The plan's step passes --exploratory: once the author has decided the thresholds, the file on disk is no
    longer the one the dir was made under, and the reading takes the pair from the file on disk."""
    from conf_pipeline import declared as D

    out, made_under = _probe_dir(tmp_path)
    decided = tmp_path / "decided.json"
    decided.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [FAM],
                                   "headroom": {**HEADROOM_RULE, "gap": 0.10, "ceiling": 0.80}}), encoding="utf-8")
    with pytest.raises(SystemExit, match="changed since"):                    # without the flag: refused
        RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(decided)])
    RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(decided), "--exploratory"])
    rep = out / "report" / "exploratory" / "headroom-probe"
    grid = pd.read_csv(rep / "grid.csv")
    every = grid.query("group == 'all'")
    assert every.loc[every["declared"], ["gap", "ceiling"]].values.tolist() == [[0.10, 0.80]]
    assert len(every) == 9 and _grid_counts(grid, 0.10, 0.80, "all") == (7, 1, 3, 1, 1)
    md = (rep / "headroom-probe.md").read_text(encoding="utf-8")
    assert md.startswith("# headroom-probe\n\nEXPLORATORY") and "PLACEHOLDERS" not in md
    assert (f"The dir was made under another declared analysis than the one read here: its campaign names "
            f"declared.json with SHA-256 {D.sha256_of(made_under)}.") in md
    assert D.sha256_of(decided) in md and "The declared pair (gap 0.1, ceiling 0.8): over every stream, 1 of 7" in md


def test_the_headroom_probe_says_so_when_its_runs_read_another_realisation(tmp_path):
    out, path = _probe_dir(tmp_path)
    rows = [json.loads(line) for line in (out / "runs.jsonl").read_text().splitlines()]
    (out / "runs.jsonl").write_text("\n".join(json.dumps({**r, "data_seed": 1001}) for r in rows) + "\n")
    RD.main(["headroom-probe", "--out-dir", str(out), "--declared", str(path)])
    md = (out / "report" / "readings_declared" / "headroom-probe" / "headroom-probe.md").read_text(encoding="utf-8")
    assert "data seed 1001" in md and "not the realisation set aside for choosing" in md


def test_the_headroom_probe_runs_as_a_module(tmp_path):
    import subprocess
    import sys

    out, path = _probe_dir(tmp_path)
    done = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_declared", "headroom-probe", "--out-dir",
                           str(out), "--declared", str(path), "--gaps", "0.05", "--ceilings", "0.9"],
                          capture_output=True, text=True, cwd=str(C.REPO_ROOT))
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().endswith("headroom-probe")
    grid = pd.read_csv(out / "report" / "readings_declared" / "headroom-probe" / "grid.csv")
    assert len(grid) == 3 and grid["declared"].all()           # the one pair is the declared one: per group and all
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_runall.py tests/test_v2_campaign_files.py tests/test_v2_release.py tests/test_v2_readings_declared.py tests/test_conf_report.py tests/test_conf_cost.py`
Expected: các test vừa thêm FAIL vì mã chưa có; các test cũ PASS.

- [ ] **Step 3: Sửa mã**

Áp các chỗ sửa theo đúng thứ tự dưới đây.

Trong `conf_pipeline/runall.py`, thay

```python
preflight, the reference of the sources, the repeat sample), ``run`` (the default) for the rest; ``--phase``
runs or lists one phase. A prelock step answers for the code and the declared analysis it ran under: the
```

bằng

```python
preflight, the reference of the sources, the repeat sample), ``probe`` (below), ``run`` (the default) for the rest;
``--phase`` runs or lists one phase. A prelock step answers for the code and the declared analysis it ran under: the
```

Trong `conf_pipeline/runall.py`, thay

```python
phase is made again only when it is asked for (``--phase prelock`` or ``--only``). A plan may name its declared
analysis (``declared``, a path): while that file lists ``placeholders``, no ``run`` step is executed.
```

bằng

```python
phase is made again only when it is asked for (``--phase prelock`` or ``--only``). A plan may name its declared
analysis (``declared``, a path): while that file lists ``placeholders``, no ``run`` step is executed.

A step of phase ``probe`` is a measurement that informs a decision of the author's (a timeout, a threshold of the
declared analysis), made once before the lock and never again, although the decision changes the code and the
declared file: it is never stale and running it marks nothing. It runs with ``--phase probe`` or ``--only``, the
placeholders do not hold it back, and a plain ``--execute`` passes it by while it is not done.
```

Trong `conf_pipeline/runall.py`, thay

```python
PRELOCK, RUN = "prelock", "run"
PHASES: tuple[str, ...] = (PRELOCK, RUN)
```

bằng

```python
PRELOCK, PROBE, RUN = "prelock", "probe", "run"
PHASES: tuple[str, ...] = (PRELOCK, PROBE, RUN)
```

Trong `conf_pipeline/runall.py`, thay

```python
    out dir holds a manifest), or None while the run phase has not begun."""
```

bằng

```python
    out dir holds a manifest), or None while the run phase has not begun: a result of phase ``prelock`` or
    ``probe`` does not begin it."""
```

Trong `conf_pipeline/runall.py`, thay

```python
def run_steps_under(plan: dict, out_dir: Path) -> list[str]:
    """The campaign stages of phase ``run`` whose out dir is ``out_dir`` or lies inside it: what would move
    with ``out_dir`` if it were set aside."""
    out_dir = Path(out_dir).resolve()
    held = []
    for s in plan["steps"]:
        if s.get("phase", RUN) == RUN and "campaign" in s:
```

bằng

```python
def protected_steps_under(plan: dict, out_dir: Path) -> list[str]:
    """The campaign stages of phase ``run`` or ``probe`` whose out dir is ``out_dir`` or lies inside it: what
    would move with ``out_dir`` if it were set aside. The results of neither phase are made again."""
    out_dir = Path(out_dir).resolve()
    held = []
    for s in plan["steps"]:
        if s.get("phase", RUN) in (RUN, PROBE) and "campaign" in s:
```

Trong `conf_pipeline/runall.py`, thay

```python
    are not compared either. A prelock command whose marker is marked ``redo`` (``redo_after``) is not done
    either; ``redo`` names the step that was made again after it."""
```

bằng

```python
    are not compared either. A prelock command whose marker is marked ``redo`` (``redo_after``) is not done
    either; ``redo`` names the step that was made again after it. A step of another phase is never stale, a
    ``probe`` step included: what it measured stands for the decision it informed."""
```

Trong `conf_pipeline/runall.py`, thay

```python
                        help="run or list the steps of this phase only (prelock: what is run before the code is locked)")
```

bằng

```python
                        help="run or list the steps of this phase only (prelock: what is run before the code is "
                             "locked; probe: the measurements made once, before the lock, for a decision)")
```

Trong `conf_pipeline/runall.py`, thay

```python
        state = step_state(plan, s)
        prelock = s.get("phase", RUN) == PRELOCK
```

bằng

```python
        state = step_state(plan, s)
        phase = s.get("phase", RUN)
        prelock = phase == PRELOCK
```

Trong `conf_pipeline/runall.py`, thay

```python
        if not prelock and open_keys:
```

bằng

```python
        if phase == PROBE and not asked:
            print(f"[probe] {s['name']}: not run; it informs a decision of the author's and runs with --phase {PROBE}")
            continue
        if phase == RUN and open_keys:
```

Trong `conf_pipeline/runall.py`, thay

```python
            held = run_steps_under(plan, Path(state["out_dir"]))
            if held:
                print(f"[STOP] {s['name']}: {state['out_dir']} was made under other code or another campaign "
                      f"config (a config names the declared analysis by its hash), but it also holds the results "
                      f"of phase {RUN} ({', '.join(held)}) and is not set aside. Give the {PRELOCK} stage an out "
                      f"dir of its own.")
```

bằng

```python
            held = protected_steps_under(plan, Path(state["out_dir"]))
            if held:
                of = " and ".join(dict.fromkeys(x.get("phase", RUN) for x in plan["steps"] if x["name"] in held))
                print(f"[STOP] {s['name']}: {state['out_dir']} was made under other code or another campaign "
                      f"config (a config names the declared analysis by its hash), but it also holds the results "
                      f"of phase {of} ({', '.join(held)}) and is not set aside. Give the {PRELOCK} stage an out "
                      f"dir of its own.")
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
TIMEOUT_MEASUREMENT: dict | None = None
```

bằng

```python
TIMEOUT_MEASUREMENT: dict | None = None
#: The timeout the timeout probe's reading proposes (``conf_pipeline.cost --propose-timeout``) is this many times
#: the longest job the probe measured, rounded up to an hour: the factor covers the arms and streams the probe does
#: not run and the load of a full machine. The author's to change.
TIMEOUT_FACTOR = 3
#: The timeout probe's own limit, one week. It measures the jobs ``OPERATIONAL["timeout_s"]`` is set from, so it does
#: not run under that value: its limit only stops a job that would not finish in a week, and a job it stops is
#: written ``timeout`` and makes the proposed timeout a lower bound (``conf_pipeline.cost`` says so).
TIMEOUT_PROBE_LIMIT_S = 7 * 24 * 3600
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    refused unless it gives ``OPERATIONAL["timeout_s"]``: the note states how the timeout was derived."""
```

bằng

```python
    refused unless it gives ``OPERATIONAL["timeout_s"]``: the note states how the timeout was derived. The
    timeout probe runs under a limit of its own (``TIMEOUT_PROBE_LIMIT_S``) and leaves ``timeout_measured`` open
    (``campaigns``)."""
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        groups=[{"name": "sample", "algos": ["CluStream", "DBSTREAM", "STREAMKMeans"], "tuner_seeds": [101]}])
    return out
```

bằng

```python
        groups=[{"name": "sample", "algos": ["CluStream", "DBSTREAM", "STREAMKMeans"], "tuner_seeds": [101]}])
    # the two probes (PROBE_STEPS): each run once before the lock for a decision of the author's, never again.
    # The matched arm's sizes before the freeze on kdd99, whose windows 1-99 are scored (window 0 calibrates)
    e_m, c_m, _ = C.matched_sizes(STREAM_WINDOWS["kdd99"], PROTOCOL["freeze_after_window"], PROTOCOL["e_size"],
                                  PROTOCOL["e_test"])
    out["timeout_probe_v2"] = _campaign(
        "timeout_probe_v2", "The jobs operational.timeout_s is measured on, run once before the lock: every "
        "algorithm on kdd99 under full_v2's protocol, one tuner seed, on the arm that tunes throughout (confstream) "
        "and on frozen_prefix_matched, which evaluates as many models but builds before the freeze the largest "
        f"ensemble any arm builds ({e_m} members and {c_m} challengers over the {STREAM_WINDOWS['kdd99']} scored "
        f"windows, against the protocol's {PROTOCOL['e_size']} and {PROTOCOL['e_test']}); the only full-length run "
        "of that ensemble before the lock. The timeout proposed is build_v2.TIMEOUT_FACTOR times its longest job.",
        ["kdd99"], [], ["confstream", "frozen_prefix_matched"], protocol=dict(out["full_v2"]["protocol"]),
        groups=[{"name": "kdd99_one_tuner_seed", "algos": ALGOS, "tuner_seeds": [101]}])
    # it measures the jobs the timeout is set from, so it runs under a limit of its own, not under that timeout;
    # timeout_measured, whose note says that timeout_s is the measured one, stays open for it
    out["timeout_probe_v2"]["operational"].update(timeout_s=TIMEOUT_PROBE_LIMIT_S, timeout_source=(
        "one week (build_v2.TIMEOUT_PROBE_LIMIT_S): this probe measures the jobs the other campaigns' timeout is set "
        "from, so it does not run under that timeout. Its own limit only stops a job that would not finish in a "
        "week, and a job it stops makes the proposed timeout a lower bound, as conf_pipeline.cost says."))
    out["timeout_probe_v2"]["closed_conditions"].pop("timeout_measured", None)
    evaluation = f"{SYNTH_SEEDS[0] + C.DATA_SEED_OFFSET} to {SYNTH_SEEDS[-1] + C.DATA_SEED_OFFSET}"
    out["headroom_probe_v2"] = _campaign(
        "headroom_probe_v2", "The cells the thresholds of the headroom rule (headroom.gap, headroom.ceiling) are "
        "chosen on, run once before the lock: the generated streams of e3_mechanism_v2 and the ten streams on which "
        "e8_factorial runs the mechanism branches, one tuner seed, the two arms of the declared anchor, and every "
        "algorithm but the implementation variants (_common.IMPL_VARIANTS), which the contrast readings leave out "
        f"(analysis_support.run_table). All on data seed {C.SELECTION_DATA_SEED}, the realisation set aside for "
        "choosing (the sweep chooses the static reference of the generated streams on it too); the readings of the "
        f"evaluation realisations (data seeds {evaluation}) do not read it. Read by readings_declared headroom-probe.",
        [], [*SYNTH, *mechanism], list(DECLARED["headroom"]["anchor"]), protocol={"data_seed": C.SELECTION_DATA_SEED},
        groups=[{"name": "selection_realisation", "algos": [a for a in ALGOS if a not in C.IMPL_VARIANTS],
                 "tuner_seeds": [101]}])
    return out
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
PREFLIGHT_PROTOCOL = {"n_samples": 3000, "h": 300, "e_size": 4, "e_test": 2, "freeze_after_window": 3}
```

bằng

```python
PREFLIGHT_PROTOCOL = {"n_samples": 3000, "h": 300, "e_size": 4, "e_test": 2, "freeze_after_window": 3}
#: The campaigns the preflight runs no miniature of: the repeat sample, itself a trial before the lock, and the
#: two probes, measurements made once at the protocol's size (``PROBE_STEPS``) that a miniature would not make.
NO_MINIATURE = ("full_v2_repeat", "timeout_probe_v2", "headroom_probe_v2")
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
PRELOCK_STEPS = ("precheck ", "preflight ", "label reach", "repeat ")
```

bằng

```python
PRELOCK_STEPS = ("precheck ", "preflight ", "label reach", "repeat ")
#: A step whose name starts with one of these belongs to the phase of the measurements made once, before the lock,
#: for a decision of the author's, and never made again (runall.PROBE): the timeout probe and the headroom probe.
PROBE_STEPS = ("timeout probe ", "headroom probe ")
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    for name, c in campaigns().items():
        if name == "full_v2_repeat":
            continue
```

bằng

```python
    for name, c in campaigns().items():
        if name in NO_MINIATURE:
            continue
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                           "--require-members"]})
    steps.append({"name": "full_v2 runs", "campaign": cfg("full_v2"), "stage": "runs"})
```

bằng

```python
                           "--require-members"]})
    # phase probe, run once with --phase probe; neither reading blocks: each informs a value and decides nothing.
    # The author sets OPERATIONAL["timeout_s"] and TIMEOUT_MEASUREMENT from what the first one prints
    probe = f"{OUT}/timeout_probe_v2"
    steps += [
        {"name": "timeout probe runs", "campaign": cfg("timeout_probe_v2"), "stage": "runs"},
        {"name": "timeout probe reading", "module": "conf_pipeline.cost", "blocking": False,
         "args": ["--from", probe, "--campaign", cfg("timeout_probe_v2"), "--stat", "max",
                  "--propose-timeout", str(TIMEOUT_FACTOR), "--out", f"{probe}/report/cost.csv"]},
        {"name": "headroom probe runs", "campaign": cfg("headroom_probe_v2"), "stage": "runs"},
        # --exploratory: the probe is made under the declared file as it stands before the author decides the two
        # thresholds, so after the decision its dir no longer names the file on disk, and the release's rebuild.sh
        # reruns every reading of the plan. The reading still takes the anchor, the metric and the declared pair
        # from the file on disk, and says under which file the dir was made
        {"name": "headroom probe reading", "module": "conf_pipeline.readings_declared", "blocking": False,
         "args": ["headroom-probe", "--out-dir", f"{OUT}/headroom_probe_v2", "--exploratory"]},
    ]
    steps.append({"name": "full_v2 runs", "campaign": cfg("full_v2"), "stage": "runs"})
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        step["phase"] = "prelock" if step["name"].startswith(PRELOCK_STEPS) else "run"
```

bằng

```python
        step["phase"] = ("prelock" if step["name"].startswith(PRELOCK_STEPS)
                         else "probe" if step["name"].startswith(PROBE_STEPS) else "run")
```

Trong `conf_pipeline/cost.py`, thay

```python
``--timeout`` lists every job projected past it, and ``--out`` writes the per-job projection as CSV.
"""
```

bằng

```python
``--timeout`` lists every job projected past it, and ``--out`` writes the per-job projection as CSV.
The longest projected job is always named. ``--propose-timeout FACTOR`` also proposes a timeout: FACTOR times
the longest ok job measured in ``--from`` (its ``wall_s``, not a projection), rounded up to a whole hour, as
``build_v2.closed_conditions`` derives ``timeout_s`` from ``TIMEOUT_MEASUREMENT``; it writes nothing, and exits 1
when no ok job was measured.
"""
```

Trong `conf_pipeline/cost.py`, thay

```python
import argparse
import heapq
```

bằng

```python
import argparse
import heapq
import math
```

Trong `conf_pipeline/cost.py`, thay

```python
def summarise(jobs: list[dict], workers: int) -> dict:
```

bằng

```python
def longest_measured(src: Path) -> dict | None:
    """The row of ``src``'s ``runs.jsonl`` with the largest ``wall_s`` among the ok runs (a job that failed or
    timed out is no measurement of a whole job), or None when no ok run has one."""
    best = None
    for r in C.read_jsonl(Path(src) / "runs.jsonl"):
        if r.get("status") == "ok" and r.get("wall_s") is not None and (
                best is None or float(r["wall_s"]) > float(best["wall_s"])):
            best = r
    return best


def proposed_timeout(longest_s: float, factor: float) -> int:
    """``factor`` x ``longest_s`` seconds, rounded up to a whole hour: the value ``build_v2.closed_conditions``
    requires of ``OPERATIONAL["timeout_s"]`` once ``TIMEOUT_MEASUREMENT`` names that job and that factor."""
    return math.ceil(factor * longest_s / 3600) * 3600


def summarise(jobs: list[dict], workers: int) -> dict:
```

Trong `conf_pipeline/cost.py`, thay

```python
def main(argv=None) -> None:
```

bằng

```python
def main(argv=None) -> int:
```

Trong `conf_pipeline/cost.py`, thay

```python
    parser.add_argument("--out", default=None, help="write the per-job projection here (CSV)")
```

bằng

```python
    parser.add_argument("--out", default=None, help="write the per-job projection here (CSV)")
    parser.add_argument("--propose-timeout", type=float, default=None, metavar="FACTOR",
                        help="also print FACTOR x the longest ok job measured in --from (its wall_s), rounded up to "
                             "a whole hour; exit 1 when no ok job was measured. Nothing is written")
```

Trong `conf_pipeline/cost.py`, thay

```python
          f"(no schedule under {s['lower_bound_h']:.2f} h)")
```

bằng

```python
          f"(no schedule under {s['lower_bound_h']:.2f} h)")
    top = max((j for j in jobs if j["cost_s"] is not None), key=lambda j: j["cost_s"], default=None)
    print("longest projected job: " + (f"{top['algo']} {top['fold']} {top['arm']} seed={top['seed']}: "
                                       f"{top['cost_s'] / 3600:.2f} h" if top is not None
                                       else "none (no job of the projection was measured)"))
```

Trong `conf_pipeline/cost.py`, thay

```python
        print(f"per-job projection: {args.out}")


if __name__ == "__main__":
    main()
```

bằng

```python
        print(f"per-job projection: {args.out}")
    if args.propose_timeout is not None:
        longest = longest_measured(Path(args.src))
        if longest is None:
            print(f"no timeout proposed: no ok job of {args.src} has a measured wall_s (runs.jsonl)")
            return 1
        wall = float(longest["wall_s"])
        print(f"proposed timeout_s: {proposed_timeout(wall, args.propose_timeout)} (= {args.propose_timeout:g} x the "
              f"longest measured job, {wall} s, rounded up to a whole hour)")
        print(f"  the longest measured job: {longest['algo']} {longest['fold']} {longest['arm']} "
              f"seed={longest.get('seed')}")
        other: dict = {}
        for r in C.read_jsonl(Path(args.src) / "runs.jsonl"):
            if r.get("status") not in ("ok", "skipped"):
                other[r.get("status")] = other.get(r.get("status"), 0) + 1
        if other:
            print(f"  {sum(other.values())} jobs of {args.src} are not ok ("
                  + ", ".join(f"{k} {v}" for k, v in sorted(other.items(), key=str))
                  + "): the proposal reads the ok jobs only, and a job that timed out ran at least as long as its "
                  "timeout")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
```

Trong `conf_pipeline/readings_declared.py`, thay

```python
    python -m conf_pipeline.readings_declared reference --out-dir conf_pipeline/out/full_v2
```

bằng

```python
    python -m conf_pipeline.readings_declared reference --out-dir conf_pipeline/out/full_v2
    python -m conf_pipeline.readings_declared headroom-probe --out-dir conf_pipeline/out/headroom_probe_v2
```

Trong `conf_pipeline/readings_declared.py`, thay

```python
code of the dir's runs (``code_record``).
"""
```

bằng

```python
code of the dir's runs (``code_record``).

``headroom-probe``: the cells of the declared headroom rule (its anchor and metric) on a dir made to choose its
two thresholds, under every pair of ``--gaps`` x ``--ceilings`` and under the declared pair, each cell filtered
on every replicate the dir holds (the split ``none``): per (algorithm, stream) the gap and the top arm
(``cells``), per pair the cells, source blocks and algorithms let in (``grid``). It informs the thresholds and
tests nothing; the tables go under ``.../headroom-probe/``. The plan reads the probe with ``--exploratory``
(``build_v2.plan`` says why): the anchor, the metric and the declared pair are those of the file read, and the
notes say under which declared file the dir was made.
"""
```

Trong `conf_pipeline/readings_declared.py`, thay

```python
def families_of(declared: dict, out_dir: Path) -> list[dict]:
```

bằng

```python
#: The thresholds the grid of ``headroom-probe`` reads unless given (``--gaps``, ``--ceilings``), beside the
#: declared pair.
PROBE_GAPS: tuple[float, ...] = (0.02, 0.05, 0.10)
PROBE_CEILINGS: tuple[float, ...] = (0.80, 0.90, 0.95)
#: ``analysis_support.HEADROOM_COLS`` without what a pair of thresholds decides (``eligible``, ``reason``).
PROBE_CELL_COLS = ["algo", "fold", "group", "block", "gap", "top_arm", "top_value"]
PROBE_GRID_COLS = ["gap", "ceiling", "declared", "group", "n_cells", "n_cells_in", "n_blocks", "n_blocks_in",
                   "n_algorithms_in"]
HEADROOM_RULE_KEYS = ("gap", "ceiling", "split", "anchor", "metric")


def headroom_probe_tables(tw: pd.DataFrame, anchor, metric: str, arms, gaps, ceilings,
                          declared_pair) -> dict[str, pd.DataFrame]:
    """The cells of the headroom rule on ``tw`` (``analysis_support.tail_windows``) under every pair of ``gaps``
    x ``ceilings`` and under ``declared_pair`` (gap, ceiling), each let in or not by
    ``analysis_support.headroom_cells`` on every replicate of ``tw`` (the split ``none``).

    ``cells`` (``PROBE_CELL_COLS``): per (algorithm, stream) that ``anchor[0]`` reads, ``gap`` (``anchor[0] -
    anchor[1]`` on ``metric``, a key of ``analysis_support.METRICS``) and the highest tail mean among ``arms``
    (``top_arm``, ``top_value``), which no threshold changes. ``grid`` (``PROBE_GRID_COLS``): per pair, in
    ascending order (``declared``: the declared pair, one row when a pair of the lists equals it), and per stream
    group, then over every stream (``all``): the cells, the cells let in, their source blocks, the source blocks
    with a cell let in and the algorithms with a cell let in."""
    declared = (float(declared_pair[0]), float(declared_pair[1]))
    pairs = sorted({*((float(g), float(c)) for g in gaps for c in ceilings), declared})
    cells, grid = pd.DataFrame(columns=PROBE_CELL_COLS), []
    for gap, ceiling in pairs:
        hc = AS.headroom_cells(tw, AS.METRICS[metric], gap, ceiling, list(arms), anchor=tuple(anchor))
        cells = hc[PROBE_CELL_COLS]                     # the same under every pair
        for group in [*C.STREAM_GROUPS, "all"]:
            sub = hc if group == "all" else hc[hc["group"] == group]
            if sub.empty:
                continue
            kept = sub[sub["eligible"].astype(bool)]
            grid.append({"gap": gap, "ceiling": ceiling, "declared": (gap, ceiling) == declared, "group": group,
                         "n_cells": int(len(sub)), "n_cells_in": int(len(kept)),
                         "n_blocks": int(sub["block"].nunique()), "n_blocks_in": int(kept["block"].nunique()),
                         "n_algorithms_in": int(kept["algo"].nunique())})
    return {"cells": cells.reset_index(drop=True), "grid": pd.DataFrame(grid, columns=PROBE_GRID_COLS)}


def cmd_headroom_probe(out_dir: Path, rule: dict, gaps, ceilings) -> tuple[dict[str, pd.DataFrame], list[str], list]:
    """``headroom_probe_tables`` of ``out_dir``'s ok runs under the declared headroom ``rule``, the ceiling checked
    on the arms of ``report.CONTRASTS`` the dir holds, as ``report --contrasts`` checks it; with those arms and the
    data seeds the runs read (``data_seed`` of their rows)."""
    from .report import CONTRASTS

    runs = AS.run_table(out_dir)
    tw, _ = AS.fill_identical_windows(AS.tail_windows(out_dir, runs))
    arms = sorted({x for a, b, _ in CONTRASTS for x in (a, b)} & set(tw["arm"])) if len(tw) else []
    seeds = sorted({int(s) for s in runs.get("data_seed", pd.Series(dtype=object)) if s is not None and s == s})
    tables = headroom_probe_tables(tw, rule["anchor"], rule["metric"], arms, gaps, ceilings,
                                   (rule["gap"], rule["ceiling"]))
    return tables, arms, seeds


def made_under_line(out_dir: Path, sha256: str) -> str:
    """Under which declared analysis the campaign that made ``out_dir`` ran, beside the file read here
    (``sha256``): after a decision the two differ, and an exploratory reading of the dir says so."""
    import json

    manifest = Path(out_dir) / D.CAMPAIGN_MANIFEST
    ref = ((json.loads(manifest.read_text(encoding="utf-8")).get("config") or {}).get("declared_analysis")
           if manifest.exists() else None)
    if not ref:
        return ("The dir names no declared analysis (it has no campaign manifest, or one written before the analysis "
                "was declared).")
    if ref.get("sha256") == sha256:
        return f"The dir was made under the declared file read here: its campaign names {ref.get('file')}."
    return (f"The dir was made under another declared analysis than the one read here: its campaign names "
            f"{ref.get('file')} with SHA-256 {ref.get('sha256')}. The anchor, the metric and the pair marked "
            "`declared` are those of the file read here.")


def notes_headroom_probe(declared: dict, path: Path, sha256: str, exploratory: bool, tables: dict, arms,
                         data_seeds, made_under: str) -> list[str]:
    rule = declared["headroom"]
    a, b = rule["anchor"]
    if data_seeds == [C.SELECTION_DATA_SEED]:
        seeds = (f"The runs read data seed {C.SELECTION_DATA_SEED} (`_common.SELECTION_DATA_SEED`), the realisation "
                 "of every generated stream set aside for choosing: the sweep chooses the static reference of the "
                 "generated streams on it too, and the readings of the evaluation realisations (data seeds 1001 to "
                 "1010) do not read it.")
    else:
        read = (f"data seed {', '.join(str(s) for s in data_seeds)}" if data_seeds
                else "no data seed (no generated stream)")
        seeds = (f"The runs read {read}, not the realisation set aside for choosing alone (data seed "
                 f"{C.SELECTION_DATA_SEED}): the readings of the evaluation realisations (data seeds 1001 to 1010) "
                 "may read these cells again.")
    grid = tables["grid"]
    every = grid[grid["declared"].astype(bool) & (grid["group"] == "all")]
    pair = f"The declared pair (gap {float(rule['gap']):g}, ceiling {float(rule['ceiling']):g}): "
    if len(every):
        r = every.iloc[0]
        pair += (f"over every stream, {r['n_cells_in']} of {r['n_cells']} cells let in; source blocks with a cell "
                 f"let in: {r['n_blocks_in']} of {r['n_blocks']}; algorithms with a cell let in: "
                 f"{r['n_algorithms_in']}.")
    else:
        pair += "no cell to read."
    return D.head_lines(declared, exploratory) + [
        f"The cells of the headroom rule, read to inform its two thresholds (`headroom.gap`, `headroom.ceiling`) "
        f"before the lock. The table tests nothing and decides nothing. Declared file: {D.shown(path)} (SHA-256 "
        f"{sha256}).",
        made_under,
        seeds,
        f"`gap` is `{a} - {b}` on {rule['metric'].upper()} (the declared anchor and metric) over the tail windows both "
        "read, the mean over a cell's replicates; `top_value` is the highest tail mean among the arms of the "
        "ceiling check and `top_arm` the arm that has it. A pair of thresholds lets a cell in when its gap is "
        "above the gap and no arm of the ceiling check is above the ceiling, as `report --contrasts` does. Each "
        f"cell is filtered on every replicate the dir holds (the split `none`), where the declared rule (split "
        f"`{rule['split']}`) filters on one half of the replicates and reads the other.",
        f"The ceiling is checked on {', '.join(arms) or 'no arm'}, the arms of the contrasts this dir holds. The "
        "declared rule checks every arm a contrast compares, so on a campaign that runs more arms a cell let in "
        "here can be kept out by an arm this dir did not run.",
        "`grid`: per pair of thresholds and per stream group, then over every stream (`all`): the cells, the cells "
        "let in (`n_cells_in`), their source blocks, the source blocks with a cell let in and the algorithms with "
        "a cell let in. `declared` marks the pair the declared file states.",
        pair,
    ]


def _floats(text: str) -> tuple[float, ...]:
    try:
        return tuple(float(v) for v in text.split(",") if v.strip())
    except ValueError:
        raise argparse.ArgumentTypeError(f"a comma-separated list of numbers, got {text!r}") from None


def families_of(declared: dict, out_dir: Path) -> list[dict]:
```

Trong `conf_pipeline/readings_declared.py`, thay

```python
    for name in ("primary", "sources", "reference"):
```

bằng

```python
    for name in ("primary", "sources", "reference", "headroom-probe"):
```

Trong `conf_pipeline/readings_declared.py`, thay

```python
            sp.add_argument("--from-window", type=int, default=None, help="the first window of the region read")
```

bằng

```python
            sp.add_argument("--from-window", type=int, default=None, help="the first window of the region read")
        if name == "headroom-probe":
            sp.add_argument("--gaps", type=_floats, default=PROBE_GAPS,
                            help="comma-separated gap thresholds the grid reads beside the declared one")
            sp.add_argument("--ceilings", type=_floats, default=PROBE_CEILINGS,
                            help="comma-separated ceilings the grid reads beside the declared one")
```

Trong `conf_pipeline/readings_declared.py`, thay

```python
        tables = cmd_reference(a.out_dir, rule, level=level)
        notes = notes_reference(declared, path, sha, a.exploratory, rule, level=level)
```

bằng

```python
        tables = cmd_reference(a.out_dir, rule, level=level)
        notes = notes_reference(declared, path, sha, a.exploratory, rule, level=level)
    elif a.command == "headroom-probe":
        lack = [k for k in HEADROOM_RULE_KEYS if k not in (declared.get("headroom") or {})]
        if lack:
            raise SystemExit("the declared analysis has no headroom rule (it lacks "
                             + ", ".join(f"headroom.{k}" for k in lack) + ")")
        if declared["headroom"]["metric"] not in AS.METRICS:
            raise SystemExit(f"headroom.metric {declared['headroom']['metric']!r} is not one of {sorted(AS.METRICS)}")
        tables, arms, seeds = cmd_headroom_probe(a.out_dir, declared["headroom"], a.gaps, a.ceilings)
        notes = notes_headroom_probe(declared, path, sha, a.exploratory, tables, arms, seeds,
                                     made_under_line(a.out_dir, sha))
```

- [ ] **Step 4: Các phép kiểm cũ đổi theo**

Trong `tests/test_v2_runall.py`, thay

```python
    assert runall.run_steps_under(plan, out) == ["tiny sweep", "tiny oracle"]
    assert runall.run_steps_under(plan, out.parent) == ["tiny sweep", "tiny oracle"]         # a dir that holds theirs
    assert runall.run_steps_under(plan, tmp_path / "elsewhere") == []
```

bằng

```python
    assert runall.protected_steps_under(plan, out) == ["tiny sweep", "tiny oracle"]
    assert runall.protected_steps_under(plan, out.parent) == ["tiny sweep", "tiny oracle"]   # a dir that holds theirs
    assert runall.protected_steps_under(plan, tmp_path / "elsewhere") == []
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert cfg["protocol"]["runtime_gate"] is False and cfg["protocol"]["data_seed"] == "per_run"
```

bằng

```python
    # the headroom probe reads one realisation of every generated stream, the one set aside for choosing
    assert cfg["protocol"]["runtime_gate"] is False and cfg["protocol"]["data_seed"] == (
        C.SELECTION_DATA_SEED if name == "headroom_probe_v2" else "per_run")
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
        ms = K.measurement_status(K.load_config(DIR / f"{name}.json"))
        assert {c: (v["status"], v.get("by")) for c, v in ms["conditions"].items()} == {
            "two_machines": ("closed", "decision"), "real_stream_smoke": ("closed", "evidence"),
            "timeout_measured": ("closed", "evidence") if measured else ("open", None)}, name
        # no algorithm of a v2 campaign has an open issue: while the timeout is a projection, it alone keeps
        # the campaign not eligible
        assert ms["reasons"] == ([] if measured else [K.OPEN_CONDITIONS["timeout_measured"]]), name
        assert ms["paper_confirmation"] == (
            "eligible on the known measurement issues" if measured else "not eligible"), name
```

bằng

```python
        ms = K.measurement_status(K.load_config(DIR / f"{name}.json"))
        # the timeout probe runs under a limit of its own, not under the measured timeout: it leaves it open
        closed = measured and name != "timeout_probe_v2"
        assert {c: (v["status"], v.get("by")) for c, v in ms["conditions"].items()} == {
            "two_machines": ("closed", "decision"), "real_stream_smoke": ("closed", "evidence"),
            "timeout_measured": ("closed", "evidence") if closed else ("open", None)}, name
        # no algorithm of a v2 campaign has an open issue: while the timeout is a projection, it alone keeps
        # the campaign not eligible
        assert ms["reasons"] == ([] if closed else [K.OPEN_CONDITIONS["timeout_measured"]]), name
        assert ms["paper_confirmation"] == (
            "eligible on the known measurement issues" if closed else "not eligible"), name
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert {s["name"].split()[1] for s in pre} == set(B.campaigns()) - {"full_v2_repeat"}
```

bằng

```python
    assert {s["name"].split()[1] for s in pre} == set(B.campaigns()) - {"full_v2_repeat", "timeout_probe_v2",
                                                                       "headroom_probe_v2"}
```

Trong `tests/test_v2_campaign_files.py`, thay (đoạn này có 2 lần trong file: thay cả 2 lần)

```python
    assert len(plan["steps"]) == 79
```

bằng

```python
    assert len(plan["steps"]) == 83
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert {s["phase"] for s in plan["steps"]} == {"prelock", "run"}
```

bằng

```python
    assert {s["phase"] for s in plan["steps"]} == {"prelock", "probe", "run"}
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert [s["phase"] for s in plan["steps"]] == ["prelock"] * 31 + ["run"] * 48      # counted here, not derived
```

bằng

```python
    assert [s["phase"] for s in plan["steps"]] == (["prelock"] * 31 + ["probe"] * 4  # counted here, not derived
                                                   + ["run"] * 48)
```

- [ ] **Step 5: Sinh lại các file campaign**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: hai file mới `timeout_probe_v2.json` và `headroom_probe_v2.json`; `v2_all.json` đổi; kế hoạch có 83 bước (31 `prelock`, 4 `probe`, 48 `run`).

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_runall.py tests/test_v2_campaign_files.py tests/test_v2_release.py tests/test_v2_readings_declared.py tests/test_conf_report.py tests/test_conf_cost.py`
Expected: mọi test PASS (261 test trên bản đã thử).

- [ ] **Step 7: Câu commit gợi ý (không chạy git)**

`feat(prelock): a probe phase for the two measurements behind a decision: the timeout probe and the headroom probe`


---

### Task 5: Mỗi phép đọc đứng ngay sau campaign cuối cùng mà nó đọc

**Files:**
- Modify: `conf_pipeline/campaigns/build_v2.py`
- Sinh lại: các file JSON dưới `conf_pipeline/campaigns/` (không sửa tay)
- Test: `tests/test_v2_campaign_files.py`

**Vì sao.** Pha `run` mất khoảng bốn mươi ngày. Hiện mọi phép đọc và mọi báo cáo đứng sau campaign CUỐI CÙNG: nếu đợt chạy bị cắt, hoặc một campaign về sau dừng lại, thì chưa bảng nào của bài tồn tại, dù các campaign bài dựa vào đã xong từ nhiều tuần trước. Thứ tự hiện tại còn để các campaign bài cần nhất (luồng nhân tố, các điểm dừng) xuống cuối.

**Điều task này làm.**

- Các campaign của pha `run` chạy theo thứ tự: `full_v2` (chạy, hai phép kiểm, sweep, oracle), `e3_mechanism_v2`, `e8_factorial`, ba điểm dừng, `full_v2_prefix`, `signals_v2`, ba `fidelity_v2_*`, rồi năm ngân sách.
- Mỗi bước lệnh của pha `run` đứng ngay sau giai đoạn campaign cuối cùng mà nó đọc: giữa hai bên chỉ có các bước lệnh khác. Gói phát hành vẫn ở cuối.
- Mỗi bước lệnh mang `reads`: danh sách các thư mục kết quả nó đọc, ghi rõ ở nơi dựng bước chứ không suy từ đối số. Task 6 cho khoá này một ý nghĩa.
- Không bước nào được thêm, bớt hay đổi tên; đối số và cờ chặn giữ nguyên.

**Interfaces:**
- Consumes: kế hoạch 83 bước của Task 4.
- Produces: khoá `reads` của mọi bước lệnh; thứ tự mới của pha `run`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_v2_campaign_files.py`

```python
# --- each reading stands right after the last campaign stage it reads (plan 4b) --------------------------------

def _stage_dir(step: dict) -> str:
    """The out dir of a campaign stage: its config's with the step's override merged in, as runall._out_dir reads
    it, without writing the derived config."""
    cfg = json.loads((C.REPO_ROOT / step["campaign"]).read_text(encoding="utf-8"))
    return runall.merge(cfg, step.get("override") or {})["out_dir"]


def test_the_run_phase_runs_first_the_campaigns_the_paper_rests_on_most():
    from collections import Counter

    plan = runall.load_plan(DIR / "v2_all.json")
    assert [s["name"] for s in plan["steps"] if "campaign" in s and s["phase"] == "run"] == [
        "full_v2 runs", "full_v2 sweep", "full_v2 oracle", "e3_mechanism_v2 runs", "e8_factorial runs",
        "freeze_v2 k10", "freeze_v2 k40", "freeze_v2 k60", "full_v2_prefix runs", "signals_v2 runs",
        "fidelity_v2_birch_global5 runs", "fidelity_v2_birch_global20 runs", "fidelity_v2_hpstream_init2000 runs",
        "budgets_v2 ec15_7", "budgets_v2 ec10_5", "budgets_v2 ec5_2", "budgets_v2 ec20_5", "budgets_v2 ec20_2"]
    assert len(plan["steps"]) == 83 and plan["steps"][-1]["name"] == "release"
    assert Counter(s["phase"] for s in plan["steps"]) == {"prelock": 31, "probe": 4, "run": 48}


def test_every_reading_of_the_run_phase_stands_right_after_the_last_campaign_stage_it_reads():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = plan["steps"]
    prelock = {_stage_dir(s) for s in steps if "campaign" in s and s["phase"] == "prelock"}
    audits = ("challenger timing audit", "partition identity on the run")
    made = {}                                   # out dir -> position of the last stage so far that writes it
    for i, s in enumerate(steps):
        if "campaign" in s:
            if s["phase"] in ("run", "probe"):
                made[_stage_dir(s)] = i
            continue
        if s["phase"] != "run":
            continue
        assert s["reads"] and all(d in made or d in prelock for d in s["reads"]), s["name"]
        last = max(made[d] for d in s["reads"] if d in made)
        assert not [t["name"] for t in steps[last + 1:i] if "campaign" in t], s["name"]
        # and no later stage writes a dir it read; only the two audits read full_v2's runs before its sweep
        later = [t["name"] for t in steps[i + 1:] if "campaign" in t and _stage_dir(t) in s["reads"]]
        assert later == (["full_v2 sweep", "full_v2 oracle"] if s["name"] in audits else []), s["name"]
    names = [s["name"] for s in steps]
    at = names.index("full_v2 runs")
    assert names[at + 1:at + 4] == [*audits, "full_v2 sweep"]
    assert steps[at + 1].get("blocking", True) is True and steps[at + 2]["blocking"] is False


def test_the_prelock_and_probe_commands_read_the_stages_of_their_phase_before_them():
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = plan["steps"]
    for i, s in enumerate(steps):
        if "module" not in s or s["phase"] == "run":
            continue
        if s["name"] == "label reach by source block (pre-lock)":
            # the file the step before it writes into full_v2's dir, before any campaign has made the dir
            assert s["reads"] == [f"{B.OUT}/full_v2"] and steps[i - 1]["name"] == "label reach of the real streams"
            continue
        before = {_stage_dir(t) for t in steps[:i] if "campaign" in t and t["phase"] == s["phase"]}
        assert set(s["reads"]) <= before, s["name"]


def test_every_command_step_reads_the_campaign_dirs_its_arguments_name():
    """``reads`` is written out where a step is built; checked here against the campaign-stage out dirs a step's
    arguments name (``--out-dir D``, ``K=D`` ...), but for the label reach, which writes into full_v2's dir and
    reads no campaign's results, and the release, which reads every dir of the phases probe and run."""
    plan = runall.load_plan(DIR / "v2_all.json")
    steps = {s["name"]: s for s in plan["steps"]}
    dirs = {_stage_dir(s) for s in plan["steps"] if "campaign" in s}
    for s in plan["steps"]:
        if "module" not in s:
            assert "reads" not in s, s["name"]
            continue
        assert isinstance(s["reads"], list) and all(isinstance(d, str) for d in s["reads"]), s["name"]
        assert len(set(s["reads"])) == len(s["reads"]), s["name"]
        if s["name"] not in ("label reach of the real streams", "release"):
            assert set(s["reads"]) == {d for a in s["args"] for d in (a, a.split("=", 1)[-1]) if d in dirs}, s["name"]
    assert [s["name"] for s in plan["steps"] if "module" in s and not s["reads"]] == [
        "precheck campaign files", "precheck data of the real streams", "label reach of the real streams"]
    assert {n: len(steps[n]["reads"]) for n in (
        "criterion choice", "freeze points", "quality against cost", "three scalings",
        "fidelity_v2_birch_global5 beside full_v2", "repeat check", "full_v2 report")} == {
        "criterion choice": 2, "freeze points": 4, "quality against cost": 6, "three scalings": 2,
        "fidelity_v2_birch_global5 beside full_v2": 2, "repeat check": 2, "full_v2 report": 1}
    release = steps["release"]["reads"]
    run_and_probe = [_stage_dir(s) for s in plan["steps"] if "campaign" in s and s["phase"] in ("run", "probe")]
    assert sorted(release) == sorted(set(run_and_probe)) and len(release) == 18


def test_the_timeout_probe_reading_lists_the_jobs_past_the_campaigns_timeout_and_proposes_as_before(
        tmp_path, capsys, monkeypatch):
    """The probe runs under a week of its own, which its config hands the reading by default: a job past it is
    stopped and is no measurement, so the jobs listed past that limit are none by construction. The step hands
    the campaigns' timeout instead; the proposed timeout does not depend on it."""
    from conf_pipeline import cost

    monkeypatch.chdir(C.REPO_ROOT)
    plan = runall.load_plan(DIR / "v2_all.json")
    args = {s["name"]: s for s in plan["steps"]}["timeout probe reading"]["args"]
    probe = f"{B.OUT}/timeout_probe_v2"
    assert args[args.index("--campaign") + 1] == "conf_pipeline/campaigns/timeout_probe_v2.json"
    assert float(args[args.index("--timeout") + 1]) == B.OPERATIONAL["timeout_s"] != B.TIMEOUT_PROBE_LIMIT_S
    cap = K.load_config(DIR / "timeout_probe_v2.json")["protocol"]["n_samples"]
    # measured at the probe's own cap: three days on one job (past 48 h, inside the week), an hour on another
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(
        {"kind": "run", "status": "ok", "algo": algo, "fold": "kdd99", "arm": arm, "seed": 101, "wall_s": wall,
         "n_samples_cap": cap}) + "\n" for algo, arm, wall in (("CluStream", "frozen_prefix_matched", 259200.0),
                                                               ("DBSTREAM", "confstream", 3600.0))))
    given = [str(tmp_path) if a == probe else str(tmp_path / "cost.csv") if a == f"{probe}/report/cost.csv" else a
             for a in args]
    assert cost.main(given) == 0
    out = capsys.readouterr().out
    assert f"jobs projected past the timeout {B.OPERATIONAL['timeout_s']} s: 1\n" in out
    assert "  CluStream kdd99 frozen_prefix_matched seed=101: 72.00 h\n" in out
    at = given.index("--timeout")
    assert cost.main([*given[:at], *given[at + 2:]]) == 0             # the arguments of the step before plan 4b
    before = capsys.readouterr().out
    assert f"jobs projected past the timeout {B.TIMEOUT_PROBE_LIMIT_S} s: 0\n" in before
    def proposal(text):
        return [x for x in text.splitlines() if "proposed timeout_s" in x or "measured job:" in x]

    assert proposal(out) == proposal(before) == [
        "proposed timeout_s: 777600 (= 3 x the longest measured job, 259200.0 s, rounded up to a whole hour)",
        "  the longest measured job: CluStream kdd99 frozen_prefix_matched seed=101"]
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_campaign_files.py tests/test_v2_runall.py tests/test_v2_release.py tests/test_conf_cost.py`
Expected: các test vừa thêm FAIL vì mã chưa có; các test cũ PASS.

- [ ] **Step 3: Sửa mã**

Áp các chỗ sửa theo đúng thứ tự dưới đây.

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
#: protocol, seeds and streams, so the quality-cost reading takes that point from e3's dir. The two must then
#: run on one kind of machine, as the cost axis is process time. tests/test_v2_campaign_files.py checks that
#: the jobs still match.
```

bằng

```python
#: protocol, seeds and streams, so the quality-cost reading takes that point from e3's dir. The cost axis is the
#: elapsed wall time inside the job processes (``wall_s``), which depends on the machine and on the number of
#: workers that run beside each job, and the budgets run weeks after e3: the two must run on one kind of machine
#: with one number of workers. The quality-against-cost reading marks each budget whose hours are not comparable
#: with the protocol's own (``readings_v2.budget_table``, columns ``workers``, ``cpu_model``, ``comparable``).
#: tests/test_v2_campaign_files.py checks that the jobs still match.
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    steps = [
        # blocking, first: a decision edited here and not regenerated would otherwise run, consistently, under the
        # campaign files of the previous one
        {"name": "precheck campaign files", "module": "conf_pipeline.campaigns.build_v2", "args": ["--check"]},
```

bằng

```python
    # every command step names the out dirs it reads (``reads``): the dirs of the campaign stages whose results it
    # opens, none for a command that reads no campaign's results
    steps = [
        # blocking, first: a decision edited here and not regenerated would otherwise run, consistently, under the
        # campaign files of the previous one
        {"name": "precheck campaign files", "module": "conf_pipeline.campaigns.build_v2", "args": ["--check"],
         "reads": []},
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                  "--out", f"{state}/data_check.json"]},
```

bằng

```python
                  "--out", f"{state}/data_check.json"], "reads": []},
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                       "args": ["equivalence", "--out-dir", mini, *EQUIVALENCE_ARGS]},
```

bằng

```python
                       "args": ["equivalence", "--out-dir", mini, *EQUIVALENCE_ARGS], "reads": [mini]},
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                       "args": ["--out-dir", mini, *HELDOUT_CHOICE_ARGS]},
```

bằng

```python
                       "args": ["--out-dir", mini, *HELDOUT_CHOICE_ARGS], "reads": [mini]},
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                       "args": ["reference", "--out-dir", mini, *PREFLIGHT_REFERENCE_ARGS]},
```

bằng

```python
                       "args": ["reference", "--out-dir", mini, *PREFLIGHT_REFERENCE_ARGS], "reads": [mini]},
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                       "args": ["reference", "--out-dir", mini]},
```

bằng

```python
                       "args": ["reference", "--out-dir", mini], "reads": [mini]},
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                       "args": ["post-freeze", "--out-dir", mini, "--workers", "{workers}", "--strict"]},
```

bằng

```python
                       "args": ["post-freeze", "--out-dir", mini, "--workers", "{workers}", "--strict"],
                       "reads": [mini]},
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                       "args": ["--read-run", mini]}]
```

bằng

```python
                       "args": ["--read-run", mini], "reads": [mini]}]
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                          "args": variant_args(f"{OUT}/_preflight/full_v2", f"{OUT}/_preflight/{name}")})
```

bằng

```python
                          "args": variant_args(f"{OUT}/_preflight/full_v2", f"{OUT}/_preflight/{name}"),
                          "reads": [f"{OUT}/_preflight/full_v2", f"{OUT}/_preflight/{name}"]})
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                          "args": ["primary", "--out-dir", f"{OUT}/_preflight/{name}"]})
```

bằng

```python
                          "args": ["primary", "--out-dir", f"{OUT}/_preflight/{name}"],
                          "reads": [f"{OUT}/_preflight/{name}"]})
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                          "args": ["--out-dir", f"{OUT}/_preflight/{name}", *CONTRAST_ARGS]})
```

bằng

```python
                          "args": ["--out-dir", f"{OUT}/_preflight/{name}", *CONTRAST_ARGS],
                          "reads": [f"{OUT}/_preflight/{name}"]})
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                  "--out-dir", f"{OUT}/full_v2", "--workers", "{workers}", "--fresh-on-code-change"]},
```

bằng

```python
                  "--out-dir", f"{OUT}/full_v2", "--workers", "{workers}", "--fresh-on-code-change"],
         # it reads the streams, and in full_v2's dir only the file it writes there: no campaign's results
         "reads": []},
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
         "args": ["sources", "--out-dir", f"{OUT}/full_v2", "--exploratory"]},
```

bằng

```python
         "args": ["sources", "--out-dir", f"{OUT}/full_v2", "--exploratory"], "reads": [f"{OUT}/full_v2"]},
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                           "--require-members"]})
```

bằng

```python
                           "--require-members"],
                  "reads": [f"{OUT}/full_v2_repeat_a", f"{OUT}/full_v2_repeat_b"]})
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        {"name": "timeout probe reading", "module": "conf_pipeline.cost", "blocking": False,
         "args": ["--from", probe, "--campaign", cfg("timeout_probe_v2"), "--stat", "max",
                  "--propose-timeout", str(TIMEOUT_FACTOR), "--out", f"{probe}/report/cost.csv"]},
```

bằng

```python
        # --timeout: the jobs projected past the timeout the other campaigns run under. Without it the reading takes
        # the probe's own limit of a week from its config and lists no job by construction: a job past that limit
        # is stopped, and a job that did not finish is no measurement
        {"name": "timeout probe reading", "module": "conf_pipeline.cost", "blocking": False,
         "args": ["--from", probe, "--campaign", cfg("timeout_probe_v2"), "--stat", "max",
                  "--timeout", str(OPERATIONAL["timeout_s"]),
                  "--propose-timeout", str(TIMEOUT_FACTOR), "--out", f"{probe}/report/cost.csv"],
         "reads": [probe]},
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
         "args": ["headroom-probe", "--out-dir", f"{OUT}/headroom_probe_v2", "--exploratory"]},
```

bằng

```python
         "args": ["headroom-probe", "--out-dir", f"{OUT}/headroom_probe_v2", "--exploratory"],
         "reads": [f"{OUT}/headroom_probe_v2"]},
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    steps.append({"name": "full_v2 runs", "campaign": cfg("full_v2"), "stage": "runs"})
    # blocking: a challenger scored on a window it had learned would void every later stage (spec 12.1); tried on
    # full_v2's miniature before the lock (preflight challenger timing audit)
    steps.append({"name": "challenger timing audit", "module": "conf_pipeline.followup",
                  "args": ["post-freeze", "--out-dir", f"{OUT}/full_v2", "--workers", "{workers}", "--strict"]})
    # not blocking: the reading has no pass criterion (it writes descriptive tables), so only a crash could stop
    # the plan here, and a crash is found before the lock by its trial on the miniature (preflight partition
    # identity)
    steps.append({"name": "partition identity on the run", "module": "conf_pipeline.identity_audit",
                  "blocking": False,
                  "args": ["--read-run", f"{OUT}/full_v2"]})
    steps.append({"name": "full_v2 sweep", "campaign": cfg("full_v2"), "stage": "sweep"})
    steps.append({"name": "full_v2 oracle", "campaign": cfg("full_v2"), "stage": "oracle"})
    for name in ("e3_mechanism_v2", "full_v2_prefix", "fidelity_v2_birch_global5", "fidelity_v2_birch_global20",
                 "fidelity_v2_hpstream_init2000", "signals_v2"):
        steps.append({"name": f"{name} runs", "campaign": cfg(name), "stage": "runs"})
    for tag in RUN_BUDGETS:
        steps.append({"name": f"budgets_v2 {tag}", "campaign": cfg("budgets_v2"), "stage": "runs",
                      "config_name": f"budgets_v2_{tag}",
                      "override": {"name": f"budgets_v2_{tag}", "out_dir": f"{OUT}/budgets_v2_{tag}",
                                   "protocol": dict(V.EC_GRID[tag])}})
    for k in FREEZE_POINTS:
        folds = freeze_folds(k)
        steps.append({"name": f"freeze_v2 k{k}", "campaign": cfg("freeze_v2"), "stage": "runs",
                      "config_name": f"freeze_v2_k{k}",
                      "override": {"name": f"freeze_v2_k{k}", "out_dir": freeze_dir(k), "folds": folds,
                                   "groups": _groups([f for f in REAL if f in folds], [f for f in SYNTH if f in folds]),
                                   "protocol": {"freeze_after_window": k}}})
    steps.append({"name": "e8_factorial runs", "campaign": cfg("e8_factorial"), "stage": "runs"})
    # readings of the finished runs that the framework already has; none blocks, each can be rerun
    for sub, extra in (("survivors", []), ("lagged-validity", []), ("equivalence", EQUIVALENCE_ARGS)):
        steps.append({"name": f"full_v2 {sub}", "module": "conf_pipeline.followup", "blocking": False,
                      "args": [sub, "--out-dir", f"{OUT}/full_v2", *extra]})
    # E8's recovery after drift (needs the static reference: the drift streams of full_v2 have one) and E3's
    # check that the branches share the online arm's prefix
    steps.append({"name": "full_v2 recovery", "module": "conf_pipeline.followup", "blocking": False,
                  "args": ["recovery", "--out-dir", f"{OUT}/full_v2"]})
    steps.append({"name": "e3 prefix identity", "module": "conf_pipeline.followup", "blocking": False,
                  "args": ["prefix-identity", "--out-dir", f"{OUT}/e3_mechanism_v2"]})
    # the primary contrasts declared before the runs, one reading per campaign a family names
    for campaign_name in FAMILY_CAMPAIGNS:
        steps.append({"name": f"primary contrasts ({campaign_name})", "module": "conf_pipeline.readings_declared",
                      "blocking": False, "args": ["primary", "--out-dir", f"{OUT}/{campaign_name}"]})
    # which real source blocks the declared rule calls informative, read under the declared file
    steps.append({"name": "informative sources", "module": "conf_pipeline.readings_declared", "blocking": False,
                  "args": ["sources", "--out-dir", f"{OUT}/full_v2"]})
    # the static reference of the real streams picked on every other block of windows and read on the rest
    steps.append({"name": "static reference on blocks", "module": "conf_pipeline.readings_declared",
                  "blocking": False, "args": ["reference", "--out-dir", f"{OUT}/full_v2"]})
    # the readings written for the review's open points (conf_pipeline.readings_v2)
    for name, args in (("replay on common windows", ["replay", "--out-dir", f"{OUT}/full_v2"]),
                       ("three scalings", ["scaling", "--rolling", f"{OUT}/full_v2", "--prefix", f"{OUT}/full_v2_prefix"]),
                       ("criterion choice", ["criterion", "--silhouette", f"{OUT}/full_v2",
                                             "--signals", f"{OUT}/signals_v2"]),
                       ("factor effects", ["factors", "--out-dir", f"{OUT}/e8_factorial"]),
                       ("freeze points", ["freeze", "--online", f"{OUT}/e3_mechanism_v2", "--dirs",
                                          *[f"{k}={freeze_dir(k)}"
                                            for k in sorted([*FREEZE_POINTS, C.FREEZE_AFTER_WINDOW])],
                                          "--out", f"{OUT}/e3_mechanism_v2"])):
        steps.append({"name": name, "module": "conf_pipeline.readings_v2", "blocking": False, "args": args})
    # each fidelity variant beside the protocol's runs of full_v2: the same algorithm, stream, arm and seeds
    for name in VARIANT_CAMPAIGNS:
        steps.append({"name": f"{name} beside full_v2", "module": "conf_pipeline.readings_v2", "blocking": False,
                      "args": variant_args(f"{OUT}/full_v2", f"{OUT}/{name}")})
    # the reports the paper's tables and figures are read from; none blocks, each can be rerun
    full = f"{OUT}/full_v2"
    for name, module, args in (
            ("full_v2 report", "conf_pipeline.report", ["--out-dir", full]),
            ("full_v2 contrasts", "conf_pipeline.report", ["--out-dir", full, *CONTRAST_ARGS]),
            ("full_v2 scaling sensitivity", "conf_pipeline.report", ["--out-dir", full, "--scaling-sensitivity"]),
            ("full_v2 analysis", "conf_pipeline.analyze", ["--out-dir", full, *LEVEL_ARGS]),
            ("full_v2 robustness", "conf_pipeline.robustness", ["--out-dir", full]),
            ("full_v2 selection", "conf_pipeline.selection", ["--out-dir", full]),
            ("full_v2 held-out choice", "conf_pipeline.selection", ["--out-dir", full, *HELDOUT_CHOICE_ARGS]),
            ("full_v2 figure data", "conf_pipeline.followup", ["figure", "--out-dir", full]),
            *((f"{tag} contrasts", "conf_pipeline.report", ["--out-dir", f"{OUT}/{name}", *CONTRAST_ARGS])
              for name, tag in CONTRAST_CAMPAIGNS.items()),
            ("quality against cost", "conf_pipeline.readings_v2",
             ["budgets", "--dirs", *[f"{tag}={budget_dir(tag)}" for tag in V.EC_GRID],
              "--out", f"{OUT}/e3_mechanism_v2"])):
        steps.append({"name": name, "module": module, "blocking": False, "args": args})
    # last: the immutable release of every out dir above (refused on a tree with uncommitted changes)
    steps.append({"name": "release", "module": "conf_pipeline.release", "blocking": False,
                  "args": ["--plan", "conf_pipeline/campaigns/v2_all.json", "--into", f"{OUT}/release_v2"]})
```

bằng

```python
    # phase run: each campaign's stages, then the readings they complete. A command step stands right after the
    # last campaign stage it reads (``reads``), so that a run cut short still leaves the tables of every campaign
    # that finished; the campaigns the paper rests on most run first (full_v2, the mechanism campaign, the
    # factorial, the freeze points) and the budgets last. The readings of a campaign close with those the declared
    # analysis names on it (``declared_readings``). No reading but the timing audit blocks; each can be rerun
    full, e3, e8 = f"{OUT}/full_v2", f"{OUT}/e3_mechanism_v2", f"{OUT}/e8_factorial"

    def declared_readings(name: str) -> list[dict]:
        """The readings of campaign ``name``'s dir that the declared analysis names: the primary contrasts declared
        before the runs when a family names the campaign (``FAMILY_CAMPAIGNS``), the paired contrasts when it runs
        the mechanism branches (``CONTRAST_CAMPAIGNS``)."""
        d, out = f"{OUT}/{name}", []
        if name in FAMILY_CAMPAIGNS:
            out.append({"name": f"primary contrasts ({name})", "module": "conf_pipeline.readings_declared",
                        "blocking": False, "args": ["primary", "--out-dir", d], "reads": [d]})
        if name in CONTRAST_CAMPAIGNS:
            out.append({"name": f"{CONTRAST_CAMPAIGNS[name]} contrasts", "module": "conf_pipeline.report",
                        "blocking": False, "args": ["--out-dir", d, *CONTRAST_ARGS], "reads": [d]})
        return out

    steps.append({"name": "full_v2 runs", "campaign": cfg("full_v2"), "stage": "runs"})
    # blocking: a challenger scored on a window it had learned would void every later stage (spec 12.1); tried on
    # full_v2's miniature before the lock (preflight challenger timing audit)
    steps.append({"name": "challenger timing audit", "module": "conf_pipeline.followup",
                  "args": ["post-freeze", "--out-dir", full, "--workers", "{workers}", "--strict"], "reads": [full]})
    # not blocking: the reading has no pass criterion (it writes descriptive tables), so only a crash could stop
    # the plan here, and a crash is found before the lock by its trial on the miniature (preflight partition
    # identity)
    steps.append({"name": "partition identity on the run", "module": "conf_pipeline.identity_audit",
                  "blocking": False,
                  "args": ["--read-run", full], "reads": [full]})
    steps.append({"name": "full_v2 sweep", "campaign": cfg("full_v2"), "stage": "sweep"})
    steps.append({"name": "full_v2 oracle", "campaign": cfg("full_v2"), "stage": "oracle"})
    # readings of the finished runs that the framework already has
    for sub, extra in (("survivors", []), ("lagged-validity", []), ("equivalence", EQUIVALENCE_ARGS)):
        steps.append({"name": f"full_v2 {sub}", "module": "conf_pipeline.followup", "blocking": False,
                      "args": [sub, "--out-dir", full, *extra], "reads": [full]})
    # E8's recovery after drift (needs the static reference: the drift streams of full_v2 have one)
    steps.append({"name": "full_v2 recovery", "module": "conf_pipeline.followup", "blocking": False,
                  "args": ["recovery", "--out-dir", full], "reads": [full]})
    # which real source blocks the declared rule calls informative, read under the declared file
    steps.append({"name": "informative sources", "module": "conf_pipeline.readings_declared", "blocking": False,
                  "args": ["sources", "--out-dir", full], "reads": [full]})
    # the static reference of the real streams picked on every other block of windows and read on the rest
    steps.append({"name": "static reference on blocks", "module": "conf_pipeline.readings_declared",
                  "blocking": False, "args": ["reference", "--out-dir", full], "reads": [full]})
    # the readings written for the review's open points (conf_pipeline.readings_v2): this one, and below each other
    # one after the last campaign it reads
    steps.append({"name": "replay on common windows", "module": "conf_pipeline.readings_v2", "blocking": False,
                  "args": ["replay", "--out-dir", full], "reads": [full]})
    # the reports the paper's tables and figures are read from
    for name, module, args in (
            ("full_v2 report", "conf_pipeline.report", ["--out-dir", full]),
            ("full_v2 contrasts", "conf_pipeline.report", ["--out-dir", full, *CONTRAST_ARGS]),
            ("full_v2 scaling sensitivity", "conf_pipeline.report", ["--out-dir", full, "--scaling-sensitivity"]),
            ("full_v2 analysis", "conf_pipeline.analyze", ["--out-dir", full, *LEVEL_ARGS]),
            ("full_v2 robustness", "conf_pipeline.robustness", ["--out-dir", full]),
            ("full_v2 selection", "conf_pipeline.selection", ["--out-dir", full]),
            ("full_v2 held-out choice", "conf_pipeline.selection", ["--out-dir", full, *HELDOUT_CHOICE_ARGS]),
            ("full_v2 figure data", "conf_pipeline.followup", ["figure", "--out-dir", full])):
        steps.append({"name": name, "module": module, "blocking": False, "args": args, "reads": [full]})
    steps += declared_readings("full_v2")
    steps.append({"name": "e3_mechanism_v2 runs", "campaign": cfg("e3_mechanism_v2"), "stage": "runs"})
    # E3's check that the branches share the online arm's prefix
    steps.append({"name": "e3 prefix identity", "module": "conf_pipeline.followup", "blocking": False,
                  "args": ["prefix-identity", "--out-dir", e3], "reads": [e3]})
    steps += declared_readings("e3_mechanism_v2")
    steps.append({"name": "e8_factorial runs", "campaign": cfg("e8_factorial"), "stage": "runs"})
    steps.append({"name": "factor effects", "module": "conf_pipeline.readings_v2", "blocking": False,
                  "args": ["factors", "--out-dir", e8], "reads": [e8]})
    steps += declared_readings("e8_factorial")
    for k in FREEZE_POINTS:
        folds = freeze_folds(k)
        steps.append({"name": f"freeze_v2 k{k}", "campaign": cfg("freeze_v2"), "stage": "runs",
                      "config_name": f"freeze_v2_k{k}",
                      "override": {"name": f"freeze_v2_k{k}", "out_dir": freeze_dir(k), "folds": folds,
                                   "groups": _groups([f for f in REAL if f in folds], [f for f in SYNTH if f in folds]),
                                   "protocol": {"freeze_after_window": k}}})
    # every freeze point beside e3_mechanism_v2's online arm; the protocol's window 20 is e3's own frozen arm
    steps.append({"name": "freeze points", "module": "conf_pipeline.readings_v2", "blocking": False,
                  "args": ["freeze", "--online", e3, "--dirs",
                           *[f"{k}={freeze_dir(k)}" for k in sorted([*FREEZE_POINTS, C.FREEZE_AFTER_WINDOW])],
                           "--out", e3],
                  "reads": [e3, *(freeze_dir(k) for k in FREEZE_POINTS)]})
    # the campaigns read beside full_v2: the scalings and the criteria of review point 4, then each fidelity
    # variant beside the protocol's runs (the same algorithm, stream, arm and seeds)
    for name, reading, args in (
            ("full_v2_prefix", "three scalings", ["scaling", "--rolling", full, "--prefix", f"{OUT}/full_v2_prefix"]),
            ("signals_v2", "criterion choice", ["criterion", "--silhouette", full, "--signals", f"{OUT}/signals_v2"]),
            *((v, f"{v} beside full_v2", variant_args(full, f"{OUT}/{v}")) for v in VARIANT_CAMPAIGNS)):
        steps.append({"name": f"{name} runs", "campaign": cfg(name), "stage": "runs"})
        steps.append({"name": reading, "module": "conf_pipeline.readings_v2", "blocking": False, "args": args,
                      "reads": [full, f"{OUT}/{name}"]})
        steps += declared_readings(name)
    for tag in RUN_BUDGETS:
        steps.append({"name": f"budgets_v2 {tag}", "campaign": cfg("budgets_v2"), "stage": "runs",
                      "config_name": f"budgets_v2_{tag}",
                      "override": {"name": f"budgets_v2_{tag}", "out_dir": f"{OUT}/budgets_v2_{tag}",
                                   "protocol": dict(V.EC_GRID[tag])}})
    # the protocol's own budget is read from e3's dir (BASE_BUDGET)
    steps.append({"name": "quality against cost", "module": "conf_pipeline.readings_v2", "blocking": False,
                  "args": ["budgets", "--dirs", *[f"{tag}={budget_dir(tag)}" for tag in V.EC_GRID], "--out", e3],
                  "reads": [budget_dir(tag) for tag in V.EC_GRID]})
    # last: the immutable release of every out dir above (refused on a tree with uncommitted changes); it reads the
    # dir of every campaign stage of the phases probe and run
    steps.append({"name": "release", "module": "conf_pipeline.release", "blocking": False,
                  "args": ["--plan", "conf_pipeline/campaigns/v2_all.json", "--into", f"{OUT}/release_v2"],
                  "reads": [probe, f"{OUT}/headroom_probe_v2", full, e3, e8, *map(freeze_dir, FREEZE_POINTS),
                            f"{OUT}/full_v2_prefix", f"{OUT}/signals_v2", *(f"{OUT}/{v}" for v in VARIANT_CAMPAIGNS),
                            *(f"{OUT}/budgets_v2_{tag}" for tag in RUN_BUDGETS)]})
```

- [ ] **Step 4: Các phép kiểm cũ đổi theo**

Trong `tests/test_v2_campaign_files.py`, thay

```python
def test_the_plan_ends_with_the_reports_and_the_release():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    assert names[-1] == "release" and plan["steps"][-1]["module"] == "conf_pipeline.release"
    for n in ("full_v2 report", "full_v2 robustness", "full_v2 held-out choice", "quality against cost"):
        assert names.index("e8_factorial runs") < names.index(n) < names.index("release")
```

bằng

```python
def test_the_plan_ends_with_the_release_and_each_report_follows_the_campaign_it_reads():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    assert names[-1] == "release" and plan["steps"][-1]["module"] == "conf_pipeline.release"
    for n, stage in (("full_v2 report", "full_v2 oracle"), ("full_v2 robustness", "full_v2 oracle"),
                     ("full_v2 held-out choice", "full_v2 oracle"), ("quality against cost", "budgets_v2 ec20_2")):
        assert names.index(stage) < names.index(n) < names.index("release")
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
def test_the_e8_contrasts_follow_e3s_and_run_once_on_a_miniature_that_holds_what_the_reading_needs():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    assert names.index("e8 contrasts") == names.index("e3 contrasts") + 1
    assert steps["e8 contrasts"] == {"name": "e8 contrasts", "module": "conf_pipeline.report", "blocking": False,
                                     "args": ["--out-dir", f"{B.OUT}/e8_factorial", *B.CONTRAST_ARGS], "phase": "run"}
```

bằng

```python
def test_the_e8_contrasts_follow_the_factorial_and_run_once_on_a_miniature_that_holds_what_the_reading_needs():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    at = names.index("e8_factorial runs")
    assert names[at + 1:at + 3] == ["factor effects", "e8 contrasts"]            # the two readings of the factorial
    assert steps["e8 contrasts"] == {"name": "e8 contrasts", "module": "conf_pipeline.report", "blocking": False,
                                     "args": ["--out-dir", f"{B.OUT}/e8_factorial", *B.CONTRAST_ARGS],
                                     "reads": [f"{B.OUT}/e8_factorial"], "phase": "run"}
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
        "args": ["--out-dir", f"{B.OUT}/_preflight/e8_factorial", *B.CONTRAST_ARGS], "phase": "prelock"}
```

bằng

```python
        "args": ["--out-dir", f"{B.OUT}/_preflight/e8_factorial", *B.CONTRAST_ARGS],
        "reads": [f"{B.OUT}/_preflight/e8_factorial"], "phase": "prelock"}
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
                     "args": ["--check"], "phase": "prelock"}
```

bằng

```python
                     "args": ["--check"], "reads": [], "phase": "prelock"}
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert reading["args"] == ["--from", timeout, "--campaign", "conf_pipeline/campaigns/timeout_probe_v2.json",
                               "--stat", "max", "--propose-timeout", "3", "--out", f"{timeout}/report/cost.csv"]
```

bằng

```python
    # --timeout: the campaigns' timeout, not the probe's own week (test_the_timeout_probe_reading_lists_...)
    assert reading["args"] == ["--from", timeout, "--campaign", "conf_pipeline/campaigns/timeout_probe_v2.json",
                               "--stat", "max", "--timeout", str(B.OPERATIONAL["timeout_s"]),
                               "--propose-timeout", "3", "--out", f"{timeout}/report/cost.csv"]
    assert reading["reads"] == [timeout]
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
                                               "args": ["headroom-probe", "--out-dir", headroom, "--exploratory"],
                                               "phase": "probe"}
```

bằng

```python
                                               "args": ["headroom-probe", "--out-dir", headroom, "--exploratory"],
                                               "reads": [headroom], "phase": "probe"}
```

- [ ] **Step 5: Sinh lại các file campaign**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: chỉ `v2_all.json` đổi (thứ tự của pha `run`, khoá `reads`, đối số của `timeout probe reading`); vẫn 83 bước.

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_campaign_files.py tests/test_v2_runall.py tests/test_v2_release.py tests/test_conf_cost.py`
Expected: mọi test PASS (136 test trên bản đã thử).

- [ ] **Step 7: Câu commit gợi ý (không chạy git)**

`feat(prelock): each reading stands right after the last campaign it reads; every command step names the dirs it reads`


---

### Task 6: Mốc của một phép đọc trả lời cho thư mục nó đã đọc; năm quy tắc nhỏ của `runall`

**Files:**
- Modify: `conf_pipeline/runall.py`
- Modify: `conf_pipeline/campaigns/build_v2.py`
- Sinh lại: các file JSON dưới `conf_pipeline/campaigns/` (không sửa tay)
- Test: `tests/test_v2_campaign_files.py`
- Test: `tests/test_v2_runall.py`

**Vì sao.** `runall` coi một bước lệnh là xong khi mốc của nó tồn tại (với bước `prelock`: khi mốc còn ghi đúng mã và file khai báo hiện tại và không bị đánh dấu `redo`). Lượt rà toàn bộ của kế hoạch 4 chỉ ra các chỗ hở dưới đây, và chúng nặng hơn khi mỗi phép đọc đứng ngay sau campaign của nó:

1. Một phép đọc của pha `run` giữ mốc của nó khi thư mục campaign bị dời đi và được làm lại. Kế hoạch in `plan complete` trên một thư mục không có báo cáo, hoặc có báo cáo cũ.
2. Pha `prelock` trả lời cho mã và file khai báo nhưng không trả lời cho các gói đã cài, dù một campaign từ chối chạy tiếp khi các gói đổi.
3. `--phase run`, `--phase probe` và `--only` đi qua một pha `prelock` còn cũ hoặc chưa từng chạy mà không nói gì.
4. Mốc được ghi thẳng vào file: một lần hỏng đúng lúc đó để lại một file làm mọi chế độ dừng với một traceback.
5. Chưa test nào chạy thật một giai đoạn `prelock` hai lần dưới `runall`.
6. Bước `precheck campaign files` bị bỏ qua khi mốc của nó đã có, nên một file campaign bị sửa tay sau đó không được thấy, và `--phase run` hay `--only` không bao giờ tới nó.

**Điều task này làm.** Sáu quy tắc, theo đúng thứ tự trên: mốc của một bước lệnh thuộc pha `run` hay `probe` ghi danh tính của từng thư mục trong `reads` và bước đó chạy lại khi một thư mục đã được làm lại (không đổi tên gì); một bước `prelock` cũ cả khi các gói đã cài đổi; một dòng báo trước vòng lặp; mốc được ghi qua file tạm và một mốc không đọc được dừng lệnh với một lời nêu tên file; một test chạy thật; và một bước mang `"always": true` chạy ở đầu MỌI lần `--execute`, bất kể `--phase` và `--only`, không ghi mốc làm nó xong và không đánh dấu bước nào.

**Interfaces:**
- Consumes: khoá `reads` của Task 5; các pha của Task 4.
- Produces: khoá `always` của một bước lệnh; trạng thái `reread` của `step_state`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_v2_runall.py`

```python
# --- a reading answers for the dirs it read; packages; one note; markers written whole; a step run always (plan 4b) ---

def _made(d, created, *later):
    """A campaign manifest in ``d`` as ``campaign.check_resume`` writes one: a history opened by the event
    ``created`` at the time ``created``, then the events named in ``later`` (resumed, extended)."""
    (Path(d) / "campaign").mkdir(parents=True, exist_ok=True)
    events = [{"event": "created", "time": created}, *({"event": e, "time": f"{created} +{i}"}
                                                       for i, e in enumerate(later, 1))]
    (Path(d) / "campaign" / "manifest.json").write_text(json.dumps(
        {"code": {"code_sha256": "0123456789abcdef"}, "history": events}))


def test_a_reading_is_not_made_again_by_the_later_stages_of_its_dir_nor_by_a_resume(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, cfg = _plan(tmp_path)
    out = cfg["out_dir"]
    raw = json.loads(plan_path.read_text())
    runs, sweep, oracle = raw["steps"]
    # as in the real plan: full_v2 runs, the audits, full_v2 sweep and full_v2 oracle into the same dir, a report
    raw["steps"] = [runs, {"name": "audit", **_py("pass"), "reads": [out]}, sweep, oracle,
                    {"name": "report", **_py("pass"), "reads": [out]}]
    plan_path.write_text(json.dumps(raw))
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    history = K.load_manifest(Path(out))["history"]
    assert [e["event"] for e in history] == ["created"]                  # the sweep and the oracle do not write it
    done = tmp_path / "state" / "done"
    assert json.loads((done / "audit.json").read_text())["reads"] == {out: history[0]["time"]}
    assert json.loads((done / "report.json").read_text())["reads"] == {out: history[0]["time"]}
    assert runall.dir_identity(out) == history[0]["time"]
    K.main(["--config", str(tmp_path / "cfg.json"), "--stage", "runs", "--execute"])     # a resume of the dir
    assert [e["event"] for e in K.load_manifest(Path(out))["history"]] == ["created", "resumed"]
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path)]) == 0
    listed = capsys.readouterr().out
    assert "[done] audit" in listed and "[done] report" in listed and "[reread]" not in listed
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert printed.count("[skip]") == 5 and "[run ]" not in printed and "[reread]" not in printed


def test_a_reading_runs_again_once_a_dir_it_read_is_made_again_and_only_then(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    a, b = str(tmp_path / "a"), str(tmp_path / "b")
    _made(a, "2026-11-21T10:00:00")
    _made(b, "2026-11-21T10:00:00")
    plan_path = _command_plan(tmp_path, [{"name": "pre", **_py("pass"), "phase": "prelock", "reads": [b]},
                                         {"name": "probe", **_py("pass"), "phase": "probe", "reads": [b]},
                                         {"name": "one", **_py("pass"), "reads": [a]},
                                         {"name": "two", **_py("pass"), "reads": [a, b]}])
    done = tmp_path / "state" / "done"
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "probe"]) == 0
    assert json.loads((done / "two.json").read_text())["reads"] == {a: "2026-11-21T10:00:00", b: "2026-11-21T10:00:00"}
    assert "reads" not in json.loads((done / "pre.json").read_text())         # a prelock command keeps its own rule
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0          # nothing moved: nothing runs
    printed = capsys.readouterr().out
    assert printed.count("[skip]") == 4 and "[run ]" not in printed
    Path(b).rename(tmp_path / "b.before")                                    # the author starts b afresh
    _made(b, "2026-11-21T11:00:00")
    plan = runall.load_plan(plan_path)
    pre, probe, one, two = (runall.step_state(plan, s) for s in plan["steps"])
    assert (pre["done"], one["done"], probe["done"], probe["reread"], two["done"], two["reread"]) == (
        True, True, False, [b], False, [b])
    assert runall.main(["--plan", str(plan_path)]) == 0
    listed = capsys.readouterr().out
    assert "[done] pre" in listed and "[reread] probe" in listed and "[done] one" in listed and "[reread] two" in listed
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert f"[reread] two: its marker does not answer for the dirs it reads as they stand now ({b})" in printed
    assert "[run ] two" in printed and "[skip] one" in printed and "[skip] pre" in printed
    assert "[probe] probe: not run" in printed                               # the plain command still passes it by
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "probe"]) == 0
    assert "[run ] probe" in capsys.readouterr().out
    assert json.loads((done / "two.json").read_text())["reads"] == {a: "2026-11-21T10:00:00", b: "2026-11-21T11:00:00"}
    assert all("redo" not in json.loads(m.read_text()) for m in done.iterdir())          # nothing is marked
    assert sorted(p.name for p in tmp_path.iterdir() if p.is_dir()) == ["a", "b", "b.before", "state"]  # or renamed
    Path(a).rename(tmp_path / "a.before")
    _made(a, "2026-11-21T12:00:00")
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0          # either dir of a reading of two
    printed = capsys.readouterr().out
    assert "[run ] one" in printed and "[run ] two" in printed and "[run ] pre" not in printed


def test_a_reading_of_a_dir_not_made_yet_runs_again_once_it_is_made_and_an_older_marker_answers_for_nothing(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    d = str(tmp_path / "d")
    plan_path = _command_plan(tmp_path, [{"name": "reader", **_py("pass"), "reads": [d]},
                                         {"name": "none", **_py("pass"), "reads": []}])
    plan = runall.load_plan(plan_path)
    marker = tmp_path / "state" / "done" / "reader.json"
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert json.loads(marker.read_text())["reads"] == {d: None} and runall.step_state(plan, plan["steps"][0])["done"]
    _made(d, "2026-11-21T10:00:00")
    assert runall.step_state(plan, plan["steps"][0])["reread"] == [d]
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert "[run ] reader" in capsys.readouterr().out
    assert json.loads(marker.read_text())["reads"] == {d: "2026-11-21T10:00:00"}
    for name in ("reader", "none"):                                           # markers written before the rule
        m = tmp_path / "state" / "done" / f"{name}.json"
        m.write_text(json.dumps({k: v for k, v in json.loads(m.read_text()).items() if k != "reads"}))
    reader, none = (runall.step_state(plan, s) for s in plan["steps"])
    assert (reader["done"], reader["reread"], none["done"], "reread" in none) == (False, [d], True, False)


def test_a_reading_made_by_only_before_its_dir_is_complete_runs_again_once_the_dir_is_complete(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, cfg = _plan(tmp_path)
    out = cfg["out_dir"]
    raw = json.loads(plan_path.read_text())
    raw["steps"] = [raw["steps"][0], {"name": "reader", **_py("pass"), "reads": [out]}]
    plan_path.write_text(json.dumps(raw))
    plan = runall.load_plan(plan_path)
    _made(out, "2026-11-21T10:00:00")                       # the runs stage has begun: no job has a row yet
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "reader"]) == 0
    marker = tmp_path / "state" / "done" / "reader.json"
    assert json.loads(marker.read_text())["reads"] == {out: None}   # it answers for no state of an unfinished dir
    assert runall.step_state(plan, plan["steps"][1])["reread"] == [out]
    # the stage is resumed and completes: every job has its row, the dir keeps its identity
    jobs = K.inventory(K.load_config(Path(raw["steps"][0]["campaign"])), Path(out))["jobs"]
    (Path(out) / "runs.jsonl").write_text("".join(json.dumps(
        {**{k: j[k] for k in ("algo", "fold", "arm", "seed", "model_seed", "config_id")}, "status": "ok"}) + "\n"
        for j in jobs))
    _made(out, "2026-11-21T10:00:00", "resumed")
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert "[skip] tiny runs: done (ok 4)" in printed and "[run ] reader" in printed
    assert json.loads(marker.read_text())["reads"] == {out: "2026-11-21T10:00:00"}
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert "[skip] reader" in capsys.readouterr().out


def test_a_prelock_step_is_stale_once_the_installed_packages_changed_and_a_run_step_is_not(
        tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    present = runall._packages()
    plan_path = _command_plan(tmp_path, [{"name": "alpha", **_py("pass"), "phase": "prelock"},
                                         {"name": "beta", **_py("pass")}])
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    marker = tmp_path / "state" / "done" / "alpha.json"
    assert json.loads(marker.read_text())["packages"] == present
    plan = runall.load_plan(plan_path)
    monkeypatch.setattr(runall, "_packages", lambda: "other packages")          # an upgrade, no .py file moved
    alpha, beta = (runall.step_state(plan, s) for s in plan["steps"])
    assert (alpha["done"], alpha.get("stale"), beta["done"], "stale" in beta) == (False, True, True, False)
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 1                # beta ran: the run phase has begun
    assert "[STOP] alpha: made under other code, other packages, another declared analysis" in capsys.readouterr().out
    # a prelock campaign stage whose manifest records other packages than the present
    (tmp_path / "s").mkdir()
    plan_path, cfg = _plan(tmp_path / "s")
    raw = json.loads(plan_path.read_text())
    raw["steps"] = [{**raw["steps"][0], "phase": "prelock"}]
    plan_path.write_text(json.dumps(raw))
    plan = runall.load_plan(plan_path)
    step, out = plan["steps"][0], Path(cfg["out_dir"])
    (out / "campaign").mkdir(parents=True)
    (out / "campaign" / "manifest.json").write_text(json.dumps(
        {"code": {"code_sha256": runall._code(), "packages_sha256": present}}))
    state = runall.step_state(plan, step)
    assert (state["done"], state["stale"], state["made_under"]) == (False, True, runall._code())
    assert "stale" not in runall.step_state(plan, {**step, "phase": "run"})              # a run stage is never stale
    monkeypatch.setattr(runall, "_packages", lambda: present)
    assert "stale" not in runall.step_state(plan, step)
    monkeypatch.setattr(runall, "_packages", lambda: "other packages")
    monkeypatch.setattr(runall, "run_step", lambda plan, step, workers: (True, "stub"))
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert "[stale] tiny runs: " + str(out) + " was made under other code, other packages or another campaign config" \
        in capsys.readouterr().out
    assert (out.parent / f"out.stale-{runall._code()[:8]}" / "campaign" / "manifest.json").exists()


def test_a_selection_that_leaves_out_prelock_steps_not_done_says_so_in_one_line(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path = _command_plan(tmp_path, [*({"name": f"p{i}", **_py("pass"), "phase": "prelock"} for i in range(1, 5)),
                                         {"name": "probe", **_py("pass"), "phase": "probe"},
                                         {"name": "beta", **_py("pass")}])
    note = ("note: {} steps of phase prelock are not done under the present code, packages and declared analysis "
            "({}); this command does not make them\n")
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "run"]) == 0
    printed = capsys.readouterr().out
    assert printed.startswith(note.format(4, "p1, p2, p3, ...")) and printed.count("note:") == 1
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "probe"]) == 0
    assert note.format(4, "p1, p2, p3, ...") in capsys.readouterr().out
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "p1"]) == 0
    assert note.format(3, "p2, p3, p4") in capsys.readouterr().out
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0                 # the plain command: no note
    printed = capsys.readouterr().out
    assert "note:" not in printed and "[run ] p2" in printed
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "run"]) == 0   # the prelock phase is done
    assert "note:" not in capsys.readouterr().out
    monkeypatch.setattr(runall, "_code", lambda: "other code")                         # stale counts as not done
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "probe"]) == 0
    assert note.format(4, "p1, p2, p3, ...") in capsys.readouterr().out


def test_a_marker_is_written_whole_and_one_that_cannot_be_parsed_stops_every_mode_with_a_message(
        tmp_path, monkeypatch, capsys):
    import os

    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path = _command_plan(tmp_path, [{"name": "make", **_py("pass"), "phase": "prelock"},
                                         {"name": "reader", **_py("pass"), "phase": "prelock"},
                                         {"name": "beta", **_py("pass")}])
    done = tmp_path / "state" / "done"
    real, replaced = os.replace, []
    monkeypatch.setattr(os, "replace", lambda src, dst: (replaced.append((Path(src), Path(dst))), real(src, dst))[1])
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    plan = runall.load_plan(plan_path)
    assert runall.redo_after(plan, plan["steps"][0]) == ["reader"]
    marked = [(src.parent, dst) for src, dst in replaced if dst.parent == done]       # each through a rename
    assert marked == [(done, done / f"{n}.json") for n in ("make", "reader", "beta", "reader")]
    assert sorted(p.name for p in done.iterdir()) == ["beta.json", "make.json", "reader.json"]   # no temporary left
    (done / "beta.json").write_text('{"exit": 0, "seconds"')                        # a write cut short
    for argv in ([], ["--status"], ["--execute"]):
        with pytest.raises(SystemExit, match=r"the marker .*beta\.json cannot be parsed .*move it aside"):
            runall.main(["--plan", str(plan_path), *argv])
    (done / "beta.json").write_text("[]")                                            # parsed, but no marker
    with pytest.raises(SystemExit, match=r"beta\.json cannot be parsed"):
        runall.main(["--plan", str(plan_path)])


def test_a_real_prelock_stage_made_once_is_done_on_the_next_execution(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path, cfg = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    raw["steps"] = [{**raw["steps"][0], "phase": "prelock"}]
    plan_path.write_text(json.dumps(raw))
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    assert "[ok  ] tiny runs: ok 4" in capsys.readouterr().out
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert "[skip] tiny runs: done (ok 4)" in printed and "[run ]" not in printed and "[stale]" not in printed
    assert sorted(p.name for p in tmp_path.iterdir()) == ["cfg.json", "out", "plan.json", "state"]   # nothing renamed
    plan = runall.load_plan(plan_path)
    state = runall.step_state(plan, plan["steps"][0])
    assert state["done"] and "stale" not in state
    # what the campaign wrote is what runall compares: the config hash, the code and the packages
    made = K.load_manifest(Path(cfg["out_dir"]))
    assert made["config_sha256"] == K.config_sha256(K.load_config(runall.step_config(plan, plan["steps"][0])))
    assert (made["code"]["code_sha256"], made["code"]["packages_sha256"]) == (runall._code(), runall._packages())


def test_an_always_step_runs_first_at_every_execution_whatever_the_selection(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    count = tmp_path / "count.txt"
    plan_path = _command_plan(tmp_path, [{"name": "make", **_py("pass"), "phase": "prelock"},
                                         {"name": "check", **_py(f"open(r'{count}', 'a').write('x')"),
                                          "phase": "prelock", "always": True},
                                         {"name": "reader", **_py("pass"), "phase": "prelock"},
                                         {"name": "beta", **_py("pass")}])
    ran = lambda: len(count.read_text()) if count.exists() else 0  # noqa: E731
    assert runall.main(["--plan", str(plan_path)]) == 0                                # the dry run runs nothing
    listed = capsys.readouterr().out
    assert "   1. [always] check: timeit -n 1" in listed and "   2. [todo] make" in listed and ran() == 0
    assert runall.main(["--plan", str(plan_path), "--phase", "run"]) == 0
    assert "[always] check" in capsys.readouterr().out and ran() == 0
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert ran() == 1 and printed.index("[always] check") < printed.index("[run ] make")   # before any other step
    assert "[run ] check" not in printed
    done = tmp_path / "state" / "done"
    assert not (done / "check.json").exists()                                           # no marker makes it done
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0                    # twice in two executions
    printed = capsys.readouterr().out
    assert ran() == 2 and "[ok  ] check" in printed and "[run ]" not in printed and "[redo ]" not in printed
    assert runall.main(["--plan", str(plan_path), "--execute", "--phase", "run"]) == 0
    assert runall.main(["--plan", str(plan_path), "--execute", "--only", "reader"]) == 0
    assert ran() == 4
    plan = runall.load_plan(plan_path)
    assert all(runall.step_state(plan, s)["done"] for s in plan["steps"] if s["name"] != "check")   # nothing marked
    assert "redo" not in json.loads((done / "reader.json").read_text())
    (done / "check.json").write_text(json.dumps({"exit": 0}))           # a marker left from before the step was always
    assert runall.step_state(plan, plan["steps"][1]) == {"kind": "command", "done": False, "always": True}
    assert runall.redo_after(plan, plan["steps"][0]) == ["reader"]      # a step made again does not mark it either


def test_a_failing_always_step_stops_the_command_before_anything_else_runs(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path = _command_plan(tmp_path, [{"name": "check", **_py("raise SystemExit(5)"), "phase": "prelock",
                                          "always": True, "blocking": False},
                                         {"name": "beta", **_py("pass")}])
    for argv in ([], ["--phase", "run"], ["--only", "beta"]):
        assert runall.main(["--plan", str(plan_path), "--execute", *argv]) == 1
        printed = capsys.readouterr().out
        assert "[STOP] check: exit 1: a blocking step failed" in printed and "beta" not in printed
    assert not (tmp_path / "state" / "done").exists()


def test_always_is_refused_on_a_campaign_stage_and_the_plan_runs_only_the_check_of_the_campaign_files_always(
        tmp_path):
    plan_path, _ = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    raw["steps"][0]["always"] = True
    plan_path.write_text(json.dumps(raw))
    with pytest.raises(SystemExit, match="'tiny runs': always is given to a command"):
        runall.load_plan(plan_path)
    real = runall.load_plan(Path(K.__file__).parent / "campaigns" / "v2_all.json")
    assert [s["name"] for s in real["steps"] if s.get("always")] == ["precheck campaign files"]
    assert real["steps"][0]["always"] is True and real["steps"][0]["args"] == ["--check"]
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_runall.py tests/test_v2_campaign_files.py tests/test_label_reach.py tests/test_v2_release.py`
Expected: các test vừa thêm FAIL vì mã chưa có; các test cũ PASS.

- [ ] **Step 3: Sửa mã**

Áp các chỗ sửa theo đúng thứ tự dưới đây.

Trong `conf_pipeline/runall.py`, thay

```python
``--phase`` runs or lists one phase. A prelock step answers for the code and the declared analysis it ran under: the
marker of a command records the code fingerprint and the hash of the plan's declared file, the manifest of a
campaign stage the code and the hash of its config (which names the declared file by its hash). Once either
has changed (an edit of a ``.py`` file the fingerprint covers; a regeneration of the campaign files after a
decision) the step is no longer done and runs again; the out dir of a prelock campaign stage made under
```

bằng

```python
``--phase`` runs or lists one phase. A prelock step answers for the code, the installed packages and the declared
analysis it ran under: the marker of a command records the code fingerprint, the hash of the packages and the hash
of the plan's declared file, the manifest of a campaign stage the code, the packages and the hash of its config
(which names the declared file by its hash). Once one of them has changed (an edit of a ``.py`` file the
fingerprint covers; a package installed or upgraded; a regeneration of the campaign files after a decision) the
step is no longer done and runs again; the out dir of a prelock campaign stage made under
```

Trong `conf_pipeline/runall.py`, thay

```python
placeholders do not hold it back, and a plain ``--execute`` passes it by while it is not done.
```

bằng

```python
placeholders do not hold it back, and a plain ``--execute`` passes it by while it is not done. An ``--execute``
whose ``--phase`` or ``--only`` leaves out prelock steps that are not done says so in one line, and goes on.

A command of phase ``run`` or ``probe`` answers for what it read: ``reads`` lists the out dirs it reads, and its
marker records the identity of each (``dir_identity``) as the command found it. While one of them differs from the
dir as it stands (made again, made since, completed since), the step is not done (``reread``) and runs again;
nothing is renamed and nothing is marked. A step marked ``always`` (a command) runs at the start of every
``--execute``, before any other step and whatever ``--phase`` and ``--only`` select: it is never done, leaves no
marker, marks nothing, and stops the command when it fails. Markers are written whole (a temporary file, then
``os.replace``); one that cannot be parsed stops the command.
```

Trong `conf_pipeline/runall.py`, thay

```python
    return manifest.code_fingerprint()
```

bằng

```python
    return manifest.code_fingerprint()


@functools.lru_cache(maxsize=1)
def _packages() -> str:
    """The hash of the installed packages as they are now (``environment.package_lock``, what a campaign manifest
    records as ``code.packages_sha256``), computed once per process."""
    from benchmark.reports.environment import package_lock

    return package_lock()["sha256"]


def dir_identity(out_dir: Path | str) -> str | None:
    """The identity of a campaign's out dir: the time of the event that opens its manifest's history (``created``,
    written by ``campaign.check_resume`` when a campaign first writes into the dir). A resume appends an event after
    it and the sweep and oracle stages do not write the manifest, so it is the same for every stage of one dir and
    across a resume; a dir made again opens a history of its own. None for a dir without a manifest (or with one
    that has no history, which no campaign writes)."""
    history = (K.load_manifest(Path(out_dir)) or {}).get("history") or [{}]
    return history[0].get("time")
```

Trong `conf_pipeline/runall.py`, thay

```python
            raise SystemExit(f"step {s['name']!r}: phase must be one of {PHASES}")
```

bằng

```python
            raise SystemExit(f"step {s['name']!r}: phase must be one of {PHASES}")
        if s.get("always") and "campaign" in s:
            raise SystemExit(f"step {s['name']!r}: always is given to a command step only, not to a campaign stage")
```

Trong `conf_pipeline/runall.py`, thay

```python
    return Path(plan["state_dir"]) / "done" / f"{_slug(step['name'])}.json"
```

bằng

```python
    return Path(plan["state_dir"]) / "done" / f"{_slug(step['name'])}.json"


def _read_marker(path: Path) -> dict | None:
    """The marker at ``path``, None when there is none. One that cannot be parsed stops the command: whether its
    step is done cannot be told."""
    if not path.exists():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(result, dict):
            raise ValueError("not a JSON object")
    except ValueError as e:
        raise SystemExit(f"the marker {path} cannot be parsed ({e}): move it aside (rename it) and run again; its "
                         f"step then counts as not done") from e
    return result


def _write_marker(path: Path, result: dict) -> None:
    """Write a marker whole: into a temporary file in the same dir, then ``os.replace``, so that a crash leaves the
    old marker or the new one, never a part."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result), encoding="utf-8")
    os.replace(tmp, path)
```

Trong `conf_pipeline/runall.py`, thay

```python
        if later.get("phase", RUN) != PRELOCK or "module" not in later or not m.exists():
            continue
        result = json.loads(m.read_text(encoding="utf-8"))
        if not result.get("redo"):
            m.write_text(json.dumps({**result, "redo": step["name"]}))
```

bằng

```python
        if later.get("phase", RUN) != PRELOCK or "module" not in later or later.get("always") or not m.exists():
            continue
        result = _read_marker(m)
        if not result.get("redo"):
            _write_marker(m, {**result, "redo": step["name"]})
```

Trong `conf_pipeline/runall.py`, thay

```python
    A ``prelock`` step made under other code or another declared analysis than the present ones is ``stale``
    and not done: a command whose marker names another code fingerprint or another hash of the plan's declared
    file (or lacks one that the plan has), a campaign stage whose dir's manifest names another code or another
    config hash (the config names the declared analysis by its hash). What a manifest does not record is not
    compared, so a manifest without them, and a dir without a manifest, are not stale; the installed packages
    are not compared either. A prelock command whose marker is marked ``redo`` (``redo_after``) is not done
    either; ``redo`` names the step that was made again after it. A step of another phase is never stale, a
    ``probe`` step included: what it measured stands for the decision it informed."""
    prelock = step.get("phase", RUN) == PRELOCK
    if "module" in step:
        m = _marker(plan, step)
        result = json.loads(m.read_text(encoding="utf-8")) if m.exists() else None
        stale = bool(prelock and result is not None and (result.get("code") != _code()
                                                          or result.get("declared") != _declared_sha(plan)))
        redo = result.get("redo") if prelock and result is not None and not stale else None
        return {"kind": "command", "done": result is not None and not stale and not redo,
                **({"stale": True} if stale else {}), **({"redo": redo} if redo else {}),
```

bằng

```python
    A ``prelock`` step made under other code, other packages or another declared analysis than the present ones is
    ``stale`` and not done: a command whose marker names another code fingerprint, another hash of the installed
    packages or another hash of the plan's declared file (or lacks one that the present has), a campaign stage
    whose dir's manifest names another code, other packages or another config hash (the config names the declared
    analysis by its hash). What a manifest does not record is not compared, so a manifest without them, and a dir
    without a manifest, are not stale. A prelock command whose marker is marked ``redo`` (``redo_after``) is not
    done either; ``redo`` names the step that was made again after it. A step of another phase is never stale, a
    ``probe`` step included: what it measured stands for the decision it informed. A command of phase ``run`` or
    ``probe`` that has ``reads`` is done only while its marker records each dir of them with the identity it has
    now (``dir_identity``); ``reread`` names the dirs that differ, every one for a marker that records none. An
    ``always`` step is never done, whatever its marker says."""
    prelock = step.get("phase", RUN) == PRELOCK
    if "module" in step:
        if step.get("always"):
            return {"kind": "command", "done": False, "always": True}
        result = _read_marker(_marker(plan, step))
        stale = bool(prelock and result is not None and (result.get("code") != _code()
                                                          or result.get("packages") != _packages()
                                                          or result.get("declared") != _declared_sha(plan)))
        redo = result.get("redo") if prelock and result is not None and not stale else None
        record = (result or {}).get("reads")
        record = record if isinstance(record, dict) else {}
        reread = [] if prelock or result is None else [d for d in step.get("reads") or []
                                                        if d not in record or record[d] != dir_identity(d)]
        return {"kind": "command", "done": result is not None and not stale and not redo and not reread,
                **({"stale": True} if stale else {}), **({"redo": redo} if redo else {}),
                **({"reread": reread} if reread else {}),
```

Trong `conf_pipeline/runall.py`, thay

```python
        made = manifest.get("code", {}).get("code_sha256")
        other_config = manifest.get("config_sha256") is not None and manifest["config_sha256"] != K.config_sha256(cfg)
    stale = bool(prelock and ((made is not None and made != _code()) or other_config))
```

bằng

```python
        made = manifest.get("code", {}).get("code_sha256")
        packages = manifest.get("code", {}).get("packages_sha256")
        other_config = manifest.get("config_sha256") is not None and manifest["config_sha256"] != K.config_sha256(cfg)
    stale = bool(prelock and ((made is not None and made != _code())
                              or (packages is not None and packages != _packages()) or other_config))
```

Trong `conf_pipeline/runall.py`, thay

```python
            **({"n_jobs": n_jobs} if n_jobs is not None else {})}
```

bằng

```python
            **({"n_jobs": n_jobs} if n_jobs is not None else {})}


def read_record(plan: dict, step: dict) -> dict:
    """What a command of phase ``run`` or ``probe`` answers for, recorded in its marker: each dir of its ``reads``
    with its ``dir_identity`` as the command starts, or None for a dir that a campaign stage standing before the
    step in the plan has not completed (a job of it has no row; the plain command stops at such a stage, ``--only``
    does not). A reading of an unfinished dir answers for no state of it: recorded as None, it differs from the
    identity the dir has, which completing the stage does not change, and the step runs again."""
    names = [s["name"] for s in plan["steps"]]
    stages = [(s, _out_dir(plan, s).resolve()) for s in plan["steps"][:names.index(step["name"])] if "campaign" in s]
    record = {}
    for d in step.get("reads") or []:
        unfinished = [s for s, out in stages if out == Path(d).resolve() and step_state(plan, s)["n_missing"]]
        record[d] = None if unfinished else dir_identity(d)
    return record
```

Trong `conf_pipeline/runall.py`, thay

```python
    """Run one step; ``(passed, note)``. ``passed`` False stops the plan."""
    env = {**os.environ, "PYTHONHASHSEED": C.PYTHONHASHSEED}
```

bằng

```python
    """Run one step; ``(passed, note)``. ``passed`` False stops the plan. A command that exits 0 writes its marker
    (an ``always`` step none), which records what a command of phase ``run`` or ``probe`` read (``read_record``,
    taken before it starts); an ``always`` step that fails is blocking."""
    env = {**os.environ, "PYTHONHASHSEED": C.PYTHONHASHSEED}
    answers = "module" in step and not step.get("always") and step.get("phase", RUN) != PRELOCK and step.get("reads")
    reads = read_record(plan, step) if answers else None
```

Trong `conf_pipeline/runall.py`, thay

```python
        if code == 0:
            m = _marker(plan, step)
            m.parent.mkdir(parents=True, exist_ok=True)
            m.write_text(json.dumps({"exit": 0, "seconds": took, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                     "code": _code(), "declared": _declared_sha(plan)}))
            return True, f"ok in {took}s"
        if step.get("blocking", True):
```

bằng

```python
        if code == 0:
            if not step.get("always"):
                _write_marker(_marker(plan, step), {
                    "exit": 0, "seconds": took, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"), "code": _code(),
                    "packages": _packages(), "declared": _declared_sha(plan),
                    **({"reads": reads} if reads is not None else {})})
            return True, f"ok in {took}s"
        if step.get("blocking", True) or step.get("always"):
```

Trong `conf_pipeline/runall.py`, thay

```python
    steps = [s for s in plan["steps"] if (only is None or s["name"] in only)
             and (args.phase is None or s.get("phase", RUN) == args.phase)]
    open_keys = undecided(plan)
    if not args.execute:
        states = {s["name"]: step_state(plan, s) for s in steps}
```

bằng

```python
    always = [s for s in plan["steps"] if s.get("always")]        # run first, whatever is selected
    steps = [s for s in plan["steps"] if (only is None or s["name"] in only) and not s.get("always")
             and (args.phase is None or s.get("phase", RUN) == args.phase)]
    open_keys = undecided(plan)
    if not args.execute:
        states = {s["name"]: step_state(plan, s) for s in always + steps}
```

Trong `conf_pipeline/runall.py`, thay

```python
        for i, s in enumerate(steps, 1):
```

bằng

```python
        for i, s in enumerate(always + steps, 1):
```

Trong `conf_pipeline/runall.py`, thay

```python
            label = "stale" if st.get("stale") else "redo" if st.get("redo") else "done" if st["done"] else "todo"
```

bằng

```python
            label = ("always" if st.get("always") else "stale" if st.get("stale") else "redo" if st.get("redo")
                     else "reread" if st.get("reread") else "done" if st["done"] else "todo")
```

Trong `conf_pipeline/runall.py`, thay

```python
    _code()                                  # read once, at the start: every marker of this execution names it
    asked = args.phase is not None or only is not None
```

bằng

```python
    _code(), _packages()                     # read once, at the start: every marker of this execution names them
    for s in always:                         # before any other step; it makes nothing a later step reads
        print(f"[always] {s['name']}", flush=True)
        passed, note = run_step(plan, s, args.workers)
        record(step=s["name"], passed=passed, note=note)
        print(f"[{'ok  ' if passed else 'STOP'}] {s['name']}: {note}", flush=True)
        if not passed:
            return 1
    asked = args.phase is not None or only is not None
    if asked:
        chosen = {s["name"] for s in steps}
        left = [s["name"] for s in plan["steps"] if s.get("phase", RUN) == PRELOCK and s["name"] not in chosen
                and not s.get("always") and not step_state(plan, s)["done"]]
        if left:
            print(f"note: {len(left)} steps of phase {PRELOCK} are not done under the present code, packages and "
                  f"declared analysis ({', '.join(left[:3])}{', ...' if len(left) > 3 else ''}); this command does "
                  f"not make them")
```

Trong `conf_pipeline/runall.py`, thay

```python
            print(f"[STOP] {s['name']}: made under other code, another declared analysis or another campaign config "
                  f"than the present ones, and phase {RUN} has begun ({began!r} has left a result). Nothing was "
                  f"renamed. To make the steps of phase {PRELOCK} again as the code and the campaign files now "
                  f"stand, run with --phase {PRELOCK}; to go on with phase {RUN} alone, run with --phase {RUN}.")
```

bằng

```python
            print(f"[STOP] {s['name']}: made under other code, other packages, another declared analysis or another "
                  f"campaign config than the present ones, and phase {RUN} has begun ({began!r} has left a result). "
                  f"Nothing was renamed. To make the steps of phase {PRELOCK} again as the code, the packages and "
                  f"the campaign files now stand, run with --phase {PRELOCK}; to go on with phase {RUN} alone, run "
                  f"with --phase {RUN}.")
```

Trong `conf_pipeline/runall.py`, thay

```python
                print(f"[STOP] {s['name']}: {state['out_dir']} was made under other code or another campaign "
                      f"config (a config names the declared analysis by its hash), but it also holds the results "
                      f"of phase {of} ({', '.join(held)}) and is not set aside. Give the {PRELOCK} stage an out "
                      f"dir of its own.")
```

bằng

```python
                print(f"[STOP] {s['name']}: {state['out_dir']} was made under other code, other packages or another "
                      f"campaign config (a config names the declared analysis by its hash), but it also holds the "
                      f"results of phase {of} ({', '.join(held)}) and is not set aside. Give the {PRELOCK} stage an "
                      f"out dir of its own.")
```

Trong `conf_pipeline/runall.py`, thay

```python
            print(f"[stale] {s['name']}: {state['out_dir']} was made under other code or another campaign config "
                  f"(a config names the declared analysis by its hash) and is set aside as {aside}")
            record(step=s["name"], set_aside=str(aside), made_under=state.get("made_under"))
```

bằng

```python
            print(f"[stale] {s['name']}: {state['out_dir']} was made under other code, other packages or another "
                  f"campaign config (a config names the declared analysis by its hash) and is set aside as {aside}")
            record(step=s["name"], set_aside=str(aside), made_under=state.get("made_under"))
        if state.get("reread"):
            print(f"[reread] {s['name']}: its marker does not answer for the dirs it reads as they stand now "
                  f"({', '.join(state['reread'])})")
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        # campaign files of the previous one
        {"name": "precheck campaign files", "module": "conf_pipeline.campaigns.build_v2", "args": ["--check"],
         "reads": []},
```

bằng

```python
        # campaign files of the previous one. Run at every execution (always), whatever --phase and --only select:
        # it compares the files every other step is built from with what this module writes, and a hand edit of a
        # file, or an edit of this module not followed by a regeneration, can make them differ at any time; it
        # takes under a second. Not the data check: it reads about a million observations
        {"name": "precheck campaign files", "module": "conf_pipeline.campaigns.build_v2", "args": ["--check"],
         "reads": [], "always": True},
```

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    # last: the immutable release of every out dir above (refused on a tree with uncommitted changes); it reads the
    # dir of every campaign stage of the phases probe and run
    steps.append({"name": "release", "module": "conf_pipeline.release", "blocking": False,
                  "args": ["--plan", "conf_pipeline/campaigns/v2_all.json", "--into", f"{OUT}/release_v2"],
                  "reads": [probe, f"{OUT}/headroom_probe_v2", full, e3, e8, *map(freeze_dir, FREEZE_POINTS),
                            f"{OUT}/full_v2_prefix", f"{OUT}/signals_v2", *(f"{OUT}/{v}" for v in VARIANT_CAMPAIGNS),
                            *(f"{OUT}/budgets_v2_{tag}" for tag in RUN_BUDGETS)]})
```

bằng

```python
    # last: the immutable release of every out dir above (refused on a tree with uncommitted changes). It copies the
    # dir of every campaign stage of the plan, of the three phases (release.plan_out_dirs), so it reads them all,
    # each once: a miniature made again makes it run again, as a campaign of the run phase made again does
    configs = campaigns()
    stage_dirs = [(s.get("override") or {}).get("out_dir", configs[Path(s["campaign"]).stem]["out_dir"])
                  for s in steps if "campaign" in s]
    steps.append({"name": "release", "module": "conf_pipeline.release", "blocking": False,
                  "args": ["--plan", "conf_pipeline/campaigns/v2_all.json", "--into", f"{OUT}/release_v2"],
                  "reads": list(dict.fromkeys(stage_dirs))})
```

- [ ] **Step 4: Các phép kiểm cũ đổi theo**

Trong `tests/test_v2_campaign_files.py`, thay

```python
    # blocking (no "blocking" key, as every prelock command) and of the prelock phase
    assert first == {"name": "precheck campaign files", "module": "conf_pipeline.campaigns.build_v2",
                     "args": ["--check"], "reads": [], "phase": "prelock"}
```

bằng

```python
    # blocking (no "blocking" key, as every prelock command), of the prelock phase, and run at every execution
    assert first == {"name": "precheck campaign files", "module": "conf_pipeline.campaigns.build_v2",
                     "args": ["--check"], "reads": [], "always": True, "phase": "prelock"}
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    reads no campaign's results, and the release, which reads every dir of the phases probe and run."""
```

bằng

```python
    reads no campaign's results, and the release, which reads every campaign-stage dir of the plan."""
```

Trong `tests/test_v2_campaign_files.py`, thay

```python
    release = steps["release"]["reads"]
    run_and_probe = [_stage_dir(s) for s in plan["steps"] if "campaign" in s and s["phase"] in ("run", "probe")]
    assert sorted(release) == sorted(set(run_and_probe)) and len(release) == 18
```

bằng

```python
    # the release copies the dirs of the three phases (release.plan_out_dirs): a miniature made again makes it
    # run again; 30 dirs: 12 prelock (10 miniatures, the repeat sample's two), 2 probe, 16 run
    release = steps["release"]["reads"]
    assert release == list(dict.fromkeys(_stage_dir(s) for s in plan["steps"] if "campaign" in s))
    assert {p: len({_stage_dir(s) for s in plan["steps"] if "campaign" in s and s["phase"] == p})
            for p in ("prelock", "probe", "run")} == {"prelock": 12, "probe": 2, "run": 16} and len(release) == 30
```

Trong `tests/test_v2_runall.py`, thay

```python
    assert "[stale] tiny runs" in printed and "other code or another campaign config" in printed
```

bằng

```python
    assert "[stale] tiny runs" in printed and "other code, other packages or another campaign config" in printed
```

Trong `tests/test_v2_runall.py`, thay

```python
    assert "[run ] probe" in printed and "[ok  ] probe" in printed and "alpha" not in printed and "beta" not in printed
```

bằng

```python
    assert "[run ] probe" in printed and "[ok  ] probe" in printed and "[run ] alpha" not in printed
    assert "beta" not in printed and "note: 1 steps of phase prelock are not done" in printed   # alpha is not made
```

- [ ] **Step 5: Sinh lại các file campaign**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: chỉ `v2_all.json` đổi (`always` ở bước đầu, `reads` của `release`); vẫn 83 bước.

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_runall.py tests/test_v2_campaign_files.py tests/test_label_reach.py tests/test_v2_release.py`
Expected: mọi test PASS (149 test trên bản đã thử).

- [ ] **Step 7: Câu commit gợi ý (không chạy git)**

`feat(prelock): a reading's marker answers for the dirs it read; packages, the note, whole markers, the check that runs at every execution`


---

### Task 7: Bảng chất lượng theo chi phí ghi mỗi ngân sách đã chạy trên máy nào

**Files:**
- Modify: `conf_pipeline/readings_v2.py`
- Test: `tests/test_v2_readings.py`

**Vì sao.** Trục chi phí của hình chất lượng theo chi phí là `hours_total`: tổng `wall_s` của các lần chạy, tức thời gian trôi qua bên trong tiến trình của job, không phải thời gian CPU. Con số này phụ thuộc máy và số worker cùng chạy. Ngân sách của chính giao thức (20 mô hình, 10 challenger) được đọc từ thư mục của `e3_mechanism_v2`, còn năm ngân sách kia chạy sau đó nhiều tuần. Nếu chúng không chạy trên cùng một loại máy với cùng số worker thì giờ của chúng không đặt chung một trục được, và bảng phải nói ra điều đó.

**Điều task này làm.**

- `readings_v2.machine_of(out_dir)` đọc loại CPU và số worker của một thư mục từ `environment.jsonl` (mỗi lệnh chạy có job ghi một dòng); chỉ khi không có file đó mới đọc từ manifest, vì `hardware` của manifest bị ghi đè ở mỗi lần khởi động.
- `budget_table` có thêm ba cột `workers`, `cpu_model`, `comparable`. `comparable` là `True` khi thư mục của ngân sách và thư mục của ngân sách gốc mỗi bên chỉ có một loại CPU và một số worker, và hai bên trùng nhau; `False` khi biết là khác, hoặc khi một thư mục được chạy trên nhiều máy hay nhiều số worker; để trống khi không biết.
- Lời ghi chú của phép đọc nói giờ là gì và ngân sách nào không so được. Phép đọc không từ chối gì: tác giả quyết định làm gì với một hàng bị đánh dấu.

**Interfaces:**
- Consumes: không gì của các task trước; task này chỉ đụng `conf_pipeline/readings_v2.py` và test của nó.
- Produces: `readings_v2.machine_of`, tham số `machines` của `budget_table`, `readings_v2.machine_note`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_v2_readings.py`

```python
# --- on which machine each budget ran (plan 4b) ---------------------------------------------------------------

def test_the_machine_of_a_dir_is_read_from_its_environment_records_before_its_manifest(tmp_path):
    from conf_pipeline import _common as C
    from conf_pipeline import campaign as K

    def record(cpu, workers, command="conf_pipeline.run"):
        """A record with the keys of ``_common.record_environment``'s (read from a real one; values made up)."""
        argv = ["--algos", "DenStream", "--out-dir", "conf_pipeline/out/x",
                *(["--workers", str(workers)] if workers else []), "--timeout", "86400"]
        return {"time": "2026-11-09T11:23:07", "command": command, "argv": argv, "os": "Linux 7.0.0-38-generic",
                "platform": "Linux-7.0.0-38-generic-x86_64-with-glibc2.43", "machine": "x86_64", "processor": None,
                "cpu_model": cpu, "python": "3.13.15", "python_hash_seed": "0", "cpu_count_physical": 8,
                "cpu_count_logical": 16, "ram_total_gb": 30.69}

    def dir_with(name, *records):
        for r in records:
            C.append_jsonl(tmp_path / name / C.ENVIRONMENT_JSONL.name, r)
        return tmp_path / name

    amd, m3 = "AMD Ryzen 7 5800H with Radeon Graphics", "Apple M3 Pro"
    assert RV.machine_of(dir_with("one", record(amd, 16))) == {"workers": "16", "cpu_model": amd}
    same = dir_with("same", record(amd, 16), record(amd, 16), record(amd, 16, "conf_pipeline.sweep"))
    assert RV.machine_of(same) == {"workers": "16", "cpu_model": amd}
    assert RV.machine_of(dir_with("cpus", record(m3, 16), record(amd, 16))) == {"workers": "16",
                                                                               "cpu_model": f"{amd}; {m3}"}
    assert RV.machine_of(dir_with("counts", record(amd, 16), record(amd, 8)))["workers"] == "8,16"
    eq = {**record(amd, None), "argv": ["--workers=8"]}
    assert RV.machine_of(dir_with("eq", eq))["workers"] == "8"
    assert RV.machine_of(dir_with("no_flag", record(amd, 16), record(amd, None)))["workers"] is None
    both = dir_with("both", record(m3, 8))
    K.write_manifest(both, {"hardware": {"cpu_model": amd}, "history": [
        {"event": "created", "workers": 16, "status": {"confstream": {"ok": 1}}}]})
    assert RV.machine_of(both) == {"workers": "8", "cpu_model": m3}                 # the records win


def test_without_environment_records_the_machine_is_read_from_the_campaign_manifest(tmp_path):
    from conf_pipeline import campaign as K

    def launch(workers, done=None):
        """A history entry; ``done``: the inventory's jobs with a row when it finished (None: it never did)."""
        e = {"event": "resumed", "workers": workers}
        return e if done is None else {**e, "status": {"confstream": {"ok": done, "not run": 10 - done}}}

    def dir_with(name, *history):
        K.write_manifest(tmp_path / name, {"hardware": {"cpu_model": "CPU A"}, "history": list(history)})
        return tmp_path / name

    assert RV.machine_of(dir_with("one", launch(16, 10))) == {"workers": "16", "cpu_model": "CPU A"}
    assert RV.machine_of(dir_with("two", launch(16, 4), launch(8, 10)))["workers"] == "8,16"   # by count, not launch
    assert RV.machine_of(dir_with("idle", launch(16, 10), launch(32, 10)))["workers"] == "16"  # found nothing to run
    assert RV.machine_of(dir_with("cut", launch(16, 4), launch(8), launch(16, 10)))["workers"] == "8,16"  # stopped
    (tmp_path / "bare").mkdir()
    assert RV.machine_of(tmp_path / "bare") == {"workers": None, "cpu_model": None}


def test_a_budget_is_comparable_only_on_the_cpu_model_and_worker_count_of_the_protocols_own():
    def runs(e, c):
        return _budget_runs([("A", fold, 101, arm, e, c, 0.5, 3600.0) for fold in ("covtype", "scale_drift")
                             for arm in ("confstream", "frozen_prefix")])

    budgets = {"ec20_10": runs(20, 10), "ec15_7": runs(15, 7), "ec5_2": runs(5, 2)}
    a16 = {"workers": "16", "cpu_model": "CPU A"}

    def comparable(budgets=budgets, **machines):
        t = RV.budget_table(budgets, machines={"ec20_10": a16, "ec15_7": a16, "ec5_2": a16, **machines})
        assert list(t.columns[-4:]) == ["n_cells", "workers", "cpu_model", "comparable"] and len(t) == 4 * len(budgets)
        per = {b: g.tolist() for b, g in t.groupby("budget")["comparable"]}
        assert all(len(set(v)) == 1 for v in per.values())                         # every row of a budget alike
        return {b: v[0] for b, v in per.items()}

    assert comparable() == {"ec20_10": True, "ec15_7": True, "ec5_2": True}
    b = {"workers": "16", "cpu_model": "CPU B"}
    assert comparable(ec5_2=b) == {"ec20_10": True, "ec15_7": True, "ec5_2": False}
    assert comparable(ec15_7={"workers": "8", "cpu_model": "CPU A"})["ec15_7"] is False
    assert comparable(ec20_10=b) == {"ec20_10": True, "ec15_7": False, "ec5_2": False}     # the reference moved
    assert comparable(ec5_2={"workers": None, "cpu_model": None}) == {"ec20_10": True, "ec15_7": True, "ec5_2": None}
    assert comparable(ec5_2={"workers": None, "cpu_model": "CPU B"})["ec5_2"] is False     # a known difference
    assert set(comparable(ec20_10={"workers": None, "cpu_model": None}).values()) == {None}
    t = RV.budget_table(budgets, machines={"ec20_10": a16, "ec15_7": a16})                 # ec5_2 not given
    assert t.set_index("budget").loc["ec5_2", "comparable"].tolist() == [None] * 4
    assert t.set_index("budget").loc["ec15_7", "cpu_model"].tolist() == ["CPU A"] * 4
    no_ref = {k: v for k, v in budgets.items() if k != "ec20_10"}
    assert set(comparable(no_ref).values()) == {None}                                  # no protocol budget
    assert set(comparable({**budgets, "again": runs(20, 10)}, again=a16).values()) == {None}   # two of them
    # a dir whose runs were made on two machines or with two worker counts is comparable with nothing
    counts, cpus = {"workers": "8,16", "cpu_model": "CPU A"}, {"workers": "16", "cpu_model": "CPU A; CPU B"}
    assert comparable(ec15_7=counts)["ec15_7"] is False and comparable(ec5_2=cpus)["ec5_2"] is False
    assert comparable(ec20_10=counts, ec15_7=counts) == {"ec20_10": False, "ec15_7": False, "ec5_2": False}
    assert comparable(ec20_10=cpus, ec5_2={"workers": None, "cpu_model": None}) == {"ec20_10": False,
                                                                                   "ec15_7": False, "ec5_2": None}
    assert comparable(ec20_10=counts, ec5_2={"workers": None, "cpu_model": "CPU A"})["ec5_2"] is False  # partly known
    assert comparable(no_ref, ec5_2=counts) == {"ec15_7": None, "ec5_2": False}


def test_without_machines_the_budget_table_keeps_its_numbers_and_leaves_the_machine_empty():
    def runs(rows):
        return pd.DataFrame(rows, columns=["algo", "fold", "seed", "arm", "e_size", "e_test", RV.METRIC, "wall_s",
                                           "status"])

    budgets = {"ec5_2": runs([("A", "covtype", 101, "confstream", 5, 2, 0.4, 600.0, "ok"),
                              ("B", "covtype", 101, "confstream", 5, 2, 0.9, 600.0, "ok")]),
               "ec20_10": runs([("A", "covtype", 101, "confstream", 20, 10, 0.5, 3600.0, "ok"),
                                ("B", "covtype", 101, "confstream", 20, 10, None, 7200.0, "timeout")])}
    new = ["workers", "cpu_model", "comparable"]
    plain = RV.budget_table(budgets)
    told = RV.budget_table(budgets, machines={b: {"workers": "16", "cpu_model": "CPU A"} for b in budgets})
    assert list(plain.columns) == ["budget", "e_size", "e_test", "arm", "group", "ari", "hours_total",
                                   "hours_per_run", "n_runs", "n_failed", "n_cells", *new]
    assert all(v is None for c in new for v in plain[c]) and told["comparable"].tolist() == [True, True]
    pd.testing.assert_frame_equal(plain.drop(columns=new), told.drop(columns=new))
    assert plain.set_index("budget").loc["ec20_10", "hours_total"] == pytest.approx(3.0)


def test_the_budgets_command_says_which_budgets_ran_on_another_machine(tmp_path):
    import json

    from conf_pipeline import _common as C
    from conf_pipeline import campaign as K

    def budget_dir(name, e, c, manifest=None, records=()):
        d = tmp_path / name
        d.mkdir()
        rows = [{"kind": "run", "algo": "A", "fold": "covtype", "arm": arm, "seed": 101, "model_seed": None,
                 "config_id": None, "status": "ok", "e_size": e, "e_test": c, RV.METRIC: 0.5, "wall_s": 3600.0}
                for arm in ("confstream", "frozen_prefix")]
        (d / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        if manifest:
            K.write_manifest(d, {"hardware": {"cpu_model": manifest[0]}, "history": [
                {"event": "created", "workers": manifest[1], "status": {"confstream": {"ok": 1}}}]})
        for cpu, workers in records:
            C.append_jsonl(d / C.ENVIRONMENT_JSONL.name, {"time": "2026-11-09T11:23:07", "command": "conf_pipeline.run",
                                                          "argv": ["--out-dir", str(d), "--workers", str(workers)],
                                                          "machine": "x86_64", "cpu_model": cpu})
        return d

    dirs = {"ec20_10": budget_dir("e3", 20, 10, records=[("CPU A", 16), ("CPU A", 16)]),
            "ec15_7": budget_dir("b15", 15, 7, manifest=("CPU A", 16)),
            "ec10_5": budget_dir("b10", 10, 5, records=[("CPU A", 16), ("CPU A", 8)]),   # resumed with 8 workers
            "ec5_2": budget_dir("b5", 5, 2, manifest=("CPU B", 16)),
            "ec3_1": budget_dir("b3", 3, 1)}                                         # no record, no manifest
    RV.main(["budgets", "--dirs", *[f"{k}={v}" for k, v in dirs.items()], "--out", str(dirs["ec20_10"])])
    rep = dirs["ec20_10"] / "report" / "readings_v2" / "budgets"
    t = pd.read_csv(rep / "quality_cost.csv").drop_duplicates("budget").set_index("budget")
    assert t["cpu_model"].fillna("").to_dict() == {"ec10_5": "CPU A", "ec15_7": "CPU A", "ec20_10": "CPU A",
                                                   "ec3_1": "", "ec5_2": "CPU B"}
    assert t.loc["ec10_5", "workers"] == "8,16" and t.loc["ec20_10", "comparable"] == True  # noqa: E712
    md = (rep / "budgets.md").read_text()
    assert "elapsed wall time inside the job processes" in md and "failed runs included" in md
    assert "more than one machine or worker count is listed as not comparable" in md
    assert "Not comparable with the protocol's own budget (20 members, 10 challengers): ec10_5, ec5_2." in md
    assert "Not known (no machine recorded for the budget or for the protocol's own): ec3_1." in md
    assert (rep / "quality_cost_real.png").exists()                                # the figure is still drawn
    same = [f"{k}={dirs[k]}" for k in ("ec20_10", "ec15_7")]
    RV.main(["budgets", "--dirs", *same, "--out", str(dirs["ec20_10"])])
    assert "Every budget ran on the machine of the protocol's own budget" in (rep / "budgets.md").read_text()
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_readings.py`
Expected: các test vừa thêm FAIL vì mã chưa có; các test cũ PASS.

- [ ] **Step 3: Sửa mã**

Áp các chỗ sửa theo đúng thứ tự dưới đây.

Trong `conf_pipeline/readings_v2.py`, thay

```python
    return r.drop_duplicates(["algo", "fold", "arm", "seed", "model_seed", "config_id"], keep="last").reset_index(drop=True)
```

bằng

```python
    return r.drop_duplicates(["algo", "fold", "arm", "seed", "model_seed", "config_id"], keep="last").reset_index(drop=True)


def machine_of(out_dir: Path) -> dict:
    """Where the runs of ``out_dir`` ran: ``cpu_model``, its distinct CPU models sorted and joined by "; ", and
    ``workers``, its distinct worker counts ascending and joined by a comma; several of either mean runs made on
    more than one machine or worker count. They are read from ``environment.jsonl`` when the dir has it: one
    record per run or sweep command that had jobs (``_common.record_environment``), with its ``cpu_model`` and
    the ``--workers`` of its ``argv``. That file wins because the campaign manifest's ``hardware`` is rewritten by
    every launch and its history records no hardware: the manifest names the latest launch's machine only. Only
    without the file are they read from the manifest: its ``hardware`` and the ``workers`` of the launches that
    ran jobs (a launch ran jobs when it finished with more of its inventory's jobs holding a row than the launch
    that finished before it, or when it did not record its end: it may have run jobs before it stopped). A value
    that a record or a counted launch does not give makes it None; a dir with neither file gives None for both."""
    env = Path(out_dir) / C.ENVIRONMENT_JSONL.name
    if env.exists():
        flag = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        flag.add_argument("--workers", type=int)
        records = list(C.read_jsonl(env))
        cpus = {r.get("cpu_model") for r in records}
        counts = {flag.parse_known_args([str(a) for a in r.get("argv") or []])[0].workers for r in records}
    else:
        from . import campaign as K

        m = K.load_manifest(out_dir)
        if m is None:
            return {"workers": None, "cpu_model": None}
        cpus, counts, done = {(m.get("hardware") or {}).get("cpu_model")}, set(), 0
        for launch in m.get("history") or []:
            if "status" in launch:
                n = sum(v for arm in launch["status"].values() for status, v in arm.items() if status != "not run")
                if n <= done:
                    continue                               # it found nothing left to run
                done = n
            counts.add(None if launch.get("workers") is None else int(launch["workers"]))

    def joined(values: set, sep: str) -> str | None:
        return None if not values or None in values else sep.join(map(str, sorted(values)))

    return {"workers": joined(counts, ","), "cpu_model": joined(cpus, "; ")}


def _comparable(machine: dict | None, reference: dict | None) -> bool | None:
    """Whether the hours of a budget run on ``machine`` can be set on one axis with those of one run on
    ``reference`` (both ``machine_of``): True when each holds one CPU model and one worker count and the two pairs
    are equal. False when ``machine`` holds several of either (its runs are comparable with nothing), when
    ``reference`` does and ``machine`` is known, or when a value known on both sides differs. None otherwise: a
    machine or a reference that is not known is never read as comparable."""
    keys = ("cpu_model", "workers")
    mixed = lambda m: "; " in str(m.get("cpu_model") or "") or "," in str(m.get("workers") or "")  # noqa: E731
    known = lambda m: bool(m) and any(m.get(k) is not None for k in keys)  # noqa: E731
    if known(machine) and mixed(machine):
        return False
    if not known(machine) or not known(reference):
        return None
    if mixed(reference):
        return False
    same = [None if machine.get(k) is None or reference.get(k) is None else machine[k] == reference[k] for k in keys]
    return False if False in same else True if all(same) else None
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
def budget_table(budgets: dict[str, pd.DataFrame], metric: str = METRIC) -> pd.DataFrame:
```

bằng

```python
def budget_table(budgets: dict[str, pd.DataFrame], metric: str = METRIC,
                 machines: dict[str, dict] | None = None) -> pd.DataFrame:
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    another's point; the process hours of all the arm's runs in the group, failed ones included (``wall_s``),
    in total and per run; the runs and the failed ones. The twins and the implementation variants are left
    out; a budget with no run, and a group an arm has no run in, have no row."""
    cols = ["budget", "e_size", "e_test", "arm", "group", "ari", "hours_total", "hours_per_run", "n_runs",
            "n_failed", "n_cells"]
```

bằng

```python
    another's point; the elapsed hours of all the arm's runs in the group, failed ones included (``wall_s``, the
    wall time inside each job process), in total and per run; the runs and the failed ones. The twins and the
    implementation variants are left out; a budget with no run, and a group an arm has no run in, have no row.
    ``machines`` (budget name -> ``machine_of`` its dir) gives each row its budget's ``workers`` and
    ``cpu_model``, and ``comparable``: whether its hours can be set on one axis with those of the protocol's own
    budget (the one budget of the table with ``_common.E_SIZE`` members and ``E_TEST`` challengers), as
    ``_comparable`` reads the two machines; with no such budget or more than one, None on every row but those of a
    budget whose runs were made on more than one machine or worker count (False). Without ``machines`` the three
    are None."""
    cols = ["budget", "e_size", "e_test", "arm", "group", "ari", "hours_total", "hours_per_run", "n_runs",
            "n_failed", "n_cells", "workers", "cpu_model", "comparable"]
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
                         "n_failed": int((~g["ok"]).sum()), "n_cells": int(len(cells))})
    return pd.DataFrame(rows, columns=cols)
```

bằng

```python
                         "n_failed": int((~g["ok"]).sum()), "n_cells": int(len(cells))})
    machines = machines or {}
    protocol = {r["budget"] for r in rows if (r["e_size"], r["e_test"]) == (C.E_SIZE, C.E_TEST)}
    reference = machines.get(protocol.pop()) if len(protocol) == 1 else None
    for r in rows:
        m = machines.get(r["budget"]) or {}
        r.update(workers=m.get("workers"), cpu_model=m.get("cpu_model"), comparable=_comparable(m, reference))
    return pd.DataFrame(rows, columns=cols)


def machine_note(table: pd.DataFrame) -> str:
    """The paragraph of the ``budgets`` reading on its cost axis: what the hours are, when the hours of two
    budgets can be set on one axis, and which budgets of ``table`` (``budget_table``) are not comparable with the
    protocol's own or not known to be."""
    ref = f"the protocol's own budget ({C.E_SIZE} members, {C.E_TEST} challengers)"
    protocol = sorted(set(table.loc[(table["e_size"] == C.E_SIZE) & (table["e_test"] == C.E_TEST), "budget"]))
    per = table.drop_duplicates("budget").set_index("budget")["comparable"]
    off = [b for b, v in per.items() if not pd.isna(v) and not v]
    unknown = [b for b, v in per.items() if pd.isna(v)]
    first = []
    if len(protocol) != 1:
        held = "not in this table" if not protocol else f"held by more than one budget ({', '.join(protocol)})"
        first, unknown = [f"No budget is marked comparable with {ref}: it is {held}."], []   # says it for all
    elif not off and not unknown:
        first = [f"Every budget ran on the machine of {ref}, with the same number of workers."]
    last = [*first, *([f"Not comparable with {ref}: {', '.join(off)}."] if off else []),
            *([f"Not known (no machine recorded for the budget or for the protocol's own): {', '.join(unknown)}."]
              if unknown else [])]
    return ("The hours are the elapsed wall time inside the job processes (`wall_s`), summed over the runs, failed "
            "runs included. They depend on the machine and on how many workers shared it: the hours of two budgets "
            "can be set on one axis only when both ran on one kind of machine (`cpu_model`) with the same number of "
            "workers (`workers`), as the dir's `environment.jsonl` records them (its campaign manifest without one). "
            "A budget whose runs were made on more than one machine or worker count is listed as not comparable. "
            + " ".join(last))
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
    """One figure per stream group: tail ARI against process hours, a line per arm through its budgets."""
```

bằng

```python
    """One figure per stream group: tail ARI against elapsed hours, a line per arm through its budgets."""
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
        ax.set_xlabel("process hours"), ax.set_ylabel("tail ARI"), ax.set_title(f"{group} streams")
```

bằng

```python
        ax.set_xlabel("elapsed hours"), ax.set_ylabel("tail ARI"), ax.set_title(f"{group} streams")
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
        table = budget_table({name: latest_runs(Path(d)) for name, d in dirs.items()})
```

bằng

```python
        table = budget_table({name: latest_runs(Path(d)) for name, d in dirs.items()},
                             machines={name: machine_of(Path(d)) for name, d in dirs.items()})
```

Trong `conf_pipeline/readings_v2.py`, thay

```python
            "Tail ARI against process hours under each ensemble budget (E members, C challengers), per arm and "
            "stream group; the figures are `quality_cost_<group>.png` beside this file."])
```

bằng

```python
            "Tail ARI against elapsed hours under each ensemble budget (E members, C challengers), per arm and "
            "stream group; the figures are `quality_cost_<group>.png` beside this file and draw every budget, "
            "comparable or not.", "", machine_note(table)])
```

- [ ] **Step 4: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q tests/test_v2_readings.py`
Expected: mọi test PASS (32 test trên bản đã thử).

- [ ] **Step 5: Câu commit gợi ý (không chạy git)**

`feat(prelock): the quality-against-cost table says on which machine each budget ran`


---

### Task 8: Runbook theo ba pha và thứ tự mới

**Files:**
- Modify: `docs/FULL_RUN_V2.md`

**Vì sao.** `docs/FULL_RUN_V2.md` là thứ tác giả làm theo trong ngày khoá và trong bốn mươi ngày chạy. Sau bảy task trên, nó còn nói 73 bước, hai pha, bốn việc, số job cũ, và bảo tác giả tự dời mốc của một thư mục đã dời.

**Điều task này làm.** Mười một chỗ của runbook được viết lại:

- mục 1: hai phép kiểm đầu của kế hoạch;
- mục 2: 83 bước trong ba pha, mười hai phép đọc chạy thử, số job mới, và trục chi phí là thời gian trôi qua bên trong tiến trình;
- mục 3: năm việc thay cho bốn (chạy pha `prelock`; chạy pha `probe`; chốt giá trị rồi khoá; pha `prelock` được làm lại; chạy toàn bộ), với timeout và hai ngưỡng dư địa được chốt từ hai phép đo;
- mục 4: mốc của một phép đọc trả lời cho thư mục nó đã đọc;
- mục 5: việc lặp lại giữa hai máy là một giới hạn được nêu;
- mục 6 và 7: mỗi phép đọc và mỗi báo cáo đứng ngay sau campaign của nó; báo cáo so sánh trên `e8_factorial`; gói phát hành mang số đo dữ liệu trước khi chạy và hai thư mục của pha `probe`.

Task này không sửa mã. Mỗi chỗ thay dưới đây là một đoạn văn nguyên vẹn của runbook: thay đúng đoạn đó, không ngắt lại dòng.

**Interfaces:**
- Consumes: mọi task trên (tên bước, số bước theo pha, tên cờ và tên hằng).
- Produces: không gì cho mã.

- [ ] **Step 1: Sửa runbook**

Áp các chỗ sửa theo đúng thứ tự dưới đây.

Trong `docs/FULL_RUN_V2.md`, thay

```text
  Bước `label reach of the real streams` đọc cả 13 luồng này trước khi khoá (mốc k-means theo cửa sổ, dưới `h`, giới hạn điểm và cách chuẩn hoá của giao thức) và ghi `conf_pipeline/out/full_v2/label_reach.jsonl`; thiếu dữ liệu của luồng nào thì bước này dừng kế hoạch.
- Các file campaign được sinh từ `conf_pipeline/campaigns/build_v2.py`. Sửa giao thức thì sửa ở đó rồi chạy
  `python -m conf_pipeline.campaigns.build_v2`; test `tests/test_v2_campaign_files.py` kiểm file khớp bộ sinh.
```

bằng

```text
  Bước thứ hai của kế hoạch, `precheck data of the real streams`, nạp cả 13 luồng này như một lần chạy nạp, ghi số điểm, số chiều, số nhãn, cửa sổ cuối và mã băm của từng luồng vào `conf_pipeline/out/_runall/v2_all/data_check.json`, và dừng kế hoạch khi một luồng thiếu hoặc có cửa sổ cuối khác con số ghi trong `build_v2.STREAM_WINDOWS`. Sau đó bước `label reach of the real streams` đọc mốc k-means theo cửa sổ của cả 13 luồng (dưới `h`, giới hạn điểm và cách chuẩn hoá của giao thức) và ghi `conf_pipeline/out/full_v2/label_reach.jsonl`.
- Các file campaign được sinh từ `conf_pipeline/campaigns/build_v2.py`. Sửa giao thức thì sửa ở đó rồi chạy
  `python -m conf_pipeline.campaigns.build_v2`; test `tests/test_v2_campaign_files.py` kiểm file khớp bộ sinh.
  Bước đầu tiên của kế hoạch, `precheck campaign files`, làm cùng phép so đó (`build_v2 --check`) ở đầu MỌI lần `--execute`, kể cả khi lệnh có `--phase` hay `--only`, và dừng lệnh khi một file trên đĩa không phải thứ bộ sinh viết ra.
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
In 73 bước, mỗi bước thuộc một trong hai pha. Pha `prelock` có 26 bước: 12 giai đoạn của các campaign thu nhỏ (preflight), chín phép đọc chạy thử trên các bản thu nhỏ đó, hai bước đọc mốc k-means của các luồng thật, và mẫu lặp lại (hai lần chạy và một phép so). Pha `run` có 47 bước: 18 giai đoạn campaign, hai phép kiểm trên chính lần chạy của `full_v2`, 16 phép đọc, 10 bước báo cáo và gói phát hành. Lệnh in bước nào đã xong, bước nào đã cũ (`stale`: một bước của pha `prelock` được làm dưới mã khác với mã hiện tại, hoặc dưới một file khai báo hay một config campaign khác với file hiện có), bước nào phải chạy lại (`redo`: một bước lệnh của pha `prelock` mà một bước đứng trước nó đã được chạy lại sau nó) và số job còn thiếu của từng giai đoạn; nó không chạy gì. `--phase prelock` hoặc `--phase run` chỉ liệt kê một pha.

Chín phép đọc chạy thử đều chặn, để phép đọc hỏng hay bị từ chối thì lộ ra trước khi khoá. Trên bản thu nhỏ của `full_v2`: phép đọc tương đương, phép chọn trên khối nguồn giữ riêng, và phép đọc static reference theo khối hai lần (một lần với khối một cửa sổ để phần chọn thật sự chạy, một lần đúng như bước thật để đi qua phép kiểm với file khai báo). Trên bản thu nhỏ của `e3_mechanism_v2`: các so sánh chính đã khai báo và báo cáo so sánh. Trên bản thu nhỏ của cả ba campaign `fidelity_v2_*`: bộ đọc thư mục biến thể. Các bước kiểm giá trị với file khai báo nhận đúng danh sách đối số của bước thật, kể cả `--require-declared`: một thư mục không mang file khai báo bị từ chối, không được đọc mà không kiểm gì.
```

bằng

```text
In 83 bước, mỗi bước thuộc một trong ba pha. Pha `prelock` có 31 bước: hai phép kiểm đầu (file campaign và dữ liệu của các luồng thật), 12 giai đoạn của các campaign thu nhỏ (preflight), 12 phép đọc chạy thử trên các bản thu nhỏ đó, hai bước đọc mốc k-means của các luồng thật, và mẫu lặp lại (hai lần chạy và một phép so). Pha `probe` có bốn bước: hai campaign đo phục vụ hai quyết định của tác giả (timeout và hai ngưỡng dư địa) và phép đọc của từng campaign. Pha `run` có 48 bước: 18 giai đoạn campaign, hai phép kiểm trên chính lần chạy của `full_v2`, 27 phép đọc và báo cáo, và gói phát hành. Lệnh in bước nào đã xong, bước nào đã cũ (`stale`: một bước của pha `prelock` được làm dưới mã, các gói đã cài, file khai báo hay config campaign khác với hiện có), bước nào phải chạy lại (`redo`: một bước lệnh của pha `prelock` mà một bước đứng trước nó đã được chạy lại sau nó; `reread`: một phép đọc của pha `probe` hay `run` mà một thư mục nó đọc đã được làm lại sau nó), bước nào chạy ở mọi lần (`always`), và số job còn thiếu của từng giai đoạn; nó không chạy gì. `--phase prelock`, `--phase probe` hoặc `--phase run` chỉ liệt kê một pha.

Mười hai phép đọc chạy thử đều chặn, để phép đọc hỏng hay bị từ chối thì lộ ra trước khi khoá. Trên bản thu nhỏ của `full_v2`: phép đọc tương đương, phép chọn trên khối nguồn giữ riêng, phép đọc static reference theo khối hai lần (một lần với khối một cửa sổ để phần chọn thật sự chạy, một lần đúng như bước thật để đi qua phép kiểm với file khai báo), và hai phép kiểm của lần chạy chính (thứ tự challenger, danh tính cụm). Trên bản thu nhỏ của `e3_mechanism_v2`: các so sánh chính đã khai báo và báo cáo so sánh. Trên bản thu nhỏ của `e8_factorial`: báo cáo so sánh. Trên bản thu nhỏ của cả ba campaign `fidelity_v2_*`: bộ đọc thư mục biến thể. Các bước kiểm giá trị với file khai báo nhận đúng danh sách đối số của bước thật, kể cả `--require-declared`: một thư mục không mang file khai báo bị từ chối, không được đọc mà không kiểm gì.
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
Số job (12/11/2026): `full_v2` 5 860, cộng sweep 9 207 điểm thiết kế và tối đa khoảng 7 560 incumbent, cộng
1 170 lần chạy lại reference; `e3_mechanism_v2` 7 290; `full_v2_prefix` 1 378; `fidelity_v2_birch_global5/20`
13 mỗi cái (chỉ arm default); `fidelity_v2_hpstream_init2000` 78; `signals_v2` 2 925; năm ngân sách
`budgets_v2_*` 3 645 mỗi cái; ba điểm dừng `freeze_v2_k10/k40/k60` 1 215, 1 080 và 990; `e8_factorial` 15 120.
```

bằng

```text
Số job (21/11/2026): `full_v2` 5 860, cộng sweep 9 207 điểm thiết kế và tối đa khoảng 7 560 incumbent, cộng
1 170 lần chạy lại reference; `e3_mechanism_v2` 8 505 (có `frozen_reinit`); `full_v2_prefix` 1 378; `fidelity_v2_birch_global5/20`
13 mỗi cái (chỉ arm default); `fidelity_v2_hpstream_init2000` 78; `signals_v2` 2 925; năm ngân sách
`budgets_v2_*` 3 645 mỗi cái; ba điểm dừng `freeze_v2_k10/k40/k60` 1 215, 1 080 và 990; `e8_factorial` 17 820
(46 luồng với ba thủ tục, mười luồng cơ chế với sáu thủ tục); hai campaign đo của pha `probe`: `timeout_probe_v2` 18 và `headroom_probe_v2` 272.
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
mục `e3_mechanism_v2`; `tests/test_v2_campaign_files.py` kiểm hai danh sách job vẫn trùng. Vì trục chi phí là
giờ tiến trình, `e3_mechanism_v2` và năm campaign ngân sách phải chạy trên cùng một loại máy.
```

bằng

```text
mục `e3_mechanism_v2`; `tests/test_v2_campaign_files.py` kiểm hai danh sách job vẫn trùng. Trục chi phí là thời gian
trôi qua bên trong tiến trình của từng job, nên `e3_mechanism_v2` và năm campaign ngân sách phải chạy trên cùng một loại máy với cùng số worker. Phép đọc ghi loại CPU và số worker của từng thư mục và đánh dấu ngân sách nào không so được với ngân sách của giao thức (cột `comparable`).
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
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
```

bằng

```text
Thứ tự gồm năm việc. Việc 1, 2 và 3 làm trước khi khoá mã, việc 4 và 5 làm sau đó.

**Việc 1: chạy pha `prelock`** (khoảng một giờ cho các bản thu nhỏ và các phép đọc thử; thời gian của mẫu lặp lại chưa được đo):

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers N --execute --phase prelock

- Hai phép kiểm đầu: các file campaign trên đĩa đúng là thứ `build_v2.py` sinh ra, và cả 13 luồng thật nạp được với đúng số cửa sổ kế hoạch ghi (khoảng mười giây).
- Preflight chạy mọi campaign ở dạng thu nhỏ (3 000 điểm, cửa sổ 300, một seed) và đòi mọi job thành công. Bản thu nhỏ của `e3_mechanism_v2` và của `e8_factorial` chạy hai seed (101 và 102) trên ba luồng: báo cáo so sánh của chúng lọc các ô trên một nửa số seed rồi đọc trên nửa còn lại, và khoảng tin cậy của nó cần ba khối nguồn. Timeout của một job thu nhỏ là 3 600 giây.
- `repeat check` dừng nếu hai lần chạy của mẫu 12 job không khớp tuyệt đối. Mẫu này chạy trên Covertype và `scale_drift` dưới giao thức của `full_v2` ở mọi khoá trừ giới hạn số điểm (30 000 điểm), và phép so đọc cả log của các mô hình bị loại. Nó là bằng chứng đóng điều kiện `real_stream_smoke` của mọi campaign.
- Bảng mốc k-means theo khối nguồn nằm ở `conf_pipeline/out/full_v2/report/exploratory/sources/sources.md`.

**Việc 2: chạy pha `probe`** (từ vài giờ tới vài ngày, tuỳ job dài nhất):

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers N --execute --phase probe

- `timeout probe`: 18 job đủ độ dài trên KDD99 (chín thuật toán, hai thủ tục `confstream` và `frozen_prefix_matched`) dưới giao thức của `full_v2`, với một giới hạn riêng là một tuần. Bước đọc in job dài nhất đã đo và timeout đề xuất: `build_v2.TIMEOUT_FACTOR` (3) lần job dài nhất, làm tròn lên một giờ. Nếu có job bị giới hạn một tuần dừng thì con số đề xuất chỉ là cận dưới, và bước đọc nói ra điều đó.
- `headroom probe`: 272 job trên bản sinh dùng để chọn (data seed 1000) của 17 luồng sinh, với hai thủ tục của cặp neo. Bước đọc ghi, cho từng cặp ngưỡng của một lưới và cho cặp đang khai báo, số ô, số khối nguồn và số thuật toán được quy tắc dư địa cho qua; bảng ở `conf_pipeline/out/headroom_probe_v2/report/exploratory/headroom-probe/`.
- Hai phép đo này chạy một lần. Chúng không bao giờ bị coi là cũ và không được làm lại sau khi khoá: chúng là bằng chứng cho một quyết định, không phải kết quả. Lệnh `--execute` không kèm `--phase` hay `--only` đi qua một bước `probe` chưa chạy và chỉ in một dòng.

**Việc 3: chốt các giá trị còn tạm, rồi khoá.** Từ kết quả của việc 1 và 2:

- đặt `timeout_s` trong `build_v2.OPERATIONAL` theo con số bước `timeout probe reading` đề xuất (hiện là 48 giờ, giá trị tạm), và ghi số đo vào `build_v2.TIMEOUT_MEASUREMENT` (thư mục đã đo, job dài nhất tính bằng giây, hệ số). Bộ sinh từ chối nếu số đo không cho ra đúng `timeout_s`. Khi số đo được ghi, điều kiện `timeout_measured` của mọi campaign đóng lại; chừng nào nó còn trống, mọi campaign vẫn ghi `not eligible`;
- quyết định mọi giá trị còn liệt kê trong `placeholders` của `conf_pipeline/campaigns/declared_v2.json`: sửa giá trị trong `build_v2.DECLARED` và làm rỗng danh sách `placeholders`. Ngưỡng `informative_source.min_ari` được chốt từ bảng mốc k-means, vì bảng đó không dùng kết quả của thủ tục nào. Hai ngưỡng `headroom.gap` và `headroom.ceiling` được chốt từ bảng của bước `headroom probe reading`, vì bảng đó chỉ đọc bản sinh dùng để chọn;
- chạy `python -m conf_pipeline.campaigns.build_v2`, rồi commit. **Từ đây không sửa code nữa** (xem mục 4).
- Khi danh sách `placeholders` đã rỗng, mười phép kiểm trong `tests/test_v2_campaign_files.py` và `tests/test_conf_campaign.py` báo hỏng: chúng kiểm rằng một giá trị vẫn còn nằm trong danh sách, và sẽ được viết lại ở một kế hoạch sau. Phép kiểm cần qua trong ngày khoá là `test_the_files_on_disk_are_what_the_builder_writes`, nằm trong file thứ nhất: nó xác nhận các file trên đĩa đúng là thứ `build_v2.py` sinh ra.

Chừng nào danh sách `placeholders` chưa rỗng, lệnh `--execute` dừng ở bước đầu tiên của pha `run` và in ra các giá trị còn thiếu; chỉ pha `prelock` và pha `probe` chạy được.

**Việc 4: pha `prelock` được làm lại dưới mã đã khoá.** Việc 3 sửa `build_v2.py`, mà dấu vân tay của mã được tính từ nội dung mọi file `.py` dưới `benchmark/` và `conf_pipeline/` và của River, kể cả một file `.py` mới chưa được git theo dõi (riêng việc sinh lại các file JSON thì không đổi nó), nên mọi thứ pha `prelock` đã ghi đều thuộc mã cũ. Một bước của pha `prelock` còn trả lời cho các gói đã cài và cho file khai báo: mốc của một bước lệnh ghi mã băm của danh sách gói và của `declared_v2.json`, còn manifest của một campaign thu nhỏ ghi mã băm của danh sách gói và của config, mà config nêu file khai báo bằng mã băm. Vì vậy, sau một lần sinh lại hoặc một lần đổi gói, kết quả nào được tạo dưới file khai báo cũ, config cũ hoặc các gói cũ cũng thành cũ và được làm lại, kể cả khi không file `.py` nào đổi thêm. Không cần xoá gì bằng tay: lệnh ở việc 5 tự làm các điều sau, và không xoá file nào.

- Bước lệnh của pha `prelock` có mốc ghi dấu vân tay của mã cũ, các gói cũ, hoặc mã băm của một file khai báo khác, thì được coi là chưa xong và chạy lại.
- Thư mục của một campaign thu nhỏ hoặc của mẫu lặp lại được tạo dưới mã cũ, các gói cũ, hoặc dưới một config khác, thì được đổi tên thành `<tên>.stale-<tám ký tự đầu của dấu vân tay mã mà nó được tạo dưới>`, rồi campaign chạy lại từ đầu trong thư mục mới. Các thư mục campaign nằm trong `conf_pipeline/out/_preflight/` có từ ngày 12/11/2026 cũng được xử lý như vậy; một thư mục không có manifest thì không bị đổi tên, và manifest nào không ghi mã, hoặc không ghi mã băm config, thì không được so ở phần đó.
- File `conf_pipeline/out/full_v2/label_reach.jsonl` do mã cũ ghi được đổi tên thành `label_reach.<tám ký tự>.jsonl` và cả 13 luồng được đọc lại, để file mốc mang đúng mã của các lần chạy sau nó. Bước này gọi `label_reach` với `--fresh-on-code-change`; nó vẫn từ chối chạy tiếp một file đã đọc dưới `h`, giới hạn điểm hay cách chuẩn hoá khác.
- Các bước của pha `prelock` đứng sau thứ chúng đọc. Vì vậy mỗi khi một bước của pha này được chạy, mốc của các bước lệnh thuộc pha này đứng sau nó trong kế hoạch được đánh dấu `redo` và các bước đó chạy lại. Nhờ vậy một phép đọc chạy thử không được tính là xong trên một thư mục mà `runall` đã làm lại sau lần đọc đó, kể cả khi nó từng được chạy riêng bằng `--only`. Mốc không thấy những gì được làm ngoài `runall`: một thư mục được làm lại bằng cách gọi thẳng `conf_pipeline.campaign`, hay một lần chạy `label_reach` bằng tay, không đánh dấu gì.
- Hai phép đo của pha `probe` không được làm lại, và thư mục của chúng không bao giờ bị đổi tên.

**Việc 5: chạy toàn bộ**, một lệnh:

    PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers N --execute

Lệnh làm lại pha `prelock` như việc 4 mô tả, rồi tới pha `run`: `full_v2` giai đoạn chạy arm; hai phép kiểm trên chính lần chạy (thứ tự challenger, danh tính cụm); sweep; chạy lại reference; các phép đọc và báo cáo của `full_v2`; rồi `e3_mechanism_v2`, `e8_factorial`, ba điểm dừng, `full_v2_prefix`, `signals_v2`, ba campaign `fidelity_v2_*` và năm ngân sách, mỗi campaign được theo ngay bởi các phép đọc và báo cáo của nó; cuối cùng là gói phát hành. Nếu đợt chạy bị cắt giữa chừng, các bảng của những campaign đã xong đều đã có.

- Dừng giữa chừng: chạy lại đúng lệnh trên. Bước và job đã xong được bỏ qua.
- Nếu mã đổi sau khi pha `run` đã bắt đầu (một bước của pha này đã để lại kết quả), lệnh trên không tự làm lại pha `prelock` nữa: nó dừng ở bước `prelock` đầu tiên đã cũ, không đổi tên gì, và in ra hai cách đi tiếp. `--phase prelock` làm lại pha này dưới mã hiện tại (kể cả đọc lại file mốc k-means nằm trong thư mục của `full_v2`); `--phase run` chỉ chạy tiếp pha `run`, và các campaign tự từ chối chạy tiếp nếu mã của chúng đã đổi (mục 4). Khi lệnh có `--phase run`, `--phase probe` hoặc `--only` mà pha `prelock` còn bước chưa xong, nó in một dòng nói có bao nhiêu bước như vậy và không làm chúng.
- Mỗi giai đoạn in số job theo trạng thái (`ok 5800, timeout 60`). Giai đoạn không có job nào thành công thì dừng cả đợt.
- Tiến độ: `--status` (JSON), hoặc `python -m conf_pipeline.campaign --config X.json --stage S --status`.
- Nhật ký các bước: `conf_pipeline/out/_runall/v2_all/runall.jsonl`.
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
- **Mốc của một bước lệnh không theo dõi thư mục mà bước đó đọc.** Ai tự tay dời một thư mục của pha `run` đi
  để chạy lại campaign của nó từ đầu thì cũng phải dời các mốc, trong `conf_pipeline/out/_runall/v2_all/done/`,
  của những bước lệnh đã đọc thư mục đó. Với `full_v2` còn phải dời mốc của hai bước label reach, vì file
  `label_reach.jsonl` nằm trong thư mục ấy. Nếu không, các bước đó được bỏ qua như đã xong trên một thư mục không còn kết
  quả của chúng.
```

bằng

```text
- **Mốc của một phép đọc trả lời cho thư mục nó đã đọc.** Mốc của một bước lệnh thuộc pha `probe` hay `run`
  ghi danh tính của từng thư mục kết quả mà bước đó đọc. Ai tự tay dời một thư mục của pha `run` đi để chạy
  lại campaign của nó từ đầu thì không cần dời mốc nào: các phép đọc của thư mục đó tự chạy lại (`reread`),
  và không có gì bị đổi tên. Riêng hai bước label reach thuộc pha `prelock` và không theo quy tắc này: file
  `label_reach.jsonl` nằm trong thư mục của `full_v2`, nên khi dời thư mục đó đi thì phải dời cả mốc của hai
  bước ấy trong `conf_pipeline/out/_runall/v2_all/done/`. Một mốc không đọc được làm lệnh dừng với một lời
  nêu tên file; dời file đó đi rồi chạy lại.
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
- Các campaign kèm theo không có static reference riêng: `sweep` chưa nhận prefix scaling và pin, và các so sánh
  của chúng không dùng reference.
```

bằng

```text
- Các campaign kèm theo không có static reference riêng: `sweep` chưa nhận prefix scaling và pin, và các so sánh
  của chúng không dùng reference.
- Việc lặp lại giữa hai máy không được kiểm và không được khẳng định (quyết định của tác giả ngày 21/11/2026):
  điều kiện `two_machines` của mọi campaign được đóng bằng quyết định đó, bài nêu phần cứng và đọc chi phí trên
  một loại máy, và nêu đây là một giới hạn.
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
## 6. Các phép đọc ở cuối kế hoạch

Mười sáu bước đọc sau các campaign chỉ đọc kết quả, không chặn, và chạy lại được:
```

bằng

```text
## 6. Các phép đọc

Các bước đọc của pha `run` chỉ đọc kết quả, không chặn, và chạy lại được. Mỗi bước đứng ngay sau campaign cuối cùng mà nó đọc, nên các bảng của một campaign có ngay khi campaign đó xong:
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
Mười bước tiếp theo dựng các bảng và hình mà bài đọc: `report` (bảng chính, contrast, độ nhạy theo scaling),
`analyze`, `robustness`, `selection` (cả chọn trên khối nguồn giữ riêng), dữ liệu hình 1 (`followup figure`),
contrast của campaign cơ chế, và đường chất lượng theo chi phí của sáu ngân sách
(`readings_v2 budgets`; ngân sách của giao thức đọc từ `e3_mechanism_v2`, bảng và hình ở
`conf_pipeline/out/e3_mechanism_v2/report/readings_v2/budgets/`).

Báo cáo contrast (`report --contrasts`, trên `full_v2` và `e3_mechanism_v2`) nay ghi thêm, cho từng cặp (thuật
```

bằng

```text
Mười một bước báo cáo dựng các bảng và hình mà bài đọc: `report` (bảng chính, contrast, độ nhạy theo scaling),
`analyze`, `robustness`, `selection` (cả chọn trên khối nguồn giữ riêng), dữ liệu hình 1 (`followup figure`),
contrast của campaign cơ chế và của `e8_factorial`, và đường chất lượng theo chi phí của sáu ngân sách
(`readings_v2 budgets`; ngân sách của giao thức đọc từ `e3_mechanism_v2`, bảng và hình ở
`conf_pipeline/out/e3_mechanism_v2/report/readings_v2/budgets/`). Như các phép đọc, mỗi báo cáo đứng ngay sau campaign cuối cùng mà nó đọc.

Báo cáo contrast (`report --contrasts`, trên `full_v2`, `e3_mechanism_v2` và `e8_factorial`) nay ghi thêm, cho từng cặp (thuật
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
  Kết quả nằm ở `results/<đường dẫn dưới conf_pipeline/out>/`, nên bản preflight (`results/_preflight/full_v2/`)
  và bản thật (`results/full_v2/`) không đè nhau; thư mục của bước kiểm tra dữ liệu cũng có mặt nếu nó đã được ghi.
```

bằng

```text
  Kết quả nằm ở `results/<đường dẫn dưới conf_pipeline/out>/`, nên bản preflight (`results/_preflight/full_v2/`)
  và bản thật (`results/full_v2/`) không đè nhau; thư mục của bước kiểm tra dữ liệu cũng có mặt nếu nó đã được ghi.
  Gói còn mang `data_check.json` (số đo của bước `precheck data of the real streams`) và
  `data_check_against_runs.json`: với từng luồng thật, mã băm mà các lần chạy ghi lại có trùng mã băm đo trước khi chạy hay không.
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
  repo git. Vì vậy phải commit ở việc 2 của mục 3, trước khi chạy toàn bộ. Phạm vi kiểm của framework là `benchmark/` và
```

bằng

```text
  repo git. Vì vậy phải commit ở việc 3 của mục 3, trước khi chạy toàn bộ. Phạm vi kiểm của framework là `benchmark/` và
```

Trong `docs/FULL_RUN_V2.md`, thay

```text
- Mỗi thư mục trong gói ghi `code_matches_release`: các lần chạy của nó có dùng đúng code của gói hay không. Các
  thư mục của pha `prelock` (preflight, mẫu lặp lại) được làm lại dưới mã đã khoá khi chạy toàn bộ (việc 3 và 4
  của mục 3), nên chúng cũng ghi `true`. Một thư mục ghi `false` nghĩa là nó được tạo dưới mã khác với mã của
  gói; điều đó được ghi lại chứ không chặn.
```

bằng

```text
- Mỗi thư mục trong gói ghi `code_matches_release`: các lần chạy của nó có dùng đúng code của gói hay không. Các
  thư mục của pha `prelock` (preflight, mẫu lặp lại) được làm lại dưới mã đã khoá khi chạy toàn bộ (việc 4 và 5
  của mục 3), nên chúng cũng ghi `true`. Hai thư mục của pha `probe` được tạo trước khi khoá và không được làm
  lại, nên chúng ghi `false`: đó là đúng vai trò của chúng. Một thư mục khác ghi `false` nghĩa là nó được tạo
  dưới mã khác với mã của gói; điều đó được ghi lại chứ không chặn.
- Gói chỉ được ghi vào một thư mục chưa có gì. Muốn dựng lại gói (chẳng hạn khi bước `release` hiện `reread` vì
  một thư mục nó đọc đã được làm lại) thì dời `conf_pipeline/out/release_v2/` đi trước rồi chạy lại lệnh.
```

- [ ] **Step 2: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.campaigns.build_v2 --check`
Expected: một dòng nói 15 file đúng là thứ bộ sinh viết ra; mã thoát 0 (task này không sửa mã).

- [ ] **Step 3: Cả bộ test và kế hoạch chạy**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q -p no:cacheprovider` (khoảng mười hai phút; nếu công cụ chạy lệnh giới hạn mười phút cho lệnh tiền cảnh thì chạy một lần ở chế độ nền của công cụ với `timeout 2400`, ghi đầu ra vào một file, và đọc kết quả khi nó báo xong, không dùng vòng chờ)
Expected: không test nào FAIL; 2 630 test qua trên bản đã thử (19 lỗi đã biết trước; trước kế hoạch này là 2 552).

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json | tail -4`
Expected: bước 83 là `release`; một dòng nói các giá trị tạm chưa chốt; không có gì được chạy.

- [ ] **Step 4: Câu commit gợi ý (không chạy git)**

`docs(prelock): the runbook in three phases and five pieces of work`


---

## Sửa sau các lượt rà (21/11/2026)

Kế hoạch đã được thực hiện ngày 21/11/2026. Mỗi task do một tác tử áp vào repo bằng công cụ đọc chính các khối sửa của văn bản này, và do một tác tử khác rà. Ba task (3, 5, 8) được duyệt ngay; năm task (1, 2, 4, 6, 7) cần sửa. Các chỗ sửa được dựng và thử trên bản sao rồi vào repo trong ba lượt. Lượt thứ nhất gồm bảy bản sửa, một cho mỗi task trừ Task 5. Lượt thứ hai gồm bốn bản sửa sau các lượt rà lại: Task 6 hai vòng, Task 2 một vòng và runbook một vòng. Lượt thứ ba gồm hai bản sửa sau lượt rà toàn bộ, và được rà lại một lần. Sau mỗi lượt, file trong repo trùng từng byte với bản sao đã thử. Sau lượt rà lại cuối, người điều phối tự sửa năm câu của runbook; ngoài năm câu đó, repo vẫn trùng bản sao đã thử. Cả bộ test trên trạng thái cuối: 2 691 qua, 1 bỏ qua, 19 lỗi đã biết trước. Kế hoạch chạy vẫn có 83 bước: 31 bước thuộc pha `prelock`, 4 bước thuộc pha `probe` và 48 bước thuộc pha `run`.

Văn bản đầy đủ của ba lượt sửa được viết theo đúng dạng khối sửa của kế hoạch này và đã được áp lại lên một bản sao mới để kiểm. Nó nằm trong thư mục sổ `.superpowers/sdd/2026-11-21-prelock-plan-4b-campaign-schema-probes-order/`, ở ba file `fix-wave.md`, `fix-wave2.md` và `fix-wave3.md`. Cùng thư mục có `progress.md`, ghi mọi lượt rà, mọi điểm được nêu và mọi phán quyết của người điều phối, và `final-review.md`, là lượt rà toàn bộ. Các bản vá và công cụ nằm ở `.superpowers/sdd/plan-4b-prototype/fix/`.

Người rà toàn bộ đã diễn lại ngày khoá trên kế hoạch thật bằng lượt xem trước với manifest thật, và chạy một ngày khoá thu nhỏ với campaign thật: không phép đo nào bị làm lại hay bị mất, pha `prelock` được làm lại dưới mã đã khoá trước khi pha `run` bắt đầu, và đúng mười phép kiểm mà runbook nêu báo hỏng.

Những chỗ code đi khác với câu chữ ở trên:

- **Task 1.** Câu của điều kiện `real_stream_smoke` là "no smoke on a real stream at the protocol's h, E and C". Ghi chú đóng điều kiện đó nêu mẫu lặp lại đã chạy gì và không chạy gì, kể cả bộ mô hình lớn hơn mà `frozen_prefix_matched` dựng trước điểm dừng. Ghi chú của `two_machines` chỉ nêu quyết định. Khi `TIMEOUT_MEASUREMENT` đã được ghi, bộ sinh từ chối chừng nào `timeout_source` còn chữ `to be replaced`. Timeout đề xuất được làm tròn tới phần triệu giây trước khi lấy trần theo giờ: 2,2 lần 54 000 giây cho 33 giờ, trước đó là 34.
- **Task 2.** Đây là task đổi nhiều thứ hai. `report --contrasts` nhận `--folds`, và bước `e8 contrasts` cùng bước chạy thử của nó chỉ đọc các luồng cơ chế: chỉ trên các luồng đó mọi thủ tục mới cùng chạy, nên so sánh neo và các so sánh nhánh đứng trên cùng các ô. Bản thu nhỏ của `e8_factorial` có hai nhóm như campaign thật (378 job, không phải 324), nhóm ba thủ tục chạy trước. Phép kiểm trần của quy tắc dư địa đọc trên thủ tục của những so sánh đọc được trên thư mục, qua một hàm dùng chung với phép đo dư địa; trên `e8_factorial` vì vậy không còn xét `default`. Bảng độ phủ chỉ đếm những job mà các so sánh đọc và nêu tên những gì được để ra ngoài có chủ ý. `readings_v2 factors` để biến thể cài đặt ra ngoài và có thêm bảng thứ ba, `same_identity`, đọc hai biến thể cùng danh tính; một phép kiểm giữ rằng mỗi luồng trong 56 luồng của `e8_factorial` được đúng một trong ba bảng đọc. `check_config` từ chối một nhóm lặp một thủ tục và một campaign có reference mà nhóm mang thủ tục riêng; phép kiểm giai đoạn oracle của Task 2 vì vậy thành phép kiểm của lời từ chối đó.
- **Task 3.** `data_check` báo một luồng được nêu trong `--expect` mà không được nạp, và một luồng không có điểm nào. Gói phát hành in một dòng `data check (...)` khi dựng xong và từ chối một file kiểm dữ liệu sai bố cục trước khi ghi gì.
- **Task 4.** Phép đo dư địa chạy hai seed của bộ tune (544 job, không phải 272), và bảng `cells` ghi số lần chạy cùng mức chênh nhỏ nhất và lớn nhất của từng ô. Khi số đo timeout đã được ghi, `build_v2 --check` mở thư mục đã đo và dừng nếu giao thức hay job dài nhất của nó không khớp; lời dừng nêu trước tiên cách không sửa file nào (đặt thư mục về như cũ) và nói hai cách còn lại chỉ dùng trước khi khoá. Một phép đo còn thiếu job so với config hiện có, mà được tạo dưới mã, các gói hay config khác, được dời đi và làm lại khi được gọi bằng `--phase probe`; một phép đo đã đủ thì không bao giờ. Phép đo timeout đóng `timeout_measured` bằng quyết định trong config của chính nó. Lời dừng vì còn giá trị tạm nêu cả pha `probe`.
- **Task 6.** Đây là task đổi nhiều nhất, qua ba vòng sửa. Một bước không chặn mà hỏng được in `[fail]`, ghi `passed: false` trong nhật ký, và dòng cuối của lệnh nêu tên nó thay cho `plan complete`. Bước `release` mang khoá mới `waits_for_all`: lệnh không chạy nó chừng nào một bước đứng trước nó chưa xong hoặc không đạt, in một dòng `[wait]`, và nêu nó ở dòng cuối; nhờ vậy gói do kế hoạch dựng luôn đi sau mọi phép đọc. Gọi riêng nó bằng `--only` khi còn bước chưa xong thì gói vẫn được dựng nhưng không mốc nào được ghi, nên kế hoạch dựng lại gói sau đó. `always` chỉ dành cho một bước lệnh của pha `prelock`. Dòng `note:` đếm cả một giai đoạn `prelock` đã đủ dòng kết quả mà không đạt. Lời dừng của một giai đoạn đã đủ dòng mà không đạt nói cách đi tiếp, ở cả ba pha. Một mốc không phải object có lời báo riêng. Các docstring về danh tính của thư mục và về mốc được viết lại cho đúng với mã.
- **Task 7.** Trong hình chất lượng theo chi phí, một ngân sách không so được, hoặc không biết có so được hay không, được vẽ bằng điểm rỗng và không nối vào đường nào, kèm một dòng chú thích dưới trục. Một lần chạy không có `--workers` được tính là một worker.
- **Task 8.** Runbook được viết lại ba lần theo các chỗ sửa trên. Mục 2 liệt kê các trạng thái của một bước thành danh sách và nói rõ hai nghĩa của chữ "mốc". Việc 2 nói phép đo timeout đo gì và hệ số phải gánh những gì, và dặn không sửa file `.py` nào trong lúc pha `probe` chạy. Việc 3 nêu ba khoá của `TIMEOUT_MEASUREMENT` và các cách đi tiếp khi bước kiểm đầu dừng. Việc 5 và mục 7 nói về `[fail]`, `[wait]`, dòng cuối, và cách dựng lại gói.
- **Lượt rà toàn bộ.** `build_v2 --check` dừng khi danh sách `placeholders` đã rỗng mà số đo timeout chưa được ghi: nếu không, đợt chạy bắt đầu với mọi campaign ghi `not eligible` và điều đó không sửa được sau khi khoá. Ghi chú đóng `timeout_measured` nói phép đo đã chạy gì và hệ số gánh những gì. `timeout_source` gọi đúng tên phép đo timeout thay cho "the pre-lock smoke".
- **Về cách viết kế hoạch.** Văn bản lượt sửa thứ nhất, khi được áp thử, không áp được ở hai bản vá: một khối thay trong file test trích những dòng mà đoạn test mới nối vào cuối file cũng có, nên khi đoạn mới đứng trước thì khối cũ xuất hiện hai lần. Các bản sửa vì vậy giữ đúng thứ tự thao tác của bản vá, test mới và mã xen nhau. Lỗi này bị bắt ở bước áp thử, trước khi chạm vào repo.

Còn treo, đã ghi vào bản thiết kế cho các kế hoạch sau:

- **Kế hoạch 5** (kế hoạch này thêm bước vào kế hoạch chạy). Một phép đọc ghép cặp cho hai biến thể cùng danh tính: mức tăng online so với frozen của biến thể trừ đi của thiết kế gốc (`k_drift`, `mixed_drift`, chạy trong `e3_mechanism_v2` với cùng thuật toán và cùng bản sinh), ghép theo thuật toán và bản sinh. Đây là phép đọc mà hai biến thể đó sinh ra để phục vụ; bảng `same_identity` của kế hoạch này chỉ đọc riêng từng biến thể. Một bước `prefix identity` trên `e8_factorial`, vì các so sánh nhánh của nó dựa vào đúng tính chất đó (người rà đã chạy phép đọc này trên bản thu nhỏ: 558 trên 558 cặp trùng). Các bước chạy thử trước khi khoá cho `readings_v2 factors`, `readings_v2 budgets` và `followup prefix-identity`.
- **Task đầu của kế hoạch 5** (các câu chữ mà lượt rà lại cuối để lại trong `build_v2.py`, đều đúng như đang viết nhưng chưa đủ). Danh sách những gì hệ số của timeout phải gánh, trong ghi chú đóng `timeout_measured` và trong chú thích của `TIMEOUT_FACTOR`, chưa nêu các thiết lập bị ghim của ba campaign `fidelity_v2_*`; trong ghi chú đó, cụm "a probe of a few jobs" được gõ tay chứ không đọc từ config của phép đo; lời chỉ cách đi tiếp của `build_v2 --check` nói điều kiện để đo lại khi danh sách `placeholders` đã rỗng (danh sách phải có lại một mục) mà chưa nói từng bước, runbook thì đã nói. Ba trường hợp của cách dựng ghi chú đó chưa có test vì kế hoạch chạy chưa đi tới: phép đo có hai nhóm, nhóm mang luồng riêng, và `from` viết bằng đường dẫn tuyệt đối.
- **Kế hoạch 7.** Mười phép kiểm khẳng định một giá trị vẫn còn nằm trong `placeholders` vẫn chờ viết lại; kế hoạch này không thêm phép kiểm nào hỏng vào ngày khoá.
- **Tác giả quyết định.** Thứ tự hai nhóm của `e8_factorial`: hiện 46 luồng của thiết kế chạy trước, mười luồng cơ chế chạy sau, nên nếu đợt chạy bị cắt giữa campaign này thì phần thiếu là mười luồng cơ chế. Hệ số `TIMEOUT_FACTOR`, biết rằng phép đo timeout chỉ có 18 job và không đo tải của một máy chạy đủ worker.
- **Để nguyên.** Một bộ nhớ đệm cho trạng thái các giai đoạn đã xong trong một lần chạy lệnh (tiết kiệm vài phút mỗi lệnh trên thư mục đủ cỡ, không kết quả nào phụ thuộc vào nó); các mục nhỏ khác mà các lượt rà xếp là để nguyên, ghi trong `progress.md`.

---

## Quyết định của tác giả mà kế hoạch này để ngỏ

Kế hoạch này không thêm giá trị tạm nào vào file khai báo. Nó để lại cho tác giả các việc sau, và mỗi lựa chọn về cách làm trong bảng thứ hai đều đổi được.

Các giá trị tác giả sẽ điền trước khi khoá:

| Chỗ điền | Hiện là | Điền khi nào |
|---|---|---|
| `build_v2.OPERATIONAL["timeout_s"]` và `build_v2.TIMEOUT_MEASUREMENT` | 172 800 giây (48 giờ, giá trị tạm) và `None` | Sau khi pha `probe` chạy: theo con số bước `timeout probe reading` đề xuất |
| `build_v2.TIMEOUT_FACTOR` | 3 | Bất cứ lúc nào trước khi đọc phép đo timeout, nếu tác giả muốn một hệ số khác |
| `headroom.gap`, `headroom.ceiling` | 0,05 và 0,90 (giá trị tạm đã có) | Sau khi pha `probe` chạy: theo bảng của bước `headroom probe reading` |
| Mọi mục còn lại trong `DECLARED["placeholders"]` | như kế hoạch 4 để lại | Trước khi khoá |

Các lựa chọn về cách làm:

| Lựa chọn | Cách kế hoạch làm | Cách khác |
|---|---|---|
| Cặp độ khó của nhóm cơ chế | `overlap` và `imbalance`: mỗi kiểu thay đổi có một luồng sớm và một luồng muộn | `overlap` và `noise` như ví dụ của bản thiết kế: `location` và `density` chỉ có luồng sớm |
| Thủ tục của phép đo timeout | `confstream` và `frozen_prefix_matched` (18 job) | Chỉ `confstream` (9 job): không đo bộ mô hình lớn nhất |
| Giới hạn của chính phép đo timeout | Một tuần | 48 giờ như các campaign: một job dài hơn sẽ bị dừng và con số đề xuất chỉ là cận dưới |
| Thủ tục của phép đo dư địa | Hai thủ tục của cặp neo, mỗi ô hai seed của bộ tune (544 job sau các lượt rà; kế hoạch ban đầu viết 272 job với một seed); phép kiểm trần chỉ đọc trên hai thủ tục đó | Mọi thủ tục mà các so sánh dùng (khoảng 950 job): phép kiểm trần như quy tắc thật |
| Các bước `probe` dưới lệnh `--execute` trơn | Bị đi qua, in một dòng | Được chạy như một bước thường trước pha `run` |
| Phép kiểm file campaign | Chạy ở đầu mọi lần `--execute` | Chỉ chạy một lần như một bước `prelock` thường |
| Mốc của một phép đọc | Trả lời cho danh tính của thư mục nó đọc; phép đọc tự chạy lại | Như kế hoạch 4: tác giả tự dời mốc khi dời thư mục |
| `partition identity on the run` | Không chặn; được thử có chặn trên bản thu nhỏ | Chặn cả ở lần chạy thật |

## Chỗ kế hoạch này đi khác bản thiết kế

- Việc J ghi "nhóm thứ hai trong `e8_factorial`". Một cặp (thuật toán, luồng) chỉ được thuộc một nhóm, nên kế hoạch CHIA 56 luồng thành hai nhóm (46 và 10) thay vì thêm một nhóm chồng lên.
- Ví dụ của việc J dùng độ khó `overlap` và `noise`; kế hoạch dùng `overlap` và `imbalance` (quyết định 1) vì lý do nêu ở "Rủi ro của việc J" trong bản thiết kế.
- Việc J ghi campaign thăm dò dư địa "chạy trên bản chọn"; kế hoạch thêm rằng nó thuộc một pha riêng (`probe`), cùng với phép đo timeout của việc N, vì cả hai phải chạy trước khi khoá và không được làm lại sau đó. Bản thiết kế không có pha này.
- Việc N ghi `OPEN_CONDITIONS` "thành bảng id và lời, thêm khoá `closed_conditions`": làm đúng như vậy, và thêm rằng câu của điều kiện chạy thử được viết lại, mẫu lặp lại nhận đủ giao thức của `full_v2`, và `repeat` so cả log của các mô hình bị loại.
- Việc N ghi "bước chặn `data_check` nạp và băm cả 13 luồng thật": kế hoạch thêm phép so với `STREAM_WINDOWS` và phép so, trong gói phát hành, giữa mã băm đo trước và mã băm các lần chạy ghi lại.
- Việc N ghi "campaign thăm dò timeout cho CluStream trên KDD99": kế hoạch chạy cả chín thuật toán và hai thủ tục trên KDD99, vì chưa có số đo nào nói thuật toán nào dài nhất dưới giao thức v2.
- Việc A ghi ba cột `workers`, `cpu_model`, `comparable`: làm đúng như vậy, và đọc máy từ `environment.jsonl` chứ không từ manifest.
- Từ lượt rà của kế hoạch 4, kế hoạch này lấy: bước kiểm file campaign (và cho nó chạy ở mọi lần), mốc của phép đọc trả lời cho thư mục, các gói đã cài, dòng báo khi một pha bị bỏ qua, ghi mốc qua file tạm, và test chạy thật một giai đoạn hai lần. Nó KHÔNG lấy: cách coi giai đoạn sweep là xong bằng thời điểm sửa của hai file (xem dưới).

## Ngoài kế hoạch này

- Giai đoạn sweep được coi là xong bằng cách so thời điểm sửa của `oracle_static.json` và `sweep.jsonl` (`campaign.stage_missing`): một bản chép không giữ thời điểm đó hiện ra là còn thiếu một job. Chưa sửa; chỉ ảnh hưởng tới người chép một thư mục đã xong.
- (Đã xử lý ở các lượt sửa, xem mục "Sửa sau các lượt rà".) Bước `e8 contrasts` chỉ đọc mười luồng cơ chế của `e8_factorial`, nơi cả sáu thủ tục đều chạy, và phép kiểm trần của quy tắc dư địa đọc trên thủ tục của những so sánh đọc được trên thư mục.
- Mẫu lặp lại không chạy `frozen_prefix_matched`; bộ mô hình lớn nhất chỉ được chạy đủ độ dài trong phép đo timeout.
- Bước `release` từ chối ghi vào một thư mục đã có nội dung: khi nó hiện `reread`, tác giả dời `release_v2` đi rồi chạy lại (runbook đã ghi).
- Hai bước label reach thuộc pha `prelock` nhưng ghi vào thư mục của `full_v2`: khi tác giả tự dời thư mục đó đi thì phải dời cả mốc của hai bước này (runbook đã ghi).
- Mười phép kiểm khẳng định một giá trị còn nằm trong `placeholders` vẫn chờ kế hoạch 7 viết lại. Kế hoạch này không thêm phép kiểm nào hỏng vào ngày tác giả quyết định: các test mới về `TIMEOUT_MEASUREMENT` đúng cả khi nó trống lẫn khi nó đã được điền.
- Kế hoạch 5 (bộ giữ lại nhỏ và λ = 0,05), 6 (thừa kế trạng thái) và 7 (tích hợp) chưa viết. Các campaign mà chúng thêm vào sẽ đứng ở đâu trong thứ tự của Task 5 là việc của từng kế hoạch đó.
