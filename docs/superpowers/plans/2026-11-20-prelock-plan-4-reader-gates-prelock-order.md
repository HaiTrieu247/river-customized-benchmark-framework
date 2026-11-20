# Trước khi khoá, kế hoạch 4/7: các sửa bộ đọc, cổng khai báo và thứ tự trước khi khoá

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Làm xong những việc mà các lượt rà của kế hoạch 2, 3 và 3b chuyển sang và không cần tác giả quyết định: (1) con số sạch của phép đọc static reference cho mọi thuật toán, kể cả ba thuật toán dùng seed của mô hình; (2) các phép đọc của kế hoạch chạy từ chối thư mục không mang file khai báo; (3) kế hoạch chạy có hai pha, và mọi thứ pha trước khi khoá đã ghi tự được làm lại dưới mã đã khoá; (4) bước chạy thử đi qua ba chỗ nó còn bỏ sót; (5) các câu chữ và tên còn sai.

**Architecture:** Không thêm module. `readings_declared` thêm một con số đo ngay trong các lần chạy của lượt quét. `declared.of_dir` nhận thêm một tham số để từ chối thư mục chưa khai báo, và ba dòng lệnh đọc truyền nó xuống. `runall` gắn mỗi bước với một pha, ghi dấu vân tay của mã vào mốc của bước lệnh, coi mọi thứ pha trước khi khoá đã làm dưới mã khác là đã cũ, đổi tên (không xoá) thư mục cũ, và không chạy pha chính khi file khai báo còn giá trị tạm. Mọi thay đổi của kế hoạch chạy đi qua `build_v2.py`.

**Tech Stack:** Python 3 (venv của repo), pytest, numpy, pandas, scipy (đã có trong venv).

**Spec:** `docs/superpowers/specs/2026-11-19-prelock-design.md` (hàng 4 của bảng kế hoạch) và phần "Sửa sau các lượt rà" ở cuối các kế hoạch 2, 3 và 3b. Kế hoạch 1, 2, 3 và 3b đã vào repo (`e01d8b8`, `b2df472`, `c141be6`, `a2f1f24`). Kế hoạch này viết trên commit `a2f1f24`.

## Phạm vi: hàng 4 của bản thiết kế được tách làm hai

Hàng 4 của bản thiết kế gồm ba việc N, J, A cộng khoảng mười lăm việc mà các lượt rà chuyển sang. Kế hoạch này làm phần **không cần quyết định của tác giả**. Phần còn lại là kế hoạch 4b, chưa viết, vì mỗi việc của nó cần một quyết định ở mục 5 của bản thiết kế:

- việc J: các nhánh cơ chế trên một phần luồng nhân tố, `frozen_reinit`, campaign thăm dò dư địa (cần chốt mức của yếu tố, số bản sinh, có CluStream hay không);
- việc N: bảng `OPEN_CONDITIONS`, bước nạp và băm 13 luồng thật, campaign thăm dò timeout của CluStream trên KDD99 (cần chốt điều kiện nào giữ, giá trị timeout);
- phần còn lại của việc A: đặt mỗi phép đọc ngay sau campaign cuối cùng mà nó đọc, và ba cột mới của bảng chất lượng theo chi phí (phụ thuộc vị trí của các campaign mà J thêm vào).

Từ việc A, kế hoạch này chỉ lấy trường `phase` và cờ `--phase`.

## Global Constraints

- Không sửa cây `river/` (`AGENTS.md`).
- File campaign là file sinh: sửa `conf_pipeline/campaigns/build_v2.py` rồi chạy `.venv/bin/python -m conf_pipeline.campaigns.build_v2`; không sửa tay file JSON.
- Mọi giá trị là quyết định nghiên cứu là giá trị tạm, phải có tên trong `DECLARED["placeholders"]`. Kế hoạch này không thêm giá trị tạm nào.
- Hành vi mặc định của các bộ đọc đang có không đổi: tham số mới có mặc định giữ kết quả cũ, bảng và cột mới được ghi cạnh cái cũ. Ba chỗ đổi có chủ ý, đều nêu ở task của chúng: các bước của kế hoạch chạy truyền `--require-declared` (Task 2); bước của pha trước khi khoá bị coi là đã cũ khi mã đổi (Task 3); danh sách `placeholders` ghi tên từng giá trị thay cho tên khoá chứa chúng (Task 5).
- Không lệnh nào trong kế hoạch này xoá file: thứ gì đã cũ thì được đổi tên và để lại.
- Mọi chỉ dẫn sửa đều nằm TRONG một hàm hoặc một danh sách: khi thay một khối thì giữ nguyên mọi thứ kế hoạch không nhắc tới, nhất là dòng `if __name__ == "__main__":` ở cuối module.
- Mỗi đoạn "thay … bằng …" dưới đây chép nguyên văn từ mã đã chạy thử; đoạn cũ xuất hiện đúng một lần trong file, trừ chỗ kế hoạch nói rõ là hai lần. Nếu không tìm thấy đoạn cũ thì dừng và báo, không tự sửa theo ý mình.
- Phép đọc mới hoặc cờ mới của một lệnh mà kế hoạch chạy gọi thì có test đi qua dòng lệnh (`main([...])`).
- Chạy test bằng `PYTHONHASHSEED=0 .venv/bin/python -m pytest` từ gốc repo. Không chạy vòng chờ nền kiểu `while pgrep -f pytest`.
- Docstring và chú thích trong code viết bằng tiếng Anh. Đoạn thêm vào `docs/FULL_RUN_V2.md` viết bằng tiếng Việt, văn xuôi, câu đủ thành phần.
- Không commit, không stage, không stash: tác giả tự commit. Bước cuối của mỗi task chỉ ghi câu commit gợi ý vào báo cáo.

## Định nghĩa dùng trong kế hoạch này

- **Cấu hình đang có:** cấu hình mà static reference của một ô (thuật toán, luồng) dùng, ghi trong `oracle_static.json`: cấu hình có trung bình ARI cao nhất của lượt quét trên toàn vùng chấm.
- **Chi phí chọn (`selection_cost`):** số đọc của lượt quét, trên các khối cửa sổ dùng để đọc, cho cấu hình đang có, trừ đi số đọc của lượt quét cho cấu hình được chọn theo khối. Cả hai số lấy từ các lần chạy của chính lượt quét, trên cùng cửa sổ.
- **Pha `prelock`:** các bước chạy trước khi khoá mã để tìm lỗi và để đo: preflight, mốc k-means của các luồng thật, mẫu lặp lại. **Pha `run`:** mọi bước còn lại.
- **Đã cũ (`stale`):** một bước của pha `prelock` được làm dưới mã khác với mã hiện tại (dấu vân tay `manifest.code_fingerprint()`).
- **Thư mục chưa khai báo:** thư mục kết quả không có manifest của campaign, hoặc có manifest nhưng manifest đó không ghi file khai báo nào.

## Dữ kiện đã kiểm trước khi viết (20/11/2026)

- Trên bản thu nhỏ thật của `full_v2` (ngày 12/11), `selection_cost` bằng 0 ở bảy trong tám thuật toán của covtype, trong đó có HPStream và STREAMKMeans là hai thuật toán mà cặp `current_on_reporting_blocks` so với `blocked` lệch +0,023 và −0,018 chỉ vì lần chạy lại khác lần chạy của lượt quét. Ô còn lại (CluStream, hai cách chọn hai cấu hình khác nhau) có chi phí 0,0055.
- `declared.of_dir` trả về `None` cho thư mục chưa khai báo, và cả ba lệnh đọc khi đó in dòng `NOT DECLARED` rồi đọc tiếp. Thư mục `conf_pipeline/out/_preflight/` đang có là của ngày 12/11, chưa mang file khai báo: hai bước chạy thử hiện đọc nó mà không kiểm gì.
- `runall` coi một bước lệnh là xong khi có file mốc, và một giai đoạn campaign là xong khi không job nào thiếu dòng kết quả; cả hai đều không nhìn mã. `campaign` thì từ chối chạy tiếp một thư mục tạo dưới mã khác.
- Dấu vân tay mã của một thư mục campaign nằm ở `campaign/manifest.json`, khoá `code.code_sha256`, và bằng `manifest.code_fingerprint()` lúc thư mục được tạo.
- `label_reach` bỏ qua luồng đã có dòng `fold`, nên sau khi mã đổi nó không đọc lại, và phép đọc `sources` ghi file mốc là "khác mã". Với luồng bị ngắt giữa chừng, các dòng đọc cũ vẫn nằm trong file; quy tắc "dòng sau thắng" chỉ thay được những cửa sổ mà lần đọc lại ghi đè.
- Bản thu nhỏ của `e3_mechanism_v2` đọc hai luồng (covtype, scale_drift), tức hai khối nguồn; khoảng tin cậy của trung bình hai chiều cần ba.
- Toàn bộ mã của năm task đã được áp vào một bản sao của repo (ở thư mục tạm, không đụng cây làm việc) theo đúng thứ tự task, và trạng thái cuối trùng từng byte với bản mẫu đã thử. Trên bản mẫu, chín file test liên quan cho 309 test qua, và test nêu ở bước "Chạy lại" của từng task đều qua ngay sau task đó. Cả bộ test của bản sao cho 2 388 qua; ba test hỏng vì bản sao thiếu file notebook và gói `hpo_pipeline` (không liên quan tới thay đổi), và chín file test của `hpo_pipeline` không chạy được trong bản sao nên bị bỏ qua. Vì vậy bước cuối của Task 5 vẫn phải chạy cả bộ test trong repo thật. Lệnh `readings_declared reference` đã chạy trên bản thu nhỏ thật cả với giá trị chạy thử lẫn với giá trị khai báo. Các phép kiểm cũ phải đổi được nêu trong từng task.

## Review Focus

Năm loại đầu vào dễ làm hỏng phần mới; mỗi dòng có test ở task giữ phần mã đó.

1. Thư mục không có `oracle_static.json`, hoặc cấu hình đang có không được đọc trên các khối dùng để đọc: các cột mới để trống, bảng `selection` rỗng, không lỗi. Test: `test_without_a_published_configuration_the_reference_table_keeps_its_columns_empty` (Task 1).
2. Thư mục chưa khai báo được đưa cho một bước của kế hoạch chạy: bị từ chối trước khi ghi bất cứ thứ gì; không có cờ thì đọc như cũ. Test: `test_the_declared_readings_refuse_an_undeclared_dir_under_require_declared` (Task 2).
3. Mã đổi giữa hai lần chạy pha `prelock` (commit khoá): mốc cũ không còn tính là xong, thư mục cũ được đổi tên trước khi campaign chạy lại, bước của pha `run` không bị ảnh hưởng. Test: `test_a_prelock_step_runs_again_once_the_code_has_changed` và `test_executing_a_stale_prelock_campaign_stage_sets_its_dir_aside_first` (Task 3).
4. File khai báo còn giá trị tạm khi người dùng gọi `--execute` không kèm `--phase`: pha `prelock` chạy, bước đầu tiên của pha `run` dừng với danh sách khoá còn thiếu. Test: `test_no_run_step_is_executed_while_the_declared_analysis_lists_placeholders` (Task 3).
5. Luồng bị ngắt giữa chừng rồi được đọc lại, có thể dưới cửa sổ dài khác: các dòng đọc cũ của luồng đó bị cắt ở dòng `restart`. Test: `test_the_readings_of_an_interrupted_fold_are_cut_at_its_restart_row` (Task 3).

---

### Task 1: Chi phí chọn của static reference, đo ngay trong lượt quét

Phép đọc static reference của kế hoạch 3b đặt cách dựng `blocked` cạnh `current_on_reporting_blocks`. Với ba thuật toán dùng seed của mô hình, hai cách dựng này đọc hai lần chạy khác nhau (lần chạy của lượt quét và lần chạy lại), nên hiệu của chúng khác 0 ngay cả khi cùng một cấu hình. Task này thêm con số không có nhược điểm đó: với mỗi ô, số đọc của chính lượt quét cho cấu hình đang có, trên các khối dùng để đọc, trừ đi số đọc của cấu hình được chọn theo khối.

**Files:**
- Modify: `conf_pipeline/readings_declared.py` (`PUBLISHED_COLS`, `SELECTION_COLS`, `published_on_reporting`, `selection_table`, `reference_tables`, `notes_reference`, `cmd_reference`)
- Test: `tests/test_v2_readings_declared.py`

**Interfaces:**
- Consumes: `robustness.block_half`, `REPORT_HALF`; `report._read_oracle`, `report._cid`; `inference.t_interval`; `_common.stream_group`, `source_block`.
- Produces:
  - `readings_declared.published_on_reporting(sweep_win, published, start, block, column) -> {(algo, fold): float}`;
  - `readings_declared.selection_table(reference) -> DataFrame` (`SELECTION_COLS`);
  - `reference_tables(..., published=None)`: bảng `reference` có thêm `PUBLISHED_COLS`, và kết quả có thêm bảng `selection`;
  - lệnh `readings_declared reference` ghi thêm `selection.csv`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_v2_readings_declared.py` (file đã có `_reference_dir`, `REF_RULE`, `RD`, `C`, `json`, `pd`, `pytest`):

```python
# --- the published configuration inside the sweep's own runs (plan 4 of 2026-11-20) ---------------------

def _publish(out, config_id):
    """Write ``oracle_static.json``: the published reference of DBSTREAM uses ``config_id`` on both streams."""
    (out / "oracle_static.json").write_text(json.dumps(
        {"DBSTREAM": {fold: {"config_id": config_id} for fold in ("covtype", "shuttle")}}), encoding="utf-8")


def test_the_selection_cost_is_read_inside_the_sweeps_own_runs(tmp_path):
    out, _ = _reference_dir(tmp_path)
    _publish(out, C.INCUMBENT_ID_BASE + 1)                  # the tuned configuration: best over the whole region
    t = RD.cmd_reference(out, REF_RULE)
    ref = t["reference"].set_index(["construction", "fold"])
    assert set(RD.PUBLISHED_COLS) <= set(t["reference"].columns)
    row = ref.loc[("blocked", "covtype")]                   # blocked picks that same configuration
    assert (row["published_config_id"], row["published_report_value"]) == (C.INCUMBENT_ID_BASE + 1, pytest.approx(0.45))
    assert row["selection_cost"] == pytest.approx(0.0)
    plain = ref.loc[("blocked_without_tuned", "covtype")]   # config 1 reports 0.40; the published one reads 0.45 there
    assert plain["selection_cost"] == pytest.approx(0.05) and plain["published_report_value"] == pytest.approx(0.45)
    assert pd.isna(ref.loc[("blocked", "shuttle"), "selection_cost"])            # no blocked reference: no cost
    s = t["selection"].set_index(["construction", "group"])
    assert list(t["selection"].columns) == RD.SELECTION_COLS
    assert tuple(s.loc[("blocked", "real"), ["n_cells", "n_same_configuration", "n_blocks"]]) == (1, 1, 1)
    assert s.loc[("blocked", "real"), "selection_cost"] == pytest.approx(0.0)
    assert s.loc[("blocked_without_tuned", "real"), "selection_cost"] == pytest.approx(0.05)
    assert s.loc[("blocked_without_tuned", "real"), "n_same_configuration"] == 0


def test_the_selection_cost_holds_no_difference_between_a_rerun_and_the_sweeps_run(tmp_path):
    from tests.test_conf_report import _write_jsonl

    out, _ = _reference_dir(tmp_path)
    _publish(out, C.INCUMBENT_ID_BASE + 1)
    rows = [json.loads(line) for line in (out / "windows.jsonl").read_text().splitlines()]
    for r in rows:                                          # a seeded algorithm: the rerun is another run
        if r["arm"] == "oracle_static" and r.get("lag_ari_win") is not None:
            r["lag_ari_win"] += 0.02
    _write_jsonl(out / "windows.jsonl", rows)
    t = RD.cmd_reference(out, REF_RULE)
    cells = t["cells"].set_index(["construction", "arm", "fold"])["delta"]
    like, blocked = cells[("current_on_reporting_blocks", "confstream", "covtype")], cells[("blocked", "confstream", "covtype")]
    assert blocked - like == pytest.approx(0.02)            # one configuration, and still the two rows differ
    ref = t["reference"].set_index(["construction", "fold"])
    assert ref.loc[("blocked", "covtype"), "selection_cost"] == pytest.approx(0.0)       # the sweep against itself


def test_without_a_published_configuration_the_reference_table_keeps_its_columns_empty(tmp_path):
    out, _ = _reference_dir(tmp_path)                       # no oracle_static.json in the dir
    t = RD.cmd_reference(out, REF_RULE)
    assert set(RD.PUBLISHED_COLS) <= set(t["reference"].columns)
    assert t["reference"]["selection_cost"].isna().all() and t["selection"].empty
    assert list(t["selection"].columns) == RD.SELECTION_COLS
    assert RD.published_on_reporting(pd.DataFrame(), {("A", "f"): 1}, 22, 5, "lag_ari_win") == {}
```


- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings_declared.py -k "selection_cost or published_configuration" -q`
Expected: ba test mới FAIL (`RD.PUBLISHED_COLS` chưa có).

- [ ] **Step 3: `readings_declared.py`**

Trong `conf_pipeline/readings_declared.py`, thêm ngay SAU đoạn

```python
UNPAIRED_COLS = ("n_point_identical", "n_point_differs", "n_point_undetermined")
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
#: What the ``reference`` table says of the published configuration inside the sweep's own runs, and the columns
#: of the table that averages it (``selection_table``).
PUBLISHED_COLS = ["published_config_id", "published_report_value", "selection_cost"]
SELECTION_COLS = ["construction", "group", "n_cells", "n_same_configuration", "n_blocks", "selection_cost", "t_low",
                  "t_high"]


def published_on_reporting(sweep_win: pd.DataFrame, published: dict, start: int, block: int, column: str) -> dict:
    """``{(algo, fold): value}``: the sweep's own mean of ``column``, over the reporting blocks of windows, of the
    configuration the published reference uses (``published``: ``{(algo, fold): config_id}``). The windows are
    those ``robustness.blocked_reference`` reports on, pooled the same way; a pair whose published
    configuration has no reading there is absent."""
    from . import robustness as R

    if not published or sweep_win.empty:
        return {}
    df = sweep_win[["algo", "fold", "config_id", "window", column]].copy()
    df[column] = pd.to_numeric(df[column], errors="coerce")
    df["window"] = pd.to_numeric(df["window"], errors="coerce")
    df = df[(df["window"] >= int(start)) & (R.block_half(df["window"], start, block) == R.REPORT_HALF)].dropna(subset=[column])
    means = df.groupby(["algo", "fold", "config_id"])[column].mean()
    return {(a, f): float(means[(a, f, c)]) for (a, f), c in published.items() if (a, f, c) in means.index}


def selection_table(reference: pd.DataFrame) -> pd.DataFrame:
    """Per construction and stream group (``SELECTION_COLS``): the mean ``selection_cost`` of the cells that have
    one, a source block's algorithms averaged first (its streams within an algorithm before that), then the
    blocks; the cells whose published configuration is the very one the construction picks (cost 0 by
    construction); a Student interval over the blocks, descriptive."""
    rows = []
    have = reference[reference["selection_cost"].notna()] if len(reference) else reference
    for construction, g in (have.groupby("construction", sort=False) if len(have) else ()):
        g = g.assign(group=g["fold"].map(C.stream_group), block=g["fold"].map(C.source_block))
        per_algo = g.groupby(["group", "block", "algo"], sort=True)["selection_cost"].mean()
        blocks = per_algo.groupby(["group", "block"], sort=True).mean().reset_index()
        for group in [*C.STREAM_GROUPS, "all"]:
            bs = blocks if group == "all" else blocks[blocks["group"] == group]
            cs = g if group == "all" else g[g["group"] == group]
            if bs.empty:
                continue
            mean, low, high = I.t_interval(bs["selection_cost"].tolist())
            rows.append({"construction": construction, "group": group, "n_cells": int(len(cs)),
                         "n_same_configuration": int((cs["published_config_id"] == cs["config_id"]).sum()),
                         "n_blocks": int(len(bs)), "selection_cost": mean, "t_low": low, "t_high": high})
    return pd.DataFrame(rows, columns=SELECTION_COLS)
```


Trong `conf_pipeline/readings_declared.py`, thay

```python
def reference_tables(tw: pd.DataFrame, sweep_win: pd.DataFrame, rule: dict, n_boot: int = 2000,
                     boot_seed: int = 0, level: float = 0.95) -> dict[str, pd.DataFrame]:
```

bằng

```python
def reference_tables(tw: pd.DataFrame, sweep_win: pd.DataFrame, rule: dict, n_boot: int = 2000,
                     boot_seed: int = 0, level: float = 0.95, published: dict | None = None) -> dict[str, pd.DataFrame]:
```


Trong `conf_pipeline/readings_declared.py`, thay

```python
    window counts are the arm's reporting windows, and ``UNPAIRED_COLS`` are empty) and ``summary`` (the
    (algorithm, stream) cells with a reference, left out for a region too short, left out for another reason)."""
```

bằng

```python
    window counts are the arm's reporting windows, and ``UNPAIRED_COLS`` are empty) and ``summary`` (the
    (algorithm, stream) cells with a reference, left out for a region too short, left out for another reason).

    ``published`` (``{(algo, fold): config_id}``, the configuration the published reference uses) adds
    ``PUBLISHED_COLS`` to ``reference``: the SWEEP's own reading of that configuration on the reporting blocks
    (``published_on_reporting``) and ``selection_cost``, that reading minus the construction's ``report_value``.
    Both numbers come from the sweep's runs on the same windows, so the cost holds no difference between a
    rerun and the sweep's run: it is what the published configuration gains on those windows from having been
    picked on them too. ``selection`` (``selection_table``) averages it per stream group."""
```


Trong `conf_pipeline/readings_declared.py`, thêm ngay SAU đoạn

```python
    report_tw = tw[(tw["window"] >= start) & (R.block_half(tw["window"], start, block) == R.REPORT_HALF)] if len(tw) else tw
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
    on_reporting = published_on_reporting(sweep_win, published or {}, start, block, column)
```


Trong `conf_pipeline/readings_declared.py`, thay

```python
        ref = R.blocked_reference(sweep_win, start, block, int(rule["min_blocks_per_half"]), incumbents, column)
        refs.append(ref.assign(construction=construction))
```

bằng

```python
        ref = R.blocked_reference(sweep_win, start, block, int(rule["min_blocks_per_half"]), incumbents, column)
        cells = list(zip(ref["algo"], ref["fold"]))
        ref["published_config_id"] = pd.Series([(published or {}).get(k) for k in cells], index=ref.index, dtype=object)
        ref["published_report_value"] = [on_reporting.get(k, float("nan")) for k in cells]
        ref["selection_cost"] = (ref["published_report_value"] - ref["report_value"]).where(ref["status"] == "ok")
        refs.append(ref.assign(construction=construction))
```


Trong `conf_pipeline/readings_declared.py`, thay

```python
    out["summary"] = pd.DataFrame(summary, columns=REFERENCE_SUMMARY_COLS)
    return out
```

bằng

```python
    out["summary"] = pd.DataFrame(summary, columns=REFERENCE_SUMMARY_COLS)
    out["selection"] = selection_table(out["reference"])
    return out
```


Trong `conf_pipeline/readings_declared.py`, thêm ngay SAU đoạn

```python
        f"this construction on the rerun. The rows of `{CURRENT}` differ from the blocked ones by the windows and "
        "the cells as well, and are not to be set against them for that.",
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
        "`selection_cost` (in `reference`, averaged in `selection`) answers the same question for every algorithm, "
        "inside the sweep's own runs: `published_report_value` is the sweep's reading, on the reporting blocks, of "
        "the configuration the published reference uses, and `selection_cost` is that reading minus the "
        "`report_value` of the construction. No rerun enters it, so it is 0 wherever the published configuration "
        "is the one the construction picks (`n_same_configuration`); where it is positive, it is what the "
        "published configuration gains on those windows from having been picked on them too. `selection` averages "
        "it per stream group, a source block's algorithms first, with a Student interval over the blocks (95%).",
```


Trong `conf_pipeline/readings_declared.py`, thay

```python
    tw, _ = AS.fill_identical_windows(tw)
    sweep_win, _, _ = R.load_sweep_measures(out_dir, columns=(AS.METRICS["ari"],))
```

bằng

```python
    tw, _ = AS.fill_identical_windows(tw)
    from . import report

    oracle = report._read_oracle(out_dir) or {}
    published = {(algo, fold): report._cid(entry.get("config_id")) for algo, by_fold in oracle.items()
                 for fold, entry in (by_fold or {}).items() if entry and entry.get("config_id") is not None}
    sweep_win, _, _ = R.load_sweep_measures(out_dir, columns=(AS.METRICS["ari"],))
```


Trong `conf_pipeline/readings_declared.py`, thay

```python
    return reference_tables(tw, sweep_win, rule, level=level)
```

bằng

```python
    return reference_tables(tw, sweep_win, rule, level=level, published=published)
```


- [ ] **Step 4: Hai phép kiểm cũ đổi**

Phép đọc nay có bốn cách dựng và ghi thêm một file.

Trong `tests/test_v2_readings_declared.py`, thay

```python
def test_the_reference_reading_sets_every_arm_beside_three_constructions_of_the_reference(tmp_path):
```

bằng

```python
def test_the_reference_reading_sets_every_arm_beside_four_constructions_of_the_reference(tmp_path):
```


Trong `tests/test_v2_readings_declared.py`, thay

```python
    assert {p.name for p in rep.iterdir()} == {"reference.csv", "cells.csv", "blocks.csv", "groups.csv",
                                               "summary.csv", "reference.md"}
```

bằng

```python
    assert {p.name for p in rep.iterdir()} == {"reference.csv", "cells.csv", "blocks.csv", "groups.csv",
                                               "summary.csv", "selection.csv", "reference.md"}
```


- [ ] **Step 5: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings_declared.py tests/test_v2_shown_names.py -q`
Expected: mọi test PASS.

- [ ] **Step 6: Câu commit gợi ý (không chạy git)**

`feat(prelock): the cost of selecting the static reference, read inside the sweep's own runs`

---

### Task 2: Các phép đọc của kế hoạch chạy từ chối thư mục chưa khai báo

Ba lệnh đọc kiểm giá trị với file khai báo (`report --contrasts`, `followup equivalence`, `selection --lobo`) hiện đọc một thư mục chưa khai báo như chưa có gì xảy ra. Với một bước của kế hoạch chạy, thư mục như vậy là thư mục cũ hoặc thư mục lạ. Task này thêm cờ `--require-declared` cho ba lệnh và cho các danh sách đối số của kế hoạch chạy truyền nó.

**Files:**
- Modify: `conf_pipeline/declared.py` (`of_dir`)
- Modify: `conf_pipeline/report.py`, `conf_pipeline/followup.py`, `conf_pipeline/selection.py` (cờ và lời gọi `of_dir` trong `main`)
- Modify: `conf_pipeline/campaigns/build_v2.py` (`CONTRAST_ARGS`, `EQUIVALENCE_ARGS`, `HELDOUT_CHOICE_ARGS`), rồi sinh lại file
- Test: `tests/test_v2_declared.py`, `tests/test_v2_campaign_files.py`

**Interfaces:**
- Produces: `declared.of_dir(out_dir, path=None, required=False)`; cờ `--require-declared` của ba lệnh; ba danh sách đối số kết thúc bằng `"--require-declared"`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_v2_declared.py` (file đã có `D`, `json`, `pytest`):

```python
# --- a reading of the run plan refuses a dir that names no declared analysis (plan 4 of 2026-11-20) -------

def test_a_required_declaration_refuses_a_dir_that_names_none(tmp_path):
    bare = tmp_path / "bare"
    bare.mkdir()
    assert D.of_dir(bare) is None                                           # read as it always was
    with pytest.raises(SystemExit, match="names no declared analysis .* --require-declared was given"):
        D.of_dir(bare, required=True)
    old = tmp_path / "old"                                                   # a manifest written before the declaration
    (old / "campaign").mkdir(parents=True)
    (old / "campaign" / "manifest.json").write_text(json.dumps({"config": {"name": "full_v2"}}), encoding="utf-8")
    assert D.of_dir(old) is None
    with pytest.raises(SystemExit, match="names no declared analysis"):
        D.of_dir(old, required=True)
    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": [], "families": []}), encoding="utf-8")
    new = tmp_path / "new"
    (new / "campaign").mkdir(parents=True)
    (new / "campaign" / "manifest.json").write_text(json.dumps(
        {"config": {"declared_analysis": {"file": "declared.json", "sha256": D.sha256_of(path)}}}), encoding="utf-8")
    assert D.of_dir(new, path, required=True) == D.load(path)               # a declared dir is read as before
```


```python
def test_the_declared_readings_refuse_an_undeclared_dir_under_require_declared(tmp_path):
    from conf_pipeline import followup as F
    from conf_pipeline import report
    from conf_pipeline import selection as S
    from tests._split_fixture import make_out_dir

    out = make_out_dir(tmp_path / "v2", arms=("default", "scaled_default", "confstream", "frozen_prefix"),
                       algos=("DenStream", "RepStream", "SOStream", "HPStreamStableLabels"))   # no manifest: undeclared
    calls = ((report.main, ["--out-dir", str(out), "--contrasts"]),
             (F.main, ["equivalence", "--out-dir", str(out), "--n-boot", "20", "--min-denominator", "0"]),
             (S.main, ["--out-dir", str(out), "--lobo", "--lobo-plan-from-runs"]))
    for main, argv in calls:
        with pytest.raises(SystemExit, match="names no declared analysis .* --require-declared was given"):
            main([*argv, "--require-declared"])
    assert not (out / "report").exists()                                     # refused before anything is written
    for main, argv in calls:                                                 # without the flag: read as before
        main(argv)
    assert (out / "report" / "contrasts" / "contrasts.md").exists()
    with pytest.raises(SystemExit, match="--require-declared belongs to --lobo"):
        S.main(["--out-dir", str(out), "--require-declared"])
```


Thêm vào cuối `tests/test_v2_campaign_files.py`:

```python
def test_the_plans_declared_readings_refuse_a_dir_made_before_the_declaration():
    steps = {s["name"]: s for s in B.plan()["steps"]}
    for args in (B.CONTRAST_ARGS, B.EQUIVALENCE_ARGS, B.HELDOUT_CHOICE_ARGS):
        assert args[-1] == "--require-declared"
    for name in ("preflight equivalence", "preflight held-out choice", "preflight e3 contrasts", "full_v2 equivalence",
                 "full_v2 held-out choice", "full_v2 contrasts", "e3 contrasts"):
        assert "--require-declared" in steps[name]["args"], name
```


- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_declared.py tests/test_v2_campaign_files.py -k "require or made_before_the_declaration or names_none" -q`
Expected: ba test mới FAIL (`of_dir` chưa nhận `required`; các lệnh chưa có cờ).

- [ ] **Step 3: `declared.py`**

Trong `conf_pipeline/declared.py`, thay

```python
def of_dir(out_dir: Path, path: Path | None = None) -> dict | None:
    """The declared analysis ``out_dir`` was made under, checked as ``check`` does; None for a dir made
    before any analysis was declared (no campaign manifest, or one that names none), which is read as it
    always was."""
    manifest = Path(out_dir) / CAMPAIGN_MANIFEST
    if not manifest.exists():
        return None
    if not (json.loads(manifest.read_text(encoding="utf-8")).get("config") or {}).get("declared_analysis"):
        return None
    return check(out_dir, path)
```

bằng

```python
def of_dir(out_dir: Path, path: Path | None = None, required: bool = False) -> dict | None:
    """The declared analysis ``out_dir`` was made under, checked as ``check`` does; None for a dir made
    before any analysis was declared (no campaign manifest, or one that names none), which is read as it
    always was. ``required`` (``--require-declared``, which the steps of the run plan pass): such a dir is
    refused instead. Every dir of the plan is made under the declared file, so one that names none is a
    stale or a foreign dir, and reading it "as it always was" would check nothing."""
    manifest = Path(out_dir) / CAMPAIGN_MANIFEST
    named = manifest.exists() and bool(
        (json.loads(manifest.read_text(encoding="utf-8")).get("config") or {}).get("declared_analysis"))
    if not named:
        if required:
            raise SystemExit(f"{out_dir} names no declared analysis (it has no campaign manifest, or one written "
                             "before the analysis was declared) and --require-declared was given: it is not a dir "
                             "of the declared campaigns. Delete it and make it again under the declared file, or "
                             "read it without --require-declared.")
        return None
    return check(out_dir, path)
```


- [ ] **Step 4: Ba dòng lệnh**

Trong `conf_pipeline/report.py`, thêm ngay SAU đoạn

```python
    parser.add_argument("--declared", default=None, help="with --contrasts: the declared analysis (default: the campaigns' file)")
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
    parser.add_argument("--require-declared", action="store_true",
                        help="with --contrasts: refuse a dir that names no declared analysis instead of reading it "
                             "unchecked (the steps of the run plan pass it)")
```


Trong `conf_pipeline/report.py`, thay

```python
            declared = D.of_dir(out_dir, path)
```

bằng

```python
            declared = D.of_dir(out_dir, path, required=args.require_declared)
```


Trong `conf_pipeline/followup.py`, thêm ngay SAU đoạn

```python
    sp.add_argument("--declared", type=Path, default=None, help="the declared analysis (default: the campaigns' file)")
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
    sp.add_argument("--require-declared", action="store_true",
                    help="refuse a dir that names no declared analysis instead of reading it unchecked (the steps "
                         "of the run plan pass it)")
```


Trong `conf_pipeline/followup.py`, thay

```python
            declared = D.of_dir(out, a.declared)
```

bằng

```python
            declared = D.of_dir(out, a.declared, required=a.require_declared)
```


Trong `conf_pipeline/selection.py`, thêm ngay SAU đoạn

```python
    parser.add_argument("--declared", default=None, help="with --lobo: the declared analysis (default: the campaigns' file)")
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
    parser.add_argument("--require-declared", action="store_true",
                        help="with --lobo: refuse a dir that names no declared analysis instead of reading it "
                             "unchecked (the steps of the run plan pass it)")
```


Trong `conf_pipeline/selection.py`, thêm ngay SAU đoạn

```python
                     ("--declared", args.declared is not None),
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
                     ("--require-declared", args.require_declared),
```


Trong `conf_pipeline/selection.py`, thay

```python
            declared = D.of_dir(out_dir, path)
```

bằng

```python
            declared = D.of_dir(out_dir, path, required=args.require_declared)
```


- [ ] **Step 5: Danh sách đối số của kế hoạch chạy**

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                 "--headroom-split", DECLARED["headroom"]["split"]]
```

bằng

```python
                 "--headroom-split", DECLARED["headroom"]["split"], "--require-declared"]
```


Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                    "--min-denominator", str(DECLARED["equivalence"]["min_denominator"]), *LEVEL_ARGS]
```

bằng

```python
                    "--min-denominator", str(DECLARED["equivalence"]["min_denominator"]), *LEVEL_ARGS,
                    "--require-declared"]
```


Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                       "--band", str(_HC["band"])]
```

bằng

```python
                       "--band", str(_HC["band"]), "--require-declared"]
```


Run: `.venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: chỉ `v2_all.json` đổi nội dung (bảy bước có thêm `--require-declared`); mã băm của file khai báo không đổi.

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_declared.py tests/test_v2_campaign_files.py tests/test_conf_report.py tests/test_conf_followup.py tests/test_conf_selection.py tests/test_v2_shown_names.py -q`
Expected: mọi test PASS; không test cũ nào phải sửa.

- [ ] **Step 7: Câu commit gợi ý (không chạy git)**

`feat(prelock): the plan's declared readings refuse a dir that names no declared analysis`

---

### Task 3: Hai pha của kế hoạch chạy và thứ tự trước khi khoá

Pha trước khi khoá (preflight, mốc k-means, mẫu lặp lại) được chạy một lần để tìm lỗi và để đo; sau đó tác giả chốt các giá trị tạm và timeout, sinh lại file, và commit. Commit đó đổi mã, nên mọi thứ pha trước khi khoá đã ghi thuộc mã cũ. Task này làm cho kế hoạch chạy tự xử lý việc đó: nó biết bước nào thuộc pha nào, coi bước của pha trước khi khoá là đã cũ khi mã đổi, đổi tên thư mục cũ rồi chạy lại, đọc lại mốc k-means, và không chạy pha chính khi file khai báo còn giá trị tạm.

**Files:**
- Modify: `conf_pipeline/runall.py` (`PHASES`, `_code`, `undecided`, `set_aside`, `load_plan`, `step_state`, `run_step`, `main`)
- Modify: `conf_pipeline/label_reach.py` (`RESTART`, `dedup_readings`, `written_by`, `set_aside`, `main`)
- Modify: `conf_pipeline/campaigns/build_v2.py` (`FAMILY_CAMPAIGNS`, `PRELOCK_STEPS`, `primary_preflight_name`, `plan`), rồi sinh lại file
- Test: `tests/test_v2_runall.py`, `tests/test_label_reach.py`, `tests/test_v2_campaign_files.py`

**Interfaces:**
- Consumes: `manifest.code_fingerprint`; `campaign.load_manifest` (khoá `code.code_sha256`).
- Produces:
  - `runall.PRELOCK`, `RUN`, `PHASES`; `runall.undecided(plan) -> list[str]`; `runall.set_aside(out_dir, code) -> Path`; cờ `--phase`;
  - `step_state` trả thêm `stale` (và `made_under` cho giai đoạn campaign) với bước của pha `prelock`;
  - mốc của bước lệnh có thêm khoá `code`;
  - `label_reach.RESTART`, `written_by(path)`, `set_aside(path, code)`, cờ `--fresh-on-code-change`;
  - mỗi bước của `v2_all.json` có `phase`; kế hoạch có khoá `declared`; `build_v2.FAMILY_CAMPAIGNS`, `PRELOCK_STEPS`, `primary_preflight_name(campaign)`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_v2_runall.py` (file đã có `_plan`, `_py`, `runall`, `C`, `json`, `Path`, `pytest`):

```python
# --- phases, markers that answer for the code, the placeholder gate (plan 4 of 2026-11-20) ----------------

def _command_plan(tmp_path, steps, **extra):
    plan_path = tmp_path / "plan.json"
    plan_path.write_text(json.dumps({"name": "p", "state_dir": str(tmp_path / "state"), "steps": steps, **extra}))
    return plan_path


def test_a_phase_selects_its_steps_and_an_unknown_phase_is_refused(tmp_path, capsys):
    plan_path = _command_plan(tmp_path, [{"name": "alpha", **_py("pass"), "phase": "prelock"},
                                         {"name": "beta", **_py("pass")}])           # no phase: a run step
    assert runall.main(["--plan", str(plan_path), "--phase", "prelock"]) == 0
    out = capsys.readouterr().out
    assert "alpha" in out and "beta" not in out
    assert runall.main(["--plan", str(plan_path), "--phase", "run"]) == 0
    out = capsys.readouterr().out
    assert "beta" in out and "alpha" not in out
    bad = _command_plan(tmp_path, [{"name": "x", **_py("pass"), "phase": "soon"}])
    with pytest.raises(SystemExit, match="phase must be one of"):
        runall.load_plan(bad)


def test_a_prelock_step_runs_again_once_the_code_has_changed(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    plan_path = _command_plan(tmp_path, [{"name": "alpha", **_py("pass"), "phase": "prelock"},
                                         {"name": "beta", **_py("pass")}])
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    marker = tmp_path / "state" / "done" / "alpha.json"
    assert json.loads(marker.read_text())["code"] == runall._code()
    plan = runall.load_plan(plan_path)
    assert all(runall.step_state(plan, s)["done"] for s in plan["steps"])
    monkeypatch.setattr(runall, "_code", lambda: "other code")                         # the commit that locks the code
    alpha, beta = (runall.step_state(plan, s) for s in plan["steps"])
    assert (alpha["done"], alpha.get("stale"), beta["done"]) == (False, True, True)    # a run step keeps its marker
    capsys.readouterr()
    assert runall.main(["--plan", str(plan_path)]) == 0
    assert "[stale] alpha" in capsys.readouterr().out
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    out = capsys.readouterr().out
    assert "[run ] alpha" in out and "[skip] beta" in out
    assert json.loads(marker.read_text())["code"] == "other code"


def test_no_run_step_is_executed_while_the_declared_analysis_lists_placeholders(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PYTHONHASHSEED", C.PYTHONHASHSEED)
    declared = tmp_path / "declared.json"
    declared.write_text(json.dumps({"schema": 1, "placeholders": ["headroom.gap"], "families": []}))
    plan_path = _command_plan(tmp_path, [{"name": "alpha", **_py("pass"), "phase": "prelock"},
                                         {"name": "beta", **_py("pass")}], declared=str(declared))
    assert runall.undecided(runall.load_plan(plan_path)) == ["headroom.gap"]
    assert runall.main(["--plan", str(plan_path)]) == 0
    assert "1 placeholders of" in capsys.readouterr().out
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 1
    out = capsys.readouterr().out
    assert "[ok  ] alpha" in out and "[STOP] beta" in out and "still lists placeholders (headroom.gap)" in out
    assert not (tmp_path / "state" / "done" / "beta.json").exists()
    declared.write_text(json.dumps({"schema": 1, "placeholders": [], "families": []}))
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0                    # decided: the plan goes on
    assert (tmp_path / "state" / "done" / "beta.json").exists()
    assert runall.undecided({"steps": []}) == []                                        # a plan that names no file


def test_the_dir_of_a_prelock_campaign_stage_made_under_other_code_is_stale_and_set_aside(tmp_path):
    plan_path, cfg = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    for s in raw["steps"]:
        s["phase"] = "prelock"
    plan_path.write_text(json.dumps(raw))
    plan = runall.load_plan(plan_path)
    out = Path(cfg["out_dir"])
    (out / "campaign").mkdir(parents=True)
    (out / "campaign" / "manifest.json").write_text(json.dumps({"code": {"code_sha256": "0123456789abcdef"}}))
    state = runall.step_state(plan, plan["steps"][0])
    assert (state["done"], state["stale"], state["made_under"]) == (False, True, "0123456789abcdef")
    aside = runall.set_aside(out, state["made_under"])
    assert aside.name == "out.stale-01234567" and (aside / "campaign" / "manifest.json").exists() and not out.exists()
    assert "stale" not in runall.step_state(plan, plan["steps"][0])                     # no dir: nothing stale
    out.mkdir()
    assert runall.set_aside(out, "0123456789abcdef").name == "out.stale-01234567-2"     # the name was taken
    (out / "campaign").mkdir(parents=True)
    (out / "campaign" / "manifest.json").write_text(json.dumps({"code": {"code_sha256": "0123456789abcdef"}}))
    plan["steps"][0]["phase"] = "run"
    assert "stale" not in runall.step_state(plan, plan["steps"][0])                     # a run step is never stale
```


```python
def test_executing_a_stale_prelock_campaign_stage_sets_its_dir_aside_first(tmp_path, monkeypatch, capsys):
    plan_path, cfg = _plan(tmp_path)
    raw = json.loads(plan_path.read_text())
    raw["steps"] = [{**raw["steps"][0], "phase": "prelock"}]
    plan_path.write_text(json.dumps(raw))
    out = Path(cfg["out_dir"])
    (out / "campaign").mkdir(parents=True)
    (out / "campaign" / "manifest.json").write_text(json.dumps({"code": {"code_sha256": "0123456789abcdef"}}))
    seen = []
    monkeypatch.setattr(runall, "run_step", lambda plan, step, workers: (seen.append(out.exists()), (True, "stub"))[1])
    assert runall.main(["--plan", str(plan_path), "--execute"]) == 0
    printed = capsys.readouterr().out
    assert "[stale] tiny runs" in printed and "set aside as" in printed
    assert seen == [False]                                              # out of the way before the stage ran
    assert (out.parent / "out.stale-01234567" / "campaign" / "manifest.json").exists()
```


Thêm vào cuối `tests/test_label_reach.py` (file đã có `driver`, `json`):

```python
# --- a file written by other code, a fold that was interrupted (plan 4 of 2026-11-20) --------------------

def test_the_readings_of_an_interrupted_fold_are_cut_at_its_restart_row():
    def reading(fold, window, value):
        return {"kind": "reading", "fold": fold, "window": window, "method": "kmeans", "representation": "raw", "ari": value}

    rows = [reading("a", 1, 0.1), reading("a", 2, 0.2), reading("a", 3, 0.3),          # interrupted: three windows
            reading("b", 1, 0.9),
            {"kind": driver.RESTART, "fold": "a"},
            reading("a", 1, 0.5), reading("a", 2, 0.6), {"kind": "fold", "fold": "a"}]  # read again: two windows
    kept = driver.dedup_readings(rows)
    assert [(r["fold"], r["window"], r["ari"]) for r in kept if r["kind"] == "reading"] == [
        ("b", 1, 0.9), ("a", 1, 0.5), ("a", 2, 0.6)]                                    # window 3 of the first read is gone
    assert [r["kind"] for r in kept if r["kind"] != "reading"] == [driver.RESTART, "fold"]


def test_the_driver_marks_a_fold_it_reads_again_after_an_interruption(tmp_path):
    path = tmp_path / "label_reach.jsonl"
    stale = {"kind": "reading", "fold": "k_drift", "window": 7, "method": "kmeans", "representation": "raw", "ari": 0.0}
    path.write_text(json.dumps(stale) + "\n")                                           # readings, no fold row
    driver.main(["--folds", "k_drift", "--n-samples", "3000", "--out-dir", str(tmp_path)])
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert lines[1] == {"kind": driver.RESTART, "fold": "k_drift"}
    assert {r["window"] for r in driver.read_rows(path) if r["kind"] == "reading"} == {0, 1, 2}   # window 7 is cut


def test_a_file_written_by_other_code_is_set_aside_and_read_again_when_asked(tmp_path, monkeypatch):
    from conf_pipeline import manifest as M

    args = ["--folds", "k_drift", "--n-samples", "3000", "--out-dir", str(tmp_path)]
    path = tmp_path / "label_reach.jsonl"
    monkeypatch.setattr(M, "code_fingerprint", lambda: "aaaaaaaa11112222")
    driver.main(args)
    first = path.read_text()
    assert driver.written_by(path) == {"aaaaaaaa11112222"} and driver.set_aside(path, "aaaaaaaa11112222") is None
    monkeypatch.setattr(M, "code_fingerprint", lambda: "bbbbbbbb33334444")              # the code changed
    driver.main(args)                                                                   # not asked: nothing is read again
    assert path.read_text() == first
    driver.main([*args, "--fresh-on-code-change"])
    assert driver.written_by(path) == {"bbbbbbbb33334444"}
    aside = tmp_path / "label_reach.aaaaaaaa.jsonl"
    assert aside.read_text() == first                                                   # set aside, not deleted
    driver.main([*args, "--fresh-on-code-change"])                                      # same code: nothing happens
    assert sorted(p.name for p in tmp_path.iterdir()) == ["label_reach.aaaaaaaa.jsonl", "label_reach.jsonl"]
    assert driver.written_by(tmp_path / "none.jsonl") == set()
```


Thêm vào cuối `tests/test_v2_campaign_files.py` (file đã có `B`, `DIR`, `runall`):

```python
def test_every_step_has_a_phase_and_the_plan_names_its_declared_analysis():
    plan = B.plan()
    assert plan["declared"] == f"conf_pipeline/campaigns/{B.DECLARED_FILE}"
    assert {s["phase"] for s in plan["steps"]} == {"prelock", "run"}
    prelock = [s["name"] for s in plan["steps"] if s["phase"] == "prelock"]
    assert all(n.startswith(("preflight ", "label reach", "repeat ")) for n in prelock)
    assert not [s["name"] for s in plan["steps"] if s["phase"] == "run" and s["name"].startswith(B.PRELOCK_STEPS)]
    names = [s["name"] for s in plan["steps"]]
    assert max(names.index(n) for n in prelock) < names.index("full_v2 runs")          # the prelock phase comes first
    reach = next(s for s in plan["steps"] if s["name"] == "label reach of the real streams")
    assert reach["args"][-1] == "--fresh-on-code-change"
    assert runall.undecided(runall.load_plan(DIR / "v2_all.json")) == B.DECLARED["placeholders"]


def test_the_declared_reading_is_preflighted_on_every_campaign_a_family_names(monkeypatch):
    assert B.FAMILY_CAMPAIGNS == ("e3_mechanism_v2",) and B.primary_preflight_name("e3_mechanism_v2") == "preflight primary contrasts"
    monkeypatch.setattr(B, "FAMILY_CAMPAIGNS", ("e3_mechanism_v2", "full_v2"))
    assert B.primary_preflight_name("full_v2") == "preflight primary contrasts (full_v2)"
    steps = {s["name"]: s for s in B.plan()["steps"]}
    for campaign in ("e3_mechanism_v2", "full_v2"):
        pre = steps[f"preflight primary contrasts ({campaign})"]
        assert pre["args"] == ["primary", "--out-dir", f"{B.OUT}/_preflight/{campaign}"] and pre["phase"] == "prelock"
        assert steps[f"primary contrasts ({campaign})"]["phase"] == "run"
```


- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_runall.py tests/test_label_reach.py tests/test_v2_campaign_files.py -k "phase or prelock or placeholders or restart or interruption or other_code or family_names" -q`
Expected: mười test mới FAIL.

- [ ] **Step 3: `runall.py`**

Trong `conf_pipeline/runall.py`, thêm ngay TRƯỚC đoạn

```python
``{workers}`` in an argument is replaced by ``--workers``. Running the same command again skips what is
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
A step may name its ``phase``: ``prelock`` for the cheap steps that are run before the code is locked (the
preflight, the reference of the sources, the repeat sample), ``run`` (the default) for the rest; ``--phase``
runs or lists one phase. A prelock step answers for the code it ran under: its marker records the code
fingerprint, and once the code has changed (the commit that locks it) the step is no longer done and runs
again; the out dir of a prelock campaign stage made under other code is set aside (renamed, never deleted)
first. A plan may name its declared analysis (``declared``, a path): while that file lists ``placeholders``,
no ``run`` step is executed.
```


Trong `conf_pipeline/runall.py`, thay

```python
import argparse
import contextlib
import io
```

bằng

```python
import argparse
import contextlib
import functools
import io
```


Trong `conf_pipeline/runall.py`, thêm ngay TRƯỚC đoạn

```python
def merge(base: dict, over: dict) -> dict:
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
#: The phases of a plan; a step without one is a ``run`` step.
PRELOCK, RUN = "prelock", "run"
PHASES: tuple[str, ...] = (PRELOCK, RUN)


@functools.lru_cache(maxsize=1)
def _code() -> str:
    """The fingerprint of the code as it is now (``manifest.code_fingerprint``), computed once per process."""
    from . import manifest

    return manifest.code_fingerprint()


def undecided(plan: dict) -> list[str]:
    """The keys the plan's declared analysis (``plan["declared"]``, a path) still lists under ``placeholders``;
    none for a plan that names no declared file."""
    path = plan.get("declared")
    if not path or not Path(path).exists():
        return []
    return list(json.loads(Path(path).read_text(encoding="utf-8")).get("placeholders") or [])


def set_aside(out_dir: Path, code: str | None) -> Path:
    """Rename ``out_dir`` to ``<name>.stale-<first eight of the code it was made under>`` beside it (a counter
    is added when that name is taken) and return the new path. Nothing is deleted."""
    out_dir = Path(out_dir)
    base = f"{out_dir.name}.stale-{(code or 'unknown')[:8]}"
    target, n = out_dir.with_name(base), 1
    while target.exists():
        n += 1
        target = out_dir.with_name(f"{base}-{n}")
    out_dir.rename(target)
    return target
```


Trong `conf_pipeline/runall.py`, thay

```python
        if "campaign" in s and not Path(s["campaign"]).exists():
            raise SystemExit(f"step {s['name']!r}: no campaign config at {s['campaign']}")
    return plan
```

bằng

```python
        if "campaign" in s and not Path(s["campaign"]).exists():
            raise SystemExit(f"step {s['name']!r}: no campaign config at {s['campaign']}")
        if s.get("phase", RUN) not in PHASES:
            raise SystemExit(f"step {s['name']!r}: phase must be one of {PHASES}")
    return plan
```


Trong `conf_pipeline/runall.py`, thay

```python
    """``{"done": bool, ...}``: a campaign stage with its missing jobs counted, a command with its marker."""
    if "module" in step:
        m = _marker(plan, step)
        return {"kind": "command", "done": m.exists(),
                **({"result": json.loads(m.read_text(encoding="utf-8"))} if m.exists() else {})}
    cfg_path = step_config(plan, step)
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = K.load_config(cfg_path)
        out_dir = Path(cfg["out_dir"])
        missing = K.stage_missing(cfg, out_dir, step["stage"])
        counts = K.stage_counts(cfg, out_dir, step["stage"])
        n_jobs = K.inventory(cfg, out_dir)["n_runnable"] if step["stage"] == "runs" else None
    return {"kind": "campaign", "config": str(cfg_path), "out_dir": str(out_dir), "stage": step["stage"],
            "done": not missing, "n_missing": len(missing), "first_missing": missing[:1], "counts": counts,
            **({"n_jobs": n_jobs} if n_jobs is not None else {})}
```

bằng

```python
    """``{"done": bool, ...}``: a campaign stage with its missing jobs counted, a command with its marker.
    A ``prelock`` step made under other code than the present one is ``stale`` and not done: a command whose
    marker names another code fingerprint (or none), a campaign stage whose dir's manifest does."""
    prelock = step.get("phase", RUN) == PRELOCK
    if "module" in step:
        m = _marker(plan, step)
        result = json.loads(m.read_text(encoding="utf-8")) if m.exists() else None
        stale = bool(prelock and result is not None and result.get("code") != _code())
        return {"kind": "command", "done": result is not None and not stale, **({"stale": True} if stale else {}),
                **({"result": result} if result is not None else {})}
    cfg_path = step_config(plan, step)
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = K.load_config(cfg_path)
        out_dir = Path(cfg["out_dir"])
        missing = K.stage_missing(cfg, out_dir, step["stage"])
        counts = K.stage_counts(cfg, out_dir, step["stage"])
        n_jobs = K.inventory(cfg, out_dir)["n_runnable"] if step["stage"] == "runs" else None
        made = (K.load_manifest(out_dir) or {}).get("code", {}).get("code_sha256") if prelock else None
    stale = bool(prelock and made is not None and made != _code())
    return {"kind": "campaign", "config": str(cfg_path), "out_dir": str(out_dir), "stage": step["stage"],
            "done": not missing and not stale, "n_missing": len(missing), "first_missing": missing[:1], "counts": counts,
            **({"stale": True, "made_under": made} if stale else {}),
            **({"n_jobs": n_jobs} if n_jobs is not None else {})}
```


Trong `conf_pipeline/runall.py`, thay

```python
            m.write_text(json.dumps({"exit": 0, "seconds": took, "finished": time.strftime("%Y-%m-%dT%H:%M:%S")}))
```

bằng

```python
            m.write_text(json.dumps({"exit": 0, "seconds": took, "finished": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                     "code": _code()}))
```


Trong `conf_pipeline/runall.py`, thay

```python
    parser.add_argument("--only", default=None, help="comma-separated step names: run or list these only")
    args = parser.parse_args(argv)
```

bằng

```python
    parser.add_argument("--only", default=None, help="comma-separated step names: run or list these only")
    parser.add_argument("--phase", default=None, choices=PHASES,
                        help="run or list the steps of this phase only (prelock: what is run before the code is locked)")
    args = parser.parse_args(argv)
```


Trong `conf_pipeline/runall.py`, thay

```python
    steps = [s for s in plan["steps"] if only is None or s["name"] in only]
```

bằng

```python
    steps = [s for s in plan["steps"] if (only is None or s["name"] in only)
             and (args.phase is None or s.get("phase", RUN) == args.phase)]
    open_keys = undecided(plan)
```


Trong `conf_pipeline/runall.py`, thay

```python
            print(f"  {i:2d}. [{'done' if st['done'] else 'todo'}] {s['name']}: {what}")
        print("dry run: nothing executed. Hours: python -m conf_pipeline.cost --campaign CONFIG --from MEASURED_DIR")
        return 0
```

bằng

```python
            print(f"  {i:2d}. [{'stale' if st.get('stale') else 'done' if st['done'] else 'todo'}] {s['name']}: {what}")
        if open_keys:
            print(f"{len(open_keys)} placeholders of {plan['declared']} are not decided ({', '.join(open_keys)}): "
                  f"the steps of phase {RUN} are refused until that list is empty")
        print("dry run: nothing executed. Hours: python -m conf_pipeline.cost --campaign CONFIG --from MEASURED_DIR")
        return 0
```


Trong `conf_pipeline/runall.py`, thêm ngay TRƯỚC đoạn

```python
        print(f"[run ] {s['name']}", flush=True)
        passed, note = run_step(plan, s, args.workers)
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
        if s.get("phase", RUN) == RUN and open_keys:
            print(f"[STOP] {s['name']}: the declared analysis {plan['declared']} still lists placeholders "
                  f"({', '.join(open_keys)}); decide them, regenerate the campaign files, and run again. Only the "
                  f"steps of phase {PRELOCK} run before that.")
            return 1
        if state.get("stale") and state["kind"] == "campaign":
            aside = set_aside(Path(state["out_dir"]), state.get("made_under"))
            print(f"[stale] {s['name']}: {state['out_dir']} was made under other code and is set aside as {aside}")
```


- [ ] **Step 4: `label_reach.py`**

Trong `conf_pipeline/label_reach.py`, thay

```python
def dedup_readings(rows: list[dict]) -> list[dict]:
    """``rows`` with, of several ``reading`` rows of one (fold, window, method, representation), only the last
    (a resumed write repeats the readings of the fold it was interrupted in); every other row unchanged, the
    order of the rows kept."""
    def key(r):
        return r.get("fold"), int(r["window"]), r.get("method"), r.get("representation")

    last = {key(r): i for i, r in enumerate(rows) if _is_reading(r)}
    return [r for i, r in enumerate(rows) if not _is_reading(r) or last[key(r)] == i]
```

bằng

```python
#: The row written before a fold that was interrupted is read again: its earlier readings no longer count.
RESTART = "restart"


def dedup_readings(rows: list[dict]) -> list[dict]:
    """``rows`` with, of several ``reading`` rows of one (fold, window, method, representation), only the last
    (a resumed write repeats the readings of the fold it was interrupted in), and without the readings of a
    fold that precede its last ``RESTART`` row (an interrupted read may have been made under another request:
    another window length gives other windows, which the last-wins rule would leave in place); every other row
    unchanged, the order of the rows kept."""
    def key(r):
        return r.get("fold"), int(r["window"]), r.get("method"), r.get("representation")

    cut = {r.get("fold"): i for i, r in enumerate(rows) if r.get("kind") == RESTART}
    live = [(i, r) for i, r in enumerate(rows) if not _is_reading(r) or i > cut.get(r.get("fold"), -1)]
    last = {key(r): i for i, r in live if _is_reading(r)}
    return [r for i, r in live if not _is_reading(r) or last[key(r)] == i]
```


Trong `conf_pipeline/label_reach.py`, thêm ngay TRƯỚC đoạn

```python
def protocol_problems(path: Path, folds: list[str], **request) -> list[str]:
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
def written_by(path: Path) -> set:
    """The ``code_sha256`` of the fold rows of ``path`` (None for a row that records none); empty for no file."""
    if not Path(path).exists():
        return set()
    return {r.get("code_sha256") for r in C.read_jsonl(path) if r.get("kind") == "fold"}


def set_aside(path: Path, code: str) -> Path | None:
    """Rename a file of which some fold row was written by other code than ``code`` (or records none) to
    ``label_reach.<first eight of that code>.jsonl`` beside it (a counter is added when the name is taken), so
    that every stream is read again by the code that asks; the new path, or None when the file is absent, holds
    no finished fold, or was all written by ``code``. Nothing is deleted."""
    path = Path(path)
    other = sorted(str(c) for c in written_by(path) if c != code)
    if not other:
        return None
    base = f"{path.stem}.{other[0][:8]}"
    target, n = path.with_name(f"{base}{path.suffix}"), 1
    while target.exists():
        n += 1
        target = path.with_name(f"{base}-{n}{path.suffix}")
    path.rename(target)
    return target
```


Trong `conf_pipeline/label_reach.py`, thay

```python
    parser.add_argument("--force", action="store_true", help="override a lock left by a dead process")
    args = parser.parse_args(argv)
```

bằng

```python
    parser.add_argument("--force", action="store_true", help="override a lock left by a dead process")
    parser.add_argument("--fresh-on-code-change", action="store_true",
                        help="a file written by other code than the present one is set aside (renamed) and every "
                             "stream is read again, so that the file carries the code of the runs made after it")
    args = parser.parse_args(argv)
```


Trong `conf_pipeline/label_reach.py`, thay

```python
    with C.JsonlLock(path, force=args.force):
        problems = protocol_problems(path, _csv(args.folds), **request)
```

bằng

```python
    with C.JsonlLock(path, force=args.force):
        if args.fresh_on_code_change:
            aside = set_aside(path, manifest.code_fingerprint())
            if aside is not None:
                print(f"{path} was written by other code: set aside as {aside}, every stream is read again")
        problems = protocol_problems(path, _csv(args.folds), **request)
```


Trong `conf_pipeline/label_reach.py`, thêm ngay SAU đoạn

```python
        todo = [f for f in _csv(args.folds) if f not in done_folds(path)]
        print(f"{len(todo)} folds to read ({path})")
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
        begun = {r.get("fold") for r in C.read_jsonl(path) if _is_reading(r)} if path.exists() else set()
        for fold in todo:               # an interrupted fold is read again whole: its earlier readings are cut
            if fold in begun:
                C.append_jsonl(path, {"kind": RESTART, "fold": fold})
```


- [ ] **Step 5: `build_v2.py`**

Trong `conf_pipeline/campaigns/build_v2.py`, thêm ngay TRƯỚC đoạn

```python
def plan() -> dict:
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
#: The campaigns a declared family names, in the order of the declaration: each gets the declared reading once
#: on its miniature (preflight) and once on its runs.
FAMILY_CAMPAIGNS = tuple(dict.fromkeys(fam["campaign"] for fam in DECLARED["families"]))
#: A step whose name starts with one of these belongs to the phase run before the code is locked (runall.PRELOCK):
#: the preflight, the reference of the sources, the repeat sample and its check.
PRELOCK_STEPS = ("preflight ", "label reach", "repeat ")


def primary_preflight_name(campaign: str) -> str:
    """The name of the preflight step of the declared reading on ``campaign``'s miniature: the plain name while
    the families name one campaign, the campaign's name added when they name several (a step's name is its own)."""
    return ("preflight primary contrasts" if len(FAMILY_CAMPAIGNS) == 1
            else f"preflight primary contrasts ({campaign})")
```


Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        if name == "e3_mechanism_v2":
            # blocking: the declared reading runs once on the miniature before the lock, so that a crash of it
            # is found now; the miniature's dir is named after its campaign, which is how the reading matches
            # the family (readings_declared.families_of)
            steps.append({"name": "preflight primary contrasts", "module": "conf_pipeline.readings_declared",
                          "args": ["primary", "--out-dir", f"{OUT}/_preflight/e3_mechanism_v2"]})
```

bằng

```python
        if name in FAMILY_CAMPAIGNS:
            # blocking: the declared reading runs once on the miniature of every campaign a declared family names,
            # before the lock, so that a crash of it is found now; the miniature's dir is named after its
            # campaign, which is how the reading matches the family (readings_declared.families_of)
            steps.append({"name": primary_preflight_name(name), "module": "conf_pipeline.readings_declared",
                          "args": ["primary", "--out-dir", f"{OUT}/_preflight/{name}"]})
        if name == "e3_mechanism_v2":
```


Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                  "--out-dir", f"{OUT}/full_v2", "--workers", "{workers}"]},
```

bằng

```python
                  "--out-dir", f"{OUT}/full_v2", "--workers", "{workers}", "--fresh-on-code-change"]},
```


Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    for campaign_name in dict.fromkeys(fam["campaign"] for fam in DECLARED["families"]):
```

bằng

```python
    for campaign_name in FAMILY_CAMPAIGNS:
```


Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    return {"name": "v2_all", "state_dir": f"{OUT}/_runall/v2_all", "steps": steps}
```

bằng

```python
    for step in steps:
        step["phase"] = "prelock" if step["name"].startswith(PRELOCK_STEPS) else "run"
    return {"name": "v2_all", "state_dir": f"{OUT}/_runall/v2_all",
            "declared": f"conf_pipeline/campaigns/{DECLARED_FILE}", "steps": steps}
```


Run: `.venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: `v2_all.json` đổi (mỗi bước có `phase`, kế hoạch có `declared`, bước đọc mốc k-means có thêm cờ); số bước vẫn là 70.

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_runall.py tests/test_label_reach.py tests/test_v2_campaign_files.py tests/test_v2_readings_declared.py tests/test_v2_release.py -q`
Expected: mọi test PASS; không test cũ nào phải sửa.

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --phase prelock | tail -3`
Expected: 23 bước của pha `prelock`; một dòng nói các giá trị tạm chưa chốt và các bước của pha `run` bị từ chối cho tới khi danh sách rỗng.

- [ ] **Step 7: Câu commit gợi ý (không chạy git)**

`feat(prelock): two phases in the run plan; what the prelock phase made under other code is set aside and made again; no run step while placeholders remain`

---

### Task 4: Bước chạy thử đi qua ba chỗ còn bỏ sót

Lượt rà toàn bộ của kế hoạch 3b chỉ ra ba đoạn mã mà bước chạy thử không chạm tới, và đã chạy tay cả ba không lỗi. Task này đưa chúng vào bước chạy thử.

**Files:**
- Modify: `conf_pipeline/campaigns/build_v2.py` (`PREFLIGHT_FOLDS_E3`, `preflight_override`, `VARIANT_CAMPAIGNS`, `plan`), rồi sinh lại file
- Test: `tests/test_v2_campaign_files.py`

**Interfaces:**
- Produces: `build_v2.PREFLIGHT_FOLDS_E3`; ba bước `preflight <campaign> beside full_v2` thay cho bước `preflight variant beside base`; bước `preflight static reference (declared path)`; hằng `VARIANT_PREFLIGHT` bị bỏ. Kế hoạch chạy có 73 bước.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_v2_campaign_files.py` (file đã có `B`, `C`):

```python
def test_the_preflight_reaches_the_block_interval_every_variant_miniature_and_the_declared_reference_path():
    plan = B.plan()
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    e3 = steps["preflight e3_mechanism_v2 runs"]["override"]
    assert e3["folds"] == ["covtype", "scale_drift", "k_drift"]                  # three source blocks
    assert len({C.source_block(f) for f in e3["folds"]}) == 3
    assert steps["preflight full_v2 runs"]["override"]["folds"] == ["covtype", "covtype_raw", "scale_drift", "scale_drift_std"]
    declared = steps["preflight static reference (declared path)"]
    assert declared["args"] == ["reference", "--out-dir", f"{B.OUT}/_preflight/full_v2"]     # as the real step runs it
    assert declared.get("blocking", True) is True and declared["phase"] == "prelock"
    assert names.index("preflight static reference on blocks") + 1 == names.index(declared["name"])
    assert steps["static reference on blocks"]["args"][0] == declared["args"][0]
    assert not hasattr(B, "VARIANT_PREFLIGHT")
```


- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_campaign_files.py -k "declared_reference_path" -q`
Expected: FAIL (bản thu nhỏ của `e3_mechanism_v2` mới có hai luồng).

- [ ] **Step 3: `build_v2.py`**

Trong `conf_pipeline/campaigns/build_v2.py`, thêm ngay SAU đoạn

```python
PREFLIGHT_FOLDS = ("covtype", "covtype_raw", "scale_drift", "scale_drift_std")
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
#: The mechanism miniature reads one stream more: the interval of the declared headroom reading redraws source
#: blocks and needs three of them (analysis_support.crossfit_groups), where the two streams above give two.
PREFLIGHT_FOLDS_E3 = (*PREFLIGHT_FOLDS, "k_drift")
```


Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
    folds = [f for f in cfg["folds"] if f in PREFLIGHT_FOLDS] or cfg["folds"][:2]
```

bằng

```python
    wanted = PREFLIGHT_FOLDS_E3 if name == "e3_mechanism_v2" else PREFLIGHT_FOLDS
    folds = [f for f in cfg["folds"] if f in wanted] or cfg["folds"][:2]
```


Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
#: The campaigns that rerun part of full_v2 with one constructor value pinned (review point 9), and the one
#: whose miniature the reader of a variant dir is run on before the lock (it has an online arm).
VARIANT_CAMPAIGNS = ("fidelity_v2_birch_global5", "fidelity_v2_birch_global20", "fidelity_v2_hpstream_init2000")
VARIANT_PREFLIGHT = "fidelity_v2_hpstream_init2000"
```

bằng

```python
#: The campaigns that rerun part of full_v2 with one constructor value pinned (review point 9). The reader of a
#: variant dir is run on the miniature of each before the lock: two hold a fixed arm of a deterministic algorithm
#: (a run without a seed), one an online arm, and the pairing keys of the two kinds differ.
VARIANT_CAMPAIGNS = ("fidelity_v2_birch_global5", "fidelity_v2_birch_global20", "fidelity_v2_hpstream_init2000")
```


Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
        if name == VARIANT_PREFLIGHT:
            # blocking: the reader of a variant dir runs once on a miniature beside full_v2's (made above)
            steps.append({"name": "preflight variant beside base", "module": "conf_pipeline.readings_v2",
                          "args": variant_args(f"{OUT}/_preflight/full_v2", f"{OUT}/_preflight/{name}")})
```

bằng

```python
        if name in VARIANT_CAMPAIGNS:
            # blocking: the reader of a variant dir runs once on each miniature beside full_v2's (made above)
            steps.append({"name": f"preflight {name} beside full_v2", "module": "conf_pipeline.readings_v2",
                          "args": variant_args(f"{OUT}/_preflight/full_v2", f"{OUT}/_preflight/{name}")})
```


Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                      {"name": "preflight static reference on blocks", "module": "conf_pipeline.readings_declared",
                       "args": ["reference", "--out-dir", mini, *PREFLIGHT_REFERENCE_ARGS]}]
```

bằng

```python
                      {"name": "preflight static reference on blocks", "module": "conf_pipeline.readings_declared",
                       "args": ["reference", "--out-dir", mini, *PREFLIGHT_REFERENCE_ARGS]},
                      # the same reading as the real step runs it: the check against the declared file, the
                      # declared values (under which the miniature's region is too short for any block)
                      {"name": "preflight static reference (declared path)", "module": "conf_pipeline.readings_declared",
                       "args": ["reference", "--out-dir", mini]}]
```


Run: `.venv/bin/python -m conf_pipeline.campaigns.build_v2`

- [ ] **Step 4: Ba phép kiểm cũ đổi theo các bước mới**

Trong `tests/test_v2_campaign_files.py`:

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert [s["name"] for s in pre if "campaign" not in s] == [
        "preflight equivalence", "preflight held-out choice", "preflight static reference on blocks",
        "preflight primary contrasts", "preflight e3 contrasts", "preflight variant beside base"]
```

bằng

```python
    assert [s["name"] for s in pre if "campaign" not in s] == [
        "preflight equivalence", "preflight held-out choice", "preflight static reference on blocks",
        "preflight static reference (declared path)", "preflight primary contrasts", "preflight e3 contrasts",
        "preflight fidelity_v2_birch_global5 beside full_v2", "preflight fidelity_v2_birch_global20 beside full_v2",
        "preflight fidelity_v2_hpstream_init2000 beside full_v2"]
```


Chỗ thay sau đây xuất hiện HAI lần trong file; thay cả hai:

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert len(plan["steps"]) == 70
```

bằng

```python
    assert len(plan["steps"]) == 73
```


Trong `tests/test_v2_campaign_files.py`, thay

```python
    pv = steps["preflight variant beside base"]
    assert pv.get("blocking", True) is True
    assert pv["args"][:5] == ["variant", "--base", f"{B.OUT}/_preflight/full_v2", "--variant",
                              f"{B.OUT}/_preflight/{B.VARIANT_PREFLIGHT}"]
    assert names.index(f"preflight {B.VARIANT_PREFLIGHT} runs") < names.index(pv["name"]) < names.index("full_v2 runs")
    assert names.index("preflight full_v2 oracle") < names.index(pv["name"])
    assert set(B.VARIANT_CAMPAIGNS) <= set(B.campaigns()) and B.VARIANT_PREFLIGHT in B.VARIANT_CAMPAIGNS
```

bằng

```python
    for name in B.VARIANT_CAMPAIGNS:                    # the reader runs on the miniature of each, blocking
        pv = steps[f"preflight {name} beside full_v2"]
        assert pv.get("blocking", True) is True and pv["phase"] == "prelock"
        assert pv["args"][:5] == ["variant", "--base", f"{B.OUT}/_preflight/full_v2", "--variant",
                                  f"{B.OUT}/_preflight/{name}"]
        assert names.index(f"preflight {name} runs") < names.index(pv["name"]) < names.index("full_v2 runs")
        assert names.index("preflight full_v2 oracle") < names.index(pv["name"])
    assert set(B.VARIANT_CAMPAIGNS) <= set(B.campaigns())
```


- [ ] **Step 5: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_campaign_files.py tests/test_v2_runall.py -q`
Expected: mọi test PASS.

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json | grep -c "preflight"`
Expected: `21` (12 giai đoạn campaign thu nhỏ và chín phép đọc chạy thử); kế hoạch có 73 bước.

- [ ] **Step 6: Câu commit gợi ý (không chạy git)**

`feat(prelock): the preflight reaches the interval over source blocks, every variant miniature and the declared path of the reference reading`

---

### Task 5: Câu chữ, tên giá trị tạm và runbook

Bốn chỗ chữ mà lượt rà lại của kế hoạch 3 để lại, danh sách giá trị tạm ghi tên từng giá trị, và runbook viết lại theo trạng thái sau năm task.

**Files:**
- Modify: `conf_pipeline/campaigns/build_v2.py` (`DECLARED["placeholders"]`), rồi sinh lại file
- Modify: `conf_pipeline/followup.py` (`cmd_figure`)
- Modify: `conf_pipeline/report.py` (`contrast_tables`, `write_contrasts`)
- Modify: `docs/FULL_RUN_V2.md` (mục 2, 3, 6, 7)
- Test: `tests/test_v2_campaign_files.py`, `tests/test_conf_report.py`, `tests/test_conf_followup.py`

**Interfaces:**
- Produces: `DECLARED["placeholders"]` ghi `headroom.gap`, `headroom.ceiling`, `headroom.split`, `static_reference.block_windows`, `static_reference.min_blocks_per_half` thay cho `headroom` và `static_reference`. Không hàm nào đổi chữ ký.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_v2_campaign_files.py`:

```python
def test_the_placeholders_name_the_values_still_to_decide_not_the_keys_that_hold_them():
    names = B.DECLARED["placeholders"]
    assert {"headroom.gap", "headroom.ceiling", "headroom.split", "static_reference.block_windows",
            "static_reference.min_blocks_per_half"} <= set(names)
    assert not {"headroom", "static_reference", "headroom.anchor", "headroom.metric", "static_reference.from_window",
                "static_reference.folds", "static_reference.arms"} & set(names)
    assert json.loads((DIR / B.DECLARED_FILE).read_text(encoding="utf-8"))["placeholders"] == names
```


Thêm vào cuối `tests/test_conf_report.py` (file đã có `_headroom_dir`, `RULE`, `report`, `pd`, `pytest`):

```python
def test_a_headroom_summary_that_lost_the_arms_of_its_ceiling_check_is_an_error_not_the_word_none(tmp_path, monkeypatch):
    out = _headroom_dir(tmp_path)
    tables = report.contrast_tables(out, n_boot=20, headroom={**RULE, "split": "none"})
    assert tables["headroom"].attrs["ceiling_arms"] == ["confstream", "frozen_ensemble", "frozen_prefix"]
    rebuilt = pd.DataFrame(tables["headroom"].to_dict("records"), columns=tables["headroom"].columns)   # no attrs
    monkeypatch.setattr(report, "contrast_tables", lambda *a, **k: {**tables, "headroom": rebuilt})
    with pytest.raises(RuntimeError, match="lost the arms of its ceiling check"):
        report.write_contrasts(out, rep_dir=tmp_path / "rep", headroom={**RULE, "split": "none"})
```


Thêm vào cuối `tests/test_conf_followup.py` (file đã có `_figure_dir`, `F`, `C`):

```python
def test_the_figure_names_the_eight_in_the_protocols_order_when_one_runs_under_its_label_variant(tmp_path):
    """The v2 layout: the eight algorithms of the protocol, HPStream under the class HPStreamStableLabels."""
    eight = [("HPStreamStableLabels" if a == "HPStream" else a) for a in C.ALGOS]
    out = _figure_dir(tmp_path / "v2", {a: 0.0 for a in eight})
    F.cmd_figure(out, out / "paper")                               # the function: the names are the classes'
    md = (out / "report" / "followup" / "figure" / "figure.md").read_text(encoding="utf-8")
    assert f"then per window the mean over the eight protocol algorithms ({', '.join(eight)}) of each arm" in md
    assert "of the eight protocol algorithms that this dir holds" not in md
```


- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_campaign_files.py tests/test_conf_report.py tests/test_conf_followup.py -k "still_to_decide or lost_the_arms or protocols_order" -q`
Expected: ba test mới FAIL.

- [ ] **Step 3: Sửa mã**

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
"replicates.level", "informative_source", "headroom", "static_reference", "heldout_choice",
                     "axis_rule"],
```

bằng

```python
"replicates.level", "informative_source", "headroom.gap", "headroom.ceiling", "headroom.split",
                     "static_reference.block_windows", "static_reference.min_blocks_per_half", "heldout_choice",
                     "axis_rule"],
```


Trong `conf_pipeline/followup.py`, thay

```python
    which = (f"the eight protocol algorithms ({', '.join(C.ALGOS)})" if averaged == list(C.ALGOS) else
             f"the {len(averaged)} of the eight protocol algorithms that this dir holds "
             f"({', '.join(averaged) or 'none'})")
```

bằng

```python
    # listed in the protocol's order, a label variant at its reference's place (it is printed under that name)
    place = {a: i for i, a in enumerate(C.ALGOS)}
    listed = sorted(averaged, key=lambda a: place.get(C.LABEL_VARIANTS.get(a, a), len(place)))
    which = (f"the eight protocol algorithms ({', '.join(listed)})" if len(listed) == len(C.ALGOS) else
             f"the {len(listed)} of the eight protocol algorithms that this dir holds "
             f"({', '.join(listed) or 'none'})")
```


Trong `conf_pipeline/report.py`, thay

```python
                        "readings are pooled. No replicate is read on a cell it helped to choose. But a cell that "
                        "only one half let in is read on the other half alone, the half that kept it out, so not "
                        "every replicate of an eligible cell is read and the pooled mean of the subset reads low: "
                        "the reading is conservative, not unbiased",
```

bằng

```python
                        "readings are pooled. No replicate is read on a cell it helped to choose. But a cell that "
                        "only one half let in is read on the other half alone, the half that kept it out (or on "
                        "nothing, when that half holds no replicate of it), so not every replicate of an eligible "
                        "cell is read. On the contrast the cells are chosen by, the pooled mean of the subset then "
                        "reads low: there the reading is conservative, not unbiased; on another contrast it can "
                        "move either way",
```


Trong `conf_pipeline/report.py`, thay

```python
                      f"half ({int(every['n_eligible_every_half'])} by both) and {int(every['n_read'])} are read; ")
```

bằng

```python
                      f"half ({int(every['n_eligible_every_half'])} by both) and {int(every['n_read'])} are read "
                      "by at least one contrast; ")
```


Trong `conf_pipeline/report.py`, thay

```python
            counts = (f" Of {int(every['n_cells'])} cells, {int(every['n_eligible'])} have headroom and "
                      f"{int(every['n_read'])} are read; ")
```

bằng

```python
            counts = (f" Of {int(every['n_cells'])} cells, {int(every['n_eligible'])} have headroom and "
                      f"{int(every['n_read'])} are read by at least one contrast; ")
```


Trong `conf_pipeline/report.py`, thay

```python
    ``headroom`` (``{"gap", "ceiling", "split"}``): every contrast is also read on the cells that have headroom
```

bằng

```python
    ``headroom`` (``{"gap", "ceiling", "split"}``): every contrast but ``scaled_default-default`` is also read on the cells that have headroom
```


Trong `conf_pipeline/report.py`, thay

```python
        top_arms = ", ".join(hs.attrs.get("ceiling_arms", [])) or "none"
```

bằng

```python
        if "ceiling_arms" not in hs.attrs:      # contrast_tables sets it on this very frame: a copy lost it
            raise RuntimeError("the headroom summary lost the arms of its ceiling check (DataFrame.attrs)")
        top_arms = ", ".join(hs.attrs["ceiling_arms"]) or "none"
```


Run: `.venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: `declared_v2.json` và mọi file campaign được ghi lại (mã băm của file khai báo đổi).

- [ ] **Step 4: Năm phép kiểm cũ đổi theo câu chữ và tên mới**

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert h["split"] in AS.HEADROOM_SPLITS and "headroom" in B.DECLARED["placeholders"]
```

bằng

```python
    assert h["split"] in AS.HEADROOM_SPLITS and "headroom.split" in B.DECLARED["placeholders"]
```


Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert rule["from_window"] == 22 and rule["folds"] == B.REAL and "static_reference" in B.DECLARED["placeholders"]
```

bằng

```python
    assert rule["from_window"] == 22 and rule["folds"] == B.REAL
    assert "static_reference.block_windows" in B.DECLARED["placeholders"]
```


Trong `tests/test_conf_report.py`, thay

```python
    assert "Of 4 cells, 3 are let in by at least one half (1 by both) and 2 are read; 1 are out for the gap and " \
           "0 for the ceiling." in md
```

bằng

```python
    assert "Of 4 cells, 3 are let in by at least one half (1 by both) and 2 are read by at least one contrast; " \
           "1 are out for the gap and 0 for the ceiling." in md
    assert "or on nothing, when that half holds no replicate of it" in md and "move either way" in md
```


Trong `tests/test_conf_report.py`, thay

```python
    assert "Of 4 cells, 3 have headroom and 3 are read; 1 are out for the gap and 0 for the ceiling." in md
```

bằng

```python
    assert "Of 4 cells, 3 have headroom and 3 are read by at least one contrast; 1 are out for the gap and " \
           "0 for the ceiling." in md
```


Trong `tests/test_conf_followup.py`, thay

```python
    assert "the mean over the 4 of the eight protocol algorithms that this dir holds " \
           "(DenStream, RepStream, SOStream, HPStream) of each arm" in md
```

bằng

```python
    assert "the mean over the 4 of the eight protocol algorithms that this dir holds " \
           "(DenStream, HPStream, RepStream, SOStream) of each arm" in md          # in the protocol's order
```


- [ ] **Step 5: Runbook**

Trong `docs/FULL_RUN_V2.md`:

(a) Mục 2: thay toàn bộ đoạn từ câu bắt đầu bằng "In 64 bước" tới hết câu "(Lệnh này ghi các config dẫn xuất vào `conf_pipeline/out/_runall/v2_all/configs/`.)" bằng:

> In 73 bước, mỗi bước thuộc một trong hai pha. Pha `prelock` có 26 bước: 12 giai đoạn của các campaign thu nhỏ (preflight), chín phép đọc chạy thử trên các bản thu nhỏ đó, hai bước đọc mốc k-means của các luồng thật, và mẫu lặp lại (hai lần chạy và một phép so). Pha `run` có 47 bước: 18 giai đoạn campaign, hai phép kiểm trên chính lần chạy của `full_v2`, 16 phép đọc, 10 bước báo cáo và gói phát hành. Lệnh in bước nào đã xong, bước nào đã cũ (`stale`: một bước của pha `prelock` được làm dưới mã khác với mã hiện tại) và số job của từng giai đoạn; nó không chạy gì. `--phase prelock` hoặc `--phase run` chỉ liệt kê một pha.
>
> Chín phép đọc chạy thử đều chặn, để phép đọc hỏng hay bị từ chối thì lộ ra trước khi khoá. Trên bản thu nhỏ của `full_v2`: phép đọc tương đương, phép chọn trên khối nguồn giữ riêng, và phép đọc static reference theo khối hai lần (một lần với khối một cửa sổ để phần chọn thật sự chạy, một lần đúng như bước thật để đi qua phép kiểm với file khai báo). Trên bản thu nhỏ của `e3_mechanism_v2`: các so sánh chính đã khai báo và báo cáo so sánh. Trên bản thu nhỏ của cả ba campaign `fidelity_v2_*`: bộ đọc thư mục biến thể. Các bước kiểm giá trị với file khai báo nhận đúng danh sách đối số của bước thật, kể cả `--require-declared`: một thư mục không mang file khai báo bị từ chối, không được đọc mà không kiểm gì.
> (Lệnh này ghi các config dẫn xuất vào `conf_pipeline/out/_runall/v2_all/configs/`.)

(b) Mục 3: thay toàn bộ mục, từ dòng `## 3. Chạy` tới ngay trước dòng `## 4. Hai quy tắc của campaign cần biết trước`, bằng:

> ## 3. Chạy
>
> Thứ tự gồm bốn việc. Việc 1 và 2 làm trước khi khoá mã, việc 3 và 4 làm sau đó.
>
> **Việc 1: chạy pha `prelock`** (vài chục phút):
>
>     PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers N --execute --phase prelock
>
> - Preflight chạy mọi campaign ở dạng thu nhỏ (3 000 điểm, cửa sổ 300, một seed) và đòi mọi job thành công. Bản thu nhỏ của `e3_mechanism_v2` chạy hai seed (101 và 102) trên ba luồng: báo cáo so sánh của nó lọc các ô trên một nửa số seed rồi đọc trên nửa còn lại, và khoảng tin cậy của nó cần ba khối nguồn.
> - `repeat check` dừng nếu hai lần chạy của mẫu 12 job không khớp tuyệt đối.
> - Bảng mốc k-means theo khối nguồn nằm ở `conf_pipeline/out/full_v2/report/exploratory/sources/sources.md`.
>
> **Việc 2: chốt các giá trị còn tạm, rồi khoá.** Từ kết quả của việc 1:
>
> - đặt `timeout_s` trong `build_v2.OPERATIONAL` theo giờ đo được (`python -m conf_pipeline.cost`; hiện là 48 giờ, giá trị tạm);
> - quyết định mọi giá trị còn liệt kê trong `placeholders` của `conf_pipeline/campaigns/declared_v2.json`: sửa giá trị trong `build_v2.DECLARED` và làm rỗng danh sách `placeholders`. Ngưỡng `informative_source.min_ari` được chốt từ bảng mốc k-means, vì bảng đó không dùng kết quả của thủ tục nào;
> - chạy `python -m conf_pipeline.campaigns.build_v2`, rồi commit. **Từ đây không sửa code nữa** (xem mục 4).
>
> Chừng nào danh sách `placeholders` chưa rỗng, lệnh `--execute` dừng ở bước đầu tiên của pha `run` và in ra các giá trị còn thiếu; chỉ pha `prelock` chạy được.
>
> **Việc 3: pha `prelock` được làm lại dưới mã đã khoá.** Commit ở việc 2 sửa `build_v2.py`, tức là đổi dấu vân tay của mã, nên mọi thứ pha `prelock` đã ghi đều thuộc mã cũ. Không cần xoá gì bằng tay: lệnh ở việc 4 tự làm ba điều sau, và không xoá file nào.
>
> - Bước lệnh của pha `prelock` có mốc ghi dấu vân tay của mã cũ thì được coi là chưa xong và chạy lại.
> - Thư mục của một campaign thu nhỏ hoặc của mẫu lặp lại được tạo dưới mã cũ thì được đổi tên thành `<tên>.stale-<tám ký tự đầu của dấu vân tay cũ>`, rồi campaign chạy lại từ đầu trong thư mục mới. Thư mục `conf_pipeline/out/_preflight/` có từ ngày 12/11/2026 cũng được xử lý như vậy.
> - File `conf_pipeline/out/full_v2/label_reach.jsonl` do mã cũ ghi được đổi tên thành `label_reach.<tám ký tự>.jsonl` và cả 13 luồng được đọc lại, để file mốc mang đúng mã của các lần chạy sau nó. Bước này gọi `label_reach` với `--fresh-on-code-change`; nó vẫn từ chối chạy tiếp một file đã đọc dưới `h`, giới hạn điểm hay cách chuẩn hoá khác.
>
> **Việc 4: chạy toàn bộ**, một lệnh:
>
>     PYTHONHASHSEED=0 python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json --workers N --execute
>
> Lệnh làm lại pha `prelock` như việc 3 mô tả, rồi tới pha `run`: `full_v2` giai đoạn chạy arm; hai phép kiểm trên chính lần chạy (thứ tự challenger, danh tính cụm); sweep; chạy lại reference; rồi các campaign kèm theo, các phép đọc, các báo cáo và gói phát hành.
>
> - Dừng giữa chừng: chạy lại đúng lệnh trên. Bước và job đã xong được bỏ qua.
> - Mỗi giai đoạn in số job theo trạng thái (`ok 5800, timeout 60`). Giai đoạn không có job nào thành công thì dừng cả đợt.
> - Tiến độ: `--status` (JSON), hoặc `python -m conf_pipeline.campaign --config X.json --stage S --status`.
> - Nhật ký các bước: `conf_pipeline/out/_runall/v2_all/runall.jsonl`.

(c) Mục 6, gạch đầu dòng của `readings_declared reference`: thêm vào cuối gạch đầu dòng đó:

> Bảng `reference.csv` còn có cột `selection_cost`: số đọc của chính lượt quét, trên các khối dùng để đọc, cho cấu hình mà static reference đang có, trừ đi số đọc của cấu hình được chọn theo khối. Cả hai số lấy từ các lần chạy của lượt quét trên cùng cửa sổ, nên hiệu này không lẫn chênh lệch giữa lần chạy lại và lần chạy của lượt quét; nó bằng 0 ở những ô mà hai cách chọn cùng một cấu hình, và `selection.csv` lấy trung bình của nó theo nhóm luồng.

(d) Mục 7: trong đoạn bắt đầu bằng "Mỗi so sánh còn được đọc trên tập con `headroom`", thay mấy chữ đầu "Mỗi so sánh còn được đọc" bằng "Mỗi so sánh, trừ `scaled_default-default`, còn được đọc".

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_campaign_files.py tests/test_conf_report.py tests/test_conf_followup.py tests/test_v2_declared.py tests/test_v2_readings_declared.py tests/test_v2_runall.py tests/test_label_reach.py tests/test_v2_shown_names.py tests/test_v2_readings.py -q`
Expected: mọi test PASS (309 test trên bản mẫu).

- [ ] **Step 7: Cả bộ test và kế hoạch chạy**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q -p no:cacheprovider` (khoảng mười phút; nếu công cụ chạy lệnh giới hạn mười phút cho lệnh tiền cảnh thì chạy một lần ở chế độ nền của công cụ với `timeout 2400` và đọc kết quả khi nó báo xong, không dùng vòng chờ)
Expected: không test nào FAIL; số test qua lớn hơn 2 524.

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json | tail -3`
Expected: bước 73 là `release`; một dòng nói các giá trị tạm chưa chốt.

- [ ] **Step 8: Câu commit gợi ý (không chạy git)**

`fix(prelock): placeholders named value by value, wording of the pooled split and of Figure 1's sentence, the runbook's order before the lock`

---

## Sửa sau các lượt rà (20/11/2026)

Kế hoạch đã được thực hiện ngày 20/11/2026, mỗi task một tác tử và một lượt rà riêng. Task 3 và Task 5 qua thêm một lượt sửa chung và được rà lại. Sau đó là một lượt rà toàn bộ, một lượt sửa, một lượt rà lại, và một chỗ sửa câu chữ do người điều phối tự làm sau lượt rà lại. Cả bộ test trên trạng thái cuối: 2 552 qua, 1 bỏ qua, 19 lỗi đã biết trước. Kế hoạch chạy có 73 bước, 26 bước thuộc pha `prelock` và 47 bước thuộc pha `run`.

Mọi chỗ sửa đều được chạy thử trên một bản sao của cây làm việc trước khi giao, và file trong repo sau khi sửa trùng từng byte với bản sao đó. Sổ ghi đầy đủ ở `.superpowers/sdd/2026-11-20-prelock-plan-4-reader-gates-prelock-order/progress.md`.

Người rà toàn bộ đã chạy thật pha `prelock` lần đầu dưới mã này, trên một bản sao sạch: 23 trong 26 bước (trừ mẫu lặp lại) đều qua trong 53 phút với bốn worker, trong đó có ba bản thu nhỏ chưa từng được chạy (`freeze_v2` và hai campaign BIRCH). 13 luồng thật được đọc mốc k-means trong 93 giây.

Những chỗ code đi khác với câu chữ ở trên:

- **Task 1.** Lời ghi chú và docstring của `selection_cost` nói rõ con số này là gì dưới từng cách dựng. Dưới `blocked` nó không âm khi hai cấu hình được đọc trên cùng cửa sổ (cấu hình đang có là tốt nhất trên cả hai nửa, cấu hình chọn theo khối là tốt nhất trên nửa dùng để chọn), nên một khoảng tin cậy nằm trên 0 là hệ quả của cách dựng chứ không phải một phát hiện. Nó gộp phần cấu hình đang có được lợi vì đã được chọn trên chính các khối dùng để đọc với phần được lợi vì được chọn trên cả hai nửa, nên thường nói quá phần thứ nhất. Dưới `blocked_without_tuned` nó còn chứa phần mà các cấu hình lấy từ lần chạy đã tune thêm vào, và có thể âm.
- **Task 2.** Lời từ chối của `--require-declared` bảo dời thư mục đi và làm lại, không bảo xoá.
- **Task 3.** Đây là task đổi nhiều nhất. Người rà chỉ ra rằng một bước đọc chạy thử có thể bị tính là đã xong trên một thư mục vừa được làm lại sau nó. Người rà toàn bộ chỉ ra thêm rằng một kết quả được tạo sau khi sửa `build_v2.py` nhưng trước khi sinh lại các file vẫn bị tính là xong dưới file khai báo mới. Sau hai lượt sửa, `runall` có năm quy tắc ngoài bản kế hoạch:
  - Một bước của pha `prelock` trả lời cho cả mã lẫn file khai báo. Mốc của một bước lệnh ghi dấu vân tay của mã và mã băm của file khai báo; một giai đoạn campaign bị coi là cũ khi manifest của nó ghi mã khác hoặc mã băm config khác (config nêu file khai báo bằng mã băm).
  - Khi một bước của pha `prelock` được chạy, mốc của các bước lệnh thuộc pha này đứng sau nó trong kế hoạch được đánh dấu `redo` và các bước đó chạy lại (`runall.redo_after`). Lượt xem trước in `[redo]`.
  - Khi một bước của pha `run` đã để lại kết quả (`runall.begun`), lệnh `--execute` không kèm `--phase` hay `--only` dừng ở bước `prelock` đầu tiên đã cũ, không đổi tên gì, và in ra hai cách đi tiếp. Pha `prelock` chỉ được làm lại khi gọi rõ `--phase prelock` hoặc `--only`.
  - Một thư mục cũ của pha `prelock` mà cũng là, hoặc chứa, thư mục kết quả của một giai đoạn thuộc pha `run` thì không bao giờ bị đổi tên: kế hoạch dừng (`runall.run_steps_under`).
  - `load_plan` từ chối một kế hoạch có file khai báo không đọc được; mỗi lần đổi tên được ghi vào `runall.jsonl`; dấu vân tay của mã được đọc một lần ở đầu mỗi lần chạy.

  Một phép kiểm cũ của `tests/test_v2_runall.py` (bước `prelock` tự chạy lại sau khi mã đổi dù một bước `run` đã xong) đổi theo quy tắc thứ ba.
- **Task 4.** Câu "mọi ô đều quá ngắn" về bước `preflight static reference (declared path)` không đúng: vùng đọc đã khai báo bắt đầu từ cửa sổ 22, sau cửa sổ cuối của bản thu nhỏ (10 cửa sổ), nên hai cách dựng theo khối không có ô nào. Bước này kiểm đường đi có khai báo (phép kiểm với file khai báo, các giá trị khai báo, cách dựng `current`, việc ghi bảng), không kiểm trạng thái "quá ngắn". Chú thích trong `build_v2.py` đã nói đúng như vậy.
- **Task 5.** Runbook được sửa nhiều chỗ hơn kế hoạch liệt kê. Mục 4 và mục 7 không còn nói "lượt 1" và "lượt 2". Gạch đầu dòng về `code_matches_release` nói các thư mục của pha `prelock` được làm lại dưới mã đã khoá. Câu về `cross` nói nó chỉ thấp trên chính so sánh dùng để chọn ô. Gạch đầu dòng của `readings_v2 variant` gọi đúng ba bước chạy thử. Mục 3 có thêm các gạch đầu dòng về `redo`, về việc dừng khi pha `run` đã bắt đầu, về những gì làm đổi dấu vân tay của mã, và về mười phép kiểm sẽ hỏng khi danh sách `placeholders` rỗng. Mục 4 có thêm quy tắc về mốc của một thư mục bị dời bằng tay. Các chú thích cùng nội dung trong `build_v2.py`, `analysis_support.py`, `runall.py`, `label_reach.py` và `readings_declared.py` cũng được sửa.
- **Về cách viết kế hoạch.** Một đoạn chèn được in trong khung mã thì mất dòng trống ở cuối đoạn, nên hai tác tử đã chép lệch một dòng trống (ở Task 1 và Task 3). Phép so từng byte sau mỗi task bắt được cả hai.

Còn treo, đã ghi vào bản thiết kế cho các kế hoạch sau:

- **Kế hoạch 4b** (kế hoạch này sẽ mở lại `runall.py` và danh sách bước). Một bước chặn đầu tiên của pha `prelock` so các file campaign trên đĩa với thứ `build_v2.py` sinh ra, vì hiện không có gì ở lúc chạy bắt được trường hợp sửa `build_v2.py` rồi quên sinh lại. Mốc của một bước lệnh thuộc pha `run` nên trả lời cho thư mục nó đọc, nhất là khi mỗi phép đọc được đặt ngay sau campaign của nó. Cần quyết định có coi một thay đổi của các gói đã cài là làm cũ pha `prelock` hay không. Một dòng báo khi `--phase run` hoặc `--only` bỏ qua một pha `prelock` còn cũ hoặc chưa chạy. Ghi mốc qua một file tạm. Một test chạy thật một giai đoạn `prelock` hai lần dưới `runall`. Hai điều thấy được khi chạy thật: mỗi job của hai bản thu nhỏ BIRCH mất khoảng 750 giây trong khi timeout của bản thu nhỏ là 1 800 giây, và giai đoạn sweep được coi là xong bằng cách so thời điểm sửa của hai file, nên một bản chép không giữ thời điểm đó hiện ra là còn thiếu một job.
- **Kế hoạch 7.** Viết lại mười phép kiểm khẳng định một giá trị vẫn còn nằm trong `placeholders` (chín phép có từ trước, một phép của kế hoạch này), để chúng đúng cả trước lẫn sau khi tác giả quyết định. Cho tới lúc đó chúng hỏng vào đúng ngày khoá, và runbook đã ghi điều này.
- **Để nguyên.** Các mục nhỏ mà người rà toàn bộ xếp là để nguyên; danh sách ở mục "Deferred minors: triage" của `final-review.md` trong thư mục sổ.

## Quyết định của tác giả mà kế hoạch này để ngỏ

Kế hoạch này không thêm giá trị tạm nào. Nó có năm lựa chọn về cách làm mà tác giả có thể đổi; ba hàng cuối của bảng là ba lựa chọn nữa, đến từ các lượt rà khi thực hiện:

| Lựa chọn | Cách kế hoạch làm | Cách khác |
|---|---|---|
| Thư mục cũ của pha `prelock` | Đổi tên thành `<tên>.stale-<mã>` và để lại | Chỉ báo lỗi và để tác giả tự xoá |
| Còn giá trị tạm trong file khai báo | `--execute` dừng ở bước đầu tiên của pha `run` | Chỉ cảnh báo |
| File mốc k-means sau khi mã đổi | Đổi tên file cũ và đọc lại cả 13 luồng (vài phút tới vài chục phút) | Giữ file cũ, chấp nhận dòng "khác mã" trong phép đọc `sources` |
| Bản thu nhỏ của `e3_mechanism_v2` | Thêm luồng `k_drift` (khoảng 108 job thu nhỏ nữa) để có ba khối nguồn | Giữ hai luồng; khoảng tin cậy của trung bình hai chiều chỉ được kiểm bằng unit test |
| Tên giá trị tạm | Ghi từng giá trị (`headroom.gap`, …) | Giữ tên khoá |
| Bước đọc chạy thử sau khi thứ nó đọc được làm lại | Mọi bước lệnh của pha `prelock` đứng sau bước vừa chạy đều chạy lại (`redo`) | Chỉ chạy lại những bước đọc đúng thư mục đó, muốn vậy kế hoạch phải ghi bước nào đọc gì |
| Mã đổi sau khi pha `run` đã bắt đầu | Lệnh `--execute` dừng lại; chỉ `--phase prelock` hoặc `--only` mới làm lại pha `prelock` | Tự làm lại pha `prelock`, kể cả đọc lại file mốc k-means nằm trong thư mục của `full_v2` |
| Một bước của pha `prelock` trả lời cho điều gì | Mã và file khai báo (với campaign: mã băm config) | Chỉ mã |

Các giá trị tạm đã có vẫn chờ tác giả: mọi khoá trong `DECLARED["placeholders"]`, và `timeout_s`.

## Chỗ kế hoạch này đi khác bản thiết kế

- Hàng 4 được tách làm hai (xem mục "Phạm vi"). Việc J, N và phần sắp lại thứ tự của việc A sang kế hoạch 4b.
- Việc A ghi `runall --phase prelock`. Kế hoạch làm thêm ba điều mà bản thiết kế chỉ ghi là chỉ dẫn trong runbook: mốc của bước lệnh mang dấu vân tay mã, thư mục cũ được đổi tên tự động, và file mốc k-means được đọc lại tự động. Lý do: chỉ dẫn "xoá `_preflight/` và các mốc trước lượt 1" phụ thuộc vào việc người chạy nhớ làm; các thư mục ngày 12/11 hiện vẫn nằm đó và đang được coi là đã xong.
- Hàng 4 ghi "kiểm của `label_reach` với một luồng bị ngắt dưới giao thức khác". Kế hoạch không so giao thức của các dòng đọc dở (chúng không mang trường giao thức); nó cắt mọi dòng đọc cũ của một luồng được đọc lại, bằng một dòng `restart`.
- Hàng 4 ghi "một cột" cho phép đọc static reference. Kế hoạch thêm ba cột (`published_config_id`, `published_report_value`, `selection_cost`) và một bảng trung bình (`selection`).

## Ngoài kế hoạch này

- Kế hoạch 4b: việc J, N và phần còn lại của việc A (xem mục "Phạm vi").
- Kế hoạch 5, trước khi dùng lại bộ đọc biến thể cho nhóm chạy với λ khác: bổ sung trường còn thiếu vào `readings_v2.VARIANT_PROTOCOL`; bảng theo nhóm lấy trung bình theo thuật toán trước.
- Các mục nhỏ của lượt rà lại kế hoạch 3b mà kế hoạch này không lấy: số đếm vẫn in dạng số thực ở bảng phụ của `contrasts.md` và dưới các cách tách khác `crossfit`; test của mức tin cậy chỉ đọc lời ghi chú; `cmd_reference` không ghi lại danh sách thuật toán được đọc thay bằng `default`; `reference.md` và `variant.md` chưa ghi mức của khoảng theo nhóm.
- Các cờ `--no-fill-identical`, `--campaign-config`, `--metric nmi` của `selection --lobo` chưa được kiểm với file khai báo: chờ tác giả quyết định.
