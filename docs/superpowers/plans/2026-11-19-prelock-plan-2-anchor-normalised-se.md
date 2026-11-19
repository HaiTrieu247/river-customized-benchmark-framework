# Trước khi khoá, kế hoạch 2/7: mốc k-means, điểm chuẩn hoá, sai số chuẩn của hiệu ghép cặp

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thêm ba cách đọc mà bài cần có trước khi khoá code: mốc k-means theo cửa sổ trên cả 13 luồng thật kèm quy tắc đã khai báo để gọi một nguồn là đủ tín hiệu; điểm chuẩn hoá trong khối nguồn cho phép đọc tương đương và cho phép chọn thuật toán trên nguồn giữ riêng; sai số chuẩn của hiệu ghép cặp theo lần lặp thay cho dải nhiễu seed, kèm hiệu ứng theo từng thuật toán và phép bỏ lần lượt từng thuật toán.

**Architecture:** Không thêm module. Mỗi cách đọc là một hàm thuần đặt ở module đã giữ loại việc đó (`readings_declared.py` cho phép đọc đã khai báo, `analysis_support.py` cho thang chuẩn hoá và sai số chuẩn), và một lớp mỏng ở bộ đọc đang có (`followup`, `selection`, `report`, `analyze`, `readings_v2`). Mọi giá trị là quyết định nghiên cứu nằm trong `build_v2.DECLARED`; bước của kế hoạch chạy lấy đối số từ đó, và bộ đọc từ chối giá trị khác với file khai báo trừ khi được gọi với `--exploratory`.

**Tech Stack:** Python 3 (venv của repo), pytest, numpy, pandas, scipy (đã có trong venv).

**Spec:** `docs/superpowers/specs/2026-11-19-prelock-design.md` (việc B, D, G) và `docs/ECML2027_WEAKNESSES_AND_PLAN.md` (mục 1.2, 1.3, 1.6, 1.8). Kế hoạch 1 đã vào repo ở commit `e01d8b8`; kế hoạch này dựng trên các hàm của nó.

## Global Constraints

- Không sửa cây `river/` (`AGENTS.md`).
- File campaign là file sinh: sửa `conf_pipeline/campaigns/build_v2.py` rồi chạy `.venv/bin/python -m conf_pipeline.campaigns.build_v2`; không sửa tay file JSON.
- Mọi giá trị là quyết định nghiên cứu (ngưỡng, cách chuẩn hoá, đối chứng) là giá trị tạm, phải có tên trong `DECLARED["placeholders"]`.
- Hành vi mặc định của các bộ đọc đang có không đổi: tham số mới có mặc định giữ nguyên kết quả cũ, bảng mới được ghi thêm chứ không thay bảng cũ.
- Chạy test bằng `PYTHONHASHSEED=0 .venv/bin/python -m pytest` từ gốc repo.
- Docstring và chú thích trong code viết bằng tiếng Anh, như phần còn lại của repo.
- Không commit, không stage, không stash: tác giả tự commit. Bước cuối của mỗi task chỉ ghi câu commit gợi ý vào báo cáo.

## Định nghĩa dùng trong kế hoạch này

- **Mốc k-means của một luồng:** trung bình ARI của k-means (k bằng số lớp thật của cửa sổ) trên các cửa sổ từ cửa sổ 22 trở đi, đọc trên đặc trưng đúng như các lần chạy nhìn thấy (sau bước chuẩn hoá của giao thức). Đây là biểu diễn `raw` của `benchmark.evaluation.label_reach`.
- **Thang của một khối nguồn:** dưới một chế độ tham chiếu, điểm của một thuật toán trong khối là trung bình trên các luồng của khối; `q_best` là điểm của thuật toán tốt nhất, `q_random` là trung bình trên các thuật toán (điểm kỳ vọng khi chọn thuật toán ngẫu nhiên đều), mẫu số là `q_best − q_random`.
- **Điểm chuẩn hoá:** `(q − q_random) / (q_best − q_random)`: bằng 1 với thuật toán tốt nhất của khối, bằng 0 với lựa chọn ngẫu nhiên. Một hiệu của hai điểm trên cùng khối chỉ chia cho mẫu số.
- **Lần lặp (replicate):** một seed của bộ tune trên luồng thật; một bản sinh (seed dữ liệu đi cùng seed của bộ tune) trên luồng tổng hợp.

## Review Focus

1. Khối mà các thuật toán gần bằng nhau (mẫu số bằng 0 hoặc dưới ngưỡng): điểm chuẩn hoá phải không xác định và khối được đếm là không có thang, không chia cho số gần 0. Test ở Task 4 và Task 5.
2. File `label_reach.jsonl` được đọc dưới `h` hoặc cách chuẩn hoá khác với giao thức đã khai báo: phép đọc `sources` phải từ chối và nêu luồng, trường lệch. Test ở Task 3.
3. Một luồng của khối chưa được đọc (thiếu dữ liệu): khối đó không được gọi là đủ hay không đủ tín hiệu, và số nguồn đạt không tính nó. Test ở Task 3.
4. Ô chỉ có một lần lặp, hoặc mọi lần lặp cho cùng một hiệu: phải ghi `no replicate`, không tính là hoà và không có sai số chuẩn bằng 0. Test ở Task 6 và Task 7.
5. Giá trị truyền cho phép đọc khác với file khai báo (ngưỡng tương đối, đối chứng của phép chọn): phải bị từ chối, và bản đọc thăm dò phải ghi vào chỗ riêng. Test ở Task 4 và Task 5.

---

### Task 1: Sửa câu ghi chú nói quá về Holm

Câu hiện có trong `readings_declared.notes_for` nói một lần bác bỏ ở mức 0,05 cần cả bảy đơn vị cùng phía. Điều đó đúng cho hai lần bác bỏ đầu của một họ ba so sánh, sai cho lần thứ ba (lúc đó Holm so p với 0,05).

**Files:**
- Modify: `conf_pipeline/readings_declared.py` (hàm `notes_for`)
- Test: `tests/test_v2_readings_declared.py`

**Interfaces:**
- Consumes: `readings_declared.primary_table`, `notes_for` (kế hoạch 1).
- Produces: không gì mới.

- [ ] **Step 1: Viết test**

Trong `tests/test_v2_readings_declared.py`, ở test `test_the_notes_name_the_file_its_hash_each_family_and_what_decides`, thay dòng

```python
    assert "all seven units on one side" in text
```

bằng

```python
    assert "first two rejections" in text and "all seven units on one side" in text
    assert "times 3 = 0.047" not in text and "the third does not" in text
```

và thêm ngay sau test đó:

```python
def test_the_third_rejection_of_a_family_does_not_need_every_unit_on_one_side():
    """What the notes say: once two contrasts are rejected, Holm tests the last one at alpha itself."""
    one_side = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7]
    six_of_seven = [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, -0.01]
    u = _units({"confstream-frozen_prefix": one_side, "confstream-portfolio_renewal": one_side,
                "frozen_ensemble-frozen_prefix": six_of_seven})
    third = RD.primary_table(u, FAM).set_index("contrast").loc["frozen_ensemble-frozen_prefix"]
    assert (third["n_above_0"], third["n_below_0"]) == (6, 1) and third["p"] == pytest.approx(4 / 128)
    assert third["p_holm"] == pytest.approx(3 * 2 / 128) and bool(third["rejected"])
    # the same contrast beside two that are not rejected meets alpha / 3 first, and fails it
    mixed = [0.1, -0.1, 0.2, -0.2, 0.1, -0.1, 0.0]
    u = _units({"confstream-frozen_prefix": mixed, "confstream-portfolio_renewal": mixed,
                "frozen_ensemble-frozen_prefix": six_of_seven})
    alone = RD.primary_table(u, FAM).set_index("contrast").loc["frozen_ensemble-frozen_prefix"]
    assert alone["p_holm"] == pytest.approx(3 * 4 / 128) and not bool(alone["rejected"])
```

- [ ] **Step 2: Chạy, thấy test ghi chú hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings_declared.py -q`
Expected: `test_the_notes_name_the_file_its_hash_each_family_and_what_decides` FAIL ở dòng `"first two rejections" in text`; test mới PASS (nó chỉ ghim hành vi mà câu mới mô tả).

- [ ] **Step 3: Sửa câu**

Trong `notes_for`, thay phần tử

```python
              "With seven units and three declared contrasts, a two-sided rejection at alpha 0.05 needs all seven "
              "units on one side (2 / 2 ** 7 = 0.0156, times 3 = 0.047).",
```

bằng

```python
              "Holm's procedure compares the smallest p of a family with alpha / m (m declared contrasts), the next "
              "with alpha / (m - 1), and so on, and stops at the first that fails. With seven units a two-sided "
              "exact p is 2 / 2 ** 7 = 0.0156 when all seven units lie on one side and at least 4 / 2 ** 7 = 0.0313 "
              "otherwise: with three declared contrasts at alpha 0.05 the first two rejections of a family each "
              "need all seven units on one side (0.0156 against 0.0167, then against 0.025); the third does not "
              "(0.0313 against 0.05).",
```

- [ ] **Step 4: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings_declared.py -q`
Expected: mọi test PASS.

- [ ] **Step 5: Câu commit gợi ý (không chạy git)**

`fix(prelock): the note on Holm says which rejections need every unit on one side`

---

### Task 2: Mốc k-means trên cả 13 luồng thật, ghi vào `full_v2`

Bước `label reach of rialto and sensor` chỉ đọc hai luồng và ghi vào `conf_pipeline/out/full_v2_prelock`, nơi không bộ đọc nào tìm. `robustness` tìm `label_reach.jsonl` trong chính thư mục nó đọc và lấy vùng từ cửa sổ 20, trong khi vùng chấm của v2 bắt đầu ở cửa sổ 22. Gói phát hành không chép file này.

**Files:**
- Modify: `conf_pipeline/campaigns/build_v2.py` (hàm `plan`)
- Modify (sinh lại): `conf_pipeline/campaigns/v2_all.json`
- Modify: `conf_pipeline/robustness.py` (`reach_table`, hàm mới `region_start`, `reach_of_dir`, lời gọi trong `write_robustness`)
- Modify: `conf_pipeline/release.py` (`OPTIONAL_FILES`, `_write`, docstring đầu file)
- Modify: `docs/FULL_RUN_V2.md` (mục 1 và mục 4)
- Test: `tests/test_v2_campaign_files.py`, `tests/test_label_reach.py`, `tests/test_v2_release.py`

**Interfaces:**
- Consumes: `build_v2.PROTOCOL`, `build_v2.REAL`, `_common.tail_start`.
- Produces:
  - bước `label reach of the real streams` (chặn) của kế hoạch chạy, ghi `conf_pipeline/out/full_v2/label_reach.jsonl`;
  - `robustness.region_start(runs: pd.DataFrame) -> int`;
  - `robustness.reach_of_dir(out_dir: Path, runs: pd.DataFrame) -> tuple[pd.DataFrame | None, pd.DataFrame | None]`;
  - `robustness.reach_table` trả hai bảng có thêm cột `from_window`;
  - `release.OPTIONAL_FILES: tuple[str, ...]`.

- [ ] **Step 1: Viết test của bước trong kế hoạch chạy**

Thêm vào cuối `tests/test_v2_campaign_files.py`:

```python
def test_the_plan_reads_the_label_reach_of_every_real_stream_into_full_v2_under_the_protocol():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    (step,) = [s for s in plan["steps"] if s.get("module") == "conf_pipeline.label_reach"]
    arg = lambda flag: step["args"][step["args"].index(flag) + 1]  # noqa: E731
    assert step["name"] == "label reach of the real streams" and step.get("blocking", True) is True
    assert arg("--folds").split(",") == list(C.REAL_FOLDS_V2)
    assert arg("--out-dir") == f"{B.OUT}/full_v2"          # where robustness and the declared reading look
    assert (int(arg("--h")), int(arg("--n-samples")), arg("--stream-scaling")) == (
        B.PROTOCOL["h"], B.PROTOCOL["n_samples"], B.PROTOCOL["stream_scaling"])
    assert names.index(step["name"]) < names.index("full_v2 runs")
    assert not any("full_v2_prelock" in a for s in plan["steps"] for a in s.get("args", []))
```

- [ ] **Step 2: Viết test của vùng chấm**

Trong `tests/test_label_reach.py`, thêm `from conf_pipeline import _common as C` ngay dưới dòng import `label_reach as driver` (giữ `conf_pipeline.label_reach` là import đầu tiên), và thêm vào cuối file:

```python
def test_reach_table_says_from_which_window_it_reads():
    rows = [{"fold": "covtype", "window": w, "method": "kmeans", "representation": "raw", "ari": 0.01 * w}
            for w in (20, 21, 22, 23)]
    per_method, reach = R.reach_table(pd.DataFrame(rows), tail_from=22)
    assert reach.set_index("fold").loc["covtype", "reach_raw"] == pytest.approx(0.225)
    assert set(reach["from_window"]) == {22} and set(per_method["from_window"]) == {22}


def test_the_region_of_a_dir_is_its_runs_tail_from_and_the_protocols_when_no_run_says():
    assert R.region_start(pd.DataFrame({"tail_from": [22, 22, None]})) == 22
    assert R.region_start(pd.DataFrame({"tail_from": [20, 22]})) == 20         # runs that disagree: the widest region
    assert R.region_start(pd.DataFrame()) == C.tail_start(C.FREEZE_AFTER_WINDOW) == 22


def test_the_reach_of_a_dir_is_read_on_its_own_region_and_is_absent_without_the_file(tmp_path):
    assert R.reach_of_dir(tmp_path, pd.DataFrame()) == (None, None)
    rows = [{"kind": "reading", "fold": "covtype", "window": w, "method": "kmeans", "representation": "raw",
             "ari": 0.9 if w < 22 else 0.3} for w in (20, 21, 22, 23)]
    (tmp_path / "label_reach.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    _, reach = R.reach_of_dir(tmp_path, pd.DataFrame({"tail_from": [22]}))
    assert reach.set_index("fold").loc["covtype", "reach_raw"] == pytest.approx(0.3)
```

- [ ] **Step 3: Viết test của gói phát hành**

Thêm vào cuối `tests/test_v2_release.py`:

```python
def test_the_label_reach_file_goes_into_the_bundle_and_is_not_missed_where_it_never_was(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    a = _out_dir(tmp_path, "full_v2")
    _out_dir(tmp_path, "full_v2_prefix", with_sweep=False)
    (a / "label_reach.jsonl").write_text('{"kind": "fold", "fold": "covtype"}\n')
    bundle = RL.build([Path("conf_pipeline/out/full_v2"), Path("conf_pipeline/out/full_v2_prefix")],
                      tmp_path / "bundle", provenance=PROV, code_archives=False)
    m = json.loads((bundle / "MANIFEST.json").read_text())
    assert "results/full_v2/label_reach.jsonl" in m["files"]
    assert "results/full_v2_prefix/label_reach.jsonl" not in m["files"]
    assert "label_reach.jsonl" not in m["out_dirs"]["full_v2_prefix"]["absent"]
```

- [ ] **Step 4: Chạy, thấy cả ba nhóm hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_campaign_files.py tests/test_label_reach.py tests/test_v2_release.py -q`
Expected: năm test mới FAIL (bước chưa đổi tên; `reach_table` chưa có cột `from_window`; `region_start`, `reach_of_dir` chưa có; file chưa được chép).

- [ ] **Step 5: Đổi bước trong `build_v2.plan`**

Thay khối

```python
    steps += [
        {"name": "label reach of rialto and sensor", "module": "conf_pipeline.label_reach", "blocking": False,
         "args": ["--folds", "rialto,sensor", "--out-dir", f"{OUT}/full_v2_prelock", "--workers", "{workers}"]},
    ]
```

bằng

```python
    # blocking, before the lock: the k-means reference of every real stream under the protocol's h, cap and
    # scaling, written where robustness and the declared reading of the sources look. The file is not a
    # campaign result (campaign.guard_out_dir does not count it), so full_v2's campaign still starts in this dir.
    steps += [
        {"name": "label reach of the real streams", "module": "conf_pipeline.label_reach",
         "args": ["--folds", ",".join(REAL), "--h", str(PROTOCOL["h"]), "--n-samples", str(PROTOCOL["n_samples"]),
                  "--stream-scaling", PROTOCOL["stream_scaling"], "--out-dir", f"{OUT}/full_v2",
                  "--workers", "{workers}"]},
    ]
```

Rồi sinh lại: `.venv/bin/python -m conf_pipeline.campaigns.build_v2`

- [ ] **Step 6: Vùng chấm trong `robustness.py`**

Thay cả hàm `reach_table` bằng ba hàm sau (đặt đúng chỗ hàm cũ):

```python
def reach_table(reach_rows: pd.DataFrame, tail_from: int = C.FREEZE_AFTER_WINDOW) -> tuple[pd.DataFrame, pd.DataFrame]:
    """From ``label_reach.jsonl``: the mean ARI of each (fold, method, representation)
    over the tail windows (the region the arms are compared on), and per fold the best of
    the methods on raw features (``reach_raw``) and on standardised ones (``reach_std``).
    Both tables say from which window they read (``from_window``)."""
    df = reach_rows
    if "kind" in df:
        df = df[df["kind"] == "reading"]
    df = df.assign(ari=pd.to_numeric(df["ari"], errors="coerce"), window=pd.to_numeric(df["window"]))
    df = df[df["window"] >= tail_from]
    per_method = (df.groupby(["fold", "method", "representation"], sort=True)["ari"]
                  .agg(ari="mean", n_windows="count").reset_index())
    best = per_method.pivot_table(index="fold", columns="representation", values="ari", aggfunc="max")
    reach = pd.DataFrame({"fold": best.index,
                          "reach_raw": best.get("raw", pd.Series(np.nan, index=best.index)).to_numpy(),
                          "reach_std": best.get("standardised", pd.Series(np.nan, index=best.index)).to_numpy()})
    return per_method.assign(from_window=int(tail_from)), reach.reset_index(drop=True).assign(from_window=int(tail_from))


def region_start(runs: pd.DataFrame) -> int:
    """The first window of the evaluation region of ``runs``: their ``tail_from``, the smallest when they
    disagree (the widest region), and ``_common.tail_start`` of the protocol's freeze when no run says."""
    vals = (pd.to_numeric(runs["tail_from"], errors="coerce").dropna()
            if len(runs) and "tail_from" in runs else pd.Series(dtype=float))
    return int(vals.min()) if len(vals) else C.tail_start(C.FREEZE_AFTER_WINDOW)


def reach_of_dir(out_dir: Path, runs: pd.DataFrame):
    """``reach_table`` of ``<out_dir>/label_reach.jsonl`` on the dir's own evaluation region
    (``region_start``); ``(None, None)`` when the file is not there."""
    path = Path(out_dir) / "label_reach.jsonl"
    if not path.exists():
        return None, None
    return reach_table(pd.DataFrame(list(C.read_jsonl(path))), tail_from=region_start(runs))
```

Trong `write_robustness`, thay bốn dòng

```python
    reach_path = out_dir / "label_reach.jsonl"
    per_method = reach = None
    if reach_path.exists():
        per_method, reach = reach_table(pd.DataFrame(list(C.read_jsonl(reach_path))))
```

bằng

```python
    reach_path = out_dir / "label_reach.jsonl"
    per_method, reach = reach_of_dir(out_dir, inputs.runs)
```

- [ ] **Step 7: Gói phát hành chép file**

Trong `conf_pipeline/release.py`, ngay dưới `RESULT_FILES` thêm:

```python
#: Result files only some dirs have by design (the k-means reference is read once, into the main run's dir):
#: copied where they exist, never reported absent.
OPTIONAL_FILES = ("label_reach.jsonl",)
```

Trong `_write`, ngay sau vòng lặp chép `RESULT_FILES`:

```python
        for f in OPTIONAL_FILES:
            if (d / f).exists():
                _copy(d / f, dst / f)
```

Trong docstring đầu file, ở mục `results/<out dir>/`, thêm `label_reach.jsonl` vào danh sách bảng kết quả, kèm chữ `where a dir has it`.

- [ ] **Step 8: Runbook**

Trong `docs/FULL_RUN_V2.md`:
- mục 1, thay câu về bước đầu của kế hoạch bằng: "Bước `label reach of the real streams` đọc cả 13 luồng này trước khi khoá (mốc k-means theo cửa sổ, dưới `h`, giới hạn điểm và cách chuẩn hoá của giao thức) và ghi `conf_pipeline/out/full_v2/label_reach.jsonl`; thiếu dữ liệu của luồng nào thì bước này dừng kế hoạch.";
- mục 4, thay gạch đầu dòng về `label reach of rialto and sensor` bằng: "Bước `label reach of the real streams` chặn: cả 13 luồng thật đều là đầu vào của `full_v2`, nên thiếu dữ liệu phải lộ ra ở lượt 1. Bước chạy lại được: luồng nào đã có dòng `fold` trong file thì được bỏ qua."

- [ ] **Step 9: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_campaign_files.py tests/test_label_reach.py tests/test_v2_release.py tests/test_conf_robustness.py -q`
Expected: mọi test PASS. Nếu một test cũ của `tests/test_v2_campaign_files.py` còn nhắc tên bước cũ thì sửa tên trong test đó, không sửa hành vi.

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json | grep -n "label reach"`
Expected: một dòng, `label reach of the real streams`, với `--out-dir conf_pipeline/out/full_v2`.

- [ ] **Step 10: Câu commit gợi ý (không chạy git)**

`feat(prelock): the k-means reference of every real stream, read into full_v2 on the v2 region`

---

### Task 3: Phép đọc `sources`: nguồn nào đủ tín hiệu theo quy tắc đã khai báo

**Files:**
- Modify: `conf_pipeline/campaigns/build_v2.py` (`DECLARED["informative_source"]`, hai bước trong `plan`)
- Modify (sinh lại): mọi file JSON trong `conf_pipeline/campaigns/` (mã băm của file khai báo đổi)
- Modify: `conf_pipeline/readings_declared.py`
- Modify: `docs/FULL_RUN_V2.md` (mục 2, 3, 6)
- Test: `tests/test_v2_readings_declared.py`, `tests/test_v2_campaign_files.py`

**Interfaces:**
- Consumes: `label_reach.jsonl` của Task 2 (dòng `kind = "reading"` có `fold, window, method, representation, ari`; dòng `kind = "fold"` có `fold, h, n_samples_cap, stream_scaling, scaling_window, n_windows, n_single_class`); `declared.load`, `declared.check`, `declared.sha256_of`.
- Produces:
  - `readings_declared.source_table(rows: list[dict], rule: dict) -> dict[str, pd.DataFrame]` với ba bảng `summary`, `blocks`, `folds`;
  - `readings_declared.cmd_sources(out_dir: Path, declared: dict) -> dict[str, pd.DataFrame]`;
  - `readings_declared.notes_sources(declared: dict, path: Path, sha256: str, exploratory: bool) -> list[str]`;
  - lệnh `python -m conf_pipeline.readings_declared sources --out-dir DIR [--declared FILE] [--exploratory]`;
  - khoá `DECLARED["informative_source"]` có `method, representation, block_rule, min_ari, from_window, folds, protocol`;
  - hai bước của kế hoạch chạy: `label reach by source block (pre-lock)` (chặn, thăm dò) và `informative sources` (không chặn).

- [ ] **Step 1: Viết test của bảng**

Trong `tests/test_v2_readings_declared.py`, thêm `import json` vào đầu file (cạnh `import pandas as pd`) và thêm vào cuối file:

```python
# --- the sources: how far the labels of each real source block can be reached -----------------------------

RULE = {"method": "kmeans", "representation": "raw", "block_rule": "mean", "min_ari": 0.10, "from_window": 22,
        "folds": ["covtype", "insects_abrupt_balanced", "insects_gradual_balanced", "shuttle"],
        "protocol": {"h": 1000, "n_samples": 100000, "stream_scaling": "protocol", "scaling_window": None}}


def _reach_rows(values, **protocol):
    """``label_reach.jsonl`` rows. ``values``: fold -> {(method, representation): the ARI on windows 22 and 23};
    window 21, before the region, reads 0.9 and must not be read."""
    base = {"h": 1000, "n_samples_cap": 100000, "stream_scaling": "rolling_standard", "scaling_window": 1000,
            **protocol}
    rows = []
    for fold, by in values.items():
        for (method, rep), ari in by.items():
            rows += [{"kind": "reading", "fold": fold, **base, "window": w, "method": method, "representation": rep,
                      "ari": 0.9 if w < 22 else ari} for w in (21, 22, 23)]
        rows.append({"kind": "fold", "fold": fold, **base, "n_windows": 24, "n_single_class": 1})
    return rows


FOUR = {"covtype": {("kmeans", "raw"): 0.04, ("ward", "raw"): 0.50, ("kmeans", "standardised"): 0.60},
        "insects_abrupt_balanced": {("kmeans", "raw"): 0.05}, "insects_gradual_balanced": {("kmeans", "raw"): 0.25},
        "shuttle": {("kmeans", "raw"): 0.10}}


def test_a_source_block_is_informative_when_its_streams_mean_reading_reaches_the_declared_threshold():
    t = RD.source_table(_reach_rows(FOUR), RULE)
    blocks = t["blocks"].set_index("block")
    assert blocks.loc["covtype", "value"] == pytest.approx(0.04) and blocks.loc["covtype", "informative"] is False
    assert blocks.loc["insects", "value"] == pytest.approx(0.15) and blocks.loc["insects", "informative"] is True
    assert blocks.loc["insects", "n_folds"] == 2
    assert blocks.loc["shuttle", "informative"] is True                      # a value at the threshold counts
    (s,) = t["summary"].to_dict("records")
    assert (s["n_blocks"], s["n_complete"], s["n_informative"]) == (3, 3, 2)
    assert s["informative"] == "insects;shuttle" and s["not_informative"] == "covtype"
    folds = t["folds"].set_index("fold")
    assert folds.loc["covtype", "n_windows"] == 2 and folds.loc["covtype", "n_single_class"] == 1
    assert folds.loc["covtype", "method"] == "kmeans"


def test_the_rule_can_take_the_best_method_of_a_stream_and_the_best_stream_of_a_block():
    best = RD.source_table(_reach_rows(FOUR), {**RULE, "method": "best"})["folds"].set_index("fold")
    assert best.loc["covtype", "method"] == "ward" and best.loc["covtype", "value"] == pytest.approx(0.50)
    top = RD.source_table(_reach_rows(FOUR), {**RULE, "block_rule": "max"})["blocks"].set_index("block")
    assert top.loc["insects", "value"] == pytest.approx(0.25)


def test_a_block_with_a_stream_that_was_not_read_is_neither_informative_nor_not():
    rows = _reach_rows({f: v for f, v in FOUR.items() if f != "insects_gradual_balanced"})
    t = RD.source_table(rows, {**RULE, "min_ari": 0.01})
    ins = t["blocks"].set_index("block").loc["insects"]
    assert ins["informative"] is None and ins["status"].startswith("incomplete: insects_gradual_balanced")
    (s,) = t["summary"].to_dict("records")
    assert (s["n_blocks"], s["n_complete"], s["n_informative"]) == (3, 2, 2)


def test_a_file_read_under_another_protocol_is_refused():
    with pytest.raises(SystemExit, match="covtype: h is 500, the declared protocol says 1000"):
        RD.source_table(_reach_rows(FOUR, h=500), RULE)
    with pytest.raises(SystemExit, match="stream_scaling is 'none'"):
        RD.source_table(_reach_rows(FOUR, stream_scaling="none", scaling_window=None), RULE)


@pytest.mark.parametrize("change, message", [({"method": "spectral"}, "method"), ({"representation": "pca"},
                                             "representation"), ({"block_rule": "median"}, "block_rule")])
def test_a_rule_naming_an_unknown_method_representation_or_block_rule_is_refused(change, message):
    with pytest.raises(SystemExit, match=message):
        RD.source_table([], {**RULE, **change})


def _sources_dir(tmp_path, manifest=True):
    from conf_pipeline import declared as D
    from tests.test_conf_report import _write_jsonl

    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": ["informative_source"], "families": [FAM],
                                "informative_source": RULE}), encoding="utf-8")
    out = tmp_path / "full_v2"
    _write_jsonl(out / "label_reach.jsonl", _reach_rows(FOUR))
    if manifest:
        (out / "campaign").mkdir()
        (out / "campaign" / "manifest.json").write_text(json.dumps(
            {"config": {"declared_analysis": {"file": "declared.json", "sha256": D.sha256_of(path)}}}), encoding="utf-8")
    return out, path


def test_the_sources_command_reads_the_dirs_label_reach_file_and_writes_three_tables(tmp_path):
    out, path = _sources_dir(tmp_path)
    RD.main(["sources", "--out-dir", str(out), "--declared", str(path)])
    rep = out / "report" / "readings_declared" / "sources"
    assert pd.read_csv(rep / "summary.csv").loc[0, "n_informative"] == 2
    assert len(pd.read_csv(rep / "blocks.csv")) == 3 and len(pd.read_csv(rep / "folds.csv")) == 4
    lines = (rep / "sources.md").read_text(encoding="utf-8").splitlines()
    assert lines[2].startswith("PLACEHOLDERS NOT DECIDED: informative_source")
    assert "k-means" in "\n".join(lines) and "from window 22" in "\n".join(lines)


def test_before_the_runs_the_sources_are_read_as_exploratory_and_a_missing_file_says_what_to_run(tmp_path):
    out, path = _sources_dir(tmp_path, manifest=False)
    with pytest.raises(SystemExit, match="no campaign manifest"):
        RD.main(["sources", "--out-dir", str(out), "--declared", str(path)])
    RD.main(["sources", "--out-dir", str(out), "--declared", str(path), "--exploratory"])
    assert (out / "report" / "exploratory" / "sources" / "blocks.csv").exists()
    assert not (out / "report" / "readings_declared").exists()
    (out / "label_reach.jsonl").unlink()
    with pytest.raises(SystemExit, match="conf_pipeline.label_reach"):
        RD.main(["sources", "--out-dir", str(out), "--declared", str(path), "--exploratory"])
```

- [ ] **Step 2: Viết test của file khai báo và của kế hoạch chạy**

Trong `tests/test_v2_campaign_files.py`, ở test `test_the_plan_reads_the_primary_contrasts_on_the_dir_of_every_declared_family`, thay hai dòng

```python
    steps = [s for s in plan["steps"] if s.get("module") == "conf_pipeline.readings_declared"]
    assert all(s["args"][0] == "primary" for s in steps)
```

bằng

```python
    steps = [s for s in plan["steps"] if s.get("module") == "conf_pipeline.readings_declared"
             and s["args"][0] == "primary"]
```

và thêm vào cuối file:

```python
def test_the_plan_reads_the_sources_before_the_lock_and_again_under_the_declared_file():
    plan = runall.load_plan(DIR / "v2_all.json")
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"] if s.get("module") == "conf_pipeline.readings_declared"
             and s["args"][0] == "sources"}
    assert set(steps) == {"label reach by source block (pre-lock)", "informative sources"}
    pre, post = steps["label reach by source block (pre-lock)"], steps["informative sources"]
    assert pre["args"] == ["sources", "--out-dir", f"{B.OUT}/full_v2", "--exploratory"]
    assert pre.get("blocking", True) is True
    assert names.index("label reach of the real streams") + 1 == names.index(pre["name"]) < names.index("full_v2 runs")
    assert post["args"] == ["sources", "--out-dir", f"{B.OUT}/full_v2"] and post["blocking"] is False
    assert names.index(post["name"]) > names.index("full_v2 runs")
    assert len(plan["steps"]) == 61


def test_the_declared_rule_for_an_informative_source_is_well_formed_and_states_the_protocol():
    from conf_pipeline import readings_declared as RD

    rule = B.DECLARED["informative_source"]
    assert rule["folds"] == list(C.REAL_FOLDS_V2)
    assert rule["from_window"] == C.tail_start(B.PROTOCOL["freeze_after_window"]) == 22
    assert rule["protocol"] == {k: B.PROTOCOL[k] for k in ("h", "n_samples", "stream_scaling", "scaling_window")}
    t = RD.source_table([], rule)                                   # nothing read yet: every block undecided
    assert len(t["blocks"]) == 7 and t["blocks"]["informative"].isna().all()
    assert "informative_source" in B.DECLARED["placeholders"]
```

- [ ] **Step 3: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings_declared.py tests/test_v2_campaign_files.py -q`
Expected: các test mới FAIL (`source_table` chưa có; kế hoạch có 59 bước; quy tắc chưa có `folds`).

- [ ] **Step 4: Mở rộng quy tắc trong `build_v2.DECLARED`**

Thay dòng

```python
    "informative_source": {"method": "kmeans", "min_ari": 0.10},
```

bằng

```python
    # a real source block is called informative when batch clustering given the true number of classes reaches
    # its labels: per stream the mean window ARI of `method` (or "best": the best of label_reach's methods) on
    # the `representation` ("raw": the features as the runs read them, after the protocol's scaling) from
    # `from_window` on; per block the `block_rule` ("mean" or "max") of its streams; informative at `min_ari`
    "informative_source": {
        "method": "kmeans", "representation": "raw", "block_rule": "mean", "min_ari": 0.10,
        "from_window": C.tail_start(PROTOCOL["freeze_after_window"]), "folds": REAL,
        "protocol": {k: PROTOCOL[k] for k in ("h", "n_samples", "stream_scaling", "scaling_window")},
    },
```

- [ ] **Step 5: Hai bước trong `build_v2.plan`**

Ngay sau bước `label reach of the real streams` (trong cùng danh sách `steps += [...]` của Task 2), thêm phần tử:

```python
        # blocking, before the lock: the table informative_source.min_ari is decided from, read on the real
        # streams themselves; exploratory because no campaign has made the dir yet
        {"name": "label reach by source block (pre-lock)", "module": "conf_pipeline.readings_declared",
         "args": ["sources", "--out-dir", f"{OUT}/full_v2", "--exploratory"]},
```

Ngay sau vòng lặp thêm các bước `primary contrasts (...)`, thêm:

```python
    # which real source blocks the declared rule calls informative, read under the declared file
    steps.append({"name": "informative sources", "module": "conf_pipeline.readings_declared", "blocking": False,
                  "args": ["sources", "--out-dir", f"{OUT}/full_v2"]})
```

Rồi sinh lại: `.venv/bin/python -m conf_pipeline.campaigns.build_v2`

- [ ] **Step 6: Phép đọc trong `readings_declared.py`**

Sửa docstring đầu file: thêm dòng lệnh `python -m conf_pipeline.readings_declared sources --out-dir conf_pipeline/out/full_v2` và một đoạn: "``sources``: which real source blocks the declared rule (``informative_source``) calls informative, from ``<out-dir>/label_reach.jsonl``; the tables go under ``.../sources/``."

Thêm `import math` vào các import đầu file. Dưới `UNIT_COLS` thêm:

```python
SOURCE_FOLD_COLS = ["fold", "block", "status", "n_windows_total", "n_single_class", "n_windows", "method", "value"]
SOURCE_BLOCK_COLS = ["block", "n_folds", "folds", "status", "value", "min_ari", "informative"]
#: How the streams of one source block combine into the block's value.
BLOCK_RULES: tuple[str, ...] = ("mean", "max")
#: ``informative_source.method`` beside the methods of ``benchmark.evaluation.label_reach``: per stream, the best.
BEST_METHOD = "best"
RULE_KEYS = ("method", "representation", "block_rule", "min_ari", "from_window", "folds", "protocol")
_EPS = 1e-12
```

Thêm sau `primary_table`:

```python
def _check_rule(rule: dict) -> None:
    from benchmark.evaluation import label_reach as LR

    lack = [k for k in RULE_KEYS if k not in rule]
    if lack:
        raise SystemExit(f"informative_source lacks {lack}")
    if rule["method"] not in (*LR.METHODS, BEST_METHOD):
        raise SystemExit(f"informative_source: method {rule['method']!r} is not one of {(*LR.METHODS, BEST_METHOD)}")
    if rule["representation"] not in LR.REPRESENTATIONS:
        raise SystemExit(f"informative_source: representation {rule['representation']!r} is not one of "
                         f"{LR.REPRESENTATIONS}")
    if rule["block_rule"] not in BLOCK_RULES:
        raise SystemExit(f"informative_source: block_rule {rule['block_rule']!r} is not one of {BLOCK_RULES}")


def _protocol_problems(fold_rows: dict[str, dict], rule: dict) -> list[str]:
    """Where a stream of ``label_reach.jsonl`` was read under another h, cap or scaling than the rule states."""
    want = rule["protocol"]
    out = []
    for fold, row in sorted(fold_rows.items()):
        scaling = C.stream_scaling_of(fold, want["stream_scaling"])
        window = C.scaling_window(want["scaling_window"], want["h"]) if scaling != "none" else None
        for key, expected in (("h", want["h"]), ("n_samples_cap", want["n_samples"]), ("stream_scaling", scaling),
                              ("scaling_window", window)):
            if row.get(key) != expected:
                out.append(f"{fold}: {key} is {row.get(key)!r}, the declared protocol says {expected!r}")
    return out


def source_table(rows: list[dict], rule: dict) -> dict[str, pd.DataFrame]:
    """Which real source blocks ``rule`` (the declared ``informative_source``) calls informative.

    ``rows``: the rows of ``label_reach.jsonl`` as written (``conf_pipeline.label_reach``). Per stream of
    ``rule["folds"]`` (``folds``): the mean ARI of the rule's method on the rule's representation over the
    windows from ``from_window`` on (with ``best``, the method whose mean is highest; ties go to the first in
    name order). Per source block (``blocks``): the mean or the maximum of its streams (``block_rule``) and
    whether it reaches ``min_ari``. A block with a stream that was not read, or that has no reading in the
    region, is ``incomplete``: its value is over the streams read and it is neither informative nor not.
    ``summary``: the blocks, those complete and those informative. A stream read under another h, cap or
    scaling than ``rule["protocol"]`` is refused."""
    _check_rule(rule)
    wanted = list(rule["folds"])
    fold_rows = {r["fold"]: r for r in rows if r.get("kind") == "fold" and r.get("fold") in wanted}
    problems = _protocol_problems(fold_rows, rule)
    if problems:
        raise SystemExit("label_reach.jsonl was not read under the declared protocol: " + "; ".join(problems))
    start = int(rule["from_window"])
    readings = pd.DataFrame([r for r in rows if r.get("kind", "reading") == "reading" and r.get("fold") in fold_rows
                             and r.get("representation") == rule["representation"] and int(r["window"]) >= start],
                            columns=["fold", "window", "method", "ari"])
    readings["ari"] = pd.to_numeric(readings["ari"], errors="coerce")
    per = readings.dropna(subset=["ari"]).groupby(["fold", "method"], sort=True)["ari"].agg(["mean", "count"])
    read = set(per.index.get_level_values(0)) if len(per) else set()
    folds = []
    for fold in wanted:
        row = {"fold": fold, "block": C.source_block(fold), "status": "ok", "n_windows_total": None,
               "n_single_class": None, "n_windows": 0, "method": None, "value": math.nan}
        if fold not in fold_rows:
            row["status"] = "not read"
        else:
            row.update(n_windows_total=int(fold_rows[fold]["n_windows"]),
                       n_single_class=int(fold_rows[fold]["n_single_class"]))
            mine = per.loc[fold] if fold in read else None
            if mine is not None and rule["method"] != BEST_METHOD:
                mine = mine[mine.index == rule["method"]]
            if mine is None or mine.empty:
                row["status"] = f"no reading from window {start} on"
            else:
                method = mine["mean"].idxmax()
                row.update(method=method, value=float(mine.loc[method, "mean"]),
                           n_windows=int(mine.loc[method, "count"]))
        folds.append(row)
    ft = pd.DataFrame(folds, columns=SOURCE_FOLD_COLS)
    blocks = []
    for block, g in ft.groupby("block", sort=True):
        ok = g[g["status"] == "ok"]
        complete = len(ok) == len(g)
        value = math.nan
        if len(ok):
            value = float(ok["value"].mean() if rule["block_rule"] == "mean" else ok["value"].max())
        gaps = "; ".join(f"{f} ({s})" for f, s in zip(g["fold"], g["status"]) if s != "ok")
        blocks.append({"block": block, "n_folds": int(len(g)), "folds": ";".join(g["fold"]),
                       "status": "ok" if complete else f"incomplete: {gaps}", "value": value,
                       "min_ari": float(rule["min_ari"]),
                       "informative": bool(value >= float(rule["min_ari"]) - _EPS) if complete else None})
    bt = pd.DataFrame(blocks, columns=SOURCE_BLOCK_COLS)
    bt["informative"] = pd.Series([b["informative"] for b in blocks], index=bt.index, dtype=object)
    yes = sorted(b["block"] for b in blocks if b["informative"] is True)
    no = sorted(b["block"] for b in blocks if b["informative"] is False)
    summary = pd.DataFrame([{
        "n_blocks": len(blocks), "n_complete": len(yes) + len(no), "n_informative": len(yes),
        "informative": ";".join(yes), "not_informative": ";".join(no), "method": rule["method"],
        "representation": rule["representation"], "block_rule": rule["block_rule"],
        "min_ari": float(rule["min_ari"]), "from_window": start}])
    return {"summary": summary, "blocks": bt, "folds": ft}
```

Tách hai dòng đầu của `notes_for` thành một hàm dùng chung, và thêm ghi chú của `sources`. Thay phần đầu thân `notes_for`

```python
    notes = []
    if exploratory:
        notes.append("EXPLORATORY: this dir was not checked against the declared analysis.")
    if declared.get("placeholders"):
        notes.append("PLACEHOLDERS NOT DECIDED: " + ", ".join(declared["placeholders"]) + ". These values of the "
                     "declared file are runnable placeholders, not yet the author's decisions.")
```

bằng `notes = _head(declared, exploratory)`, và thêm ngay trên `notes_for`:

```python
def _head(declared: dict, exploratory: bool) -> list[str]:
    """The lines every reading opens with: ``EXPLORATORY`` on an exploratory one, then the placeholders the
    declared file still lists."""
    notes = []
    if exploratory:
        notes.append("EXPLORATORY: this dir was not checked against the declared analysis.")
    if declared.get("placeholders"):
        notes.append("PLACEHOLDERS NOT DECIDED: " + ", ".join(declared["placeholders"]) + ". These values of the "
                     "declared file are runnable placeholders, not yet the author's decisions.")
    return notes
```

Thêm sau `notes_for`:

```python
def notes_sources(declared: dict, path: Path, sha256: str, exploratory: bool) -> list[str]:
    rule = declared["informative_source"]
    method = ("the best of batch k-means, Ward and DBSCAN" if rule["method"] == BEST_METHOD
              else {"kmeans": "batch k-means"}.get(rule["method"], rule["method"]))
    return _head(declared, exploratory) + [
        f"How far the class labels of each real source block can be reached. Declared file: {path} (SHA-256 "
        f"{sha256}).",
        f"Per stream: the mean window ARI of {method} (given the window's true number of classes) on the "
        f"{rule['representation']} features, from window {int(rule['from_window'])} on, the region the procedures "
        f"are compared on. Per block: the {rule['block_rule']} of its streams. A block is informative at "
        f"{float(rule['min_ari']):g} or more.",
        "The reference is label-informed and reads one window at a time: it says whether the labels are reachable "
        "from the features at all, not how well a stream clusterer can do. It uses no result of any procedure.",
        "A block with a stream that was not read, or without a reading in the region, is incomplete: it is counted "
        "neither as informative nor as not.",
    ]
```

Thêm sau `cmd_primary`:

```python
def cmd_sources(out_dir: Path, declared: dict) -> dict[str, pd.DataFrame]:
    path = Path(out_dir) / "label_reach.jsonl"
    if not path.exists():
        raise SystemExit(f"{path} is missing: run python -m conf_pipeline.label_reach --out-dir {out_dir} first")
    if "informative_source" not in declared:
        raise SystemExit("the declared analysis has no informative_source rule")
    return source_table(list(C.read_jsonl(path)), declared["informative_source"])
```

Thay thân `main` từ dòng `sp = sub.add_parser("primary")` tới hết bằng:

```python
    for name in ("primary", "sources"):
        sp = sub.add_parser(name)
        sp.add_argument("--out-dir", type=Path, required=True)
        sp.add_argument("--declared", type=Path, default=None, help="the declared analysis (default: the campaigns' file)")
        sp.add_argument("--exploratory", action="store_true",
                        help="read a dir that was not made under the declared file; the tables go under "
                             "report/exploratory/")
    a = ap.parse_args(argv)
    declared = D.load(a.declared) if a.exploratory else D.check(a.out_dir, a.declared)
    path = Path(a.declared or D.DEFAULT)
    sha = D.sha256_of(path)
    if a.command == "primary":
        notes = notes_for({**declared, "families": families_of(declared, a.out_dir)}, path, sha, a.exploratory)
        tables = cmd_primary(a.out_dir, declared)
    else:
        tables = cmd_sources(a.out_dir, declared)
        notes = notes_sources(declared, path, sha, a.exploratory)
    print(_save(a.out_dir, a.command, tables, notes, a.exploratory))
```

- [ ] **Step 7: Runbook**

Trong `docs/FULL_RUN_V2.md`:
- mục 2: đổi "59 bước (13 bước preflight, 24 bước chạy, 11 phép đọc, 10 bước báo cáo và bước cuối là gói phát hành)" thành "61 bước (13 bước preflight, 24 bước chạy, một lần đọc mốc k-means theo khối nguồn trước khi khoá, 12 phép đọc, 10 bước báo cáo và bước cuối là gói phát hành)";
- mục 3, trong gạch đầu dòng "Sau lượt này", thêm câu: "Bảng mốc k-means theo khối nguồn nằm ở `conf_pipeline/out/full_v2/report/exploratory/sources/sources.md`; ngưỡng `informative_source.min_ari` được chốt từ bảng này, vì nó không dùng kết quả của thủ tục nào.";
- mục 6: đổi "Mười một bước đọc" thành "Mười hai bước đọc" và thêm gạch đầu dòng: "`readings_declared sources` trên `full_v2`: theo quy tắc `informative_source` của file khai báo, mốc k-means của từng luồng thật, giá trị của từng khối nguồn và số khối đạt ngưỡng. Khối có luồng chưa đọc được ghi là chưa đủ, không tính là đạt hay không đạt."

- [ ] **Step 8: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings_declared.py tests/test_v2_campaign_files.py tests/test_v2_declared.py tests/test_conf_campaign.py tests/test_v2_release.py -q`
Expected: mọi test PASS.

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json | tail -2`
Expected: dòng cuối cùng của danh sách là bước 61 (`release`), rồi dòng `dry run: nothing executed...`.

- [ ] **Step 9: Câu commit gợi ý (không chạy git)**

`feat(prelock): the declared rule for an informative source and its reading by source block`

---

### Task 4: Điểm chuẩn hoá trong khối nguồn và phép đọc tương đương trên thang đó

Trên các luồng thật ở sàn, ngưỡng tuyệt đối 0,05 rộng hơn chính mức điểm, nên phép đọc tương đương gần như tự động đạt. Task này thêm thang của từng khối nguồn và đọc lại các so sánh trên thang đó, cạnh cách đọc tuyệt đối.

**Files:**
- Modify: `conf_pipeline/analysis_support.py` (`SCALE_COLS`, `block_scales`, `normalised`)
- Modify: `conf_pipeline/declared.py` (`of_dir`; `require` nêu tên khoá chưa khai báo)
- Modify: `conf_pipeline/followup.py` (`RELATIVE_MARGIN`, `MIN_DENOMINATOR`, `cell_values`, `pair_equivalence`, `cmd_equivalence`, dòng lệnh `equivalence`)
- Modify: `conf_pipeline/campaigns/build_v2.py` (`DECLARED["equivalence"]`, `placeholders`, đối số của bước `full_v2 equivalence`); sinh lại các file JSON
- Modify: `docs/FULL_RUN_V2.md` (mục 5, mục 6)
- Create: `tests/test_v2_normalised.py`
- Test: `tests/test_v2_declared.py`, `tests/test_conf_followup.py`, `tests/test_v2_campaign_files.py`

**Interfaces:**
- Consumes: `followup.run_seeds`, `followup.equivalence_table`, `declared.check`, `declared.value`.
- Produces:
  - `analysis_support.block_scales(cells: pd.DataFrame, min_denominator: float = 0.0) -> pd.DataFrame` (cột `SCALE_COLS`; `cells` có `algo, fold, value`);
  - `analysis_support.normalised(values: pd.DataFrame, scales: pd.DataFrame, value: str = "value", difference: bool = False) -> pd.DataFrame`;
  - `declared.of_dir(out_dir: Path, path: Path | None = None) -> dict | None`;
  - `followup.cell_values(seeds: pd.DataFrame, arm: str) -> pd.DataFrame`;
  - `followup.cmd_equivalence(out_dir, margin, n_boot, boot_seed, relative_margin, scale_arm, min_denominator, suffix)`, ghi thêm `equivalence_normalised.csv` và `scales.csv`;
  - cờ `--relative-margin`, `--scale-arm`, `--min-denominator`, `--declared`, `--exploratory` của `followup equivalence`;
  - các khoá `DECLARED["equivalence"]["scale_arm"]`, `["min_denominator"]`.

- [ ] **Step 1: Viết test của thang**

Tạo `tests/test_v2_normalised.py`:

```python
"""Scores on the scale of a source block (analysis_support.block_scales, normalised), by hand."""
import pandas as pd
import pytest

from conf_pipeline import analysis_support as AS

CELLS = pd.DataFrame([("A", "insects_abrupt_balanced", 0.2), ("A", "insects_gradual_balanced", 0.4),
                      ("B", "insects_abrupt_balanced", 0.1), ("B", "insects_gradual_balanced", 0.1),
                      ("A", "covtype", 0.05), ("B", "covtype", 0.05), ("A", "shuttle", 0.9),
                      ("A", "covtype_raw", 0.99)], columns=["algo", "fold", "value"])


def test_a_block_scale_is_the_best_algorithm_against_a_uniform_pick_its_streams_averaged_first():
    s = AS.block_scales(CELLS, min_denominator=0.02).set_index("block")
    assert s.loc["insects", ["q_best", "q_random", "denominator"]].tolist() == pytest.approx([0.3, 0.2, 0.1])
    assert s.loc["insects", "status"] == "ok" and s.loc["insects", "n_algorithms"] == 2
    assert s.loc["insects", "group"] == "real"
    assert s.loc["covtype", "status"] == "no spread among the algorithms"      # the unscaled twin is not read
    assert s.loc["shuttle", "status"] == "fewer than two algorithms"
    tight = AS.block_scales(CELLS, min_denominator=0.2).set_index("block")
    assert tight.loc["insects", "status"] == "denominator 0.1 below 0.2"


def test_scores_and_differences_go_onto_the_scale_of_their_block_and_a_block_without_one_is_dropped():
    scales = AS.block_scales(CELLS, min_denominator=0.02)
    values = pd.DataFrame([("A", "insects_abrupt_balanced", 0.3), ("B", "insects_gradual_balanced", 0.1),
                           ("A", "covtype", 0.05)], columns=["algo", "fold", "value"])
    n = AS.normalised(values, scales)
    assert n["fold"].tolist() == ["insects_abrupt_balanced", "insects_gradual_balanced"]   # covtype has no scale
    assert n["value"].tolist() == pytest.approx([1.0, -1.0])
    d = AS.normalised(values, scales, difference=True)
    assert d["value"].tolist() == pytest.approx([3.0, 1.0])
    assert values["value"].tolist() == [0.3, 0.1, 0.05]                                    # the input is not touched
    assert AS.normalised(values, scales.iloc[0:0]).empty
```

- [ ] **Step 2: Viết test của `declared`**

Thêm vào cuối `tests/test_v2_declared.py`:

```python
def test_a_dir_made_before_any_declaration_has_none_and_one_made_under_it_is_checked(tmp_path):
    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [],
                                "equivalence": {"absolute": 0.05}}), encoding="utf-8")
    old = tmp_path / "old"
    old.mkdir()
    assert D.of_dir(old, path) is None                                    # no campaign manifest
    (old / "campaign").mkdir()
    (old / "campaign" / "manifest.json").write_text(json.dumps({"config": {}}), encoding="utf-8")
    assert D.of_dir(old, path) is None                                    # a campaign that names no declaration
    new = tmp_path / "new"
    (new / "campaign").mkdir(parents=True)
    ref = {"file": "declared.json", "sha256": D.sha256_of(path)}
    (new / "campaign" / "manifest.json").write_text(json.dumps({"config": {"declared_analysis": ref}}),
                                                    encoding="utf-8")
    assert D.of_dir(new, path)["equivalence"] == {"absolute": 0.05}
    path.write_text(path.read_text(encoding="utf-8") + " ", encoding="utf-8")
    with pytest.raises(SystemExit, match="changed since"):
        D.of_dir(new, path)


def test_a_key_the_declared_analysis_does_not_state_is_refused_by_name():
    declared = {"equivalence": {"absolute": 0.05}}
    with pytest.raises(SystemExit, match="states no equivalence.relative"):
        D.require(declared, "equivalence.relative", 0.25)
    assert D.require(declared, "equivalence.absolute", 0.05) == 0.05
```

- [ ] **Step 3: Viết test của phép đọc tương đương**

Trong `tests/test_conf_followup.py`, thêm `from conf_pipeline import analysis_support as AS` vào các import đầu file và thêm ngay sau `test_the_noise_band_and_equivalence_are_different_readings`:

```python
def test_at_the_floor_the_absolute_margin_calls_equivalent_what_the_block_scale_does_not():
    """Two algorithms on three low-scoring sources: every gap is 0.02, inside 0.05, and yet it is the whole
    distance between a uniform pick and the best algorithm of the block."""
    rows = []
    for fold in ("covtype", "electricity", "kdd99"):
        for algo, online, frozen in (("A", 0.060, 0.040), ("B", 0.020, 0.000)):
            for s, jitter in zip((1, 2, 3), (-0.001, 0.0, 0.001)):
                rows += [{"algo": algo, "fold": fold, "arm": "confstream", "seed": s, "value": online + jitter},
                         {"algo": algo, "fold": fold, "arm": "frozen_prefix", "seed": s, "value": frozen},
                         {"algo": algo, "fold": fold, "arm": "default", "seed": s, "value": frozen}]
    seeds = pd.DataFrame(rows)
    scales = AS.block_scales(F.cell_values(seeds, "confstream"))
    assert scales.set_index("block").loc["covtype", ["q_best", "q_random", "denominator"]].tolist() == pytest.approx(
        [0.06, 0.04, 0.02])

    def pooled(table):
        return table[(table["algo"] == "pooled") & (table["group"] == "real") & (table["unit"] == "block")
                     & (table["contrast"] == "confstream - frozen_prefix")].iloc[0]

    absolute = pooled(F.equivalence_table(seeds, margin=0.05, n_boot=200))
    relative = pooled(F.equivalence_table(AS.normalised(seeds, scales), margin=0.25, n_boot=200))
    assert absolute["point"] == pytest.approx(0.02) and absolute["verdict"] == "equivalent"
    assert relative["point"] == pytest.approx(1.0) and relative["verdict"] == "different beyond the margin"


def _declared_dir(tmp_path, body):
    """An out dir whose campaign names a declared file holding ``body`` beside an empty family list."""
    from conf_pipeline import declared as D

    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [], **body}), encoding="utf-8")
    out = tmp_path / "full_v2"
    (out / "campaign").mkdir(parents=True)
    (out / "campaign" / "manifest.json").write_text(json.dumps(
        {"config": {"declared_analysis": {"file": "declared.json", "sha256": D.sha256_of(path)}}}), encoding="utf-8")
    return out, path


def test_equivalence_refuses_a_margin_the_dirs_declared_analysis_does_not_state(tmp_path):
    out, path = _declared_dir(tmp_path, {"equivalence": {"absolute": 0.05, "relative": 0.25,
                                                        "scale_arm": "confstream", "min_denominator": 0.02}})
    with pytest.raises(SystemExit, match="equivalence.relative = 0.5"):
        F.main(["equivalence", "--out-dir", str(out), "--declared", str(path), "--relative-margin", "0.5"])
    assert not (out / "report").exists()


def test_the_equivalence_command_writes_the_block_scale_reading_and_an_exploratory_one_apart(tmp_path):
    from tests._split_fixture import make_out_dir

    out = make_out_dir(tmp_path / "o", arms=("default", "scaled_default", "confstream", "frozen_prefix"))
    F.main(["equivalence", "--out-dir", str(out), "--n-boot", "50", "--min-denominator", "0"])
    rep = out / "report" / "followup" / "equivalence"
    scales = pd.read_csv(rep / "scales.csv")
    assert "real" in set(scales["group"]) and (scales["status"] == "ok").all()
    assert set(pd.read_csv(rep / "equivalence_normalised.csv")["margin"]) == {F.RELATIVE_MARGIN}
    assert set(pd.read_csv(rep / "equivalence.csv")["margin"]) == {F.MARGIN}
    pairs = pd.read_csv(rep / "pairs.csv")
    assert {"gap_normalised", "low90_normalised", "high90_normalised", "equivalent_normalised"} <= set(pairs.columns)
    assert "on the scale of each source block" in (rep / "equivalence.md").read_text(encoding="utf-8")
    F.main(["equivalence", "--out-dir", str(out), "--n-boot", "50", "--relative-margin", "0.5", "--exploratory"])
    assert (rep / "equivalence_normalised_exploratory.csv").exists() and (rep / "equivalence_exploratory.md").exists()
    assert set(pd.read_csv(rep / "equivalence_normalised_exploratory.csv")["margin"]) == {0.5}
    assert set(pd.read_csv(rep / "equivalence_normalised.csv")["margin"]) == {F.RELATIVE_MARGIN}   # not written over
```

Thêm vào cuối `tests/test_v2_campaign_files.py`:

```python
def test_the_equivalence_step_is_handed_exactly_the_declared_margins_and_scale():
    plan = runall.load_plan(DIR / "v2_all.json")
    args = next(s for s in plan["steps"] if s["name"] == "full_v2 equivalence")["args"]
    arg = lambda flag: args[args.index(flag) + 1]  # noqa: E731
    eq = B.DECLARED["equivalence"]
    assert (float(arg("--margin")), float(arg("--relative-margin")), arg("--scale-arm"),
            float(arg("--min-denominator"))) == (eq["absolute"], eq["relative"], eq["scale_arm"], eq["min_denominator"])
    assert eq["absolute"] == B.PROTOCOL["equivalence_margin"] and eq["scale_arm"] in B.MAIN_ARMS
    assert {"equivalence.relative", "equivalence.scale_arm", "equivalence.min_denominator"} <= set(
        B.DECLARED["placeholders"])
```

- [ ] **Step 4: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_normalised.py tests/test_v2_declared.py tests/test_conf_followup.py tests/test_v2_campaign_files.py -q`
Expected: các test mới FAIL (`block_scales`, `of_dir`, `cell_values` chưa có; lệnh chưa nhận cờ mới).

- [ ] **Step 5: Thang trong `analysis_support.py`**

Thêm ngay trước dòng `# --- coverage ---`:

```python
# --- scores on the scale of a source block ------------------------------------------------------

SCALE_COLS = ["group", "block", "n_algorithms", "q_best", "q_random", "denominator", "status"]


def block_scales(cells: pd.DataFrame, min_denominator: float = 0.0) -> pd.DataFrame:
    """The scale a score is normalised on within each source block (``SCALE_COLS``).

    ``cells``: ``algo, fold, value``, one row per (algorithm, stream) of ONE arm, the reference regime.
    Within a block an algorithm's score is its mean over the block's streams; ``q_best`` is the best
    algorithm's, ``q_random`` the mean over the algorithms (what a uniform pick among them is expected to
    score) and ``denominator`` their difference. A normalised score is ``(q - q_random) / denominator``: 1
    for the block's best algorithm, 0 for a uniform pick, negative below it. ``status`` is ``ok`` or says
    why the block has no scale: fewer than two algorithms, no spread among them, or a spread below
    ``min_denominator`` (the algorithms differ too little there for a ratio to mean anything). The
    scaling-sensitivity twins are left out."""
    c = cells.dropna(subset=["value"])
    c = c[~c["fold"].isin(C.TWIN_FOLDS)]
    rows = []
    if len(c):
        c = c.assign(block=c["fold"].map(C.source_block), group=c["fold"].map(C.stream_group))
        per = c.groupby(["group", "block", "algo"], sort=True)["value"].mean().reset_index()
        for (group, block), g in per.groupby(["group", "block"], sort=True):
            best, rand = float(g["value"].max()), float(g["value"].mean())
            den = best - rand
            if len(g) < 2:
                status = "fewer than two algorithms"
            elif den <= _EPS:
                status = "no spread among the algorithms"
            elif den < min_denominator - _EPS:
                status = f"denominator {den:.4g} below {min_denominator:g}"
            else:
                status = "ok"
            rows.append({"group": group, "block": block, "n_algorithms": int(len(g)), "q_best": best,
                         "q_random": rand, "denominator": den, "status": status})
    return pd.DataFrame(rows, columns=SCALE_COLS)


def normalised(values: pd.DataFrame, scales: pd.DataFrame, value: str = "value",
               difference: bool = False) -> pd.DataFrame:
    """``values`` (rows with ``fold`` and ``value``) on the scale of their source block (``block_scales``):
    ``(v - q_random) / denominator``, or ``v / denominator`` when ``value`` holds a difference of two scores
    of one block (``difference``: the offset cancels). The rows of a block without a usable scale, and of the
    scaling-sensitivity twins, are dropped; ``values`` itself is not changed."""
    ok = scales[scales["status"] == "ok"].set_index("block")
    v = values[~values["fold"].isin(C.TWIN_FOLDS)]
    if not len(ok) or not len(v):
        return v.iloc[0:0].copy()
    block = v["fold"].map(C.source_block)
    keep = block.isin(ok.index)
    out, block = v[keep].copy(), block[keep]
    offset = 0.0 if difference else block.map(ok["q_random"]).to_numpy(dtype=float)
    out[value] = (out[value].to_numpy(dtype=float) - offset) / block.map(ok["denominator"]).to_numpy(dtype=float)
    return out
```

Trong docstring đầu file, thêm một gạch đầu dòng: "**Block scales** (``block_scales``, ``normalised``): a score on the scale of its source block, the block's best algorithm against a uniform pick among the algorithms."

- [ ] **Step 6: `declared.py`**

Thay hàm `require` bằng:

```python
def require(declared: dict, key: str, given=None):
    """The declared value of ``key``; a reading handed another value (``given``) is refused, and so is a
    key the declared analysis does not state."""
    try:
        want = value(declared, key)
    except (KeyError, TypeError):
        raise SystemExit(f"the declared analysis states no {key}; an undeclared value is read with "
                         "--exploratory") from None
    if given is not None and given != want:
        raise SystemExit(f"{key} = {given!r} was asked for, the declared analysis says {want!r}; an undeclared "
                         "value is read with --exploratory")
    return want
```

Thêm sau `check`:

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

- [ ] **Step 7: `followup.py`**

(a) Import: thêm `from . import declared as D` cạnh các import `from . import ...` đầu file.

(b) Hằng, ngay dưới `MIN_MEMBERS = 3`:

```python
#: Placeholders, each a flag: the equivalence margin on the scale of a source block (a share of the distance
#: from a uniform pick among the algorithms to the block's best one), and the smallest such distance a block
#: is normalised on.
RELATIVE_MARGIN = 0.25
MIN_DENOMINATOR = 0.02
```

(c) Thêm ngay sau `run_seeds`:

```python
def cell_values(seeds: pd.DataFrame, arm: str) -> pd.DataFrame:
    """``algo, fold, value``: ``arm``'s mean over its seeds per (algorithm, stream), from ``run_seeds`` rows;
    what ``analysis_support.block_scales`` reads."""
    return seeds[seeds["arm"] == arm].groupby(["algo", "fold"])["value"].mean().reset_index()
```

(d) Trong `pair_equivalence`: đổi chữ ký thành

```python
def pair_equivalence(summary: pd.DataFrame, seeds: pd.DataFrame, margin: float = MARGIN, other: str = "frozen_prefix",
                     metric: str = report.TAIL, scales: pd.DataFrame | None = None,
                     relative_margin: float = RELATIVE_MARGIN) -> pd.DataFrame:
```

thêm vào cuối docstring: "With ``scales`` (``analysis_support.block_scales``) the gap and its interval are also given on the scale of the pair's source block, and ``equivalent_normalised`` reads them against ``relative_margin``; they are undefined where the block has no scale."; ngay trước dòng `rows = []` thêm

```python
    ok = scales[scales["status"] == "ok"] if scales is not None and len(scales) else None
    dens = dict(zip(ok["block"], ok["denominator"])) if ok is not None else {}
```

và thay lệnh `rows.append({...})` bằng

```python
        den = dens.get(C.source_block(fold))
        norm = {"gap_normalised": np.nan, "low90_normalised": np.nan, "high90_normalised": np.nan,
                "relative_margin": relative_margin, "equivalent_normalised": None}
        if den:
            norm.update(gap_normalised=gap / den, low90_normalised=lo / den, high90_normalised=hi / den)
            if status == "ok":
                norm["equivalent_normalised"] = bool(-relative_margin < lo / den and hi / den < relative_margin)
        rows.append({"algo": algo, "fold": fold, "group": C.stream_group(fold), "contrast": f"{ONLINE} - {other}",
                     "gap": gap, "band": band, "within_band": abs(gap) <= band + _EPS,
                     "n_paired_seeds": n, "low90": lo, "high90": hi, "margin": margin,
                     "equivalent": (None if status != "ok" else bool(-margin < lo and hi < margin)), "status": status,
                     **norm})
```

(e) Trong `cmd_equivalence`: đổi chữ ký thành

```python
def cmd_equivalence(out_dir: Path, margin: float = MARGIN, n_boot: int = N_BOOT, boot_seed: int = BOOT_SEED,
                    relative_margin: float = RELATIVE_MARGIN, scale_arm: str = ONLINE,
                    min_denominator: float = MIN_DENOMINATOR, suffix: str = "") -> list[Path]:
```

thay ba dòng tính `eq`, `summary`, `pairs` bằng

```python
    from . import analysis_support as AS

    eq = equivalence_table(seeds, margin, n_boot, boot_seed)
    scales = AS.block_scales(cell_values(seeds, scale_arm), min_denominator)
    eq_norm = equivalence_table(AS.normalised(seeds, scales), relative_margin, n_boot, boot_seed)
    pooled_norm = eq_norm[eq_norm["algo"] == "pooled"] if len(eq_norm) else eq_norm
    summary = report.summary_table(out_dir)
    pairs = pd.concat([pair_equivalence(summary, seeds, margin, o, scales=scales, relative_margin=relative_margin)
                       for o in ("frozen_prefix", "default")], ignore_index=True)
```

trong danh sách `lines`, chèn ngay sau phần tử `_table(pooled, [...])` của mục "## Pooled contrasts":

```python
        "## Pooled contrasts on the scale of each source block", "",
        f"The same contrasts with every score put on the scale of its source block. Under `{scale_arm}`, an "
        "algorithm's score in a block is its mean over the block's streams, `q_best` the best algorithm's and "
        "`q_random` the mean over the algorithms (a uniform pick among them); a score becomes (q - q_random) / "
        "(q_best - q_random), so a difference of 1 is the distance from a uniform pick to the block's best "
        f"algorithm (`scales.csv`). **Equivalent** when the whole 90% interval lies within +-{relative_margin} "
        "(`--relative-margin`, a placeholder). A block whose algorithms differ by less than "
        f"{min_denominator} (`--min-denominator`, a placeholder), or not at all, has no scale and is left out: "
        f"{int((scales['status'] != 'ok').sum())} of {len(scales)} blocks. Where every algorithm scores near "
        "zero the absolute margin is wider than the scores themselves; this reading is the one that can tell "
        "such a source's contrasts apart.", "",
        _table(pooled_norm, ["contrast", "unit", "group", "point", "low90", "high90", "low95", "high95", "verdict",
                             "n_pairs", "n_units"]),
```

và thay lệnh `return _save(...)` bằng

```python
    return _save(out_dir, "equivalence", {"equivalence": eq, "equivalence_normalised": eq_norm, "scales": scales,
                                          "pairs": pairs, "pairs_crosstab": cross}, "\n".join(lines) + "\n",
                 suffix=suffix)
```

(f) Trong `main`: thay hai dòng khai báo cờ của `equivalence`

```python
    sp = sub("equivalence", "E6: two one-sided tests of the main contrasts")
    sp.add_argument("--margin", type=float, default=MARGIN, help="equivalence margin in tail ARI (a placeholder)")
```

bằng

```python
    sp = sub("equivalence", "E6: two one-sided tests of the main contrasts, in ARI and on the scale of each block")
    sp.add_argument("--margin", type=float, default=MARGIN, help="equivalence margin in tail ARI (a placeholder)")
    sp.add_argument("--relative-margin", type=float, default=RELATIVE_MARGIN,
                    help="equivalence margin on the scale of a source block (a placeholder)")
    sp.add_argument("--scale-arm", default=ONLINE, help="the arm whose scores give each block its scale")
    sp.add_argument("--min-denominator", type=float, default=MIN_DENOMINATOR,
                    help="the smallest best-minus-uniform distance a block is normalised on (a placeholder)")
    sp.add_argument("--declared", type=Path, default=None, help="the declared analysis (default: the campaigns' file)")
    sp.add_argument("--exploratory", action="store_true",
                    help="read with values the dir's declared analysis does not state; the files get the suffix "
                         "_exploratory")
```

và thay nhánh

```python
    elif a.command == "equivalence":
        paths = cmd_equivalence(out, a.margin, a.n_boot, a.boot_seed)
```

bằng

```python
    elif a.command == "equivalence":
        declared = None if a.exploratory else D.of_dir(out, a.declared)
        if declared is not None:
            for key, given in (("absolute", a.margin), ("relative", a.relative_margin), ("scale_arm", a.scale_arm),
                               ("min_denominator", a.min_denominator)):
                D.require(declared, f"equivalence.{key}", given)
        paths = cmd_equivalence(out, a.margin, a.n_boot, a.boot_seed, a.relative_margin, a.scale_arm,
                                a.min_denominator, suffix="_exploratory" if a.exploratory else "")
```

Sửa dòng mô tả `equivalence` trong docstring đầu file cho khớp (thêm "and on the scale of each source block").

- [ ] **Step 8: `build_v2.py`**

Thay dòng `"equivalence": {...}` trong `DECLARED` bằng

```python
    # absolute: in tail ARI; relative: on the scale of a source block (analysis_support.block_scales under
    # scale_arm), where 1 is the distance from a uniform pick among the algorithms to the block's best one
    "equivalence": {"absolute": PROTOCOL["equivalence_margin"], "relative": 0.25, "scale_arm": "confstream",
                    "min_denominator": 0.02},
```

đổi `placeholders` thành

```python
    "placeholders": ["families", "equivalence.relative", "equivalence.scale_arm", "equivalence.min_denominator",
                     "informative_source", "headroom", "axis_rule"],
```

và trong `plan`, thay phần tử `("equivalence", ["--margin", str(PROTOCOL["equivalence_margin"])])` bằng

```python
                       ("equivalence", ["--margin", str(DECLARED["equivalence"]["absolute"]),
                                        "--relative-margin", str(DECLARED["equivalence"]["relative"]),
                                        "--scale-arm", DECLARED["equivalence"]["scale_arm"],
                                        "--min-denominator", str(DECLARED["equivalence"]["min_denominator"])])
```

Rồi sinh lại: `.venv/bin/python -m conf_pipeline.campaigns.build_v2`

- [ ] **Step 9: Runbook**

Trong `docs/FULL_RUN_V2.md`:
- mục 5, thay gạch đầu dòng "Ngưỡng tương đương 0,05 được truyền..." bằng: "Ngưỡng tương đương (0,05 theo ARI và 0,25 trên thang của khối nguồn, giá trị sau còn là giá trị tạm) nằm trong file khai báo; bước `full_v2 equivalence` nhận đúng các giá trị đó và phép đọc từ chối giá trị khác, trừ khi gọi với `--exploratory`.";
- mục 6, trong gạch đầu dòng đầu tiên, thay `equivalence --margin 0.05` bằng "`equivalence` (đọc theo ARI với ngưỡng 0,05 và trên thang của từng khối nguồn với ngưỡng tương đối đã khai báo; khối mà các thuật toán gần bằng nhau không có thang và được đếm riêng)".

- [ ] **Step 10: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_normalised.py tests/test_v2_declared.py tests/test_conf_followup.py tests/test_v2_campaign_files.py tests/test_conf_campaign.py tests/test_v2_readings_declared.py -q`
Expected: mọi test PASS. `tests/test_conf_campaign.py` có một test đếm số dòng in ra về `placeholders`; nếu nó so cả chuỗi tên khoá thì cập nhật chuỗi theo danh sách mới.

- [ ] **Step 11: Câu commit gợi ý (không chạy git)**

`feat(prelock): scores on the scale of a source block, and equivalence read on it beside the absolute margin`

---

### Task 5: Phép chọn thuật toán trên nguồn giữ riêng: thang của khối, đối chứng, khai báo

Ba điều còn thiếu ở `selection --lobo`: trung bình ARI thô để nguồn có điểm cao nhất quyết định cả lựa chọn lẫn hiệu; bài chính và supplementary dùng hai đối chứng khác nhau; không giá trị nào của phép đọc được kiểm với file khai báo. Bảng thuật toán được chọn ở từng lần gập đã có (`lobo_folds.csv`, mục "Choices per fold"), không cần thêm.

**Files:**
- Modify: `conf_pipeline/selection.py`
- Modify: `conf_pipeline/campaigns/build_v2.py` (`DECLARED["heldout_choice"]`, `placeholders`, đối số của bước `full_v2 held-out choice`); sinh lại các file JSON
- Modify: `docs/FULL_RUN_V2.md` (mục 7)
- Test: `tests/test_conf_selection.py`, `tests/test_v2_campaign_files.py`

**Interfaces:**
- Consumes: `declared.of_dir`, `declared.require` (Task 4); `inference.sign_flip_exact`, `inference.t_interval` (kế hoạch 1); `selection.lobo_real`, `lobo_once`, `write_lobo`.
- Produces:
  - `selection.LOBO_COMPARATORS`, `TRAIN_SCORES`, `TRAIN_SCALES`;
  - `selection.set_primary_comparator(regime: str) -> None`;
  - `selection._train_scores(block_scores, regime, cands, train_score="raw", train_scale="selector", min_denominator=0.0) -> dict[str, float]`;
  - `selection.lobo_normalised(rows: pd.DataFrame, min_denominator: float = 0.0) -> pd.DataFrame`;
  - `selection.lobo_normalised_tables(rows, status, min_denominator=0.0) -> dict[str, pd.DataFrame]` với ba bảng `normalised`, `normalised_differences`, `normalised_summary`;
  - tham số `train_score`, `train_scale`, `min_denominator` của `lobo_once`, `lobo_real`, `write_lobo`;
  - cờ `--lobo-comparator`, `--lobo-score`, `--lobo-train-scale`, `--lobo-min-denominator`, `--declared`, `--exploratory`;
  - khoá `DECLARED["heldout_choice"]` có `comparator, train_score, train_scale, min_denominator`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_conf_selection.py` (file đã có `_isolate_lobo_globals`, `_lobo`, `_flat`, `make_out_dir`, `FX_ALGOS`, `FX_REAL`):

```python
# --- the held-out choice on the scale of each block, and its declared settings (plan 2 of 2026-11-19) ----

def _one_high_source():
    """SOStream wins by far on Shuttle and loses everywhere else; DenStream is the best elsewhere."""
    def value(a, f):
        if f == "shuttle":
            return {"SOStream": 0.9, "DenStream": 0.5}.get(a, 0.05)
        return {"SOStream": 0.0, "DenStream": 0.1}.get(a, 0.05)
    return {(a, f, arm): _flat(value(a, f)) for a in FX_ALGOS for f in FX_REAL
            for arm in ("default", "scaled_default", "confstream")}


def _choice(res, held_out, selector="lobo_target"):
    return res["folds"].query(f"variant == 'same_data' and held_out == '{held_out}' and selector == '{selector}'").iloc[0]


def test_the_primary_comparator_is_named_without_changing_the_selectors_or_the_panel(monkeypatch):
    _isolate_lobo_globals(monkeypatch)
    before = (list(S.LOBO_SELECTORS.items()), S.LOBO_REGIMES, set(S.LOBO_CONTRASTS))
    S.set_primary_comparator("default")
    S.set_primary_comparator("default")  # idempotent
    assert S.LOBO_PRIMARY == ("lobo_target", "lobo_default") and S.LOBO_CONTRASTS[0] == S.LOBO_PRIMARY
    assert (list(S.LOBO_SELECTORS.items()), S.LOBO_REGIMES, set(S.LOBO_CONTRASTS)) == before
    S.set_primary_comparator("scaled_default")
    assert S.LOBO_PRIMARY == ("lobo_target", "lobo_scaled_default")
    with pytest.raises(SystemExit, match="must be one of"):
        S.set_primary_comparator("frozen_prefix")
    S.drop_scaled_default_selector()
    with pytest.raises(SystemExit, match="lobo_scaled_default is not among the selectors"):
        S.set_primary_comparator("scaled_default")


def test_normalised_training_scores_weigh_a_block_by_standing_not_by_how_high_it_scores(tmp_path):
    out = make_out_dir(tmp_path / "o", override=_one_high_source())
    raw, _ = _lobo(out)
    assert _choice(raw, "kdd99")["pick"] == "SOStream"                  # Shuttle alone decides the raw mean
    assert _choice(raw, "kdd99")["train_score"] == pytest.approx(0.225)
    norm, _ = _lobo(out, train_score="normalised")
    assert _choice(norm, "kdd99")["pick"] == "DenStream"
    assert _choice(norm, "kdd99")["train_score"] == pytest.approx((3 + (0.5 - 0.375) / 0.525) / 4)
    same, _ = _lobo(out, train_score="normalised", train_scale="target")
    assert _choice(same, "kdd99")["pick"] == "DenStream"                # every regime reads the same values here
    none, _ = _lobo(out, train_score="normalised", min_denominator=0.9)
    assert _choice(none, "kdd99")["pick"] is None                       # no training block has a scale


def test_the_normalised_test_score_is_one_for_the_blocks_winner_and_zero_for_a_uniform_pick(tmp_path):
    res, _ = _lobo(make_out_dir(tmp_path / "o", override=_one_high_source()))
    t = S.lobo_normalised_tables(res["folds"], res["status"], min_denominator=0.02)
    n = t["normalised"].query("variant == 'same_data'")
    shuttle = n[n["held_out"] == "shuttle"].set_index("selector")
    assert shuttle.loc["lobo_target", "pick"] == "DenStream"
    assert shuttle.loc["lobo_target", "score"] == pytest.approx((0.5 - 0.375) / 0.525)
    assert shuttle.loc["random", "score"] == pytest.approx(0.0)
    cov = n[n["held_out"] == "covtype"].set_index("selector")
    assert cov.loc["lobo_target", "pick"] == "SOStream" and cov.loc["lobo_target", "score"] == pytest.approx(-1.0)
    summ = t["normalised_summary"].query("variant == 'same_data'").set_index("difference")
    primary = "_minus_".join(S.LOBO_PRIMARY)
    assert bool(summ.loc[primary, "primary"]) and summ.loc[primary, "analysis_status"] == "eligible"
    assert summ.loc[primary, "n_blocks"] == 5 and summ.loc[primary, "mean"] == pytest.approx(0.0)
    assert summ.loc["lobo_target_minus_random", "p_min"] == pytest.approx(2 / 32)
    tight = S.lobo_normalised_tables(res["folds"], res["status"], min_denominator=0.1)
    c = tight["normalised"].query("variant == 'same_data' and held_out == 'covtype'")
    assert c["score"].isna().all() and set(c["status"]) == {"denominator 0.05 below 0.1"}
    left = tight["normalised_summary"].query("variant == 'same_data'").set_index("difference")
    assert left.loc[primary, "n_blocks"] == 1 and left.loc[primary, "n_blocks_without_scale"] == 4


def test_write_lobo_adds_the_normalised_tables_and_says_how_the_choice_was_scored(tmp_path):
    out = make_out_dir(tmp_path / "o")
    paths = S.write_lobo(out, plan_from_runs=True, train_score="normalised", min_denominator=0.0)
    rep = out / "report" / "lobo"
    for name in ("lobo_normalised.csv", "lobo_normalised_differences.csv", "lobo_normalised_summary.csv"):
        assert rep / name in paths and (rep / name).exists()
    md = (rep / "lobo.md").read_text()
    assert "Training score: `normalised`" in md and "On the scale of each held-out block" in md


def test_the_held_out_choice_checks_its_settings_against_the_declared_analysis(tmp_path, monkeypatch):
    import json

    from conf_pipeline import declared as D

    _isolate_lobo_globals(monkeypatch)
    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [], "heldout_choice": {
        "comparator": "default", "train_score": "raw", "train_scale": "selector", "min_denominator": 0.02}}))
    out = tmp_path / "full_v2"
    (out / "campaign").mkdir(parents=True)
    (out / "campaign" / "manifest.json").write_text(json.dumps(
        {"config": {"declared_analysis": {"file": "declared.json", "sha256": D.sha256_of(path)}}}))
    base = ["--out-dir", str(out), "--lobo", "--declared", str(path), "--lobo-min-denominator", "0.02"]
    with pytest.raises(SystemExit, match="heldout_choice.comparator = 'scaled_default'"):
        S.main(base)                                                    # the code's own primary, not the declared one
    with pytest.raises(SystemExit, match="heldout_choice.train_score = 'normalised'"):
        S.main([*base, "--lobo-comparator", "default", "--lobo-score", "normalised"])
    assert not (out / "report").exists()


def test_an_exploratory_held_out_choice_is_written_apart(tmp_path, monkeypatch):
    _isolate_lobo_globals(monkeypatch)
    out = make_out_dir(tmp_path / "o")
    S.main(["--out-dir", str(out), "--lobo", "--lobo-plan-from-runs", "--lobo-comparator", "default", "--exploratory"])
    assert (out / "report" / "exploratory" / "lobo" / "lobo.md").exists()
    assert not (out / "report" / "lobo").exists()
```

Thêm vào cuối `tests/test_v2_campaign_files.py`:

```python
def test_the_held_out_choice_step_is_handed_exactly_the_declared_settings():
    plan = runall.load_plan(DIR / "v2_all.json")
    args = next(s for s in plan["steps"] if s["name"] == "full_v2 held-out choice")["args"]
    arg = lambda flag: args[args.index(flag) + 1]  # noqa: E731
    hc = B.DECLARED["heldout_choice"]
    assert (arg("--lobo-comparator"), arg("--lobo-score"), arg("--lobo-train-scale"),
            float(arg("--lobo-min-denominator"))) == (hc["comparator"], hc["train_score"], hc["train_scale"],
                                                      hc["min_denominator"])
    assert "--lobo" in args and "--lobo-frozen-selector" in args and "heldout_choice" in B.DECLARED["placeholders"]
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_selection.py tests/test_v2_campaign_files.py -q`
Expected: bảy test mới FAIL (`set_primary_comparator`, `lobo_normalised_tables`, tham số `train_score` chưa có; bước chưa có cờ mới).

- [ ] **Step 3: Đối chứng của hiệu chính**

Trong `conf_pipeline/selection.py`, thêm ngay sau hàm `drop_scaled_default_selector`:

```python
#: The regimes whose selector the primary difference may be read against (``--lobo-comparator``).
LOBO_COMPARATORS: tuple[str, ...] = ("default", "scaled_default")


def set_primary_comparator(regime: str) -> None:
    """Make ``Q_online,test(a_lobo_target) - Q_online,test(a_lobo_<regime>)`` the primary difference of this
    process (idempotent): it moves to the head of ``LOBO_CONTRASTS``. No selector, regime or contrast is added
    or removed, so every selector still reads the same panel."""
    global LOBO_PRIMARY, LOBO_CONTRASTS
    if regime not in LOBO_COMPARATORS:
        raise SystemExit(f"--lobo-comparator must be one of {LOBO_COMPARATORS}, got {regime!r}")
    selector = f"lobo_{regime}"
    if selector not in LOBO_SELECTORS:
        raise SystemExit(f"{selector} is not among the selectors of this reading ({', '.join(LOBO_SELECTORS)})")
    LOBO_PRIMARY = ("lobo_target", selector)
    LOBO_CONTRASTS = (LOBO_PRIMARY,) + tuple(c for c in LOBO_CONTRASTS if c != LOBO_PRIMARY)
```

- [ ] **Step 4: Điểm huấn luyện trên thang của khối**

Thêm ngay trước hàm `lobo_once`:

```python
#: How a selector's training score combines the training blocks: the mean of the block scores as they are, or
#: of the scores put on each block's own scale.
TRAIN_SCORES: tuple[str, ...] = ("raw", "normalised")
#: Whose scores give a training block its scale: the selector's own regime, or ``PRIMARY_TARGET``'s.
TRAIN_SCALES: tuple[str, ...] = ("selector", "target")


def _train_scores(block_scores: dict, regime: str, cands: list[str], train_score: str = "raw",
                  train_scale: str = "selector", min_denominator: float = 0.0) -> dict[str, float]:
    """An algorithm's training score under ``regime``: the mean over the training blocks of its block scores
    (``raw``), or of those scores on the block's own scale (``normalised``): ``(q - mean) / (best - mean)``
    over the candidates, the mean and the best read on the regime's own scores (``train_scale`` ``selector``)
    or on ``PRIMARY_TARGET``'s (``target``). A block then weighs by where an algorithm stands in it, not by how
    high the block scores. A block without spread, or with a spread below ``min_denominator``, is left out;
    with every block left out no algorithm has a score and nothing is chosen."""
    mine = block_scores[regime]
    if train_score == "raw":
        return {a: float(np.mean(list(mine[a].values()))) for a in cands if mine[a]}
    ref = mine if train_scale == "selector" else block_scores[PRIMARY_TARGET]
    out: dict[str, list[float]] = {a: [] for a in cands}
    for b in sorted({b for a in cands for b in mine[a]}):
        vals = [ref[a][b] for a in cands if b in ref[a]]
        if len(vals) < 2:
            continue
        centre = float(np.mean(vals))
        den = float(max(vals)) - centre
        if den <= LOBO_TIE_TOL or den < min_denominator - LOBO_TIE_TOL:
            continue
        for a in cands:
            if b in mine[a]:
                out[a].append((mine[a][b] - centre) / den)
    return {a: float(np.mean(v)) for a, v in out.items() if v}
```

Trong `lobo_once`: thêm vào cuối chữ ký ba tham số `train_score: str = "raw", train_scale: str = "selector", min_denominator: float = 0.0`; thêm vào docstring câu "``train_score``, ``train_scale`` and ``min_denominator``: how a regime's training score combines the blocks (``_train_scores``)."; và thay hai dòng

```python
            scores = {a: float(np.mean(list(block_scores[regime][a].values())))
                      for a in cands if block_scores[regime][a]}
```

bằng

```python
            scores = _train_scores(block_scores, regime, cands, train_score, train_scale, min_denominator)
```

Trong `lobo_real`: thêm vào cuối chữ ký cùng ba tham số với cùng mặc định; trong hàm con `run`, thêm ba đối số đó vào cuối lời gọi `lobo_once(...)` (sau `plan.get("problems", ())`).

- [ ] **Step 5: Điểm kiểm trên thang của khối giữ riêng**

Thêm ngay sau hàm `_lobo_summary`:

```python
LOBO_NORMALISED_COLS = ["variant", "held_out", "selector", "pick", "q_test", "q_random", "best_test",
                        "denominator", "score", "status"]


def lobo_normalised(rows: pd.DataFrame, min_denominator: float = 0.0) -> pd.DataFrame:
    """Each selector's test quality on the scale of its held-out block (``LOBO_NORMALISED_COLS``), from
    ``lobo_real``'s ``folds``: ``score = (q_test - q_random) / (best_test - q_random)``, with ``q_random`` the
    uniform pick's expected quality on the block (the ``random`` selector's ``q_test``: the mean over the
    candidates) and ``best_test`` the best candidate's. 1 is the block's winner, 0 a uniform pick. ``status``
    says why a block has no scale: no test reading, no spread among the candidates, or a spread below
    ``min_denominator``."""
    out = []
    for (variant, held), g in rows.groupby(["variant", "held_out"], sort=True):
        rand = pd.to_numeric(g.loc[g["selector"] == "random", "q_test"], errors="coerce")
        q_random = float(rand.iloc[0]) if len(rand) else np.nan
        best = float(pd.to_numeric(g["best_test"], errors="coerce").iloc[0])
        den = best - q_random
        if np.isnan(den):
            status = "no test reading"
        elif den <= _EPS:
            status = "no spread among the candidates"
        elif den < min_denominator - _EPS:
            status = f"denominator {den:.4g} below {min_denominator:g}"
        else:
            status = "ok"
        for r in g.to_dict("records"):
            q = pd.to_numeric(pd.Series([r["q_test"]]), errors="coerce").iloc[0]
            read = status == "ok" and not np.isnan(q)
            out.append({"variant": variant, "held_out": held, "selector": r["selector"], "pick": r["pick"],
                        "q_test": q, "q_random": q_random, "best_test": best, "denominator": den,
                        "score": (float(q) - q_random) / den if read else np.nan, "status": status})
    return pd.DataFrame(out, columns=LOBO_NORMALISED_COLS)


def lobo_normalised_tables(rows: pd.DataFrame, status: pd.DataFrame, min_denominator: float = 0.0) -> dict:
    """The held-out reading on the scale of each block: ``normalised`` (``lobo_normalised``),
    ``normalised_differences`` (per held-out block, every ``LOBO_CONTRASTS`` pair as a difference of scores)
    and ``normalised_summary`` (per variant and difference: the blocks with a scale, their mean with a Student
    interval, the blocks above and below zero, and the exact sign-flip p with the smallest p that number of
    blocks allows). Like the raw summary, a variant whose primary reading is not eligible (``status``:
    ``lobo_real``'s) is left undefined. Every block weighs the same whatever its level of ARI."""
    from . import inference as I

    norm = lobo_normalised(rows, min_denominator) if len(rows) else pd.DataFrame(columns=LOBO_NORMALISED_COLS)
    eligible = set(status.loc[status["analysis_status"] == "eligible", "variant"]) if len(status) else set()
    diffs = []
    for (variant, held), g in norm.groupby(["variant", "held_out"], sort=True):
        score = dict(zip(g["selector"], g["score"]))
        row = {"variant": variant, "held_out": held, "status": g["status"].iloc[0],
               "denominator": g["denominator"].iloc[0]}
        for a, b in LOBO_CONTRASTS:
            sa, sb = score.get(a, np.nan), score.get(b, np.nan)
            row[f"{a}_minus_{b}"] = (sa - sb) if not (pd.isna(sa) or pd.isna(sb)) else np.nan
        diffs.append(row)
    diffs = pd.DataFrame(diffs)
    summary = []
    for variant, g in (diffs.groupby("variant", sort=True) if len(diffs) else ()):
        read = variant in eligible
        for a, b in LOBO_CONTRASTS:
            col = f"{a}_minus_{b}"
            v = pd.to_numeric(g[col], errors="coerce").dropna().tolist() if read else []
            test = I.sign_flip_exact(v)
            mean, low, high = I.t_interval(v)
            summary.append({"variant": variant, "difference": col, "primary": (a, b) == LOBO_PRIMARY,
                            "analysis_status": "eligible" if read else "ineligible",
                            "n_blocks_expected": int(len(g)), "n_blocks": test["n"],
                            "n_blocks_without_scale": int((g["status"] != "ok").sum()), "mean": mean,
                            "t_low": low, "t_high": high, "n_above_0": int(sum(x > _EPS for x in v)),
                            "n_below_0": int(sum(x < -_EPS for x in v)), "p": test["p"], "p_min": test["p_min"]})
    return {"normalised": norm, "normalised_differences": diffs, "normalised_summary": pd.DataFrame(summary)}
```

- [ ] **Step 6: `write_lobo`, markdown và dòng lệnh**

Trong `write_lobo`: thêm vào cuối chữ ký `train_score: str = "raw", train_scale: str = "selector", min_denominator: float = 0.0`; thay dòng `res = lobo_real(tw, col, band, plan=plan, runs=runs, reduced_panel=reduced_panel)` bằng

```python
    res = lobo_real(tw, col, band, plan=plan, runs=runs, reduced_panel=reduced_panel, train_score=train_score,
                    train_scale=train_scale, min_denominator=min_denominator)
    res.update(lobo_normalised_tables(res["folds"], res["status"], min_denominator))
    res["settings"] = {"train_score": train_score, "train_scale": train_scale, "min_denominator": min_denominator}
```

và thay tuple tên bảng của vòng lặp ghi CSV đầu tiên `("status", "folds", "training_scores", "differences", "summary", "loso")` bằng

```python
    for name in ("status", "folds", "training_scores", "differences", "summary", "loso", "normalised",
                 "normalised_differences", "normalised_summary"):
```

Thêm vào docstring của `write_lobo`: "``lobo_normalised*.csv``: the same reading on the scale of each held-out block (``lobo_normalised_tables``). ``train_score``, ``train_scale`` and ``min_denominator`` as in ``lobo_once``."

Trong `_lobo_markdown`: ngay sau dòng `lines.append(f"- Practical threshold: {band:g} {metric.upper()}.")` thêm

```python
    st = res.get("settings") or {}
    if st:
        how = (f" (each training block on its own scale, read on the scores of the {st['train_scale']})"
               if st["train_score"] == "normalised" else " (the mean of the training blocks' scores as they are)")
        lines.append(f"- Training score: `{st['train_score']}`{how}. A block whose candidates differ by less than "
                     f"{st['min_denominator']:g}, or not at all, has no scale.")
```

và ngay trước khối `if len(res["loso"]):` thêm

```python
    if len(res.get("normalised_summary", ())):
        lines += ["## On the scale of each held-out block", "",
                  "Each selector's test quality as (q - q_random) / (q_best - q_random) on its held-out block: 1 "
                  "for the block's best candidate, 0 for a uniform pick among the candidates. A difference between "
                  "two selectors is then a share of that distance, and every block weighs the same whatever its "
                  "level of ARI. `p` is the exact sign-flip test over the blocks with a scale and `p_min` the "
                  "smallest p that number of blocks allows; the Student interval is descriptive.", "",
                  _table(res["normalised_summary"]), "", _table(res["normalised_differences"]), ""]
```

Trong `main`: thêm các cờ ngay sau cờ `--lobo-plan-from-runs`:

```python
    parser.add_argument("--lobo-comparator", default=None, choices=LOBO_COMPARATORS,
                        help="with --lobo: the regime whose selector the primary difference is read against "
                             "(default: the scaled default, or the default where the former is left out)")
    parser.add_argument("--lobo-score", default="raw", choices=TRAIN_SCORES,
                        help="with --lobo: how a selector's training score combines the training blocks")
    parser.add_argument("--lobo-train-scale", default="selector", choices=TRAIN_SCALES,
                        help="with --lobo-score normalised: whose scores give a training block its scale")
    parser.add_argument("--lobo-min-denominator", type=float, default=0.0,
                        help="with --lobo: the smallest best-minus-uniform distance a block is normalised on "
                             "(a placeholder)")
    parser.add_argument("--declared", default=None, help="with --lobo: the declared analysis (default: the campaigns' file)")
    parser.add_argument("--exploratory", action="store_true",
                        help="with --lobo: read with settings the dir's declared analysis does not state, into "
                             "<out-dir>/report/exploratory/lobo/")
```

thêm hai mục vào tuple của vòng lặp kiểm "belongs to --lobo": `("--lobo-comparator", args.lobo_comparator is not None)` và `("--exploratory", args.exploratory)`; ngay sau khối `if args.lobo_without_scaled_default: drop_scaled_default_selector()` thêm

```python
    if args.lobo_comparator is not None:
        set_primary_comparator(args.lobo_comparator)
```

và thay khối `if args.lobo:` bằng

```python
    if args.lobo:
        from . import declared as D

        out_dir = Path(args.out_dir)
        declared = None if args.exploratory else D.of_dir(out_dir, Path(args.declared) if args.declared else None)
        if declared is not None:
            for key, given in (("comparator", LOBO_PRIMARY[1].removeprefix("lobo_")), ("train_score", args.lobo_score),
                               ("train_scale", args.lobo_train_scale),
                               ("min_denominator", args.lobo_min_denominator)):
                D.require(declared, f"heldout_choice.{key}", given)
        rep_dir = out_dir / C.REPORT_DIR.name / "exploratory" if args.exploratory else None
        for p in write_lobo(out_dir, rep_dir=rep_dir, metric=args.metric, band=args.band,
                            fill=not args.no_fill_identical,
                            config=Path(args.campaign_config) if args.campaign_config else None,
                            reduced_panel=args.reduced_panel, plan_from_runs=args.lobo_plan_from_runs,
                            train_score=args.lobo_score, train_scale=args.lobo_train_scale,
                            min_denominator=args.lobo_min_denominator):
            print(p)
        return
```

- [ ] **Step 7: `build_v2.py`**

Thêm vào `DECLARED`, ngay sau khoá `"headroom"`:

```python
    # the held-out choice of an algorithm (selection --lobo): the selector the online-based choice is compared
    # with, how a selector's training score combines the training blocks, and the smallest spread a block is
    # put on its own scale with
    "heldout_choice": {"comparator": "default", "train_score": "raw", "train_scale": "selector",
                       "min_denominator": 0.02},
```

thêm `"heldout_choice"` vào `placeholders` (trước `"axis_rule"`), và trong `plan` thay phần tử

```python
            ("full_v2 held-out choice", "conf_pipeline.selection", ["--out-dir", full, "--lobo",
                                                                    "--lobo-frozen-selector"]),
```

bằng

```python
            ("full_v2 held-out choice", "conf_pipeline.selection",
             ["--out-dir", full, "--lobo", "--lobo-frozen-selector",
              "--lobo-comparator", DECLARED["heldout_choice"]["comparator"],
              "--lobo-score", DECLARED["heldout_choice"]["train_score"],
              "--lobo-train-scale", DECLARED["heldout_choice"]["train_scale"],
              "--lobo-min-denominator", str(DECLARED["heldout_choice"]["min_denominator"])]),
```

Rồi sinh lại: `.venv/bin/python -m conf_pipeline.campaigns.build_v2`

- [ ] **Step 8: Runbook**

Trong `docs/FULL_RUN_V2.md`, mục 7, ở chỗ nói về bước `full_v2 held-out choice`, thêm: "Đối chứng của hiệu chính, cách tính điểm huấn luyện và mẫu số nhỏ nhất lấy từ khoá `heldout_choice` của file khai báo (đều còn là giá trị tạm). Ngoài các bảng theo ARI, bước này ghi `lobo_normalised*.csv`: cùng phép đọc trên thang của từng khối giữ riêng, kèm p đổi dấu chính xác trên các khối có thang." Nếu mục 7 chưa có dòng nào về bước này thì thêm một gạch đầu dòng với nội dung đó.

- [ ] **Step 9: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_selection.py tests/test_v2_campaign_files.py tests/test_conf_followup.py tests/test_v2_release.py -q`
Expected: mọi test PASS (các test cũ của `--lobo` không đổi kết quả: mặc định là `raw`).

- [ ] **Step 10: Câu commit gợi ý (không chạy git)**

`feat(prelock): the held-out choice on the scale of each block, a named comparator, settings checked against the declaration`

---

### Task 6: Sai số chuẩn của hiệu ghép cặp, hiệu ứng theo thuật toán, bỏ lần lượt từng thuật toán

`aggregate_contrast` đang cho mỗi ô (thuật toán, luồng) một trung bình trên các lần lặp và không nói trung bình đó chắc tới đâu; báo cáo chỉ in số gộp trên các thuật toán.

**Files:**
- Modify: `conf_pipeline/analysis_support.py` (`VERDICTS`, `replicate_summary`, `aggregate_contrast`)
- Modify: `conf_pipeline/report.py` (`contrast_tables`, `write_contrasts`, cờ `--level`)
- Test: `tests/test_conf_report.py`

**Interfaces:**
- Consumes: `inference.paired_se`, `inference.t_interval` (kế hoạch 1).
- Produces:
  - `analysis_support.VERDICTS = ("above", "below", "undecided", "no replicate")`;
  - `analysis_support.replicate_summary(deltas, level: float = 0.95) -> dict` với các khoá `n_replicates, se, t_low, t_high, replicate_status, verdict`;
  - `aggregate_contrast(pairs, threshold, n_boot, boot_seed, level=0.95)`: bảng `cells` thêm cột `se, t_low, t_high, replicate_status, verdict`; bảng `groups` thêm cột `n_cells_above, n_cells_below, n_cells_undecided, n_cells_no_replicate` ở mức `group`, cột `n_blocks_above_0, n_blocks_below_0` ở mức `per_algorithm`, và các hàng mức mới `without_algorithm`;
  - `report.contrast_tables(..., level=0.95)`, `report.write_contrasts(..., level=0.95)`, cờ `--level` của `python -m conf_pipeline.report --contrasts`.

- [ ] **Step 1: Viết test**

Trong `tests/test_conf_report.py`, thêm ngay sau `test_variants_of_a_source_are_averaged_before_the_sources_and_seeds_add_no_block`:

```python
def _pairs(rows):
    return pd.DataFrame([{"algo": a, "fold": f, "group": g, "block": b, "replicate": r, "delta": d, "n_common": 5}
                         for a, f, g, b, r, d in rows])


def test_a_cell_carries_the_standard_error_of_its_replicates_and_a_verdict_from_their_interval():
    pairs = _pairs([("A", "covtype", "real", "covtype", s, d) for s, d in zip((101, 102, 103), (0.10, 0.12, 0.14))]
                   + [("B", "covtype", "real", "covtype", s, d) for s, d in zip((101, 102, 103), (-0.2, 0.3, 0.1))]
                   + [("C", "covtype", "real", "covtype", "fixed", 0.4)]
                   + [("D", "covtype", "real", "covtype", s, 0.05) for s in (101, 102)])
    agg = AS.aggregate_contrast(pairs, n_boot=50)
    cells = agg["cells"].set_index("algo")
    assert cells.loc["A", "se"] == pytest.approx(0.02 / 3 ** 0.5) and cells.loc["A", "verdict"] == "above"
    assert cells.loc["A", "t_low"] > 0 and cells.loc["A", "n_replicates"] == 3
    assert cells.loc["B", "verdict"] == "undecided" and cells.loc["B", "t_low"] < 0 < cells.loc["B", "t_high"]
    assert cells.loc["C", "replicate_status"] == "no replicate" and cells.loc["C", "verdict"] == "no replicate"
    assert _math.isnan(cells.loc["C", "se"])                                 # one replicate: no error, not zero
    assert cells.loc["D", "replicate_status"] == "replicates identical" and cells.loc["D", "verdict"] == "no replicate"
    assert _math.isnan(cells.loc["D", "se"])
    real = agg["groups"].query("level == 'group' and unit == 'real'").iloc[0]
    assert (real["n_cells_above"], real["n_cells_below"], real["n_cells_undecided"],
            real["n_cells_no_replicate"]) == (1, 0, 1, 2)
    wide = AS.aggregate_contrast(pairs, n_boot=50, level=0.5)["cells"].set_index("algo")
    assert wide.loc["A", "t_low"] > cells.loc["A", "t_low"]                  # a lower level: a narrower interval


def test_per_algorithm_effects_and_the_mean_without_each_algorithm_stand_beside_the_pooled_one():
    pairs = _pairs([("A", "covtype", "real", "covtype", 101, 0.9), ("B", "covtype", "real", "covtype", 101, 0.0),
                    ("A", "kdd99", "real", "kdd99", 101, 0.5), ("B", "kdd99", "real", "kdd99", 101, -0.1)])
    g = AS.aggregate_contrast(pairs, n_boot=50)["groups"].set_index(["level", "unit"])
    assert g.loc[("group", "real"), "delta_block_mean"] == pytest.approx((0.45 + 0.2) / 2)
    assert g.loc[("per_algorithm", "real/A"), "delta_block_mean"] == pytest.approx(0.7)
    assert g.loc[("per_algorithm", "real/B"), ["n_blocks_above_0", "n_blocks_below_0"]].tolist() == [0, 1]
    assert g.loc[("without_algorithm", "real/without A"), "delta_block_mean"] == pytest.approx(-0.05)
    assert g.loc[("without_algorithm", "real/without B"), "delta_block_mean"] == pytest.approx(0.7)
    assert g.loc[("without_algorithm", "real/without A"), "n_algorithms"] == 1
    assert g.loc[("without_algorithm", "real/without A"), ["n_blocks", "n_blocks_below_0"]].tolist() == [2, 1]


def test_the_contrast_report_prints_replicate_verdicts_per_algorithm_effects_and_leave_one_algorithm_out(tmp_path):
    from tests._split_fixture import make_out_dir

    out = make_out_dir(tmp_path / "o", arms=("default", "scaled_default", "confstream", "frozen_prefix"))
    report.write_contrasts(out, level=0.9)
    rep = out / "report" / "contrasts"
    cells = pd.read_csv(rep / "cells.csv")
    assert {"se", "t_low", "t_high", "replicate_status", "verdict"} <= set(cells.columns)
    fixed = cells.query("contrast == 'scaled_default-default' and subset == 'all'")
    assert len(fixed) and (fixed["replicate_status"] == "no replicate").all()   # two fixed arms: one replicate
    groups = pd.read_csv(rep / "groups.csv")
    assert {"group", "per_algorithm", "without_algorithm"} <= set(groups["level"])
    md = (rep / "contrasts.md").read_text()
    assert "**Replicates.**" in md and "level 0.9" in md and "/without " in md
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_report.py -q -k "standard_error or per_algorithm_effects or replicate_verdicts"`
Expected: ba test FAIL (cột `se` chưa có; mức `without_algorithm` chưa có; `write_contrasts` chưa nhận `level`).

- [ ] **Step 3: `analysis_support.py`**

Thêm ngay trước hàm `aggregate_contrast`:

```python
#: What the replicates of one (algorithm, stream) say about a paired difference.
VERDICTS: tuple[str, ...] = ("above", "below", "undecided", "no replicate")


def replicate_summary(deltas, level: float = 0.95) -> dict:
    """The error of a mean paired difference over its replicates: their number, the standard error of the
    mean (``inference.paired_se``), the Student interval at ``level`` and a verdict: ``above`` or ``below``
    when the interval excludes zero, ``undecided`` when it holds zero. A difference that rests on one
    replicate (``replicate_status`` ``no replicate``), or on replicates that all give the same value
    (``replicates identical``: a deterministic pair, with no spread to estimate an error from), has no
    standard error and the verdict ``no replicate``: it is neither a tie nor a difference without error."""
    from . import inference as I

    v = [float(x) for x in deltas if x is not None and not (isinstance(x, float) and math.isnan(x))]
    out = {"n_replicates": len(v), "se": math.nan, "t_low": math.nan, "t_high": math.nan,
           "replicate_status": "ok", "verdict": "no replicate"}
    if len(v) < 2:
        out["replicate_status"] = "no replicate"
        return out
    se = I.paired_se(v)
    if se <= _EPS:
        out["replicate_status"] = "replicates identical"
        return out
    _, low, high = I.t_interval(v, level)
    out.update(se=se, t_low=low, t_high=high, verdict="above" if low > 0 else "below" if high < 0 else "undecided")
    return out
```

Trong `aggregate_contrast`: đổi chữ ký thành

```python
def aggregate_contrast(pairs: pd.DataFrame, threshold: float = THRESHOLD, n_boot: int = 2000,
                       boot_seed: int = 0, level: float = 0.95) -> dict[str, pd.DataFrame]:
```

sửa docstring: ở mục ``cells`` thêm "the standard error of that mean over the replicates, its Student interval at ``level`` and a verdict (``replicate_summary``)"; ở mục ``groups`` thêm "the cells by verdict (``n_cells_<verdict>``); ``per_algorithm`` rows: per algorithm, the mean over blocks and the blocks above and below zero; ``without_algorithm`` rows: the mean over blocks recomputed with that algorithm left out".

Ngay sau hai dòng gán `cells["above_threshold"]` và `cells["below_threshold"]`, thêm:

```python
    keys = ["algo", "fold", "group", "block"]
    reps = {key: replicate_summary(g["delta"].tolist(), level) for key, g in p.groupby(keys, sort=True)}
    for col in ("se", "t_low", "t_high", "replicate_status", "verdict"):
        cells[col] = [reps[key][col] for key in zip(*(cells[k] for k in keys))]
```

Trong vòng lặp dựng `rows` của `groups`: thêm vào dict của hàng `"level": "group"` (sau dòng `**{f"n_point_{s}": ...}`)

```python
            **{f"n_cells_{v.replace(' ', '_')}": int((csub["verdict"] == v).sum()) for v in VERDICTS},
```

và thay vòng lặp `for algo, g in absub.groupby("algo", sort=True):` cùng thân của nó bằng

```python
        for algo, g in absub.groupby("algo", sort=True):
            rows.append({"level": "per_algorithm", "unit": f"{group}/{algo}",
                         "delta_block_mean": float(g["delta"].mean()), "n_blocks": int(len(g)),
                         "n_blocks_above_0": int((g["delta"] > _EPS).sum()),
                         "n_blocks_below_0": int((g["delta"] < -_EPS).sum()), "n_algorithms": 1,
                         "n_cells": int(len(csub[csub["algo"] == algo]))})
        for algo in sorted(absub["algo"].unique()):
            rest = absub[absub["algo"] != algo]
            if rest.empty:
                continue
            left = rest.groupby(["group", "block"], sort=True)["delta"].mean()
            rows.append({"level": "without_algorithm", "unit": f"{group}/without {algo}",
                         "delta_block_mean": float(left.mean()), "n_blocks": int(len(left)),
                         "n_blocks_above_0": int((left > _EPS).sum()),
                         "n_blocks_below_0": int((left < -_EPS).sum()),
                         "n_algorithms": int(rest["algo"].nunique()),
                         "n_cells": int(len(csub[csub["algo"] != algo]))})
```

Trước khi sửa, chạy `grep -rn "per_algorithm\|\"level\"" conf_pipeline/*.py` để chắc không bộ đọc nào coi mọi hàng khác `group` là `per_algorithm`; nếu có, sửa bộ đọc đó thành lọc đúng `level == "per_algorithm"` và ghi vào báo cáo.

- [ ] **Step 4: `report.py`**

Trong `contrast_tables`: thêm tham số `level: float = 0.95` vào cuối chữ ký và đổi lời gọi thành `agg = AS.aggregate_contrast(q, threshold, n_boot, boot_seed, level)`.

Trong `write_contrasts`: đổi chữ ký thành

```python
def write_contrasts(out_dir: Path, rep_dir: Path | None = None, threshold: float = C.MIN_CEILING_GAIN,
                    level: float = 0.95) -> list[Path]:
```

đổi `t = contrast_tables(out_dir, threshold)` thành `t = contrast_tables(out_dir, threshold, level=level)`; chèn vào danh sách `lines` ban đầu, ngay sau phần tử cuối của đoạn "**Point support.**" (phần tử `""` đứng sau câu kết thúc bằng "nothing here is recomputed on the intersection of points."):

```python
        "**Replicates.** Per (algorithm, stream), `cells.csv` gives the standard error of the mean paired "
        f"difference over its replicates (`se`), its Student interval at level {level:g} (`--level`, a conventional "
        "default, not a decision) and a verdict: `above` or `below` when the interval excludes zero, `undecided` "
        "when it holds zero. A replicate is a tuner seed on a real stream and a realisation (a data seed with its "
        "tuner seed) on a generated one, so `se` is the tuner's noise on the former and the data's with the "
        "tuner's on the latter. A cell with one replicate, or whose replicates all give the same difference (a "
        "deterministic pair), has no standard error and is counted as `no replicate`, never as a tie. The mean "
        "over algorithms hides the sign of the effect for each of them: below every pooled table stand the "
        "effect per algorithm and the pooled mean with each algorithm left out.", "",
```

trong vòng lặp `for a, b, what in CONTRASTS:`, thêm bốn tên cột vào cuối danh sách `cols`: `"n_cells_above", "n_cells_below", "n_cells_undecided", "n_cells_no_replicate"`; và ngay sau khối

```python
        if len(main):
            lines += [_md_table(main, cols, 4), ""]
        else:
            lines += ["No common reading: one of the arms did not run here.", ""]
```

thêm

```python
        by_algo = (g[(g["contrast"] == f"{a}-{b}") & g["level"].isin(["per_algorithm", "without_algorithm"])
                     & (g["metric"] == "ari") & (g["subset"] == "all")] if len(g) else g)
        if len(by_algo):
            lines += ["Per algorithm (its mean over source blocks) and the pooled mean with each algorithm left "
                      "out (ARI, every cell):", "",
                      _md_table(by_algo, ["level", "unit", "delta_block_mean", "n_blocks", "n_blocks_above_0",
                                          "n_blocks_below_0", "n_algorithms", "n_cells"], 4), ""]
```

Trong `main`: thêm cờ

```python
    parser.add_argument("--level", type=float, default=0.95,
                        help="with --contrasts: the level of the Student interval a cell's verdict is read from")
```

và đổi lời gọi thành `write_contrasts(Path(args.out_dir), threshold=args.threshold, level=args.level)`.

- [ ] **Step 5: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_report.py tests/test_v2_readings_declared.py tests/test_conf_selection.py -q`
Expected: mọi test PASS. Một test cũ có thể so đúng danh sách cột của `cells` hoặc `groups`; nếu vậy thì thêm các cột mới vào danh sách chờ của test đó, không bỏ cột khỏi code.

- [ ] **Step 6: Câu commit gợi ý (không chạy git)**

`feat(prelock): the standard error of a paired difference per cell, per-algorithm effects and leave-one-algorithm-out`

---

### Task 7: Thắng, hoà, thua theo hiệu ghép cặp; `se` trong các phép đọc theo bản sinh

Dải nhiễu của `analyze.win_tie_loss` là độ lệch chuẩn của từng nhánh, không phải sai số của hiệu; với nhánh cố định tất định nó bằng 0. Task này đặt cách đọc theo hiệu ghép cặp bên cạnh, giữ dải nhiễu làm cột phụ.

**Files:**
- Modify: `conf_pipeline/analyze.py` (`PWTL_COLS`, `replicate_seeds`, `paired_win_tie_loss`, `write_analysis`, `_markdown`)
- Modify: `conf_pipeline/followup.py` (`pair_equivalence`, đoạn markdown của `cmd_equivalence`)
- Modify: `conf_pipeline/readings_v2.py` (`factor_effects`, `stationary_controls`, `_groups_of`)
- Test: `tests/test_conf_analyze.py`, `tests/test_conf_followup.py`, `tests/test_v2_readings.py`

**Interfaces:**
- Consumes: `analysis_support.replicate_summary` (Task 6); `inference.paired_se` (kế hoạch 1); `followup.pair_equivalence` sau Task 4.
- Produces:
  - `analyze.replicate_seeds(runs: pd.DataFrame, metric: str = TAIL) -> pd.DataFrame` (cột `algo, fold, arm, seed, value`);
  - `analyze.paired_win_tie_loss(seeds: pd.DataFrame, arm: str, other: str = "default", level: float = 0.95) -> pd.DataFrame` (cột `PWTL_COLS = ["algo", "wins", "ties", "losses", "no_replicate", "n_folds"]`), ghi ra `paired_win_tie_loss_<arm>.csv`;
  - `followup.pair_equivalence(..., level: float = 0.95)`: thêm cột `se, n_replicates, replicate_status, verdict`;
  - cột `se` trong các bảng của `readings_v2.factor_effects`, `stationary_controls`, `_groups_of`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_conf_analyze.py`:

```python
def test_paired_win_tie_loss_reads_the_error_of_the_difference_not_each_arms_own_spread():
    rows = []
    for s, online in zip((101, 102, 103), (0.50, 0.52, 0.54)):              # a steady gain over a fixed default
        rows += [{"algo": "A", "fold": "covtype", "arm": "confstream", "seed": s, "value": online},
                 {"algo": "A", "fold": "covtype", "arm": "default", "seed": s, "value": 0.40}]
    for s, online in zip((101, 102, 103), (0.2, 0.6, 0.4)):                 # a gain lost in the spread
        rows += [{"algo": "A", "fold": "kdd99", "arm": "confstream", "seed": s, "value": online},
                 {"algo": "A", "fold": "kdd99", "arm": "default", "seed": s, "value": 0.3}]
    rows += [{"algo": "A", "fold": "shuttle", "arm": "confstream", "seed": 101, "value": 0.9},   # one seed only
             {"algo": "A", "fold": "shuttle", "arm": "default", "seed": 101, "value": 0.1}]
    (r,) = analyze.paired_win_tie_loss(pd.DataFrame(rows), "confstream").to_dict("records")
    assert (r["wins"], r["ties"], r["losses"], r["no_replicate"], r["n_folds"]) == (1, 1, 0, 1, 3)
    assert analyze.paired_win_tie_loss(pd.DataFrame(rows), "frozen_prefix").empty


def test_the_analysis_writes_the_paired_reading_beside_the_band(tmp_path):
    from tests._split_fixture import make_out_dir

    out = make_out_dir(tmp_path / "o", arms=("default", "scaled_default", "confstream", "frozen_prefix"))
    paths = analyze.write_analysis(out)
    rep = next(p for p in paths if p.name == "win_tie_loss_confstream.csv").parent
    paired = pd.read_csv(rep / "paired_win_tie_loss_confstream.csv")
    assert list(paired.columns) == analyze.PWTL_COLS and (paired["n_folds"] > 0).all()
    assert (paired[["wins", "ties", "losses", "no_replicate"]].sum(axis=1) == paired["n_folds"]).all()
    md = next(p for p in paths if p.suffix == ".md").read_text()
    assert "by paired differences" in md
```

Trong `tests/test_conf_followup.py`, thêm ngay sau `test_the_noise_band_and_equivalence_are_different_readings`:

```python
def test_a_pair_reads_the_standard_error_of_its_paired_differences_and_keeps_the_band_beside_it():
    seeds = pd.DataFrame([
        *[{"algo": "A", "fold": "covtype", "arm": "confstream", "seed": s, "value": v} for s, v in zip((1, 2, 3), (0.3, 0.5, 0.7))],
        *[{"algo": "A", "fold": "covtype", "arm": "frozen_prefix", "seed": s, "value": 0.4} for s in (1, 2, 3)],
        *[{"algo": "A", "fold": "kdd99", "arm": "confstream", "seed": s, "value": v} for s, v in zip((1, 2, 3), (0.51, 0.52, 0.53))],
        *[{"algo": "A", "fold": "kdd99", "arm": "frozen_prefix", "seed": s, "value": 0.5} for s in (1, 2, 3)],
        {"algo": "A", "fold": "shuttle", "arm": "confstream", "seed": 1, "value": 0.9},
        {"algo": "A", "fold": "shuttle", "arm": "frozen_prefix", "seed": 1, "value": 0.1},
    ])
    summary = seeds.groupby(["algo", "fold", "arm"])["value"].agg(["mean", "std"]).reset_index().rename(
        columns={"mean": TAIL, "std": "lag_ari_win_tail_sd"})
    summary["lag_ari_win_tail_sd"] = summary["lag_ari_win_tail_sd"].fillna(0.0)
    p = F.pair_equivalence(summary, seeds, margin=0.05, level=0.90).set_index("fold")
    assert p.loc["covtype", "se"] == pytest.approx(0.2 / 3 ** 0.5) and p.loc["covtype", "verdict"] == "undecided"
    assert p.loc["kdd99", "se"] == pytest.approx(0.01 / 3 ** 0.5) and p.loc["kdd99", "verdict"] == "above"
    assert p.loc["kdd99", "n_replicates"] == 3 and p.loc["kdd99", "replicate_status"] == "ok"
    assert p.loc["shuttle", "verdict"] == "no replicate" and np.isnan(p.loc["shuttle", "se"])
    assert {"band", "within_band"} <= set(p.columns)
```

Thêm vào cuối `tests/test_v2_readings.py`:

```python
def test_the_readings_over_realisations_carry_the_standard_error_of_their_mean():
    gain = pd.DataFrame([{"algo": "A", "fold": "fd_location_abrupt_easy_early", "seed": s, "gain": g}
                         for s, g in zip((101, 102, 103), (0.1, 0.2, 0.3))])
    e = RV.factor_effects(gain, n_boot=50).query("factor == 'type'").iloc[0]
    assert e["se"] == pytest.approx(0.1 / 3 ** 0.5) and e["n_realisations"] == 3
    cells = pd.DataFrame([{"algo": "A", "fold": "scale_drift", "seed": s, "gap": g, "k": 20}
                          for s, g in zip((101, 102, 103), (0.1, 0.2, 0.3))])
    own = RV._groups_of(cells, "gap", ["k"], n_boot=50).iloc[0]
    assert own["se"] == pytest.approx(0.1 / 3 ** 0.5) and own["n_seeds"] == 3
    one = RV._groups_of(cells[cells["seed"] == 101], "gap", ["k"], n_boot=50).iloc[0]
    assert np.isnan(one["se"])                                                # one realisation: no error
```

- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_analyze.py tests/test_conf_followup.py tests/test_v2_readings.py -q -k "paired or standard_error"`
Expected: bốn test FAIL (`paired_win_tie_loss` chưa có; `pair_equivalence` chưa nhận `level`; cột `se` chưa có).

- [ ] **Step 3: `analyze.py`**

Ngay dưới `WTL_COLS` thêm `PWTL_COLS = ["algo", "wins", "ties", "losses", "no_replicate", "n_folds"]`.

Thêm ngay sau hàm `_typed_wtl`:

```python
def replicate_seeds(runs: pd.DataFrame, metric: str = TAIL) -> pd.DataFrame:
    """``algo, fold, arm, seed, value`` of the ok runs of ``runs`` (``report.current_runs``): the frame the
    paired readings take. Under the split seed policy a fixed configuration's mean is set beside every tuner
    seed (``report.replicate_view``), so that it pairs with each online replicate."""
    cols = ["algo", "fold", "arm", "seed", "value"]
    r = runs[runs["status"] == "ok"] if len(runs) and "status" in runs else runs
    if r.empty or metric not in r:
        return pd.DataFrame(columns=cols)
    seeds = r[["algo", "fold", "arm", "seed"]].copy()
    seeds["value"] = pd.to_numeric(r[metric], errors="coerce")
    seeds = seeds.dropna(subset=["value"]).reset_index(drop=True)
    if report.is_split(r):
        seeds = report.replicate_view(seeds, split=True)[cols]
    return seeds


def paired_win_tie_loss(seeds: pd.DataFrame, arm: str, other: str = "default", level: float = 0.95) -> pd.DataFrame:
    """Per algorithm, ``arm`` against ``other`` by the paired differences of their replicates (``PWTL_COLS``).

    On each stream the differences are taken seed by seed (``seeds``: ``replicate_seeds``); a win when the
    Student interval at ``level`` of their mean lies above zero, a loss when below, a tie when it holds
    zero, and ``no_replicate`` when the stream has fewer than two paired seeds or no spread among the
    differences (``analysis_support.replicate_summary``). ``win_tie_loss`` compares a gap with the spread of
    each arm's own runs, which is zero for a deterministic fixed configuration; this reads the error of the
    difference itself. A replicate is a tuner seed on a real stream and a realisation on a generated one."""
    from . import analysis_support as AS

    key = ["algo", "fold", "seed"]
    a = seeds[seeds["arm"] == arm].groupby(key)["value"].mean()
    b = seeds[seeds["arm"] == other].groupby(key)["value"].mean()
    d = (a - b).dropna()
    rows = []
    for algo, g in d.groupby(level="algo", sort=True):
        counts = dict.fromkeys(AS.VERDICTS, 0)
        for _, x in g.groupby(level="fold", sort=True):
            counts[AS.replicate_summary(x.tolist(), level)["verdict"]] += 1
        rows.append({"algo": algo, "wins": counts["above"], "ties": counts["undecided"], "losses": counts["below"],
                     "no_replicate": counts["no replicate"], "n_folds": sum(counts.values())})
    return pd.DataFrame(rows, columns=PWTL_COLS)
```

Trong `write_analysis`, ngay sau khối dựng `wtl` (khối `if "default" in arms:` ghi các file `win_tie_loss_<arm>.csv`), thêm:

```python
    pwtl = {}
    if "default" in arms:
        seeds = replicate_seeds(report.current_runs(out_dir))
        for arm in arms:
            if arm != "default":
                pwtl[arm] = paired_win_tie_loss(seeds, arm)
                written.append(_csv(pwtl[arm], rep / f"paired_win_tie_loss_{arm}.csv"))
```

Thêm tham số từ khoá `pwtl=None` vào cuối chữ ký của `_markdown` và truyền `pwtl=pwtl` ở lời gọi trong `write_analysis`. Trong `_markdown`, ngay trước dòng `lines += ["", "## Pareto (ARI vs throughput)", ""]`, thêm:

```python
    lines += ["", "## Win/tie/loss vs default, by paired differences", ""]
    lines.append(
        "The same comparison read on the differences themselves: on each fold `arm - default` is taken seed by "
        "seed (a fixed configuration's mean beside every tuner seed), and the fold is a win when the 95% Student "
        "interval of the mean difference lies above zero, a loss when below, a tie when it holds zero. A fold "
        "with fewer than two paired seeds, or whose differences are all equal, has no error to read and is "
        "counted under `no_replicate`, not as a tie. The band above is the spread of each arm's own runs (zero "
        "for a deterministic default); this is the error of the difference."
    )
    lines.append("")
    if pwtl:
        table = pd.concat([w.assign(arm=a)[["arm", *PWTL_COLS]] for a, w in pwtl.items()], ignore_index=True)
        lines.append(_md_table(table, digits=3))
    else:
        lines.append("no paired reading: no `default` arm, or no arm besides it")
```

- [ ] **Step 4: `followup.py`**

Trong `pair_equivalence`: thêm tham số `level: float = 0.95` vào cuối chữ ký; thêm vào docstring câu "``se``, ``n_replicates``, ``replicate_status`` and ``verdict`` (``analysis_support.replicate_summary`` at ``level``) read the paired differences themselves; the band stays beside them as a secondary column."; thêm `from . import analysis_support as AS` vào đầu thân hàm (cạnh `from scipy import stats`); và trong `rows.append({...})`, ngay trước `**norm`, thêm

```python
                     **{k: v for k, v in AS.replicate_summary(d.tolist(), level).items()
                        if k in ("se", "n_replicates", "replicate_status", "verdict")},
```

Trong `cmd_equivalence`, ở đoạn markdown "## Per algorithm-stream pair", thêm vào đầu chuỗi mô tả (trước "Two different readings of `confstream - X`...") câu: "`se` is the standard error of the mean paired difference over the seeds both arms ran and `verdict` reads its 95% Student interval (`above`, `below`, `undecided`, or `no replicate` with fewer than two paired seeds or no spread among the differences); the band is kept beside it as a secondary column. "

- [ ] **Step 5: `readings_v2.py`**

Thêm `from . import inference as I` cạnh `from . import _common as C`. Trong `factor_effects`, thêm `"se": I.paired_se(per_seed.tolist()),` vào dict của `rows.append` (sau `"high": hi,`). Trong `stationary_controls`, thêm cùng khoá đó sau `"high": hi,`. Trong `_groups_of`, thêm `"se": I.paired_se(per_seed.tolist()),` sau `"high": hi,` và thêm `"se"` vào danh sách cột của `pd.DataFrame(rows, columns=[...])` ngay sau `"high"`. Trong docstring của ba hàm, thêm "and the standard error of that mean over the realisations (``se``; NaN with one)".

- [ ] **Step 6: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_analyze.py tests/test_conf_followup.py tests/test_v2_readings.py tests/test_conf_report.py -q`
Expected: mọi test PASS. Nếu một test cũ của `tests/test_v2_readings.py` so đúng danh sách cột của một bảng thì thêm `se` vào danh sách chờ của test đó.

- [ ] **Step 7: Cả bộ test và kế hoạch chạy**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q` (vài phút, chạy một lần ở tiền cảnh)
Expected: không test nào FAIL; số test qua lớn hơn 2 373.

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json | tail -3`
Expected: bước 61 là `release`, rồi dòng `dry run: nothing executed...`.

- [ ] **Step 8: Câu commit gợi ý (không chạy git)**

`feat(prelock): win, tie and loss by paired differences beside the band; standard errors over realisations`

---

## Sửa sau các lượt rà (20/11/2026)

Kế hoạch đã được thực hiện ngày 20/11/2026, mỗi task một tác tử và một lượt rà riêng, rồi một lượt rà toàn bộ, một lượt sửa và một lượt rà lại. Cả bộ test trên trạng thái cuối: 2 450 qua, 1 bỏ qua, 19 lỗi đã biết trước. Kế hoạch chạy có 63 bước. Chưa commit. Sổ ghi đầy đủ: `.superpowers/sdd/2026-11-19-prelock-plan-2-anchor-normalised-se/progress.md`.

Những chỗ code đi khác với câu chữ ở trên:

- **Task 3, bước 6.** Chỉ dẫn "thay thân `main` ... tới hết" làm mất dòng `if __name__ == "__main__": main()` của `readings_declared.py`, nên mọi bước `python -m conf_pipeline.readings_declared` thoát với mã 0 mà không làm gì. Lượt rà của task bắt được; dòng đó đã được khôi phục và có test chạy module qua `python -m`. `source_table` còn từ chối luồng có hai dòng `fold` hoặc có dòng đọc dưới giao thức khác, bỏ dòng đọc lặp, và ghi "readings missing" khi vùng chấm thiếu cửa sổ.
- **Task 7.** `followup.run_seeds` gọi sang `analyze.replicate_seeds` thay vì giữ hai bản của cùng một đoạn.
- **F1.** Thang của khối trong `followup equivalence` tính trên các thuật toán của campaign (bỏ `IMPL_VARIANTS`), như phép chọn trên nguồn giữ riêng; `scales.csv` có cột `algorithms`. Bảng thắng hoà thua theo hiệu ghép cặp đọc cùng tập thuật toán với bảng theo dải nhiễu.
- **F2.** Test kiểm các giá trị khai báo nằm trong tập mà bộ đọc nhận; `--scale-arm` chỉ nhận các nhánh của `robustness.ARMS`. Kế hoạch chạy thêm hai bước chạy thử chặn, `preflight equivalence` và `preflight held-out choice`, dùng đúng danh sách đối số của bước thật: 63 bước.
- **F3.** `label_reach` từ chối chạy tiếp trên một file đã đọc dưới `h`, giới hạn điểm hoặc cách chuẩn hoá khác; dòng `fold` ghi dấu vân tay code; hai bộ đọc dùng chung một bộ nạp có bỏ dòng lặp; phép đọc `sources` ghi file mốc và các lần chạy có cùng code hay không.
- **F4.** Đoạn markdown của phép đọc tương đương trên thang khối nói rõ thang được ước lượng từ chính các lần chạy đó và lệch lên; `scales.csv` có sai số chuẩn của mẫu số.
- **F5.** Mức tin cậy của kết luận theo lần lặp vào file khai báo (`replicates.level`), ngược với lựa chọn ban đầu của kế hoạch này; `analyze` và `followup equivalence` có cờ `--level`.
- **F6.** `heldout_choice` khai báo thêm `regimes` và `band`, và `selection --lobo` kiểm cả hai.
- **F7.** Mọi phép đọc mở đầu bằng dòng nói nó đã được kiểm với file khai báo, là thăm dò, hay thư mục chưa khai báo; `--declared` trên thư mục không ghi file khai báo nào thì bị từ chối.
- **F8.** Các sửa chữ và mặc định nhỏ; tên cột `n_single_class` của bảng luồng đổi thành `n_single_class_stream`.

Còn treo, đã ghi vào bản thiết kế cho các kế hoạch sau:

- **Kế hoạch 4:** trên thư mục chạy thử tạo ra trước khi có file khai báo, hai bước chạy thử mới đi qua mà không kiểm giá trị nào (cần cờ `--require-declared` và xoá `_preflight/` trước lượt 1); file mốc k-means đọc ở lượt 1 luôn bị ghi là khác code sau commit khoá, nên phải đọc lại sau commit đó.
- **Task đầu của kế hoạch 3:** ba chỗ chữ trong file `.py` (đường dẫn tuyệt đối trong dòng DECLARED; `report.py` còn gọi `--level` là mặc định quy ước; thư mục chưa khai báo không còn câu "giá trị tạm").
- **Chờ tác giả quyết định:** trên thư mục v2, `analyze`, `robustness` và các phép đọc khác của `followup` bỏ `HPStreamStableLabels` (qua `C.variant_algos()`), nên chỉ đọc 7 trong 8 thuật toán; các cờ `--no-fill-identical`, `--campaign-config`, `--metric nmi` của `selection --lobo` chưa được kiểm với file khai báo.

## Chỗ kế hoạch này đi khác bản thiết kế

- Việc B ghi "thêm file vào `release.RESULT_FILES`". Kế hoạch đặt `label_reach.jsonl` vào một danh sách riêng, `OPTIONAL_FILES`: file chỉ có ở `full_v2`, nên nếu vào `RESULT_FILES` thì mọi thư mục khác sẽ bị ghi là thiếu nó.
- Việc B ghi "1 bước thay 1 bước". Kế hoạch chạy thành 61 bước: bước đọc mốc được thay tại chỗ, cộng hai bước của phép đọc `sources` (một lần trước khi khoá, một lần dưới file khai báo).
- Việc D ghi cờ `--scale absolute|normalised`. Kế hoạch không thêm cờ này: phép đọc tương đương luôn ghi cả hai cách đọc cạnh nhau, vì cách đọc tuyệt đối được giữ làm cách đọc phụ chứ không bị thay.
- Việc D ghi "in thuật toán được chọn ở từng lần gập". Phần này đã có sẵn trong `lobo_folds.csv` và mục "Choices per fold" của `lobo.md`, nên không có task nào cho nó.
- Việc G ghi sửa `readings_v2`. Các phép đọc ở đó đã ghép cặp theo bản sinh và có khoảng bootstrap; kế hoạch chỉ thêm cột `se`.

Các đoạn mã của Task 3, 4, 5 và hàm `replicate_summary`, `paired_win_tie_loss` đã được trích từ chính file này và chạy trên fixture của repo ngày 19/11/2026 (mã chưa vào module): các con số trong test khớp.

## Quyết định của tác giả mà kế hoạch này để ngỏ

Mỗi mục dưới đây là một giá trị tạm chạy được trong `build_v2.DECLARED`, có tên trong `placeholders`, và đổi được mà không sửa code nào khác.

| Khoá | Giá trị tạm | Điều cần quyết định |
|---|---|---|
| `informative_source.min_ari` | 0,10 | Ngưỡng; chốt sau khi xem bảng mốc k-means của lượt 1. |
| `informative_source.method`, `block_rule` | `kmeans`, `mean` | Chỉ k-means hay cách tốt nhất trong ba cách; trung bình hay lớn nhất trong một khối. |
| `equivalence.relative` | 0,25 | Ngưỡng tương đương trên thang của khối. |
| `equivalence.scale_arm` | `confstream` | Chế độ nào cho thang của khối. |
| `equivalence.min_denominator`, `heldout_choice.min_denominator` | 0,02 | Khối có độ chênh giữa các thuật toán dưới mức này không có thang. |
| `heldout_choice.comparator` | `default` | Bài viết so với cách chọn theo mặc định; code trước đây lấy mặc định đã hiệu chỉnh làm chính. |
| `heldout_choice.train_score`, `train_scale` | `raw`, `selector` | Điểm huấn luyện để chọn có đưa về thang của khối không, và theo chế độ của cách chọn hay của đích. |

Hai lựa chọn tôi đã đặt và cần bạn xác nhận:

- Bước `label reach of the real streams` và bước đọc theo khối nguồn trước khi khoá đều **chặn**. Lý do: cả 13 luồng là đầu vào của `full_v2`, và ngưỡng nguồn đủ tín hiệu được chốt từ bảng này. Muốn giữ như cũ thì thêm `"blocking": False` vào hai bước.
- Mức tin cậy của kết luận theo ô (`--level`, mặc định 0,95) không vào file khai báo, vì nó chỉ dùng cho các số đếm mô tả, không quyết định so sánh chính nào.

## Ngoài kế hoạch này

- Loại các nguồn không đủ tín hiệu khỏi họ so sánh chính: không làm. Với 6 khối, p nhỏ nhất của phép kiểm đổi dấu là 2/64 = 0,031, nên hiệu chỉnh Holm trên ba so sánh không bao giờ bác bỏ được ở mức 0,05. Bảng `units.csv` của phép đọc `primary` in đủ bảy giá trị, và bảng `blocks.csv` của `sources` nói khối nào đạt, nên người đọc tự đối chiếu được.
- Phép tách seed của `selection` (seed 1 so với 2–3) chưa định nghĩa cho seed của v2: thuộc việc F (kế hoạch 3).
- Quy tắc dư địa, mức trần của τ, static reference xen kẽ, bộ đọc biến thể: kế hoạch 3.
- Thứ tự trước khi khoá trong runbook và việc từ chối hẳn khi còn giá trị tạm: kế hoạch 4.

