# Trước khi khoá, kế hoạch 3b/7: static reference theo khối, thư mục biến thể, quy tắc dư địa đọc theo hai chiều

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Thêm bốn cách đọc phải có trước khi khoá code: (1) tập con dư địa của các so sánh cơ chế đọc theo hai chiều rồi lấy trung bình, không chệch và dùng đủ lần lặp (tác giả đồng ý ngày 20/11/2026); (2) static reference của luồng thật được chọn trên các khối cửa sổ xen kẽ và đọc trên các khối còn lại; (3) bộ đọc đặt một thư mục biến thể cạnh thư mục gốc, dùng cho ba campaign `fidelity_v2_*`; (4) ARI trên mọi cửa sổ có nhãn đặt cạnh ARI vùng chấm trong báo cáo.

**Architecture:** Không thêm module. Mỗi cách đọc là một hàm thuần nhận bảng dữ liệu, ở module đang giữ loại việc đó (`analysis_support`, `robustness`, `readings_declared`, `readings_v2`, `report`), cộng một lớp mỏng ở dòng lệnh. Giá trị nào là quyết định nghiên cứu thì nằm trong `build_v2.DECLARED`; phép đọc nào được kế hoạch chạy gọi thì có một bước chạy thử chặn trên bản thu nhỏ, và bước chạy thử đó phải đi qua đúng nhánh tính toán của phép đọc.

**Tech Stack:** Python 3 (venv của repo), pytest, numpy, pandas, scipy (đã có trong venv).

**Spec:** `docs/superpowers/specs/2026-11-19-prelock-design.md` (việc H, I; hàng 3b của bảng kế hoạch) và `docs/ECML2027_WEAKNESSES_AND_PLAN.md` (mục 1.7, 1.9; điểm yếu II.7). Kế hoạch 1, 2 và 3 đã vào repo (`e01d8b8`, `b2df472`, `c141be6`). Kế hoạch này viết trên commit `c141be6`.

## Global Constraints

- Không sửa cây `river/` (`AGENTS.md`).
- File campaign là file sinh: sửa `conf_pipeline/campaigns/build_v2.py` rồi chạy `.venv/bin/python -m conf_pipeline.campaigns.build_v2`; không sửa tay file JSON.
- Mọi giá trị là quyết định nghiên cứu là giá trị tạm, phải có tên trong `DECLARED["placeholders"]`.
- Hành vi mặc định của các bộ đọc đang có không đổi: tham số mới có mặc định giữ kết quả cũ, bảng mới được ghi cạnh bảng cũ. Một chỗ đổi có chủ ý: giá trị khai báo của `headroom.split` chuyển từ `cross` sang `crossfit` (Task 1).
- Mọi chỉ dẫn sửa đều nằm TRONG một hàm hoặc một danh sách: khi thay một khối thì giữ nguyên mọi thứ kế hoạch không nhắc tới, nhất là dòng `if __name__ == "__main__": main()` ở cuối module.
- Mỗi đoạn "thay … bằng …" dưới đây chép nguyên văn từ mã đã chạy thử; đoạn cũ phải xuất hiện đúng một lần trong file. Nếu không tìm thấy đoạn cũ thì dừng và báo, không tự sửa theo ý mình.
- Phép đọc mới nào được kế hoạch chạy gọi bằng `python -m` thì phải có test chạy nó qua dòng lệnh (`main([...])`), và ít nhất một test qua `subprocess` cho mỗi lệnh con mới.
- Chạy test bằng `PYTHONHASHSEED=0 .venv/bin/python -m pytest` từ gốc repo. Không chạy vòng chờ nền kiểu `while pgrep -f pytest`.
- Docstring và chú thích trong code viết bằng tiếng Anh. Đoạn thêm vào `docs/FULL_RUN_V2.md` viết bằng tiếng Việt, văn xuôi, câu đủ thành phần.
- Không commit, không stage, không stash: tác giả tự commit. Bước cuối của mỗi task chỉ ghi câu commit gợi ý vào báo cáo.

## Định nghĩa dùng trong kế hoạch này

- **Hai chiều đọc:** các lần lặp của một thư mục được chia thành hai nửa theo vị trí của seed đã sắp xếp (`analysis_support.replicate_halves`). Chiều `a`: nửa ở vị trí chẵn chọn ô, nửa ở vị trí lẻ đọc. Chiều `b`: ngược lại.
- **Đọc theo hai chiều rồi lấy trung bình (`crossfit`):** mỗi chiều được tổng hợp riêng từ ô lên khối nguồn lên nhóm luồng; con số của tập con là trung bình của hai chiều. Khác với `cross`, hai phần đọc của một ô không bao giờ bị trộn trong ô đó.
- **Khối cửa sổ:** vùng chấm của một luồng (từ cửa sổ `from_window`) được cắt thành các khối `block_windows` cửa sổ liên tiếp. Khối ở vị trí chẵn dùng để chọn static reference, khối ở vị trí lẻ dùng để đọc.
- **Thư mục biến thể:** một thư mục kết quả chạy lại một phần của thư mục gốc với đúng một thiết lập khác đi (ở đây: một giá trị của constructor bị ghim, trường `pins` của dòng chạy).
- **ARI trên mọi cửa sổ có nhãn:** `lag_ari_all_win`; khác ARI thường ở chỗ cửa sổ chỉ có một lớp thật vẫn được tính (bằng 1 khi dự đoán cũng chỉ có một nhãn, bằng 0 nếu không).

## Dữ kiện đã kiểm trước khi viết (20/11/2026)

- Trong v2 chỉ `full_v2` có static reference. Với luồng sinh, lượt quét chạy trên một bản sinh riêng (data seed 1000) và cấu hình được chọn rồi mới chạy lại trên các bản sinh dùng để đánh giá, nên ở đó static reference không được chọn trên cửa sổ nó được đọc. Với luồng thật, lượt quét và phần đọc dùng cùng các cửa sổ, và với thuật toán tất định lần chạy lại chính là lần chạy đã được chọn. Vì vậy cách đọc theo khối chỉ áp cho 13 luồng thật.
- Bản thu nhỏ của `full_v2` có 10 cửa sổ, vùng chấm bắt đầu ở cửa sổ 5. Với khối 5 cửa sổ thì mọi luồng của nó đều "quá ngắn" và phần chọn không bao giờ chạy; bước chạy thử vì thế đọc khối 1 cửa sổ từ cửa sổ 5, dưới dạng thăm dò.
- `lag_ari_all_win` có trong mọi dòng cửa sổ của v2, và `lag_ari_all_win_tail_mean` có trong dòng chạy. Chưa bộ đọc nào dùng chúng.
- Dòng chạy của thư mục biến thể mang `pins` (ví dụ `{"n_samples_init": 2000}`); dòng chạy của `full_v2` không có trường đó. Trong hai bảng pandas, cột `seed` có thể là số nguyên ở bảng này và số thực ở bảng kia (khi bảng có dòng không mang seed), nên phép ghép phải so giá trị sau khi đưa về cùng một dạng chữ.
- Cờ `--headroom-split` của `report` đang ghi cứng ba giá trị; phải thêm `crossfit`, nếu không dòng lệnh từ chối giá trị khai báo mới.
- Toàn bộ mã của bốn task đã được áp vào một bản sao của repo (ở thư mục tạm, không đụng cây làm việc) theo đúng thứ tự task của kế hoạch này: sau mỗi task, các file test nêu ở bước "Chạy lại" của task đó đều qua, và trạng thái cuối trùng từng byte với bản mẫu đã thử. Trên bản mẫu, chín file test liên quan cho 384 test qua; cả bộ test của bản sao cho 2 357 qua, ba test hỏng vì bản sao thiếu file notebook và gói `hpo_pipeline` (không liên quan tới thay đổi), và chín file test của `hpo_pipeline` không chạy được trong bản sao nên bị bỏ qua. Vì vậy bước cuối của Task 4 vẫn phải chạy cả bộ test trong repo thật. Lệnh `readings_declared reference` và `readings_v2 variant` đã chạy trên bản thu nhỏ thật của ngày 12/11 (`conf_pipeline/out/_preflight/full_v2` và `fidelity_v2_hpstream_init2000`, chép sang thư mục tạm). Ba phép kiểm cũ duy nhất phải đổi là danh sách các bước chạy thử và hai chỗ đếm số bước trong `tests/test_v2_campaign_files.py`.

## Review Focus

Năm loại đầu vào mà bản thiết kế ngụ ý và dễ làm hỏng một phép đọc; mỗi dòng có test ở task giữ phần mã đó.

1. Luồng có nhiều cửa sổ một lớp (KDD99): cửa sổ không có số đọc không tạo thành khối, nên số khối của một nửa có thể tụt dưới mức tối thiểu. Test: `test_a_window_without_a_reading_makes_no_block_and_a_candidate_needs_both_halves` (Task 2).
2. Thư mục có vùng chấm không bắt đầu ở cửa sổ khai báo (bản thu nhỏ): phép đọc có khai báo từ chối giá trị khác, phép đọc thăm dò nhận. Test: `test_the_reference_command_checks_the_declared_blocks_and_reads_others_only_as_exploratory` (Task 2).
3. Một chiều đọc không có ô nào (nửa kia không cho ô nào qua): con số là của chiều còn lại và `n_directions` bằng 1. Test: `test_crossfit_groups_average_the_directions_and_redraw_the_blocks_together` (Task 1).
4. Thư mục biến thể có lần chạy không có cặp ở thư mục gốc, hoặc cặp khác nhau ở một trường giao thức khác: cặp được liệt kê, không vào trung bình, và `--strict` thoát với mã lỗi. Test: `test_a_pair_that_differs_elsewhere_or_not_at_all_is_listed_and_left_out_of_every_mean` và test của dòng lệnh (Task 3).
5. Thư mục được chạy trước khi có `lag_ari_all_win_tail_mean`: báo cáo ghi đúng như cũ, không có bảng mới. Test: `test_the_report_writes_the_table_of_every_labelled_window_only_for_runs_that_carry_it` (Task 4).

---

### Task 1: Tập con dư địa đọc theo hai chiều (`crossfit`)

Cách tách `cross` gộp hai phần đọc ngay trong từng ô, nên một ô chỉ được một nửa cho qua được tính nặng ngang một ô được cả hai nửa cho qua, và con số gộp đọc thấp. Task này thêm cách tách `crossfit`: mỗi chiều là một tập con riêng (`headroom_a`, `headroom_b`), được tổng hợp như mọi tập con khác; hàng của tập con `headroom` trong `groups.csv` là trung bình của hai chiều, kèm khoảng tin cậy rút lại các khối nguồn một lần cho cả hai chiều. `cross`, `alternate` và `none` giữ nguyên. Giá trị khai báo chuyển sang `crossfit`.

**Files:**
- Modify: `conf_pipeline/analysis_support.py` (`HEADROOM_SPLITS`, `TWO_WAY_SPLITS`, `crossfit_groups`)
- Modify: `conf_pipeline/report.py` (`contrast_tables`, `write_contrasts`, cờ `--headroom-split`)
- Modify: `conf_pipeline/campaigns/build_v2.py` (`DECLARED["headroom"]["split"]`), rồi sinh lại file
- Modify: `docs/FULL_RUN_V2.md` (đoạn về tập con `headroom`)
- Test: `tests/test_conf_report.py`, `tests/test_v2_campaign_files.py`

**Interfaces:**
- Consumes: `analysis_support.aggregate_contrast`, `replicate_halves`, `half_windows`, `headroom_cells`; `report.HEADROOM_SUBSET`.
- Produces:
  - `analysis_support.TWO_WAY_SPLITS = ("cross", "crossfit")`;
  - `analysis_support.crossfit_groups(directions: dict[str, dict[str, DataFrame]], n_boot=2000, boot_seed=0, level=0.95) -> DataFrame` với các cột `level, unit, delta_block_mean, ci_low, ci_high, n_blocks, n_directions, delta_<tên chiều>, n_blocks_<tên chiều>`;
  - dưới `crossfit`, `contrast_tables` ghi hai tập con `headroom_a`, `headroom_b` ở mọi mức và chỉ ghi tập con `headroom` ở bảng `groups`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_conf_report.py` (file đã có `_headroom_dir`, `report`, `pd`, `pytest`; thêm `import numpy as np` và `from conf_pipeline import analysis_support as AS` ở đầu file nếu chưa có):

```python
# --- the headroom subset read both ways round and averaged (plan 3b of 2026-11-20) -------------------------

RULE = {"gap": 0.05, "ceiling": 0.90}


def test_crossfit_reads_each_direction_apart_and_averages_the_two(tmp_path):
    out = _headroom_dir(tmp_path)
    t = report.contrast_tables(out, n_boot=50, headroom={**RULE, "split": "crossfit"})
    cells = t["cells"].query("contrast == 'confstream-frozen_prefix' and metric == 'ari'")
    a = cells.query("subset == 'headroom_a'").set_index("fold")["delta"]      # let in by 101, 103; read on 102, 104
    b = cells.query("subset == 'headroom_b'").set_index("fold")["delta"]      # let in by 102, 104; read on 101, 103
    assert a.to_dict() == pytest.approx({"covtype": 0.20, "kdd99": 0.0}) and b.to_dict() == pytest.approx({"covtype": 0.20})
    assert "headroom" not in set(t["cells"]["subset"])                        # no cell pools the two directions
    g = t["groups"].query("contrast == 'confstream-frozen_prefix' and metric == 'ari' and level == 'group' and unit == 'real'")
    by = g.set_index("subset")
    assert by.loc["headroom_a", "delta_block_mean"] == pytest.approx(0.10)    # blocks covtype 0.20, kdd99 0.00
    assert by.loc["headroom_b", "delta_block_mean"] == pytest.approx(0.20)    # block covtype alone
    row = by.loc["headroom"]
    assert row["delta_block_mean"] == pytest.approx(0.15) and row["n_directions"] == 2
    assert (row["delta_a"], row["delta_b"], row["n_blocks"]) == (pytest.approx(0.10), pytest.approx(0.20), 2)
    pooled = report.contrast_tables(out, n_boot=50, headroom={**RULE, "split": "cross"})["groups"].query(
        "contrast == 'confstream-frozen_prefix' and metric == 'ari' and level == 'group' and unit == 'real' and subset == 'headroom'")
    assert pooled["delta_block_mean"].iloc[0] == pytest.approx(0.10)          # covtype 0.20 and kdd99 0.00 weigh the same
    (s,) = t["headroom"].query("group == 'real'").to_dict("records")
    assert (s["split"], s["n_eligible"], s["n_eligible_every_half"], s["n_read"]) == ("crossfit", 2, 1, 2)


def _agg(blocks):
    """blocks: {(group, block): delta} -> the two tables ``crossfit_groups`` reads."""
    b = pd.DataFrame([{"group": g, "block": k, "delta": v, "n_algorithms": 1} for (g, k), v in blocks.items()])
    rows = [{"level": "group", "unit": u, "delta_block_mean": float(s["delta"].mean()), "n_blocks": len(s)}
            for u, s in [*b.groupby("group"), ("all", b)]]
    return {"blocks": b, "groups": pd.DataFrame(rows)}


def test_crossfit_groups_average_the_directions_and_redraw_the_blocks_together():
    a = _agg({("real", "b1"): 0.10, ("real", "b2"): 0.20, ("real", "b3"): 0.30})
    b = _agg({("real", "b1"): 0.30, ("real", "b2"): 0.40, ("real", "b4"): 0.50})
    out = AS.crossfit_groups({"a": a, "b": b}, n_boot=400, boot_seed=0).set_index(["level", "unit"])
    row = out.loc[("group", "real")]
    assert row["delta_block_mean"] == pytest.approx(0.30) and (row["delta_a"], row["delta_b"]) == (pytest.approx(0.20), pytest.approx(0.40))
    assert (row["n_blocks"], row["n_blocks_a"], row["n_blocks_b"], row["n_directions"]) == (4, 3, 3, 2)   # b1..b4
    assert 0.10 <= row["ci_low"] < 0.30 < row["ci_high"] <= 0.50
    one = AS.crossfit_groups({"a": a, "b": {"blocks": pd.DataFrame(), "groups": pd.DataFrame()}}, n_boot=50)
    row = one.set_index(["level", "unit"]).loc[("group", "real")]
    assert row["delta_block_mean"] == pytest.approx(0.20) and row["n_directions"] == 1 and np.isnan(row["delta_b"])
    two = AS.crossfit_groups({"a": _agg({("real", "b1"): 0.1}), "b": _agg({("real", "b2"): 0.3})}, n_boot=50)
    row = two.set_index(["level", "unit"]).loc[("group", "real")]
    assert row["delta_block_mean"] == pytest.approx(0.2) and np.isnan(row["ci_low"]) and row["n_blocks"] == 2
    assert AS.crossfit_groups({"a": {"groups": pd.DataFrame(), "blocks": pd.DataFrame()},
                               "b": {"groups": pd.DataFrame(), "blocks": pd.DataFrame()}}).empty


def test_the_contrast_report_describes_the_crossfit_reading(tmp_path):
    out = _headroom_dir(tmp_path)
    paths = report.write_contrasts(out, headroom={**RULE, "split": "crossfit"})
    md = next(p for p in paths if p.name == "contrasts.md").read_text()
    assert "aggregated apart" in md and "`headroom_a`" in md and "let in by at least one half (1 by both)" in md
    groups = pd.read_csv(next(p for p in paths if p.name == "groups.csv"))
    assert {"delta_a", "delta_b", "n_directions"} <= set(groups.columns)
    plain = report.write_contrasts(out, rep_dir=tmp_path / "plain")
    assert "n_directions" not in pd.read_csv(next(p for p in plain if p.name == "groups.csv")).columns


def test_the_contrast_command_takes_crossfit_from_the_command_line(tmp_path):
    out = _headroom_dir(tmp_path)
    report.main(["--out-dir", str(out), "--contrasts", "--headroom-gap", "0.05", "--headroom-ceiling", "0.90",
                 "--headroom-split", "crossfit"])
    groups = pd.read_csv(out / "report" / "contrasts" / "groups.csv")
    assert {"headroom", "headroom_a", "headroom_b"} <= set(groups["subset"])
    assert pd.read_csv(out / "report" / "contrasts" / "headroom.csv")["split"].unique().tolist() == ["crossfit"]
```


Thêm vào cuối `tests/test_v2_campaign_files.py`:

```python
def test_the_declared_headroom_split_reads_the_two_directions_apart():
    from conf_pipeline import analysis_support as AS

    assert B.DECLARED["headroom"]["split"] == "crossfit" and "crossfit" in AS.HEADROOM_SPLITS
    assert AS.TWO_WAY_SPLITS == ("cross", "crossfit")
    assert B.CONTRAST_ARGS[B.CONTRAST_ARGS.index("--headroom-split") + 1] == "crossfit"
```


- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_report.py -k "crossfit" tests/test_v2_campaign_files.py -k "crossfit or two_directions" -q`
Expected: các test mới FAIL (`crossfit` không thuộc `HEADROOM_SPLITS`, `crossfit_groups` chưa có).

- [ ] **Step 3: `analysis_support.py`**

Thêm `import warnings` vào khối import thư viện chuẩn ở đầu file (ngay sau `import math`).

Trong `conf_pipeline/analysis_support.py`, thay

```python
#: one), fixed by the seed numbers before any run; a fixed run made once sits in both (``half_windows``).
HEADROOM_SPLITS: tuple[str, ...] = ("none", "alternate", "cross")
```

bằng

```python
#: one), fixed by the seed numbers before any run; a fixed run made once sits in both (``half_windows``).
#: ``crossfit`` filters as ``cross`` does but never pools the two readings in a cell: each direction is
#: aggregated apart and the two results are averaged (``crossfit_groups``), which reads every replicate of a
#: cell the other half let in and keeps each direction's reading free of the replicates that chose its cells.
HEADROOM_SPLITS: tuple[str, ...] = ("none", "alternate", "cross", "crossfit")
#: The splits in which each half of the replicates filters the cells the other half reads.
TWO_WAY_SPLITS: tuple[str, ...] = ("cross", "crossfit")
```


Trong `conf_pipeline/analysis_support.py`, thêm ngay TRƯỚC đoạn

```python
def replicate_halves(tw: pd.DataFrame) -> tuple[set, set, set]:
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
def crossfit_groups(directions: dict[str, dict[str, pd.DataFrame]], n_boot: int = 2000, boot_seed: int = 0,
                    level: float = 0.95) -> pd.DataFrame:
    """One contrast read both ways round: per row of ``groups`` (``level``, ``unit``), the mean over the
    directions of their ``delta_block_mean``.

    ``directions``: the name of a filtering half -> ``aggregate_contrast`` of the rows the OTHER half reads on
    the cells that half let in. Within one direction the cells are chosen without the replicates that are read,
    so its mean is an unbiased reading of the mean effect over the cells its filtering half lets in; the mean of
    the two directions keeps that and uses every replicate. The two readings of one cell are never averaged
    inside the cell: that pooling weighs a cell only one half let in as much as a cell both did, and reads low
    (the ``cross`` split).

    Columns: ``level``, ``unit``, ``delta_block_mean``, ``ci_low`` and ``ci_high`` (``group`` rows with three
    source blocks or more: the blocks either direction reads are redrawn together, each direction's mean over
    blocks is recomputed on the draw and the two are averaged; percentile interval at ``level``), ``n_blocks``
    (``group`` rows: the blocks either direction reads; other rows: the larger of the two directions' counts),
    ``n_directions`` (the directions that have the row: 1 when the other half let no cell of the unit in) and,
    per direction, ``delta_<name>`` and ``n_blocks_<name>``."""
    names = list(directions)
    groups = {n: directions[n].get("groups", pd.DataFrame()) for n in names}
    keys: list[tuple] = []
    for n in names:
        if len(groups[n]):
            keys += [k for k in zip(groups[n]["level"], groups[n]["unit"]) if k not in keys]
    rows = []
    for lvl, unit in keys:
        delta, n_blocks = {}, {}
        for n in names:
            g = groups[n]
            hit = g[(g["level"] == lvl) & (g["unit"] == unit)] if len(g) else g
            delta[n] = float(hit["delta_block_mean"].iloc[0]) if len(hit) else np.nan
            n_blocks[n] = int(hit["n_blocks"].iloc[0]) if len(hit) else 0
        have = [v for v in delta.values() if v == v]
        row = {"level": lvl, "unit": unit, "delta_block_mean": float(np.mean(have)) if have else np.nan,
               "ci_low": np.nan, "ci_high": np.nan, "n_blocks": max(n_blocks.values()), "n_directions": len(have),
               **{f"delta_{n}": delta[n] for n in names}, **{f"n_blocks_{n}": n_blocks[n] for n in names}}
        if lvl == "group":
            per = []
            for n in names:
                b = directions[n].get("blocks", pd.DataFrame())
                b = b if not len(b) or unit == "all" else b[b["group"] == unit]
                per.append(pd.Series(b["delta"].to_numpy(dtype=float), index=list(zip(b["group"], b["block"])))
                           if len(b) else pd.Series(dtype=float))
            union = sorted(set().union(*(s.index for s in per)))
            row["n_blocks"] = len(union)
            if len(union) >= 3:
                arr = np.array([s.reindex(union).to_numpy(dtype=float) for s in per])      # directions x blocks
                idx = np.random.default_rng(boot_seed).integers(0, len(union), size=(n_boot, len(union)))
                with np.errstate(invalid="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=RuntimeWarning)       # a draw one direction is absent from
                    means = np.nanmean(np.nanmean(arr[:, idx], axis=2), axis=0)
                means = means[~np.isnan(means)]
                if len(means):
                    lo, hi = np.quantile(means, [(1 - level) / 2, 1 - (1 - level) / 2])
                    row["ci_low"], row["ci_high"] = float(lo), float(hi)
        rows.append(row)
    cols = ["level", "unit", "delta_block_mean", "ci_low", "ci_high", "n_blocks", "n_directions",
            *[f"delta_{n}" for n in names], *[f"n_blocks_{n}" for n in names]]
    return pd.DataFrame(rows, columns=cols)
```


- [ ] **Step 4: `report.py`, hàm `contrast_tables`**

Trong `conf_pipeline/report.py`, thay

```python
    arms, n_filters, read_cells = [], 0, set()
    if headroom is not None:
        split = headroom["split"]
```

bằng

```python
    arms, n_filters, read_cells, split = [], 0, set(), None
    if headroom is not None:
        split = headroom["split"]
```


Trong `conf_pipeline/report.py`, thay

```python
                      "cross": [("a", half["a"], half["b"]), ("b", half["b"], half["a"])]}[split]
```

bằng

```python
                      "cross": [("a", half["a"], half["b"]), ("b", half["b"], half["a"])],
                      "crossfit": [("a", half["a"], half["b"]), ("b", half["b"], half["a"])]}[split]
```


Trong `conf_pipeline/report.py`, thay

```python
            readings.append((read_tw, set(zip(hc.loc[hc["eligible"], "algo"], hc.loc[hc["eligible"], "fold"]))))
```

bằng

```python
            readings.append((name, read_tw, set(zip(hc.loc[hc["eligible"], "algo"], hc.loc[hc["eligible"], "fold"]))))
```


Trong `conf_pipeline/report.py`, thay

```python
            if any(ok for _, ok in readings) and (a, b) != ("scaled_default", "default"):
                kept = []
                for read_tw, ok in readings:        # one reading per filtering half; their replicates are disjoint
```

bằng

```python
            if any(ok for _, _, ok in readings) and (a, b) != ("scaled_default", "default"):
                kept = []
                for _, read_tw, ok in readings:     # one reading per filtering half; their replicates are disjoint
```


Trong `conf_pipeline/report.py`, thay

```python
                subsets.append((HEADROOM_SUBSET, pd.concat(kept, ignore_index=True)))
            for subset, q in subsets:
                tag = {"contrast": f"{a}-{b}", "metric": metric, "subset": subset}
                agg = AS.aggregate_contrast(q, threshold, n_boot, boot_seed, level)
```

bằng

```python
                if split == "crossfit":             # each direction is a subset of its own, never pooled in a cell
                    subsets += [(f"{HEADROOM_SUBSET}_{name}", k) for (name, _, _), k in zip(readings, kept)]
                else:
                    subsets.append((HEADROOM_SUBSET, pd.concat(kept, ignore_index=True)))
            both_ways = {}
            for subset, q in subsets:
                tag = {"contrast": f"{a}-{b}", "metric": metric, "subset": subset}
                agg = AS.aggregate_contrast(q, threshold, n_boot, boot_seed, level)
                if split == "crossfit" and subset.startswith(f"{HEADROOM_SUBSET}_"):
                    both_ways[subset[len(HEADROOM_SUBSET) + 1:]] = agg
```


Trong `conf_pipeline/report.py`, thêm ngay SAU đoạn

```python
                    if len(agg[name]):
                        store.append(agg[name].assign(**tag, question=what))
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
            if both_ways:
                mean = AS.crossfit_groups(both_ways, n_boot, boot_seed, level)
                if len(mean):
                    groups.append(mean.assign(contrast=f"{a}-{b}", metric=metric, subset=HEADROOM_SUBSET, question=what))
```


Trong docstring của `contrast_tables`, ở đoạn nói về `headroom`, thêm một câu: ``with ``crossfit`` each direction is a subset of its own (``headroom_a``, ``headroom_b``) and ``headroom`` holds only the mean of the two in ``groups`` (``analysis_support.crossfit_groups``)``.

- [ ] **Step 5: `report.py`, hàm `write_contrasts` và cờ dòng lệnh**

Trong `conf_pipeline/report.py`, thay

```python
    if headroom is not None:
        hs = t["headroom"]
        every = hs[hs["group"] == "all"].iloc[0] if len(hs) and (hs["group"] == "all").any() else None
```

bằng

```python
    if headroom is not None:
        from .analysis_support import TWO_WAY_SPLITS as AS_TWO_WAY

        hs = t["headroom"]
        every = hs[hs["group"] == "all"].iloc[0] if len(hs) and (hs["group"] == "all").any() else None
```


Trong `conf_pipeline/report.py`, thêm ngay TRƯỚC đoạn

```python
               "none": "filtered and read on the same replicates, so the subset is selected on what it reports and "
                       "reads high"}[headroom["split"]]
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
               "crossfit": f"filtered twice, once on each half of the replicates (the even and the odd positions "
                           f"of {seeds}: {which}), and each half is read on the cells the other half let in. The "
                           f"two directions are aggregated apart (`{HEADROOM_SUBSET}_a`: the cells the even "
                           f"positions let in, read on the odd ones; `{HEADROOM_SUBSET}_b`: the reverse) and "
                           f"`{HEADROOM_SUBSET}` is the mean of the two (`delta_a`, `delta_b`, `n_directions` in "
                           "`groups.csv`). No replicate is read on a cell it helped to choose, and the two "
                           "readings of a cell are never averaged inside the cell, so each direction, and their "
                           "mean, reads the mean effect over the cells a half lets in without the bias of the "
                           "selection. Its interval redraws the source blocks once for both directions",
```


Trong `conf_pipeline/report.py`, thay

```python
        elif headroom["split"] == "cross":
```

bằng

```python
        elif headroom["split"] in AS_TWO_WAY:
```


Trong `conf_pipeline/report.py` (hàm `main`), thay

```python
    parser.add_argument("--headroom-split", default=None, choices=("none", "alternate", "cross"),
                        help="with --contrasts: filter and read the cells on the same replicates, on alternate ones, "
                             "or each half filtering for the other")
```

bằng

```python
    parser.add_argument("--headroom-split", default=None, choices=("none", "alternate", "cross", "crossfit"),
                        help="with --contrasts: filter and read the cells on the same replicates, on alternate ones, "
                             "each half filtering for the other and the readings pooled (cross), or each direction "
                             "read apart and the two averaged (crossfit)")
```


- [ ] **Step 6: Giá trị khai báo**

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
"headroom": {"gap": 0.05, "ceiling": 0.90, "split": "cross",
```

bằng

```python
"headroom": {"gap": 0.05, "ceiling": 0.90, "split": "crossfit",
```


Trong chú thích ngay phía trên khoá `"headroom"` của `DECLARED`, thêm một dòng nói `"crossfit"`: each half filters for the other, each direction is aggregated apart and the two are averaged (unbiased, every replicate read). Rồi sinh lại file:

Run: `.venv/bin/python -m conf_pipeline.campaigns.build_v2`
Expected: `declared_v2.json`, mọi file campaign (mã băm mới) và `v2_all.json` được ghi lại.

- [ ] **Step 7: Runbook**

Trong `docs/FULL_RUN_V2.md`, đoạn bắt đầu bằng "Mỗi so sánh còn được đọc trên tập con `headroom`", thay hai câu từ "Với `headroom.split = cross` (giá trị tạm), …" tới hết câu "… không phải một cách đọc không chệch." bằng:

> Với `headroom.split = crossfit` (giá trị tạm), mỗi nửa lần lặp lọc ô cho nửa kia, nhưng hai chiều đọc không bị trộn vào nhau trong một ô: mỗi chiều được tổng hợp riêng thành một tập con (`headroom_a`: ô do các vị trí chẵn chọn, đọc trên các vị trí lẻ; `headroom_b`: ngược lại), và `headroom` là trung bình của hai chiều (các cột `delta_a`, `delta_b`, `n_directions` trong `groups.csv`). Không lần lặp nào được đọc trên ô do chính nó chọn, và mỗi chiều là một cách đọc không chệch của hiệu trung bình trên các ô mà một nửa cho qua, nên trung bình của hai chiều cũng vậy. Khoảng tin cậy của nó rút lại các khối nguồn một lần cho cả hai chiều. Giá trị `cross` vẫn dùng được: nó gộp hai phần đọc ngay trong từng ô, nên một ô chỉ được một nửa cho qua được tính nặng ngang một ô được cả hai nửa cho qua, và con số gộp hơi thấp (một cách đọc thận trọng, không phải một cách đọc không chệch).

Các câu còn lại của đoạn (hai nửa được cố định theo thứ tự seed; cấu hình cố định nằm trong cả hai nửa; các cột đếm) giữ nguyên.

- [ ] **Step 8: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_report.py tests/test_v2_campaign_files.py tests/test_v2_declared.py -q`
Expected: mọi test PASS. Không test cũ nào phải sửa ở task này.

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json | grep "headroom-split" | head -2`
Expected: các bước contrasts mang `--headroom-split crossfit`; kế hoạch vẫn 64 bước.

- [ ] **Step 9: Câu commit gợi ý (không chạy git)**

`feat(prelock): the headroom subset read both ways round and averaged (crossfit), the declared split`

---

### Task 2: Static reference chọn và đọc trên các khối cửa sổ xen kẽ

Trên luồng thật, static reference đang được chọn và đọc trên cùng các cửa sổ, và trong các ứng viên có cả cấu hình lấy từ chính các lần chạy đã tune. Task này thêm một phép đọc đặt mọi chế độ cạnh static reference dưới ba cách dựng: `current` (cách đang có), `blocked` (chọn trên khối ở vị trí chẵn, đọc trên khối ở vị trí lẻ) và `blocked_without_tuned` (như trên nhưng bỏ các cấu hình lấy từ lần chạy đã tune). Dưới hai cách sau, mỗi chế độ cũng chỉ được đọc trên các khối dùng để đọc.

**Files:**
- Modify: `conf_pipeline/robustness.py` (`block_half`, `blocked_reference`)
- Modify: `conf_pipeline/readings_declared.py` (`reference_tables`, `notes_reference`, `cmd_reference`, lệnh con `reference`)
- Modify: `conf_pipeline/campaigns/build_v2.py` (`DECLARED["static_reference"]`, `PREFLIGHT_REFERENCE_ARGS`, hai bước), rồi sinh lại file
- Modify: `docs/FULL_RUN_V2.md` (mục 6)
- Test: `tests/test_conf_robustness.py`, `tests/test_v2_readings_declared.py`, `tests/test_v2_campaign_files.py`

**Interfaces:**
- Consumes: `robustness.load_sweep_measures`, `report.config_source`, `analysis_support.tail_windows`, `paired_contrast`, `aggregate_contrast`, `_common.stream_group`, `source_block`, `declared.require`.
- Produces:
  - `robustness.SELECT_HALF, REPORT_HALF = 0, 1`; `robustness.block_half(window, start, block)`;
  - `robustness.blocked_reference(sweep_win, start, block, min_blocks, incumbents=True, column="lag_ari_win") -> DataFrame` (`BLOCKED_REFERENCE_COLS`);
  - `readings_declared.reference_tables(tw, sweep_win, rule, n_boot=2000, boot_seed=0, level=0.95) -> dict` với các bảng `reference, cells, blocks, groups, summary`;
  - lệnh `python -m conf_pipeline.readings_declared reference --out-dir DIR [--declared F] [--exploratory] [--block-windows N] [--min-blocks N] [--from-window N]`;
  - khoá khai báo `static_reference = {block_windows, min_blocks_per_half, from_window, folds, arms}`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_conf_robustness.py` (file đã có `_sweep_windows`, `R`, `C`, `pd`, `pytest`):

```python
# --- the reference selected and read on alternating blocks of windows (plan 3b of 2026-11-20) ------------

LUCKY = {w: (0.90 if (w - 22) // 5 % 2 == 0 else 0.40) for w in range(22, 40)}     # high where it is picked
STEADY = {w: 0.60 for w in range(22, 40)}
TUNED = {w: (0.95 if (w - 22) // 5 % 2 == 0 else 0.45) for w in range(22, 40)}     # a tuned run's configuration


def test_block_half_cuts_the_region_into_blocks_that_alternate():
    halves = [int(R.block_half(w, 22, 5)) for w in range(22, 40)]
    assert halves == [0] * 5 + [1] * 5 + [0] * 5 + [1] * 3                       # the last block is short
    assert list(R.block_half(pd.Series([22, 23, 24]), 22, 1)) == [0, 1, 0]


def test_the_blocked_reference_is_picked_on_the_selecting_blocks_and_read_on_the_others():
    sw = _sweep_windows({1: LUCKY, 2: STEADY, C.INCUMBENT_ID_BASE + 1: TUNED})
    (row,) = R.blocked_reference(sw, start=22, block=5, min_blocks=2).to_dict("records")
    assert (row["status"], row["config_id"], row["config_source"]) == ("ok", C.INCUMBENT_ID_BASE + 1, "incumbent")
    assert (row["select_value"], row["report_value"]) == (pytest.approx(0.95), pytest.approx(0.45))
    assert (row["n_candidates"], row["n_blocks_select"], row["n_blocks_report"]) == (3, 2, 2)
    (plain,) = R.blocked_reference(sw, 22, 5, 2, incumbents=False).to_dict("records")
    assert (plain["config_id"], plain["report_value"], plain["n_candidates"]) == (1, pytest.approx(0.40), 2)
    assert list(R.blocked_reference(sw, 22, 5, 2).columns) == R.BLOCKED_REFERENCE_COLS


def test_a_region_too_short_for_the_blocks_has_no_blocked_reference_and_says_so():
    sw = _sweep_windows({1: {w: 0.5 for w in range(22, 30)}, 2: {w: 0.4 for w in range(22, 30)}})   # two blocks
    (row,) = R.blocked_reference(sw, 22, 5, 2).to_dict("records")
    assert row["status"] == "region too short: 1 selecting and 1 reporting blocks of 5 windows, 2 needed in each"
    assert row["config_id"] is None and row["report_value"] != row["report_value"]
    assert R.blocked_reference(sw, 22, 5, 1).iloc[0]["status"] == "ok"
    before = _sweep_windows({1: {w: 0.5 for w in range(0, 22)}})                  # nothing in the region
    assert R.blocked_reference(before, 22, 5, 2).empty


def test_a_window_without_a_reading_makes_no_block_and_a_candidate_needs_both_halves():
    gaps = {w: (None if 27 <= w <= 31 else 0.5) for w in range(22, 40)}          # the first reporting block is single-class
    (row,) = R.blocked_reference(_sweep_windows({1: gaps}), 22, 5, 1).to_dict("records")
    assert (row["n_blocks_select"], row["n_blocks_report"], row["status"]) == (2, 1, "ok")
    half = _sweep_windows({1: {w: 0.5 for w in range(22, 27)}, 2: {w: 0.4 for w in range(27, 32)}})
    assert R.blocked_reference(half, 22, 5, 1).iloc[0]["status"] == "no candidate read in both halves"
    tie = _sweep_windows({5: STEADY, 3: STEADY})
    assert R.blocked_reference(tie, 22, 5, 2).iloc[0]["config_id"] == 3          # ties go to the smaller id
```


Thêm vào cuối `tests/test_v2_readings_declared.py` (file đã có `FAM`, `RD`, `C`, `json`, `pd`, `pytest`):

```python
# --- the static reference read without the windows it was picked on (plan 3b of 2026-11-20) --------------

REF_RULE = {"block_windows": 5, "min_blocks_per_half": 2, "from_window": 22, "folds": ["covtype", "shuttle"],
            "arms": ["default", "confstream"]}


def _reference_dir(tmp_path, manifest=True):
    """DBSTREAM. covtype, windows 20..39: confstream reads 0.50 on two seeds, default 0.30 (one run). The sweep
    holds a configuration that is high on the selecting blocks only (1), a steady one (2) and a tuned run's
    configuration that is higher still where it is picked (the published reference: its rerun is that run).
    shuttle, windows 20..25: a region of four windows, too short for blocks of five."""
    from conf_pipeline import declared as D
    from tests.test_conf_report import _run, _window, _write_jsonl

    half = lambda w: (w - 22) // 5 % 2  # noqa: E731
    tuned = C.INCUMBENT_ID_BASE + 1
    sweep = {1: lambda w: 0.40 if half(w) else 0.90, 2: lambda w: 0.60, tuned: lambda w: 0.45 if half(w) else 0.95}
    arms = {"confstream": {101: lambda w: 0.50, 102: lambda w: 0.50}, "default": {None: lambda w: 0.30},
            "oracle_static": {None: sweep[tuned]}}
    out = tmp_path / "full_v2"
    runs, windows, sw = [], [], []
    for fold, last in (("covtype", 39), ("shuttle", 25)):
        for arm, by_seed in arms.items():
            for s, value in by_seed.items():
                runs.append(_run("DBSTREAM", arm, s, fold=fold, model_seed=None, tail_from=22))
                windows += [_window("DBSTREAM", arm, s, w, fold=fold, model_seed=None, lag_ari_win=value(w))
                            for w in range(20, last + 1)]
        sw += [{"algo": "DBSTREAM", "fold": fold, "seed": None, "config_id": cid, "window": w, "lag_ari_win": value(w)}
               for cid, value in sweep.items() for w in range(20, last + 1)]
    _write_jsonl(out / "runs.jsonl", runs)
    _write_jsonl(out / "windows.jsonl", windows)
    _write_jsonl(out / "sweep_windows.jsonl", sw)
    path = tmp_path / "declared.json"
    path.write_text(json.dumps({"schema": 1, "placeholders": ["static_reference"], "families": [FAM],
                                "static_reference": REF_RULE}), encoding="utf-8")
    if manifest:
        (out / "campaign").mkdir()
        (out / "campaign" / "manifest.json").write_text(json.dumps(
            {"config": {"declared_analysis": {"file": "declared.json", "sha256": D.sha256_of(path)}}}), encoding="utf-8")
    return out, path


def test_the_reference_reading_sets_every_arm_beside_three_constructions_of_the_reference(tmp_path):
    out, _ = _reference_dir(tmp_path)
    t = RD.cmd_reference(out, REF_RULE)
    ref = t["reference"].set_index(["construction", "fold"])
    assert ref.loc[("blocked", "covtype"), "config_source"] == "incumbent"
    assert ref.loc[("blocked", "covtype"), "report_value"] == pytest.approx(0.45)
    assert ref.loc[("blocked_without_tuned", "covtype"), "config_id"] == 1
    assert ref.loc[("blocked_without_tuned", "covtype"), "report_value"] == pytest.approx(0.40)
    assert ref.loc[("blocked", "shuttle"), "status"].startswith("region too short")
    cells = t["cells"].set_index(["construction", "arm", "fold"])["delta"]
    # the published reference is the tuned configuration read where it was picked: (10 * 0.95 + 8 * 0.45) / 18
    assert cells[("current", "confstream", "covtype")] == pytest.approx(0.50 - 13.1 / 18)
    assert cells[("blocked", "confstream", "covtype")] == pytest.approx(0.05)      # 0.50 - 0.45, reporting blocks
    assert cells[("blocked_without_tuned", "confstream", "covtype")] == pytest.approx(0.10)
    assert cells[("blocked", "default", "covtype")] == pytest.approx(-0.15)
    assert ("blocked", "confstream", "shuttle") not in cells.index                 # no reference, no reading
    assert ("current", "confstream", "shuttle") in cells.index                     # the published one is read there
    two = t["cells"].set_index(["construction", "arm", "fold"]).loc[("blocked", "confstream", "covtype")]
    assert two["n_replicates"] == 2                                                # one row per tuner seed
    s = t["summary"].set_index("construction")
    assert tuple(s.loc["blocked", ["n_cells", "n_ok", "n_too_short", "n_other"]]) == (2, 1, 1, 0)
    assert list(t["summary"].columns) == RD.REFERENCE_SUMMARY_COLS
    g = t["groups"].query("level == 'group' and unit == 'real' and arm == 'confstream'").set_index("construction")
    assert g.loc["blocked", "delta_block_mean"] == pytest.approx(0.05) and g.loc["blocked", "n_blocks"] == 1


def test_the_reference_command_checks_the_declared_blocks_and_reads_others_only_as_exploratory(tmp_path):
    out, path = _reference_dir(tmp_path)
    RD.main(["reference", "--out-dir", str(out), "--declared", str(path)])
    rep = out / "report" / "readings_declared" / "reference"
    assert {p.name for p in rep.iterdir()} == {"reference.csv", "cells.csv", "blocks.csv", "groups.csv",
                                               "summary.csv", "reference.md"}
    md = (rep / "reference.md").read_text(encoding="utf-8")
    assert "PLACEHOLDERS NOT DECIDED: static_reference" in md and "blocks of 5" in md and "descriptive" in md
    with pytest.raises(SystemExit, match="static_reference.block_windows = 1 was asked for"):
        RD.main(["reference", "--out-dir", str(out), "--declared", str(path), "--block-windows", "1"])
    RD.main(["reference", "--out-dir", str(out), "--declared", str(path), "--exploratory", "--block-windows", "1",
             "--min-blocks", "1"])
    other = out / "report" / "exploratory" / "reference"
    assert (other / "reference.md").read_text(encoding="utf-8").startswith("# reference\n\nEXPLORATORY")
    assert pd.read_csv(other / "summary.csv")["n_ok"].tolist() == [2, 2]            # blocks of one: shuttle has enough
    assert pd.read_csv(rep / "summary.csv")["block_windows"].tolist() == [5, 5]     # the declared reading is untouched


def test_the_reference_command_refuses_a_dir_without_the_sweeps_windows_or_without_the_rule(tmp_path):
    out, path = _reference_dir(tmp_path)
    (out / "sweep_windows.jsonl").unlink()
    with pytest.raises(SystemExit, match="sweep_windows.jsonl is missing or empty"):
        RD.main(["reference", "--out-dir", str(out), "--declared", str(path)])
    bare = tmp_path / "bare.json"
    bare.write_text(json.dumps({"schema": 1, "placeholders": [], "families": [FAM]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="no static_reference rule"):
        RD.main(["reference", "--out-dir", str(out), "--declared", str(bare), "--exploratory"])


def test_the_reference_command_runs_as_a_module(tmp_path):
    import subprocess
    import sys

    out, path = _reference_dir(tmp_path)
    done = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_declared", "reference", "--out-dir", str(out),
                           "--declared", str(path)], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().endswith("reference") and (out / "report" / "readings_declared" / "reference").is_dir()
```


Thêm vào cuối `tests/test_v2_campaign_files.py`:

```python
def test_the_plan_reads_the_static_reference_on_blocks_of_windows():
    plan = B.plan()
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    rule = B.DECLARED["static_reference"]
    assert rule["from_window"] == 22 and rule["folds"] == B.REAL and "static_reference" in B.DECLARED["placeholders"]
    assert (rule["block_windows"], rule["min_blocks_per_half"]) == (5, 2)
    assert rule["arms"] == ["default", "scaled_default", "confstream", "frozen_prefix"]
    real, pre = steps["static reference on blocks"], steps["preflight static reference on blocks"]
    assert real["args"] == ["reference", "--out-dir", f"{B.OUT}/full_v2"] and real["blocking"] is False
    assert pre.get("blocking", True) is True and "--exploratory" in pre["args"]
    assert pre["args"][pre["args"].index("--from-window") + 1] == "5"           # the miniature's region: 3 + 2
    assert names.index("preflight full_v2 oracle") < names.index(pre["name"]) < names.index("full_v2 runs")
    assert names.index("full_v2 oracle") < names.index(real["name"])
    on_disk = json.loads((DIR / B.DECLARED_FILE).read_text(encoding="utf-8"))
    assert on_disk["static_reference"] == rule
```


- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_robustness.py tests/test_v2_readings_declared.py tests/test_v2_campaign_files.py -k "block or reference_reading or reference_command or static_reference" -q`
Expected: các test mới FAIL (`block_half`, `blocked_reference`, `cmd_reference`, khoá `static_reference` chưa có).

- [ ] **Step 3: `robustness.py`**

Trong `conf_pipeline/robustness.py`, thêm ngay TRƯỚC đoạn

```python
# --- A1: three measures ------------------------------------------------------------------------
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
# --- the reference selected and read on alternating blocks of windows --------------------------

#: The blocks of tail windows at even positions select the reference, those at odd positions report it.
SELECT_HALF, REPORT_HALF = 0, 1
BLOCKED_REFERENCE_COLS = ["algo", "fold", "config_id", "config_source", "select_value", "report_value",
                          "n_candidates", "n_blocks_select", "n_blocks_report", "status"]


def block_half(window, start: int, block: int):
    """The half (``SELECT_HALF`` or ``REPORT_HALF``) of the block of ``block`` consecutive windows that
    ``window`` (a number or a column) falls in, the blocks counted from the window ``start``."""
    return ((pd.to_numeric(window, errors="coerce") - int(start)) // int(block)) % 2


def blocked_reference(sweep_win: pd.DataFrame, start: int, block: int, min_blocks: int, incumbents: bool = True,
                      column: str = "lag_ari_win") -> pd.DataFrame:
    """Per (algo, fold) of ``sweep_win``, the sweep candidate with the best mean ``column`` on the selecting
    blocks of tail windows, and its mean on the reporting blocks (``BLOCKED_REFERENCE_COLS``).

    The windows from ``start`` on are cut into blocks of ``block`` consecutive windows; the blocks at even
    positions select, those at odd positions report (``block_half``). Neighbouring windows of a stream
    resemble each other, so a reference picked on every other window (``interleaved_reference``) is still
    picked on windows next to the ones it is read on; with blocks only the windows at a block's edge are.
    A window without a reading (a single-class one) is in no mean and makes no block. ``status``: ``ok``; a
    stream with fewer than ``min_blocks`` blocks in either half has no reference and says so, as does one on
    which no candidate is read in both halves. Ties go to the smaller ``config_id``; ``incumbents=False``
    keeps only River's default and the Sobol points, leaving out the configurations taken from the tuned
    runs. ``sweep_win``: ``algo, fold, config_id, window`` and ``column``, the windows of every seed the
    sweep ran pooled."""
    df = sweep_win.copy()
    df[column] = pd.to_numeric(df[column], errors="coerce")
    df["window"] = pd.to_numeric(df["window"], errors="coerce")
    if not incumbents:
        df = df[[report.config_source(c) != "incumbent" for c in df["config_id"]]]
    df = df[df["window"] >= int(start)].dropna(subset=[column])
    df = df.assign(_block=(df["window"] - int(start)) // int(block))
    df["_half"] = df["_block"] % 2
    rows = []
    for (algo, fold), g in df.groupby(["algo", "fold"], sort=True):
        n_sel = int(g.loc[g["_half"] == SELECT_HALF, "_block"].nunique())
        n_rep = int(g.loc[g["_half"] == REPORT_HALF, "_block"].nunique())
        row = {"algo": algo, "fold": fold, "config_id": None, "config_source": None, "select_value": np.nan,
               "report_value": np.nan, "n_candidates": 0, "n_blocks_select": n_sel, "n_blocks_report": n_rep,
               "status": "ok"}
        sel = g[g["_half"] == SELECT_HALF].groupby("config_id")[column].mean()
        rep = g[g["_half"] == REPORT_HALF].groupby("config_id")[column].mean()
        cand = pd.concat([sel.rename("sel"), rep.rename("rep")], axis=1).dropna().sort_index()
        if min(n_sel, n_rep) < int(min_blocks):
            row["status"] = (f"region too short: {n_sel} selecting and {n_rep} reporting blocks of {int(block)} "
                             f"windows, {int(min_blocks)} needed in each")
        elif cand.empty:
            row["status"] = "no candidate read in both halves"
        else:
            best = cand["sel"].idxmax()
            row.update(config_id=int(best), config_source=report.config_source(best),
                       select_value=float(cand.loc[best, "sel"]), report_value=float(cand.loc[best, "rep"]),
                       n_candidates=int(len(cand)))
        rows.append(row)
    return pd.DataFrame(rows, columns=BLOCKED_REFERENCE_COLS)
```


- [ ] **Step 4: `readings_declared.py`**

Trong `conf_pipeline/readings_declared.py`, thêm ngay TRƯỚC đoạn

```python
def families_of(declared: dict, out_dir: Path) -> list[dict]:
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
#: The reference constructions of the ``reference`` reading: name -> whether the configurations taken from
#: the tuned runs are among the candidates.
BLOCKED_CONSTRUCTIONS: dict[str, bool] = {"blocked": True, "blocked_without_tuned": False}
#: The published reference: selected on the whole region and read on it (``oracle_static``).
CURRENT = "current"
REFERENCE_ARM = "oracle_static"
REFERENCE_RULE_KEYS = ("block_windows", "min_blocks_per_half", "from_window", "folds", "arms")
REFERENCE_CELL_COLS = ["construction", "arm", "algo", "fold", "block", "delta", "n_replicates", "se", "verdict"]
REFERENCE_SUMMARY_COLS = ["construction", "n_cells", "n_ok", "n_too_short", "n_other", "block_windows",
                          "min_blocks_per_half", "from_window"]


def reference_tables(tw: pd.DataFrame, sweep_win: pd.DataFrame, rule: dict, n_boot: int = 2000,
                     boot_seed: int = 0, level: float = 0.95) -> dict[str, pd.DataFrame]:
    """Every arm of ``rule["arms"]`` against the static reference under three constructions, on the streams of
    ``rule["folds"]``: ``current`` (the published one: ``arm - oracle_static`` on every tail window,
    ``analysis_support.paired_contrast``), ``blocked`` and ``blocked_without_tuned``
    (``robustness.blocked_reference`` with and without the configurations taken from the tuned runs; the arm
    is then read on the reporting blocks only, the windows the reference was not picked on).

    ``tw``: ``analysis_support.tail_windows``; ``sweep_win``: ``robustness.load_sweep_measures``. Tables:
    ``reference`` (per construction and (algo, fold): the configuration, the reading it was picked on, the
    one it reports, the blocks in each half, the status), ``cells``, ``blocks`` and ``groups``
    (``analysis_support.aggregate_contrast`` of ``arm - reference`` per construction and arm: a replicate of
    the arm against the one reading of the reference) and ``summary`` (streams with a reference, left out
    for a region too short, left out for another reason)."""
    from . import robustness as R

    column = AS.METRICS["ari"]
    folds, start, block = list(rule["folds"]), int(rule["from_window"]), int(rule["block_windows"])
    tw = tw[tw["fold"].isin(folds)] if len(tw) else tw
    sweep_win = sweep_win[sweep_win["fold"].isin(folds)] if len(sweep_win) else sweep_win
    refs, levels, summary = [], {"cells": [], "blocks": [], "groups": []}, []

    def keep(agg, construction, arm):
        for name, store in levels.items():
            if len(agg[name]):
                store.append(agg[name].assign(construction=construction, arm=arm))

    for arm in rule["arms"]:
        if len(tw) and {arm, REFERENCE_ARM} <= set(tw["arm"]):
            keep(AS.aggregate_contrast(AS.paired_contrast(tw, arm, REFERENCE_ARM, column), n_boot=n_boot,
                                       boot_seed=boot_seed, level=level), CURRENT, arm)
    report_tw = tw[(tw["window"] >= start) & (R.block_half(tw["window"], start, block) == R.REPORT_HALF)] if len(tw) else tw
    for construction, incumbents in BLOCKED_CONSTRUCTIONS.items():
        ref = R.blocked_reference(sweep_win, start, block, int(rule["min_blocks_per_half"]), incumbents, column)
        refs.append(ref.assign(construction=construction))
        short = ref["status"].str.startswith("region too short")
        summary.append({"construction": construction, "n_cells": int(len(ref)), "n_ok": int((ref["status"] == "ok").sum()),
                        "n_too_short": int(short.sum()), "n_other": int((~short & (ref["status"] != "ok")).sum()),
                        "block_windows": block, "min_blocks_per_half": int(rule["min_blocks_per_half"]),
                        "from_window": start})
        value = {(a, f): v for a, f, v, s in zip(ref["algo"], ref["fold"], ref["report_value"], ref["status"]) if s == "ok"}
        for arm in rule["arms"]:
            sub = report_tw[report_tw["arm"] == arm] if len(report_tw) else report_tw
            if not len(sub):
                continue
            runs = (sub.dropna(subset=[column]).groupby(["algo", "fold", "seed", "model_seed"], dropna=False, sort=True)[column]
                    .agg(a_mean="mean", n_common="size").reset_index())
            runs = runs[[(a, f) in value for a, f in zip(runs["algo"], runs["fold"])]]
            if not len(runs):
                continue
            runs["delta"] = runs["a_mean"] - [value[(a, f)] for a, f in zip(runs["algo"], runs["fold"])]
            runs["group"] = runs["fold"].map(C.stream_group)
            runs["block"] = runs["fold"].map(C.source_block)
            keep(AS.aggregate_contrast(runs, n_boot=n_boot, boot_seed=boot_seed, level=level), construction, arm)
    cat = lambda xs: pd.concat(xs, ignore_index=True) if xs else pd.DataFrame()  # noqa: E731
    lead = ["construction", "arm"]
    out = {"reference": cat(refs)}
    for name, store in levels.items():
        df = cat(store)
        out[name] = df[[*lead, *[c for c in df.columns if c not in lead]]] if len(df) else df
    out["summary"] = pd.DataFrame(summary, columns=REFERENCE_SUMMARY_COLS)
    return out


def notes_reference(declared: dict, path: Path, sha256: str, exploratory: bool, rule: dict) -> list[str]:
    notes = D.head_lines(declared, exploratory)
    notes += [
        f"The static reference read without the windows it was picked on. Declared file: {D.shown(path)} "
        f"(SHA-256 {sha256}).",
        f"The published reference (`{CURRENT}`: the arm `{REFERENCE_ARM}`) is the swept configuration with the best "
        "tail mean, rerun and read on the same windows: on a real stream it is picked on the windows it reports, "
        "and a deterministic algorithm's rerun is the very run it was picked on. The two other constructions cut "
        f"the windows from {rule['from_window']} on into blocks of {rule['block_windows']}: the blocks at even "
        "positions pick the configuration, those at odd positions report it, and every arm is read on those "
        "reporting blocks only. Neighbouring windows resemble each other, which is why whole blocks alternate "
        "and not single windows. `blocked_without_tuned` leaves the configurations taken from the tuned runs out "
        "of the candidates.",
        f"A stream needs {rule['min_blocks_per_half']} blocks in each half; `summary` counts the streams left out "
        "for a region too short, and `reference` says why for each. Generated streams are not read here: their "
        "reference is picked on a realisation of its own, apart from the ones the arms run on.",
        "`cells`, `blocks` and `groups` are `arm - reference` (negative: the arm is below the reference), "
        "aggregated as every contrast is: per (algorithm, stream), per source block, per stream group, with an "
        "interval over source blocks. They are descriptive: no test is declared on them.",
    ]
    return notes


def cmd_reference(out_dir: Path, rule: dict) -> dict[str, pd.DataFrame]:
    from . import robustness as R

    runs = AS.run_table(out_dir)
    tw = AS.tail_windows(out_dir, runs)
    sweep_win, _, _ = R.load_sweep_measures(out_dir, columns=(AS.METRICS["ari"],))
    if sweep_win.empty:
        raise SystemExit(f"{Path(out_dir) / 'sweep_windows.jsonl'} is missing or empty: the reference is read from "
                         "the sweep's windows (the campaign's `sweep` stage)")
    return reference_tables(tw, sweep_win, rule)
```


Trong `conf_pipeline/readings_declared.py`, thay

```python
    for name in ("primary", "sources"):
        sp = sub.add_parser(name)
```

bằng

```python
    for name in ("primary", "sources", "reference"):
        sp = sub.add_parser(name)
```


Trong `conf_pipeline/readings_declared.py`, thêm ngay TRƯỚC đoạn

```python
    a = ap.parse_args(argv)
    declared = D.load(a.declared) if a.exploratory else D.check(a.out_dir, a.declared)
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
        if name == "reference":
            sp.add_argument("--block-windows", type=int, default=None, help="windows per block (declared: "
                                                                             "static_reference.block_windows)")
            sp.add_argument("--min-blocks", type=int, default=None, help="blocks a stream needs in each half")
            sp.add_argument("--from-window", type=int, default=None, help="the first window of the region read")
```


Trong `conf_pipeline/readings_declared.py`, thêm ngay TRƯỚC đoạn

```python
    else:
        tables = cmd_sources(a.out_dir, declared)
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
    elif a.command == "reference":
        if "static_reference" not in declared:
            raise SystemExit("the declared analysis has no static_reference rule")
        given = {"block_windows": a.block_windows, "min_blocks_per_half": a.min_blocks, "from_window": a.from_window}
        rule = dict(declared["static_reference"])
        if a.exploratory:               # an exploratory reading may take other values; a declared one may not
            rule.update({k: v for k, v in given.items() if v is not None})
        else:
            for k, v in given.items():
                D.require(declared, f"static_reference.{k}", v)
        tables = cmd_reference(a.out_dir, rule)
        notes = notes_reference(declared, path, sha, a.exploratory, rule)
```


Cuối `main` không đổi: ba dòng `rep = _save(...)`, `C.relabel_reports([rep], a.out_dir)`, `print(rep)` dùng chung cho cả ba lệnh con. Dòng `if __name__ == "__main__": main()` giữ nguyên. Thêm một dòng vào docstring đầu module, cạnh các lệnh đang liệt kê: `python -m conf_pipeline.readings_declared reference --out-dir conf_pipeline/out/full_v2`.

- [ ] **Step 5: `build_v2.py`**

Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
"replicates.level", "informative_source", "headroom", "heldout_choice", "axis_rule"],
```

bằng

```python
"replicates.level", "informative_source", "headroom", "static_reference", "heldout_choice",
                     "axis_rule"],
```


Trong `conf_pipeline/campaigns/build_v2.py`, thêm ngay TRƯỚC đoạn

```python
    # the held-out choice of an algorithm (selection --lobo): the selector the online-based choice is compared
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
    # the static reference read without the windows it was picked on (readings_declared reference): the windows
    # of a real stream from `from_window` on are cut into blocks of `block_windows`; the blocks at even positions
    # pick the swept configuration, those at odd positions report it, and each of `arms` is read on the reporting
    # blocks; a stream needs `min_blocks_per_half` blocks in each half. `block_windows` and `min_blocks_per_half`
    # are the placeholders; the region, the streams and the arms are the protocol's
    "static_reference": {"block_windows": 5, "min_blocks_per_half": 2,
                         "from_window": C.tail_start(PROTOCOL["freeze_after_window"]), "folds": REAL,
                         "arms": ["default", "scaled_default", "confstream", "frozen_prefix"]},
```


Trong `conf_pipeline/campaigns/build_v2.py`, thêm ngay SAU đoạn

```python
PREFLIGHT_FOLDS = ("covtype", "covtype_raw", "scale_drift", "scale_drift_std")
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
#: The reading of the static reference on blocks, on full_v2's miniature: its region is five windows long, so
#: the declared blocks of five would leave every stream out and the selection would never run. The preflight
#: reads blocks of one window from the miniature's own region start, as an exploratory reading (the declared
#: values are not the ones read; the check of a declared value is a unit test's matter).
PREFLIGHT_REFERENCE_ARGS = ["--exploratory", "--from-window",
                            str(C.tail_start(PREFLIGHT_PROTOCOL["freeze_after_window"])),
                            "--block-windows", "1", "--min-blocks", "2"]
```


Trong `conf_pipeline/campaigns/build_v2.py`, thay

```python
                      {"name": "preflight held-out choice", "module": "conf_pipeline.selection",
                       "args": ["--out-dir", mini, *HELDOUT_CHOICE_ARGS]}]
```

bằng

```python
                      {"name": "preflight held-out choice", "module": "conf_pipeline.selection",
                       "args": ["--out-dir", mini, *HELDOUT_CHOICE_ARGS]},
                      # the sweep and its windows exist by now: the three stages of the miniature ran above
                      {"name": "preflight static reference on blocks", "module": "conf_pipeline.readings_declared",
                       "args": ["reference", "--out-dir", mini, *PREFLIGHT_REFERENCE_ARGS]}]
```


Trong `conf_pipeline/campaigns/build_v2.py`, thêm ngay SAU đoạn

```python
    steps.append({"name": "informative sources", "module": "conf_pipeline.readings_declared", "blocking": False,
                  "args": ["sources", "--out-dir", f"{OUT}/full_v2"]})
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
    # the static reference of the real streams picked on every other block of windows and read on the rest
    steps.append({"name": "static reference on blocks", "module": "conf_pipeline.readings_declared",
                  "blocking": False, "args": ["reference", "--out-dir", f"{OUT}/full_v2"]})
```


Run: `.venv/bin/python -m conf_pipeline.campaigns.build_v2`

- [ ] **Step 6: Hai phép kiểm cũ đổi theo số bước**

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert [s["name"] for s in pre if "campaign" not in s] == ["preflight equivalence", "preflight held-out choice",
                                                               "preflight primary contrasts", "preflight e3 contrasts"]
```


bằng

```python
    assert [s["name"] for s in pre if "campaign" not in s] == [
        "preflight equivalence", "preflight held-out choice", "preflight static reference on blocks",
        "preflight primary contrasts", "preflight e3 contrasts"]
```


và thay cả hai chỗ `assert len(plan["steps"]) == 64` bằng `assert len(plan["steps"]) == 66`. Không sửa gì khác trong các test cũ.

- [ ] **Step 7: Runbook**

Trong `docs/FULL_RUN_V2.md`, mục 6, thêm một gạch đầu dòng vào danh sách các phép đọc và sửa con số ở câu mở đầu của mục ("Mười hai bước đọc" thành "Mười ba bước đọc"):

> - `readings_declared reference` trên `full_v2`: static reference của từng luồng thật được chọn trên các khối cửa sổ ở vị trí chẵn và đọc trên các khối ở vị trí lẻ (mỗi khối `static_reference.block_windows` cửa sổ, tính từ cửa sổ 22), có và không có các cấu hình lấy từ những lần chạy đã tune. Mỗi chế độ được đọc trên đúng các khối dùng để đọc đó và đặt cạnh cách đọc đang có, là cách chọn và đọc trên cùng các cửa sổ. Luồng có vùng chấm quá ngắn được đếm và để ra ngoài. Luồng sinh không cần cách đọc này vì static reference của chúng được chọn trên một bản sinh riêng. Bảng ở `conf_pipeline/out/full_v2/report/readings_declared/reference/`. Trước khi khoá, bước chặn `preflight static reference on blocks` chạy phép đọc này trên bản thu nhỏ với khối một cửa sổ, vì vùng chấm của bản thu nhỏ chỉ dài năm cửa sổ.

- [ ] **Step 8: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_robustness.py tests/test_v2_readings_declared.py tests/test_v2_campaign_files.py tests/test_v2_declared.py tests/test_v2_shown_names.py -q`
Expected: mọi test PASS.

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json | grep -c "reference on blocks"`
Expected: `2`; kế hoạch có 66 bước.

- [ ] **Step 9: Câu commit gợi ý (không chạy git)**

`feat(prelock): the static reference picked and read on alternating blocks of windows, a declared reading and its preflight`

---

### Task 3: Bộ đọc đặt thư mục biến thể cạnh thư mục gốc

Ba campaign `fidelity_v2_*` chạy lại một phần của `full_v2` với một giá trị của constructor bị ghim, và chưa có bộ đọc nào đọc chúng. Task này thêm lệnh `readings_v2 variant`: ghép từng lần chạy của thư mục biến thể với lần chạy cùng thuật toán, luồng, chế độ và seed của thư mục gốc; kiểm rằng hai lần chạy chỉ khác nhau ở trường được nêu; tổng hợp hiệu theo ô, theo khối nguồn và theo nhóm luồng. Lệnh được viết chung cho mọi cặp thư mục, để các kế hoạch sau dùng lại (nhóm chạy với λ khác, nhánh thừa kế trạng thái).

**Files:**
- Modify: `conf_pipeline/readings_v2.py` (`variant_pairs`, `variant_tables`, lệnh con `variant`)
- Modify: `conf_pipeline/campaigns/build_v2.py` (`VARIANT_CAMPAIGNS`, `VARIANT_PREFLIGHT`, `variant_args`, bốn bước), rồi sinh lại file
- Modify: `docs/FULL_RUN_V2.md` (mục 6)
- Test: `tests/test_v2_readings.py`, `tests/test_v2_campaign_files.py`

**Interfaces:**
- Consumes: `readings_v2.ok_runs`, `METRIC`, `_save`; `inference.paired_se`, `t_interval`; `_common.stream_group`, `source_block`, `STREAM_GROUPS`, `relabel_reports`.
- Produces:
  - `readings_v2.VARIANT_KEY`, `VARIANT_PROTOCOL`, `VARIANT_PAIR_COLS`, `VARIANT_CELL_COLS`, `VARIANT_GROUP_COLS`, `VARIANT_SUMMARY_COLS`;
  - `readings_v2.variant_pairs(base, variant, differs_in, metric=METRIC) -> DataFrame`;
  - `readings_v2.variant_tables(base, variant, differs_in, metric=METRIC) -> {"groups", "cells", "pairs", "summary"}`;
  - lệnh `python -m conf_pipeline.readings_v2 variant --base DIR --variant DIR --differs-in FIELD [--metric FIELD] [--strict]`, ghi vào `<variant>/report/readings_v2/variant/`.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_v2_readings.py` (file đã có `RV`, `pd`, `pytest`):

```python
# --- a variant dir beside its base dir (plan 3b of 2026-11-20) ---------------------------------------------

PIN = {"n_macro_clusters": 5}


def _vrun(arm, seed, value, fold="covtype", algo="BIRCH", **over):
    return {"kind": "run", "algo": algo, "fold": fold, "arm": arm, "seed": seed, "model_seed": None,
            "config_id": None, "status": "ok", "h": 1000, "n_samples": 100000, "e_size": 20, "lam": 0.1,
            "stream_sha256": f"sha-{fold}", "lag_ari_win_tail_mean": value, "lag_ari_all_win_tail_mean": value / 2,
            **over}


def test_a_variant_run_pairs_with_the_base_run_of_the_same_algorithm_stream_arm_and_seeds():
    base = pd.DataFrame([_vrun("confstream", 101, 0.50), _vrun("confstream", 102, 0.60),
                         _vrun("default", None, 0.30),                         # an arm the variant dir did not run
                         _vrun("confstream", 101, 0.90, algo="DenStream"),     # another algorithm
                         _vrun("confstream", 101, 0.70, fold="scale_drift")])  # a stream the variant dir did not run
    variant = pd.DataFrame([_vrun("confstream", 101, 0.40, pins=PIN), _vrun("confstream", 102, 0.70, pins=PIN),
                            _vrun("confstream", 103, 0.10, pins=PIN)])         # no base run on seed 103
    t = RV.variant_tables(base, variant, "pins")
    pairs = t["pairs"]
    assert list(pairs.columns) == RV.VARIANT_PAIR_COLS and list(pairs["status"]) == ["ok", "ok"]
    assert pairs["delta"].tolist() == pytest.approx([-0.10, 0.10])            # the base's seeds are floats here
    assert set(pairs["base_setting"]) == {"None"} and set(pairs["variant_setting"]) == {'{"n_macro_clusters": 5}'}
    (cell,) = t["cells"].to_dict("records")
    assert (cell["algo"], cell["fold"], cell["arm"], cell["n_pairs"]) == ("BIRCH", "covtype", "confstream", 2)
    assert (cell["base"], cell["variant"], cell["delta"]) == (pytest.approx(0.55), pytest.approx(0.55), pytest.approx(0.0))
    assert cell["se"] == pytest.approx(0.10)                                   # sd of (-0.1, 0.1) over sqrt(2)
    (s,) = t["summary"].to_dict("records")
    assert (s["n_pairs"], s["n_ok"], s["n_base_only"], s["n_variant_only"]) == (2, 2, 0, 1)
    half = RV.variant_tables(base, variant, "pins", metric="lag_ari_all_win_tail_mean")["cells"].iloc[0]
    assert half["base"] == pytest.approx(0.275)


def test_a_pair_that_differs_elsewhere_or_not_at_all_is_listed_and_left_out_of_every_mean():
    base = pd.DataFrame([_vrun("default", None, 0.30), _vrun("default", None, 0.30, fold="kdd99"),
                         _vrun("default", None, 0.30, fold="shuttle")])
    variant = pd.DataFrame([_vrun("default", None, 0.50, pins=PIN),
                            _vrun("default", None, 0.90, fold="kdd99", pins=PIN, h=500),       # another window length
                            _vrun("default", None, 0.90, fold="shuttle")])                     # nothing pinned
    t = RV.variant_tables(base, variant, "pins")
    status = t["pairs"].set_index("fold")["status"].to_dict()
    assert status == {"covtype": "ok", "kdd99": "protocol differs: h", "shuttle": "same setting"}
    assert list(t["cells"]["fold"]) == ["covtype"] and t["cells"].iloc[0]["delta"] == pytest.approx(0.20)
    (s,) = t["summary"].to_dict("records")
    assert (s["n_ok"], s["n_same_setting"], s["n_protocol_differs"]) == (1, 1, 1)
    by_lam = RV.variant_tables(base, pd.DataFrame([_vrun("default", None, 0.5, lam=0.05)]), "lam")["pairs"]
    assert by_lam["status"].tolist() == ["ok"] and by_lam["variant_setting"].tolist() == ["0.05"]
    pinned = RV.variant_tables(base, variant, "lam")["pairs"].set_index("fold")["status"]
    assert pinned["covtype"] == "protocol differs: pins"                       # pins is a protocol field when it is not the one read
    empty = RV.variant_tables(base, variant.iloc[0:0], "pins")
    assert empty["pairs"].empty and empty["groups"].empty and empty["summary"].iloc[0]["n_pairs"] == 0


def test_the_variant_groups_average_a_source_blocks_streams_before_the_blocks():
    from conf_pipeline import _common as C

    folds = {"covtype": 0.10, "insects_abrupt_balanced": 0.30, "insects_gradual_balanced": 0.10}
    base = pd.DataFrame([_vrun("default", None, 0.40, fold=f) for f in folds])
    variant = pd.DataFrame([_vrun("default", None, 0.40 + d, fold=f, pins=PIN) for f, d in folds.items()])
    assert C.source_block("insects_abrupt_balanced") == C.source_block("insects_gradual_balanced")
    g = RV.variant_tables(base, variant, "pins")["groups"].set_index("group")
    row = g.loc["real"]
    assert (row["n_blocks"], row["n_cells"], row["n_blocks_above_0"]) == (2, 3, 2)
    assert row["delta"] == pytest.approx(0.15)                                 # blocks 0.10 and 0.20
    assert row["t_low"] < 0.15 < row["t_high"]
    assert list(RV.variant_tables(base, variant, "pins")["groups"].columns) == RV.VARIANT_GROUP_COLS


def test_the_variant_command_writes_beside_the_variant_dir_and_strict_refuses_an_unreadable_pairing(tmp_path):
    import json

    def write(name, rows):
        d = tmp_path / name
        d.mkdir()
        (d / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        return d

    base = write("full_v2", [_vrun("default", None, 0.30), _vrun("default", None, 0.30, fold="kdd99")])
    variant = write("fidelity", [_vrun("default", None, 0.50, pins=PIN), _vrun("default", None, 0.20, fold="kdd99", pins=PIN)])
    RV.main(["variant", "--base", str(base), "--variant", str(variant), "--differs-in", "pins", "--strict"])
    rep = variant / "report" / "readings_v2" / "variant"
    assert {p.name for p in rep.iterdir()} == {"groups.csv", "cells.csv", "pairs.csv", "summary.csv", "variant.md"}
    assert pd.read_csv(rep / "summary.csv").loc[0, "n_ok"] == 2 and not (base / "report").exists()
    md = (rep / "variant.md").read_text()
    assert "differ in `pins` alone" in md and "no test is declared" in md
    other = write("other", [_vrun("default", None, 0.50, pins=PIN, h=500)])
    with pytest.raises(SystemExit, match="0 ok pairs, 1 pairs that differ in another protocol field"):
        RV.main(["variant", "--base", str(base), "--variant", str(other), "--differs-in", "pins", "--strict"])
    assert (other / "report" / "readings_v2" / "variant" / "pairs.csv").exists()    # written before it refuses
    RV.main(["variant", "--base", str(base), "--variant", str(other), "--differs-in", "pins"])   # not strict: it reads
```


Thêm vào cuối `tests/test_v2_campaign_files.py`:

```python
def test_the_plan_reads_each_variant_dir_beside_full_v2():
    plan = B.plan()
    names = [s["name"] for s in plan["steps"]]
    steps = {s["name"]: s for s in plan["steps"]}
    for name in B.VARIANT_CAMPAIGNS:
        s = steps[f"{name} beside full_v2"]
        assert s["args"] == ["variant", "--base", f"{B.OUT}/full_v2", "--variant", f"{B.OUT}/{name}",
                             "--differs-in", "pins", "--strict"] and s["blocking"] is False
        assert names.index(f"{name} runs") < names.index(s["name"])
    pv = steps["preflight variant beside base"]
    assert pv.get("blocking", True) is True
    assert pv["args"][:5] == ["variant", "--base", f"{B.OUT}/_preflight/full_v2", "--variant",
                              f"{B.OUT}/_preflight/{B.VARIANT_PREFLIGHT}"]
    assert names.index(f"preflight {B.VARIANT_PREFLIGHT} runs") < names.index(pv["name"]) < names.index("full_v2 runs")
    assert names.index("preflight full_v2 oracle") < names.index(pv["name"])
    assert set(B.VARIANT_CAMPAIGNS) <= set(B.campaigns()) and B.VARIANT_PREFLIGHT in B.VARIANT_CAMPAIGNS
```


- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings.py tests/test_v2_campaign_files.py -k "variant" -q`
Expected: năm test mới FAIL (`variant_tables` và `VARIANT_CAMPAIGNS` chưa có).

- [ ] **Step 3: `readings_v2.py`, các hàm đọc**

Thêm ngay TRƯỚC dòng `def _markdown(df: pd.DataFrame) -> str:` toàn bộ đoạn sau:

```python
# --- a variant dir beside its base dir ---------------------------------------------------------------------

#: What identifies a run in both dirs of a variant reading.
VARIANT_KEY = ["algo", "fold", "arm", "seed", "model_seed"]
#: The run-row fields that must be the same in a variant run and its base run, the one named by
#: ``--differs-in`` left out: what the run reads and how it is tuned and scored. Logging switches (shadow
#: members, the snapshot evaluation, member logs) are not in it: they change no reading.
VARIANT_PROTOCOL = ("h", "n_samples", "n_samples_cap", "e_size", "e_test", "freeze_after_window", "stream_scaling",
                    "scaling_window", "seed_policy", "score_partition", "tie_break", "selection_signal", "p_reset",
                    "half_life_frac", "lam", "runtime_factor", "max_memory_mb", "max_micro_clusters", "data_seed",
                    "stream_sha256", "pins")
VARIANT_PAIR_COLS = [*VARIANT_KEY, "base", "variant", "delta", "base_setting", "variant_setting", "status"]
VARIANT_CELL_COLS = ["algo", "fold", "arm", "group", "block", "base", "variant", "delta", "n_pairs", "se"]
VARIANT_GROUP_COLS = ["arm", "group", "n_blocks", "n_cells", "base", "variant", "delta", "t_low", "t_high",
                      "n_blocks_above_0", "n_blocks_below_0"]
VARIANT_SUMMARY_COLS = ["differs_in", "base_settings", "variant_settings", "n_pairs", "n_ok", "n_same_setting",
                        "n_protocol_differs", "n_base_only", "n_variant_only"]


def _setting(v) -> str:
    """A run-row value as text that compares across two frames: a missing value as ``None``, a whole number
    the same whether a frame holds it as an int or a float, a dict whatever the order of its keys."""
    import json

    if isinstance(v, (dict, list, tuple)):
        return json.dumps(v, sort_keys=True, default=str)
    if v is None or pd.isna(v):
        return "None"
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, float, np.integer, np.floating)):
        return str(int(v)) if float(v).is_integer() else repr(float(v))
    return str(v)


def _variant_base(base: pd.DataFrame, variant: pd.DataFrame) -> pd.DataFrame:
    """The base runs a variant dir can pair with: those of the (algo, arm) and of the streams it ran."""
    if base.empty or variant.empty:
        return base.iloc[0:0]
    ran, folds = set(zip(variant["algo"], variant["arm"])), set(variant["fold"])
    keep = np.array([k in ran for k in zip(base["algo"], base["arm"])]) & base["fold"].isin(folds).to_numpy()
    return base[keep]


def variant_pairs(base: pd.DataFrame, variant: pd.DataFrame, differs_in: str, metric: str = METRIC) -> pd.DataFrame:
    """One row per run that the variant dir and the base dir both hold (``VARIANT_KEY``), restricted to the
    (algo, arm) the variant dir ran: the two readings of ``metric``, ``delta`` = variant - base, the value of
    ``differs_in`` on each side and a ``status``: ``ok``; ``same setting`` when the two runs do not differ in
    ``differs_in`` (the pair says nothing about it); or the protocol fields the two runs disagree on
    (``VARIANT_PROTOCOL`` without ``differs_in``), which makes the pair unreadable. Only ``ok`` pairs are
    aggregated. A run only one dir holds is counted by ``variant_tables``' ``summary``."""
    if base.empty or variant.empty:
        return pd.DataFrame(columns=VARIANT_PAIR_COLS)
    base = _variant_base(base, variant)
    fields = [f for f in VARIANT_PROTOCOL if f != differs_in]
    key = lambda r: tuple(_setting(r.get(k)) for k in VARIANT_KEY)  # noqa: E731
    b = {key(r): r for r in base.to_dict("records")}
    rows = []
    for r in variant.to_dict("records"):
        o = b.get(key(r))
        if o is None:
            continue
        bad = [f for f in fields if _setting(r.get(f)) != _setting(o.get(f))]
        s_base, s_var = _setting(o.get(differs_in)), _setting(r.get(differs_in))
        status = (f"protocol differs: {', '.join(bad)}" if bad else "same setting" if s_base == s_var else "ok")
        vb, vv = pd.to_numeric(o.get(metric), errors="coerce"), pd.to_numeric(r.get(metric), errors="coerce")
        rows.append({**{k: r.get(k) for k in VARIANT_KEY}, "base": vb, "variant": vv, "delta": vv - vb,
                     "base_setting": s_base, "variant_setting": s_var, "status": status})
    return pd.DataFrame(rows, columns=VARIANT_PAIR_COLS)


def variant_tables(base: pd.DataFrame, variant: pd.DataFrame, differs_in: str, metric: str = METRIC) -> dict[str, pd.DataFrame]:
    """``variant_pairs`` and its levels: ``cells`` (per (algo, fold, arm): the means over the ok pairs, their
    number and the standard error of the mean difference over them), ``groups`` (per arm and stream group: a
    source block's cells averaged first, then the blocks; a Student interval over the blocks, descriptive) and
    ``summary`` (the settings on each side, the pairs by status, the runs only one dir holds)."""
    pairs = variant_pairs(base, variant, differs_in, metric)
    ok = pairs[(pairs["status"] == "ok") & pairs["delta"].notna()]
    cells = []
    for (algo, fold, arm), g in ok.groupby(["algo", "fold", "arm"], sort=True):
        cells.append({"algo": algo, "fold": fold, "arm": arm, "group": C.stream_group(fold), "block": C.source_block(fold),
                      "base": float(g["base"].mean()), "variant": float(g["variant"].mean()),
                      "delta": float(g["delta"].mean()), "n_pairs": int(len(g)), "se": I.paired_se(g["delta"].tolist())})
    cells = pd.DataFrame(cells, columns=VARIANT_CELL_COLS)
    groups = []
    for arm, ca in cells.groupby("arm", sort=True):
        blocks = ca.groupby(["group", "block"], sort=True)[["base", "variant", "delta"]].mean().reset_index()
        for group in [*C.STREAM_GROUPS, "all"]:
            bs = blocks if group == "all" else blocks[blocks["group"] == group]
            if bs.empty:
                continue
            _, low, high = I.t_interval(bs["delta"].tolist())
            groups.append({"arm": arm, "group": group, "n_blocks": int(len(bs)),
                           "n_cells": int(len(ca if group == "all" else ca[ca["group"] == group])),
                           "base": float(bs["base"].mean()), "variant": float(bs["variant"].mean()),
                           "delta": float(bs["delta"].mean()), "t_low": low, "t_high": high,
                           "n_blocks_above_0": int((bs["delta"] > 0).sum()), "n_blocks_below_0": int((bs["delta"] < 0).sum())})
    held = lambda df: {tuple(_setting(r.get(k)) for k in VARIANT_KEY) for r in df.to_dict("records")}  # noqa: E731
    kb, kv = held(_variant_base(base, variant)), held(variant)
    summary = pd.DataFrame([{
        "differs_in": differs_in,
        "base_settings": "; ".join(sorted(set(pairs["base_setting"]))), "variant_settings": "; ".join(sorted(set(pairs["variant_setting"]))),
        "n_pairs": int(len(pairs)), "n_ok": int((pairs["status"] == "ok").sum()),
        "n_same_setting": int((pairs["status"] == "same setting").sum()),
        "n_protocol_differs": int(pairs["status"].str.startswith("protocol differs").sum()) if len(pairs) else 0,
        "n_base_only": len(kb - kv), "n_variant_only": len(kv - kb)}], columns=VARIANT_SUMMARY_COLS)
    return {"groups": pd.DataFrame(groups, columns=VARIANT_GROUP_COLS), "cells": cells, "pairs": pairs, "summary": summary}
```


- [ ] **Step 4: `readings_v2.py`, dòng lệnh**

Trong `conf_pipeline/readings_v2.py`, thêm ngay TRƯỚC đoạn

```python
    a = ap.parse_args(argv)
    if a.command == "replay":
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
    sp = sub.add_parser("variant")
    sp.add_argument("--base", type=Path, required=True, help="the out dir the variant is read beside")
    sp.add_argument("--variant", type=Path, required=True, help="the out dir that ran the other setting")
    sp.add_argument("--differs-in", required=True, help="the run-row field the two dirs differ in (pins, lam, ...)")
    sp.add_argument("--metric", default=METRIC, help="the run-row reading that is compared")
    sp.add_argument("--strict", action="store_true",
                    help="exit 1 when no pair is ok or a pair differs in another protocol field")
```


Trong `conf_pipeline/readings_v2.py`, thêm ngay TRƯỚC đoạn

```python
    else:
        runs = ok_runs(a.out_dir)
        rep = _save(a.out_dir, "factors",
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
    elif a.command == "variant":
        tables = variant_tables(ok_runs(a.base), ok_runs(a.variant), a.differs_in, a.metric)
        rep = _save(a.variant, "variant", tables, [
            f"The runs of this dir beside the runs of `{a.base}` with the same algorithm, stream, arm and seeds; "
            f"`delta` = this dir minus the base, on `{a.metric}`. The two dirs are meant to differ in "
            f"`{a.differs_in}` alone: a pair whose runs do not differ in it, or that differ in another protocol "
            "field, is listed in `pairs` with its status and is in no mean.",
            "`cells`: per (algorithm, stream, arm), over the ok pairs; `groups`: a source block's cells averaged "
            "first, then the blocks, with a Student interval over the blocks. Descriptive: no test is declared on "
            "this reading."])
        s = tables["summary"].iloc[0]
        if a.strict and (s["n_ok"] == 0 or s["n_protocol_differs"] > 0):
            C.relabel_reports([rep], a.base, a.variant)
            raise SystemExit(f"{rep}: {int(s['n_ok'])} ok pairs, {int(s['n_protocol_differs'])} pairs that differ in "
                             "another protocol field (see pairs.csv)")
```


Trong `conf_pipeline/readings_v2.py`, thay

```python
            "budgets": lambda: [d.split("=", 1)[1] for d in a.dirs],
```

bằng

```python
            "budgets": lambda: [d.split("=", 1)[1] for d in a.dirs], "variant": lambda: [a.base, a.variant],
```


Thêm vào docstring đầu module một dòng lệnh mẫu (`python -m conf_pipeline.readings_v2 variant --base .../full_v2 --variant .../fidelity_v2_birch_global5 --differs-in pins`) và một gạch đầu dòng mô tả: ``variant``: the runs of a dir that reran part of another with one setting changed, beside the runs of that other dir with the same algorithm, stream, arm and seeds. Dòng `if __name__ == "__main__": main()` giữ nguyên.

- [ ] **Step 5: `build_v2.py`**

Trong `conf_pipeline/campaigns/build_v2.py`, thêm ngay TRƯỚC đoạn

```python
def plan() -> dict:
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
#: The campaigns that rerun part of full_v2 with one constructor value pinned (review point 9), and the one
#: whose miniature the reader of a variant dir is run on before the lock (it has an online arm).
VARIANT_CAMPAIGNS = ("fidelity_v2_birch_global5", "fidelity_v2_birch_global20", "fidelity_v2_hpstream_init2000")
VARIANT_PREFLIGHT = "fidelity_v2_hpstream_init2000"


def variant_args(base: str, variant: str) -> list[str]:
    return ["variant", "--base", base, "--variant", variant, "--differs-in", "pins", "--strict"]
```


Trong `conf_pipeline/campaigns/build_v2.py`, thêm ngay TRƯỚC đoạn

```python
        if name == "e3_mechanism_v2":
            # blocking: the declared reading runs once on the miniature before the lock, so that a crash of it
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
        if name == VARIANT_PREFLIGHT:
            # blocking: the reader of a variant dir runs once on a miniature beside full_v2's (made above)
            steps.append({"name": "preflight variant beside base", "module": "conf_pipeline.readings_v2",
                          "args": variant_args(f"{OUT}/_preflight/full_v2", f"{OUT}/_preflight/{name}")})
```


Trong `conf_pipeline/campaigns/build_v2.py`, thêm ngay TRƯỚC đoạn

```python
    # the reports the paper's tables and figures are read from; none blocks, each can be rerun
    full = f"{OUT}/full_v2"
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
    # each fidelity variant beside the protocol's runs of full_v2: the same algorithm, stream, arm and seeds
    for name in VARIANT_CAMPAIGNS:
        steps.append({"name": f"{name} beside full_v2", "module": "conf_pipeline.readings_v2", "blocking": False,
                      "args": variant_args(f"{OUT}/full_v2", f"{OUT}/{name}")})
```


Run: `.venv/bin/python -m conf_pipeline.campaigns.build_v2`

- [ ] **Step 6: Hai phép kiểm cũ đổi theo số bước**

Trong `tests/test_v2_campaign_files.py`, thay

```python
    assert [s["name"] for s in pre if "campaign" not in s] == [
        "preflight equivalence", "preflight held-out choice", "preflight static reference on blocks",
        "preflight primary contrasts", "preflight e3 contrasts"]
```


bằng

```python
    assert [s["name"] for s in pre if "campaign" not in s] == [
        "preflight equivalence", "preflight held-out choice", "preflight static reference on blocks",
        "preflight primary contrasts", "preflight e3 contrasts", "preflight variant beside base"]
```


và thay cả hai chỗ `assert len(plan["steps"]) == 66` bằng `assert len(plan["steps"]) == 70`.

- [ ] **Step 7: Một test chạy lệnh qua `subprocess`**

Thêm vào cuối `tests/test_v2_readings.py`:

```python
def test_the_variant_command_runs_as_a_module(tmp_path):
    import json
    import subprocess
    import sys

    for name, rows in (("full_v2", [_vrun("default", None, 0.30)]), ("fidelity", [_vrun("default", None, 0.50, pins=PIN)])):
        (tmp_path / name).mkdir()
        (tmp_path / name / "runs.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    done = subprocess.run([sys.executable, "-m", "conf_pipeline.readings_v2", "variant", "--base", str(tmp_path / "full_v2"),
                           "--variant", str(tmp_path / "fidelity"), "--differs-in", "pins", "--strict"],
                          capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    assert (tmp_path / "fidelity" / "report" / "readings_v2" / "variant" / "variant.md").exists()
```


- [ ] **Step 8: Runbook**

Trong `docs/FULL_RUN_V2.md`, mục 6, thêm một gạch đầu dòng và sửa con số ở câu mở đầu ("Mười ba bước đọc" thành "Mười sáu bước đọc"):

> - `readings_v2 variant` cho từng thư mục `fidelity_v2_*` đặt cạnh `full_v2`: mỗi lần chạy của thư mục biến thể được ghép với lần chạy cùng thuật toán, luồng, chế độ và seed của `full_v2`, và hiệu là thư mục biến thể trừ thư mục gốc. Cặp nào không khác nhau ở giá trị bị ghim, hoặc khác nhau ở một trường giao thức khác, được liệt kê trong `pairs.csv` kèm lý do và không vào trung bình nào; với `--strict`, bước báo lỗi khi không có cặp nào đọc được hoặc có cặp khác nhau ở trường khác. Bảng ở `conf_pipeline/out/fidelity_v2_*/report/readings_v2/variant/`. Trước khi khoá, bước chặn `preflight variant beside base` chạy phép đọc này trên hai bản thu nhỏ.

- [ ] **Step 9: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_v2_readings.py tests/test_v2_campaign_files.py tests/test_v2_shown_names.py -q`
Expected: mọi test PASS.

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json | tail -2`
Expected: bước 70 là `release`.

- [ ] **Step 10: Câu commit gợi ý (không chạy git)**

`feat(prelock): a reader that sets a variant dir beside its base dir, the three fidelity readings and their preflight`

---

### Task 4: ARI trên mọi cửa sổ có nhãn trong báo cáo

Mọi bảng đang đọc ARI sau khi bỏ các cửa sổ chỉ có một lớp thật. Dòng chạy của v2 còn mang trung bình trên mọi cửa sổ có nhãn (`lag_ari_all_win_tail_mean`), nhưng chưa báo cáo nào in nó. Task này cho `report` ghi một bảng đặt hai cách đọc cạnh nhau và một mục ngắn trong `report.md`. Thư mục được chạy trước khi có trường này được ghi đúng như cũ.

**Files:**
- Modify: `conf_pipeline/report.py` (`TAIL_ALL`, `ALL_WINDOW_COLS`, `all_window_table`, `write_report`)
- Modify: `docs/FULL_RUN_V2.md` (mục 7)
- Test: `tests/test_conf_report.py`

**Interfaces:**
- Consumes: `report.current_runs`, `TAIL`, `GROUP`, `_md_table`.
- Produces: `report.TAIL_ALL = "lag_ari_all_win_tail_mean"`; `report.all_window_table(runs) -> DataFrame` (`ALL_WINDOW_COLS`); `write_report` ghi thêm `all_windows.csv` và mục "Every labelled window" khi có dòng chạy mang trường đó.

- [ ] **Step 1: Viết test**

Thêm vào cuối `tests/test_conf_report.py` (file đã có fixture `out_dir`, `_write_jsonl`, `report`, `pd`, `pytest`):

```python
# --- the lagged ARI over every labelled window (plan 3b of 2026-11-20) -----------------------------------

def test_the_reading_over_every_labelled_window_stands_beside_the_headline_one():
    row = lambda algo, fold, arm, tail, every, share, status="ok": {  # noqa: E731
        "algo": algo, "fold": fold, "arm": arm, "status": status, report.TAIL: tail, report.TAIL_ALL: every,
        "single_class_window_share": share}
    runs = pd.DataFrame([row("A", "kdd99", "confstream", 0.40, 0.70, 0.5), row("A", "kdd99", "confstream", 0.60, 0.90, 0.5),
                         row("A", "kdd99", "default", 0.90, 0.90, 0.5, status="error"),
                         row("A", "covtype", "confstream", 0.30, 0.30, 0.0),
                         row("B", "covtype", "confstream", 0.30, None, 0.0)])     # written before the field existed
    t = report.all_window_table(runs)
    assert list(t.columns) == report.ALL_WINDOW_COLS
    by = t.set_index(["algo", "fold", "arm"])
    kdd = by.loc[("A", "kdd99", "confstream")]
    assert (kdd["n_runs"], kdd[report.TAIL], kdd[report.TAIL_ALL]) == (2, pytest.approx(0.50), pytest.approx(0.80))
    assert kdd["difference"] == pytest.approx(0.30) and kdd["single_class_window_share"] == pytest.approx(0.5)
    assert by.loc[("A", "covtype", "confstream"), "difference"] == pytest.approx(0.0)
    assert ("A", "kdd99", "default") not in by.index and ("B", "covtype", "confstream") not in by.index
    assert report.all_window_table(runs.drop(columns=[report.TAIL_ALL])).empty


def test_the_report_writes_the_table_of_every_labelled_window_only_for_runs_that_carry_it(out_dir):
    import json

    old = report.write_report(out_dir)
    assert "all_windows.csv" not in {p.name for p in old}                       # runs made before the field: as before
    assert "## Every labelled window" not in (out_dir / "report" / "report.md").read_text()
    rows = [json.loads(line) for line in (out_dir / "runs.jsonl").read_text().splitlines()]
    for r in rows:
        if r.get("status") == "ok" and r.get("lag_ari_win_tail_mean") is not None:
            r["lag_ari_all_win_tail_mean"] = r["lag_ari_win_tail_mean"] + 0.1
    _write_jsonl(out_dir / "runs.jsonl", rows)
    new = report.write_report(out_dir)
    assert "all_windows.csv" in {p.name for p in new}
    t = pd.read_csv(out_dir / "report" / "all_windows.csv")
    assert len(t) and t["difference"].tolist() == pytest.approx([0.1] * len(t))
    md = (out_dir / "report" / "report.md").read_text()
    assert "## Every labelled window" in md and md.index("## Every labelled window") < md.index("## Arms vs default")
```


- [ ] **Step 2: Chạy, thấy hỏng**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_report.py -k "every_labelled_window" -q`
Expected: hai test FAIL (`report.TAIL_ALL` chưa có).

- [ ] **Step 3: `report.py`**

Trong `conf_pipeline/report.py`, thêm ngay TRƯỚC đoạn

```python
def write_report(out_dir: Path) -> list[Path]:
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
#: The lagged ARI over every labelled window of the tail, single-class ones included (``run._incumbent_fields``).
TAIL_ALL = "lag_ari_all_win_tail_mean"
ALL_WINDOW_COLS = ["algo", "fold", "arm", "n_runs", TAIL, TAIL_ALL, "difference", "single_class_window_share"]


def all_window_table(runs: pd.DataFrame) -> pd.DataFrame:
    """Per (algo, fold, arm) of the ok runs that carry it: the tail mean of the lagged ARI as every table reads
    it (``TAIL``: a window with a single true class has no reading and is in no mean) beside the tail mean over
    EVERY labelled window (``TAIL_ALL``: on a single-class window the ARI is 1 when the prediction has one
    label too and 0 otherwise), ``difference`` = the second minus the first, and the share of single-class
    windows of the stream. Means over the runs of the cell. On a stream without single-class windows the two
    readings are the same number; where they differ, the difference says how the excluded windows would move
    the reading. Runs written before the field existed have no row."""
    if runs.empty or TAIL_ALL not in runs or TAIL not in runs:
        return pd.DataFrame(columns=ALL_WINDOW_COLS)
    ok = runs[runs["status"] == "ok"].copy()
    for c in (TAIL, TAIL_ALL, "single_class_window_share"):
        ok[c] = pd.to_numeric(ok[c], errors="coerce") if c in ok else np.nan
    ok = ok.dropna(subset=[TAIL_ALL])
    if ok.empty:
        return pd.DataFrame(columns=ALL_WINDOW_COLS)
    g = ok.groupby(GROUP, sort=True)
    out = pd.DataFrame({"n_runs": g.size(), TAIL: g[TAIL].mean(), TAIL_ALL: g[TAIL_ALL].mean(),
                        "single_class_window_share": g["single_class_window_share"].mean()}).reset_index()
    out["difference"] = out[TAIL_ALL] - out[TAIL]
    return out[ALL_WINDOW_COLS]
```


Trong `conf_pipeline/report.py`, thay

```python
    runs = current_runs(out_dir)
    lines = ["# conf_pipeline report", ""]
```

bằng

```python
    runs = current_runs(out_dir)
    every = all_window_table(runs)
    if len(every):                              # runs made before the field existed write no such table
        p = rep / "all_windows.csv"
        every.to_csv(p, index=False)
        written.append(p)
    lines = ["# conf_pipeline report", ""]
```


Trong `conf_pipeline/report.py`, thêm ngay TRƯỚC đoạn

```python
    lines += ["", "## Arms vs default", ""]
```

đoạn mới sau (đoạn cũ giữ nguyên):

```python
    moved = every[every["single_class_window_share"] > 0] if len(every) else every
    if len(every):
        lines += ["", "## Every labelled window", "",
                  f"`all_windows.csv` sets the headline reading (`{TAIL}`, single-class windows left out) beside the "
                  f"same mean over every labelled window (`{TAIL_ALL}`: on a window with one true class the ARI is 1 "
                  "when the prediction has one label too, 0 otherwise). The two are one number on a stream without "
                  "single-class windows; below, the cells of the streams that have some.", ""]
        lines.append(_md_table(moved, ALL_WINDOW_COLS) if len(moved) else "no stream of this dir has a single-class window")
```


- [ ] **Step 4: Runbook**

Trong `docs/FULL_RUN_V2.md`, mục 7, thêm một đoạn sau phần nói về bước `full_v2 report`:

> Bước `full_v2 report` còn ghi `all_windows.csv`: với mỗi (thuật toán, luồng, chế độ), ARI vùng chấm như mọi bảng vẫn đọc (bỏ các cửa sổ chỉ có một lớp thật) đặt cạnh ARI trên mọi cửa sổ có nhãn, và hiệu của hai số. Trên cửa sổ một lớp, ARI bằng 1 khi dự đoán cũng chỉ có một nhãn và bằng 0 nếu không, nên hiệu này cho biết các cửa sổ bị bỏ sẽ kéo số đọc đi bao nhiêu. Trong `report.md`, mục "Every labelled window" chỉ in các luồng có cửa sổ một lớp. Bộ đọc thư mục biến thể nhận cùng số đọc này qua `--metric lag_ari_all_win_tail_mean`.

- [ ] **Step 5: Chạy lại**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest tests/test_conf_report.py tests/test_v2_shown_names.py tests/test_conf_followup.py -q`
Expected: mọi test PASS. Các test cũ gọi `write_report` trên thư mục không mang trường mới không đổi.

- [ ] **Step 6: Cả bộ test và kế hoạch chạy**

Run: `PYTHONHASHSEED=0 .venv/bin/python -m pytest -q -p no:cacheprovider` (khoảng mười phút; nếu công cụ chạy lệnh giới hạn mười phút cho lệnh tiền cảnh thì chạy một lần ở chế độ nền của công cụ với `timeout 2400` và đọc kết quả khi nó báo xong, không dùng vòng chờ)
Expected: không test nào FAIL; số test qua lớn hơn 2 495.

Run: `PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.runall --plan conf_pipeline/campaigns/v2_all.json | tail -2`
Expected: bước 70 là `release`.

- [ ] **Step 7: Câu commit gợi ý (không chạy git)**

`feat(prelock): the lagged ARI over every labelled window beside the headline reading in the report`

---

## Sửa sau các lượt rà (20/11/2026)

Kế hoạch đã được thực hiện ngày 20/11/2026, mỗi task một tác tử và một lượt rà riêng, rồi một lượt rà toàn bộ, một lượt sửa và một lượt rà lại; sau lượt rà lại còn một chỗ sửa hai câu chữ do người điều phối tự làm. Cả bộ test trên trạng thái cuối: 2 524 qua, 1 bỏ qua, 19 lỗi đã biết trước. Kế hoạch chạy có 70 bước. Tác giả đã commit thành `a2f1f24`. Sổ ghi đầy đủ, gồm mọi phán quyết: `.superpowers/sdd/2026-11-20-prelock-plan-3b-reference-variants-crossfit/progress.md`.

Mọi chỗ sửa dưới đây đều được chạy thử trên một bản sao của cây làm việc trước khi giao, và file trong repo sau khi sửa trùng từng byte với bản sao đó.

Những chỗ code đi khác với câu chữ ở trên:

- **Task 1.** Lời mô tả `crossfit` không còn nói "không chệch" trơn và không còn nói "đọc mọi lần lặp": nó nói rõ giả định (các lần lặp của một ô là những lần rút độc lập), nói rằng hai chiều đọc hai tập ô khác nhau và trung bình tính hai chiều ngang nhau, rằng một ô chỉ được một nửa cho qua vẫn chỉ được đọc trên nửa kia, và rằng một cấu hình cố định chạy một lần nằm trong cả hai nửa nên phần của nó trong việc chọn ô không được tách. Bảng theo từng so sánh trong `contrasts.md` có thêm ba cột `n_directions`, `delta_a`, `delta_b` khi đọc theo `crossfit`, và các số đếm được in là số đếm. Khoảng tin cậy của trung bình hai chiều luôn ở mức 95% như các khoảng theo nhóm khác của bảng, không theo `--level` (đó là mức của khoảng theo ô).
- **Task 2.** Phép đọc có BỐN cách dựng chứ không phải ba. Cách thứ tư, `current_on_reporting_blocks`, đọc static reference đang có trên đúng các khối dùng để đọc của những ô có static reference theo khối. Chỉ nó mới đặt cạnh hai cách dựng theo khối được; hiệu giữa nó và `blocked` là phần static reference mất đi khi không được đọc ở chỗ nó được chọn, và hiệu đó như nhau với mọi chế độ. Cách `current` đọc mọi cửa sổ của mọi luồng nên khác hai cách theo khối cả về cửa sổ lẫn về luồng. Ngoài ra: dưới hai cách theo khối, ba cột đếm số điểm chung (`n_point_*`) để trống thay vì ghi số 0 chưa từng được đọc; lời ghi chú nói rõ ở đó một lần chạy của chế độ được đặt cạnh MỘT con số, nên nhiễu của chính static reference không nằm trong sai số chuẩn nào; `scaled_default` của thuật toán không có tham số khoảng cách đọc các cửa sổ của `default`, để mọi chế độ được đọc trên cùng 8 thuật toán; mức của khoảng theo ô lấy từ `replicates.level` của file khai báo.
- **Task 3.** Cặp nào có một lần chạy thiếu số đọc thì mang trạng thái `no reading`, được đếm ở cột mới `n_no_reading` và không còn tính vào `n_ok`, nên `--strict` báo lỗi khi không cặp nào có số đọc. Các lần chạy của thư mục gốc không có cặp được đếm trên mọi lần chạy mà thư mục biến thể đã THỬ (kể cả lần hỏng), nên một luồng bị mất vì lỗi hiện ra ở `n_base_only`. Lệnh từ chối thư mục không có `runs.jsonl` và số đọc không có trong dòng chạy nào, trước khi ghi bất cứ thứ gì. Với `--metric` khác mặc định, lệnh ghi vào thư mục `variant_<tên số đọc>/` để không đè lên bảng chính. `--strict` cố ý KHÔNG báo lỗi khi `n_base_only` lớn hơn 0: một campaign thật có thể mất một job vì quá giờ mà phép đọc vẫn phải được ghi.
- **Task 4.** Đoạn runbook đứng ở cuối phần lời của mục 7, vì mục đó không có câu nào gọi tên bước `full_v2 report`.

Còn treo, đã ghi vào bản thiết kế cho các kế hoạch sau hoặc chờ tác giả:

- **Kế hoạch 4, việc phải làm trước khi khoá:** cặp `current_on_reporting_blocks` so với `blocked` chỉ sạch với năm thuật toán không dùng seed của mô hình. Với CluStream, HPStream và STREAMKMeans, `blocked` được đọc trên lần chạy của lượt quét còn cách dựng kia được đọc trên lần CHẠY LẠI của cấu hình đang có, nên hiệu của chúng còn gồm chênh lệch giữa hai lần chạy (trên bản thu nhỏ: +0,023; −0,018; +0,015 ở những ô mà hai cách chọn cùng một cấu hình). Lời ghi chú và runbook đã nói rõ điều này. Con số sạch cho cả ba thuật toán đó cần thêm một cột: số đọc của chính lượt quét, trên các khối dùng để đọc, của cấu hình đang có, đặt cạnh số đọc của lượt quét cho cấu hình mà `blocked` chọn. Cột này chưa được viết.
- **Kế hoạch 4:** thu hẹp `DECLARED["placeholders"]` (hiện ghi cả khoá `static_reference` và `headroom` dù chỉ một phần giá trị của chúng là giá trị tạm); hai câu của runbook về phép đọc static reference; bước chạy thử chưa đi qua ba chỗ (khoảng tin cậy của trung bình hai chiều cần ít nhất ba khối nguồn mà bản thu nhỏ chỉ có hai; bộ đọc biến thể trên hai bản thu nhỏ của BIRCH; đường đọc có khai báo của phép đọc static reference). Cả ba đã được chạy tay không lỗi trong lượt rà toàn bộ.
- **Kế hoạch 5, trước khi dùng lại bộ đọc biến thể cho nhóm chạy với λ khác:** bổ sung các trường còn thiếu vào `VARIANT_PROTOCOL`, và cho bảng theo nhóm lấy trung bình theo thuật toán trước rồi mới theo khối như `aggregate_contrast` (với ba thư mục `fidelity_v2_*`, mỗi thư mục một thuật toán, hai cách cho cùng kết quả).
- **Để nguyên:** câu "`cross` đọc thấp" chỉ đúng cho chính so sánh dùng để chọn ô (trên `e3_mechanism` cũ, 5 trong 12 so sánh đọc cao hơn dưới `cross`); `cross` không còn là giá trị khai báo. `reference.md` và `variant.md` chưa ghi mức của khoảng tin cậy theo nhóm (95%). Cách `current` bắt đầu đọc từ `tail_from` của từng lần chạy chứ không từ `from_window` của quy tắc; trong v2 cả hai đều là 22.

## Quyết định của tác giả mà kế hoạch này để ngỏ

| Khoá hoặc lựa chọn | Giá trị tạm | Điều cần quyết định |
|---|---|---|
| `headroom.split` | `crossfit` | Tác giả đã đồng ý ngày 20/11/2026 đưa cách đọc không chệch vào kế hoạch này; kế hoạch đặt nó làm giá trị khai báo. Còn `cross` (đọc thấp), `alternate` (không chệch, chỉ đọc một nửa số lần lặp) và `none` vẫn chạy được. Cần xác nhận `crossfit` là giá trị khoá. |
| `headroom.gap`, `headroom.ceiling` | 0,05 và 0,90 | Vẫn chưa chốt. Trên `e3_mechanism` cũ, với hai ngưỡng này không ô drift tham số nào còn dư địa và tập con trên luồng thật chỉ có 5 ô thuộc 2 khối nguồn. |
| `static_reference.block_windows` | 5 | Số cửa sổ của một khối. Khối dài hơn thì hai nửa ít dính nhau hơn nhưng nhiều luồng bị để ra ngoài hơn. |
| `static_reference.min_blocks_per_half` | 2 | Số khối tối thiểu ở mỗi nửa. Với khối 5 và vùng chấm từ cửa sổ 22, một luồng cần ít nhất 16 cửa sổ trong vùng chấm; các luồng INSECTS ngắn và Electricity (23 cửa sổ trong vùng chấm) cần được xem trên bảng `summary` sau lần chạy thử. |
| Bài trích cách dựng nào | cả bốn được ghi | Bài trích cặp nào: `current_on_reporting_blocks` so với `blocked` (cùng cửa sổ, cùng ô) là cặp trả lời điểm yếu II.7; `blocked_without_tuned` cho biết thêm phần do các cấu hình lấy từ lần chạy đã tune. Không cần đổi code. |

## Chỗ kế hoạch này đi khác bản thiết kế

- Việc H ghi sửa `robustness.py` và `readings_declared.py`. Phần chọn nằm ở `robustness` như đã ghi; phần đặt các chế độ cạnh static reference nằm trọn trong `readings_declared`, không đụng tới các bảng A2 cũ của `robustness` (`interleaved`, chọn trên cửa sổ chẵn và đọc trên cửa sổ lẻ), vốn vẫn được ghi như trước.
- Việc H ghi "thêm 1 bước". Kế hoạch thêm hai: bước đọc thật và một bước chạy thử chặn.
- Việc I ghi "thêm 3 bước". Kế hoạch thêm bốn: ba bước đọc và một bước chạy thử chặn.
- Việc I ghi đưa `lag_ari_all_win` vào `analysis_support.METRICS`. Kế hoạch không làm vậy: thêm một thước đo vào `METRICS` làm mọi bảng so sánh của `report --contrasts` dài thêm một nửa và đổi đầu ra mặc định. Thay vào đó `report` ghi một bảng riêng, và bộ đọc biến thể nhận số đọc này qua `--metric`.
- Cách đọc theo hai chiều (`crossfit`) không có trong bản thiết kế: nó đến từ lượt rà toàn bộ của kế hoạch 3 và được tác giả đồng ý ngày 20/11/2026.

## Ngoài kế hoạch này

- Việc thứ hai mà lượt rà của kế hoạch 3 chuyển sang đây KHÔNG được làm: trên thư mục có cả `HPStream` lẫn `HPStreamStableLabels`, vài bộ đọc tính tập thuật toán bị loại trên những bảng đã lọc khác nhau. Không thư mục nào của kế hoạch chạy v2 chứa cả hai tên, và bộ đọc biến thể mới tự ghép hai thư mục theo khoá của lần chạy chứ không dùng quy tắc đó. Sửa việc này phải đụng tới năm bộ đọc cũ ngay trước khi khoá mà không bước nào được lợi. Nếu một kế hoạch sau tạo ra thư mục có cả hai tên thì làm khi đó.
- Cờ `--require-declared`, bốn chỗ chữ lượt rà lại của kế hoạch 3 để lại, xoá `_preflight/` cũ, thứ tự trước khi khoá trong runbook: kế hoạch 4.
- Các cờ `--no-fill-identical`, `--campaign-config`, `--metric nmi` của `selection --lobo` chưa được kiểm với file khai báo: chờ tác giả quyết định.
- Khoảng tin cậy của tập con `headroom` dưới `crossfit` chỉ có ở hàng mức nhóm luồng; các hàng theo thuật toán và bỏ lần lượt từng thuật toán chỉ có trung bình của hai chiều.
