# Full run v2, kế hoạch 2/6: static reference theo bản sinh, campaign ba giai đoạn

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Static reference của luồng tổng hợp được chọn trên bản sinh riêng (data seed 1000) và đọc trên các bản đánh giá; một campaign chạy được ba giai đoạn `runs`, `sweep`, `oracle` theo thứ tự.

**Architecture:** `sweep.py` nhận `--data-seed per_run` và đặt mọi job quét của luồng sinh lên bản chọn. `run.py` cho phép `oracle_static` dưới `per_run` khi file reference ghi bản chọn khác bản đang chạy. `campaign.py` có thêm khối `reference` trong config và cờ `--stage`.

**Tech Stack:** như kế hoạch 1.

**Spec:** `docs/superpowers/specs/2026-11-12-full-run-v2-design.md` (mục 3.4, 5.1).

## Global Constraints

- Bản chọn: data seed `C.SELECTION_DATA_SEED` (1000). Bản đánh giá: 1001 trở đi.
- Luồng thật giữ quy tắc của `split`: reference không được đọc trên model seed đã chọn ra nó.
- Data seed số nguyên giữ nghĩa cũ ở cả `sweep` lẫn `run`.
- Giai đoạn sau không chạy khi giai đoạn trước còn job chưa có kết quả.
- Không commit khi user chưa bảo.

## Review Focus

1. Sweep số nguyên cũ: job và manifest không đổi.
2. Reference được chọn trên một bản đánh giá (file viết tay hoặc sweep cũ): `run --arms oracle_static` phải từ chối.
3. Giai đoạn `sweep` khi `runs` còn job lỗi hoặc timeout: job có dòng kết quả (dù lỗi) được coi là đã chạy; job chưa có dòng nào thì chặn.
4. Campaign không có khối `reference`: `--stage sweep` bị từ chối kèm thông báo.
5. Incumbent lấy từ nhiều bản sinh: mỗi cấu hình chỉ vào danh sách ứng viên một lần.

## Task 1: Sweep trên bản chọn

Files: `conf_pipeline/sweep.py` (`_protocol`, `_sweep_job`, `--data-seed`, `select_oracle`), test `tests/test_v2_reference.py`.
Produces: job quét có `data_seed` (1000 trên luồng sinh dưới `per_run`, `None` trên luồng thật) và `data_seed_mode`; mục reference có `select_data_seed`.

## Task 2: Chạy lại reference theo bản sinh

Files: `conf_pipeline/run.py` (`plan_jobs`, nhánh `oracle_static`), test `tests/test_v2_reference.py`.
Quy tắc: dưới `per_run`, trên luồng sinh, từ chối khi `select_data_seed` thiếu hoặc bằng data seed của job; khi khác thì không áp quy tắc model seed (dữ liệu đã khác).

## Task 3: Ba giai đoạn của campaign

Files: `conf_pipeline/campaign.py` (`check_config`, `sweep_argv`, `oracle_argv`, `stage_ready`, `main --stage`), `conf_pipeline/sweep.py` (`main(argv=None)`), test `tests/test_v2_stages.py`.
Config: khối `reference: {n_points, sobol_seed, model_seeds, incumbents}`.

## Task 4: Tài liệu và toàn bộ test

`docs/SEED_RULES.md` mục 11, `conf_pipeline/README.md`; chạy toàn bộ test.
