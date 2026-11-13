# Full run v2, kế hoạch 5/6: đường chất lượng theo chi phí, các bước báo cáo, gói phát hành

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Phần cuối của spec mục 12.8: đọc các ngân sách (E, C) thành đường chất lượng theo chi phí; đưa các lệnh
dựng bảng và hình của bài vào kế hoạch chạy; đóng gói một bản phát hành bất biến, kiểm được bằng mã băm.

**Architecture:** `readings_v2 budgets` đọc các thư mục `budgets_v2_*`. `build_v2.plan()` thêm các bước báo cáo
không chặn ở cuối `v2_all.json`. Module mới `conf_pipeline/release.py` dựng gói từ một file kế hoạch (`--plan`)
hoặc một danh sách thư mục (`--out-dirs`), và kiểm lại gói (`--verify`). Phần ghi log của mỗi lần chạy đã xong
ở lượt trước (thời gian học và đoán, bộ nhớ của ensemble).

**Spec:** `docs/superpowers/specs/2026-11-12-full-run-v2-design.md`, mục 12.8 và 12.10.

## Global Constraints

- Gói phát hành không bao giờ ghi vào một thư mục đã có nội dung; mọi file trong gói chỉ đọc (0444).
- Gói từ chối khi cây code có thay đổi chưa commit, trừ khi có `--allow-dirty` (khi đó ghi lại danh sách file đổi).
- Mọi bước mới trong `v2_all.json` chỉ đọc kết quả và không chặn, trừ bước cuối là gói phát hành.
- Không commit khi user chưa bảo.

## Review Focus

1. Gói dựng trên thư mục thiếu một file kết quả (ví dụ chưa có `sweep.jsonl`): gói vẫn dựng được và ghi rõ file nào
   vắng; `--verify` không báo lỗi vì file vắng.
2. Một file trong gói bị sửa sau khi dựng: `--verify` phải báo đúng file đó.
3. Thư mục đích đã tồn tại: từ chối, không ghi đè.
4. Ngân sách có arm thiếu lần chạy ok: bảng vẫn ra, ô thiếu để trống, không chia cho 0.
5. Lệnh dựng lại trong gói trỏ vào đường dẫn trong gói, không trỏ về `conf_pipeline/out/`.

## Task 1: `readings_v2 budgets`
Files: `conf_pipeline/readings_v2.py`, `tests/test_v2_readings.py`.
Per (ngân sách, arm, nhóm luồng): ARI vùng chấm (trung bình qua các ô, bản sao loại ra), giờ tiến trình tổng và
trung bình mỗi lần chạy (`wall_s`), số lần chạy. Một hình ARI theo giờ cho mỗi nhóm luồng.

## Task 2: các bước báo cáo trong kế hoạch
Files: `conf_pipeline/campaigns/build_v2.py`, `tests/test_v2_campaign_files.py`.
Thêm: `report`, `report --contrasts` (full_v2, e3_mechanism_v2), `report --scaling-sensitivity`, `analyze`,
`robustness`, `selection`, `selection --lobo --lobo-frozen-selector`, `followup figure`, `readings_v2 budgets`,
và bước cuối `release`.

## Task 3: `release`
Files: `conf_pipeline/release.py`, `tests/test_v2_release.py`.
Nội dung gói: `MANIFEST.json` (mọi file, kích thước, sha256; commit và trạng thái của framework và River; python;
khoá gói), `environment/packages.txt`, `code/framework.tar` (`git archive HEAD`), `configs/` (file kế hoạch, mọi
config campaign kể cả config dẫn xuất), `results/<thư mục>/` (bảng kết quả, manifest, report; log thành viên khi
`--logs copy`), `data_checksums.json` (mã băm luồng lấy từ manifest các thư mục), `runall.jsonl` khi có,
`rebuild.sh` (mọi lệnh đọc của kế hoạch, đường dẫn đổi sang gói), `README.md`. `--verify BUNDLE` tính lại mã băm.

## Task 4: thử trên kết quả preflight, runbook, toàn bộ test, rà độc lập
