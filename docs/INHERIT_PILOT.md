# Lượt thử thừa kế trạng thái (kế hoạch 6, Task 4) và quyết định ở cổng (Task 5)

Ngày 23/11/2026, trên máy phát triển (macOS, 12 nhân). Lượt thử chạy thủ tục `confstream` của giao thức v2 với một seed của bộ tune (101, seed mô hình 201, bản sinh theo từng lần chạy) trên ba luồng: covtype (luồng thật dài), insects_abrupt_balanced (luồng thật có drift) và scale_drift (luồng drift tham số đổi thang đo, nên các ngưỡng khoảng cách phải đổi theo). Bốn thuật toán: SOStream, DBSTREAM, DenStream, CluStream. Mỗi job chạy hai lần, vào hai thư mục riêng: một lần với con dựng mới (`--child-init fresh`, cách của mọi lần chạy cho tới nay) và một lần với con thừa kế (`--child-init inherit`). Lệnh:

```bash
for init in fresh inherit; do
  PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.run \
    --algos SOStream,DBSTREAM,DenStream,CluStream \
    --folds covtype,insects_abrupt_balanced,scale_drift \
    --arms confstream --seed-policy split --tuner-seeds 101 --model-seed 201 \
    --data-seed per_run --log-members --child-init $init --timeout 172800 \
    --out-dir conf_pipeline/out/_inherit_pilot/$init --workers 6
done
PYTHONHASHSEED=0 .venv/bin/python -m conf_pipeline.readings_v2 inheritance \
  --dir conf_pipeline/out/_inherit_pilot/inherit --base conf_pipeline/out/_inherit_pilot/fresh --strict
```

Hai thư mục chạy cùng lúc, mỗi bên sáu worker. Các cờ khác của giao thức lấy mặc định của `run.py`, trùng với `build_v2.PROTOCOL`; `--timeout` đặt bằng giới hạn của các campaign vì mặc định của `run.py` (6 giờ) thấp hơn.

## Diễn biến

Lượt thử bắt đầu lúc 11:24. Khoảng 12:00 nó tự dừng: `run.py` từ chối ghi kết quả khi mã của framework đổi trong lúc chạy, và các task 4 đến 7 của kế hoạch đang sửa `readings_v2.py`, `build_v2.py` và `campaign.py`. Bảy lần chạy đã được ghi (bốn bên dựng mới, ba bên thừa kế); bốn job đang chạy bị mất. Từ lúc khởi động, không file nào trên đường chạy của mô hình đổi (`benchmark/` và `run.py` giữ nguyên, chỉ bộ đọc và bộ sinh campaign đổi), nên bảy lần chạy đó vẫn đúng với mã hiện tại. Lượt thử được chạy tiếp vào cùng hai thư mục với `--allow-code-change`, và manifest của mỗi thư mục ghi lại việc này; bảy dòng đầu mang dấu vân tay mã cũ hơn.

Lúc 13:25, mọi job của SOStream, DBSTREAM và DenStream đã xong ở cả hai bên, không job nào lỗi. Các job CluStream được dừng trước khi hết luồng, vì sổ vòng đời của chúng đã cho thấy chúng không thể đạt tiêu chí (b) ở dưới (xem mục CluStream).

## Bảng của phép đọc `inheritance`

Dòng `all` của mỗi thuật toán (bảng đầy đủ theo nhóm luồng ở `conf_pipeline/out/_inherit_pilot/inherit/report/readings_v2/inheritance/`):

| Thuật toán | Lần chạy | Con có cha | Đặt tại chỗ | Dựng mới | Tỉ lệ tại chỗ | Tham số vô tác dụng | Tỉ lệ lỗi (thừa kế / dựng mới, cùng lần chạy) |
|---|---|---|---|---|---|---|---|
| SOStream | 3 | 2 490 | 2 490 | 0 | 1,00 | không | 0 / 0 |
| DBSTREAM | 3 | 2 490 | 2 490 | 0 | 1,00 | không | 0 / 0 |
| DenStream | 3 | 2 490 | 2 490 | 0 | 1,00 | `n_samples_init` ở 1 590 con | 0 / 0 |

Với DenStream, `n_samples_init` vô tác dụng ở 1 590 trong 2 490 con: mô hình cha đã khởi tạo xong, nên giá trị mới của con chỉ còn nằm trong cấu hình được ghi, không đổi gì trên trạng thái đã chép. Ở 900 con còn lại, con không đổi tham số đó so với cha.

## CluStream

Sổ vòng đời của ba job CluStream bên thừa kế, tính tới lúc dừng (khoảng 13:30): trên covtype 2 con đặt tại chỗ và 338 con dựng mới (tới cửa sổ 34); trên insects_abrupt_balanced 3 và 117 (tới cửa sổ 12); trên scale_drift 1 và 449 (tới cửa sổ 45). Tổng cộng 6 trong 910 con (0,66%). Mọi lần dựng mới có cùng một lý do: con đổi `max_micro_clusters`, tham số CluStream cố định lúc dựng (quyết định 6). Tham số này là số nguyên trên thang log từ 25 tới 800, nên hầu như con nào cũng đổi nó cho tới khi độ rộng lấy mẫu co rất nhỏ. Lượt rà toàn bộ của kế hoạch đã mô phỏng bộ lấy mẫu của giao thức (λ = 0,1): ở độ sâu 5 tới 20 thế hệ chỉ 0,4 tới 1% con giữ giá trị của cha, 16% ở độ sâu 60, 73% ở cuối luồng; dưới tune đoạn đầu (dừng ở cửa sổ 20) khoảng 1%. Tỉ lệ này không thể lên tới 0,8 trên cả luồng, nên các job CluStream được dừng thay vì chạy thêm vài giờ. Vì vậy lượt thử không đo được thời gian và tỉ lệ lỗi của CluStream.

## Thời gian

Tỉ lệ thời gian giữa hai bên không đọc được từ lượt thử này. Hai thư mục chạy cùng lúc, nhưng nửa sau của lượt thử chạy dưới tải khác nửa đầu: lần khởi động lại xếp các job vào lại theo một thứ tự khác, và lượt rà toàn bộ của kế hoạch chạy test trên cùng máy trong lúc đó. Hệ quả là các tỉ lệ đi từ 0,22 (DenStream trên luồng thật, khi bên dựng mới chạy ở nửa sau) tới 3,7 (DBSTREAM trên luồng thật, khi bên thừa kế chạy ở nửa sau). Hai cặp chạy cùng lúc ở nửa đầu cho tỉ lệ gần 1: DBSTREAM trên scale_drift 0,96 và SOStream trên scale_drift 1,03. Thời gian không phải điều kiện của cổng; ngân sách của campaign dưới đây là ước lượng thô theo thời gian của các job bên dựng mới.

## Quyết định ở cổng

Tác giả bảo làm cả phần A và phần B "theo kế hoạch của bạn" (23/11/2026), nên cổng áp đúng ba điều của quyết định 12, không đọc ARI:

| Thuật toán | (a) Test của quy tắc | (b) Tỉ lệ tại chỗ ≥ 0,8 | (c) Tỉ lệ lỗi không cao hơn bên dựng mới quá 1 điểm | Kết luận |
|---|---|---|---|---|
| SOStream | qua | 1,00 | 0 so với 0 | chạy |
| DBSTREAM | qua | 1,00 | 0 so với 0 | chạy |
| DenStream | qua | 1,00 | 0 so với 0 | chạy |
| CluStream | qua | dưới 0,01 | không đo | không chạy |

Trả lời bốn câu hỏi của Task 5:

1. Có chạy campaign `inherit_v2`.
2. `INHERIT_ALGOS = ["SOStream", "DBSTREAM", "DenStream"]`. Thiếu CluStream là một giới hạn phải ghi trong bài: với CluStream của River, con chỉ thừa kế được khi không đổi `max_micro_clusters`, nên một nhánh thừa kế của nó gần như trùng với nhánh dựng mới.
3. Giữ thủ tục `frozen_prefix` dưới cách thừa kế (quyết định 10).
4. Các quyết định 3 đến 8 và 11 giữ nguyên.

Campaign vì thế có 3 thuật toán × 75 job × 2 thủ tục = 450 job. Trên lượt thử, một job `confstream` của ba thuật toán này mất từ 3 tới 66 phút ở bên dựng mới, và tune đoạn đầu rẻ hơn nhiều, nên campaign cỡ vài trăm giờ máy, thay cho khoảng 750 giờ khi có CluStream; con số dùng được chỉ có sau khi chạy trên máy thật.
