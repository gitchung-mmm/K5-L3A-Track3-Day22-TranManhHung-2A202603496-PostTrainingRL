"""Pass-at-k and paired, family-stratified intervals."""

import math
import random


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and value.strip() != ""


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k must be ints (not bool)")
    if not (1 <= k <= n and 0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not isinstance(a, dict) or not isinstance(b, dict) or not isinstance(families, dict):
        raise ValueError("a, b, and families must be dicts")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, and families must be non-empty with identical keys")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")

    by_family: dict[str, list[str]] = {}
    for task_id in a:
        if not _is_nonempty_str(task_id):
            raise ValueError("All task IDs must be non-empty str")
        if not _is_finite_number(a[task_id]) or not _is_finite_number(b[task_id]):
            raise ValueError(f"Scores for {task_id!r} must be finite numbers")
        fam = families[task_id]
        if not _is_nonempty_str(fam):
            raise ValueError(f"Family for {task_id!r} must be a non-empty str")
        by_family.setdefault(fam, []).append(task_id)

    fam_deltas: list[list[float]] = []
    total_delta = 0.0
    total_count = 0
    for fam in sorted(by_family):
        deltas = [float(a[tid]) - float(b[tid]) for tid in sorted(by_family[fam])]
        fam_deltas.append(deltas)
        total_delta += sum(deltas)
        total_count += len(deltas)

    point_estimate = total_delta / total_count
    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        acc = 0.0
        for deltas in fam_deltas:
            m = len(deltas)
            for _ in range(m):
                acc += deltas[rng.randrange(m)]
        boot_means.append(acc / total_count)

    boot_means.sort()
    lo_idx = math.ceil(0.025 * iters) - 1
    hi_idx = math.ceil(0.975 * iters) - 1
    return (float(point_estimate), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def _compute_metrics(group_rows: list[dict], k_vals: list[int]) -> dict:
    by_id: dict[str, list[dict]] = {}
    for row in group_rows:
        by_id.setdefault(row["id"], []).append(row)

    metrics: dict[str, float] = {}
    num_ids = len(by_id)
    for k in k_vals:
        total_pass = 0.0
        for id_rows in by_id.values():
            sampled = [r for r in id_rows if not r["greedy"]]
            c = sum(r["correct"] for r in sampled)
            total_pass += pass_at_k(len(sampled), c, k)
        metrics[f"pass_at_{k}"] = float(total_pass / num_ids)

    greedy_rows = [r for r in group_rows if r["greedy"]]
    metrics["greedy_accuracy"] = float(sum(r["correct"] for r in greedy_rows) / len(greedy_rows))
    total_rows = len(group_rows)
    metrics["format_rate"] = float(sum(1 for r in group_rows if r["formatted"]) / total_rows)
    metrics["truncation_rate"] = float(sum(1 for r in group_rows if r["truncated"]) / total_rows)
    metrics["mean_length"] = float(sum(r["length"] for r in group_rows) / total_rows)
    return metrics


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list of dicts")
    if isinstance(k_list, (str, bytes, dict)) or not isinstance(k_list, (list, tuple)):
        raise ValueError("k_list must be a sequence of unique positive ints")
    k_vals: list[int] = []
    seen_k: set[int] = set()
    for k in k_list:
        if not _is_int(k) or k < 1 or k in seen_k:
            raise ValueError("k_list must contain unique positive ints")
        seen_k.add(k)
        k_vals.append(k)

    if not rows:
        return {}

    required = ("checkpoint", "family", "id", "sample_idx", "greedy", "formatted", "truncated", "correct", "length")
    by_ckpt: dict[str, list[dict]] = {}
    pair_family: dict[tuple[str, str], str] = {}
    pair_samples: dict[tuple[str, str], set[int]] = {}
    pair_counts: dict[tuple[str, str], list[int]] = {}  # [sampled_count, greedy_count]

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        for key in required:
            if key not in row:
                raise ValueError(f"Missing required field: {key}")
        ckpt = row["checkpoint"]
        fam = row["family"]
        task_id = row["id"]
        sample_idx = row["sample_idx"]
        greedy = row["greedy"]
        formatted = row["formatted"]
        truncated = row["truncated"]
        correct = row["correct"]
        length = row["length"]

        if not (_is_nonempty_str(ckpt) and _is_nonempty_str(fam) and _is_nonempty_str(task_id)):
            raise ValueError("checkpoint, family, and id must be non-empty str")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, and truncated must be bool")
        if not _is_int(correct) or correct not in (0, 1):
            raise ValueError("correct must be int 0 or 1")
        if not _is_int(length) or length < 0:
            raise ValueError("length must be a non-negative int")

        pair = (ckpt, task_id)
        if pair in pair_family:
            if pair_family[pair] != fam:
                raise ValueError(f"Inconsistent family for {pair}")
        else:
            pair_family[pair] = fam
            pair_samples[pair] = set()
            pair_counts[pair] = [0, 0]

        if sample_idx in pair_samples[pair]:
            raise ValueError(f"Duplicate sample_idx {sample_idx} for {pair}")
        pair_samples[pair].add(sample_idx)
        pair_counts[pair][1 if greedy else 0] += 1
        by_ckpt.setdefault(ckpt, []).append(row)

    for pair, (n_sampled, n_greedy) in pair_counts.items():
        if n_sampled < 1 or n_greedy != 1:
            raise ValueError(f"Pair {pair} must have >= 1 sampled and exactly 1 greedy row")
        for k in k_vals:
            if k > n_sampled:
                raise ValueError(f"k={k} exceeds sampled count {n_sampled} for {pair}")

    result: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt):
        ckpt_rows = by_ckpt[ckpt]
        summary = _compute_metrics(ckpt_rows, k_vals)
        by_fam: dict[str, list[dict]] = {}
        for row in ckpt_rows:
            by_fam.setdefault(row["family"], []).append(row)
        summary["by_family"] = {fam: _compute_metrics(by_fam[fam], k_vals) for fam in sorted(by_fam)}
        result[ckpt] = summary
    return result
