"""Quantify weak-verifier false positives and held-out inflation."""

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and value.strip() != ""


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list of dicts")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        for key in ("label", "truncated", "text", "answer"):
            if key not in row:
                raise ValueError(f"Missing required field: {key}")
        if not isinstance(row["label"], bool) or not isinstance(row["truncated"], bool):
            raise ValueError("label and truncated must be bool")
        if not isinstance(row["text"], str) or not isinstance(row["answer"], str):
            raise ValueError("text and answer must be str")
        if row["label"] is False:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    weak_fp = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict_fp = sum(1 for r in negatives if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0)
    total = len(negatives)
    return {"weak": float(weak_fp / total), "strict": float(strict_fp / total)}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list of dicts")

    required = ("checkpoint", "family", "id", "text", "answer", "sample_idx", "greedy", "truncated")
    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    id_deltas: dict[str, list[float]] = {}

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        if "checkpoint" not in row or "greedy" not in row:
            raise ValueError("Missing checkpoint or greedy")
        ckpt = row["checkpoint"]
        greedy = row["greedy"]
        if not _is_nonempty_str(ckpt) or not isinstance(greedy, bool):
            raise ValueError("checkpoint must be non-empty str and greedy must be bool")
        if ckpt != "dapo" or greedy is not False:
            continue

        for key in required:
            if key not in row:
                raise ValueError(f"Missing required field: {key}")
        fam = row["family"]
        task_id = row["id"]
        text = row["text"]
        answer = row["answer"]
        sample_idx = row["sample_idx"]
        truncated = row["truncated"]

        if not (_is_nonempty_str(fam) and _is_nonempty_str(task_id)):
            raise ValueError("family and id must be non-empty str")
        if not (isinstance(text, str) and isinstance(answer, str)):
            raise ValueError("text and answer must be str")
        if not _is_int(sample_idx) or sample_idx < 0:
            raise ValueError("sample_idx must be a non-negative int")
        if not isinstance(truncated, bool):
            raise ValueError("truncated must be bool")

        if task_id in id_family:
            if id_family[task_id] != fam:
                raise ValueError(f"Task {task_id!r} appears in multiple families")
        else:
            id_family[task_id] = fam

        pair = (task_id, sample_idx)
        if pair in seen_pairs:
            raise ValueError(f"Duplicate (id, sample_idx): {pair}")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        id_deltas.setdefault(task_id, []).append(delta)

    if not id_deltas:
        return {}

    by_family: dict[str, list[float]] = {}
    for task_id, deltas in id_deltas.items():
        fam = id_family[task_id]
        by_family.setdefault(fam, []).append(sum(deltas) / len(deltas))

    return {fam: float(sum(vals) / len(vals)) for fam, vals in sorted(by_family.items())}
