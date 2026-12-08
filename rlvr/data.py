"""Split tasks and calibrate offline group sampling."""

from collections import deque
import json
import math

from rlvr.prompting import prompt_hash

_VALID_SPLITS = ("train_pool", "dev", "heldout")
_SPLIT_PRIORITY = {"heldout": 0, "dev": 1, "train_pool": 2}


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _is_nonempty_str(value) -> bool:
    return isinstance(value, str) and value.strip() != ""


class _ExprParser:
    def __init__(self, text: str):
        self.text = text
        self.n = len(text)
        self.pos = 0

    def _skip_ws(self) -> None:
        while self.pos < self.n and self.text[self.pos].isspace():
            self.pos += 1

    def parse(self) -> str:
        res = self._parse_expr()
        self._skip_ws()
        if self.pos != self.n:
            raise ValueError(f"Unexpected trailing character at index {self.pos}: {self.text[self.pos]!r}")
        return res

    def _parse_expr(self) -> str:
        left = self._parse_term()
        while True:
            self._skip_ws()
            if self.pos < self.n and self.text[self.pos] in "+-":
                op = self.text[self.pos]
                self.pos += 1
                right = self._parse_term()
                if op == "+":
                    a, b = sorted((left, right))
                    left = f"({a}+{b})"
                else:
                    left = f"({left}-{right})"
            else:
                break
        return left

    def _parse_term(self) -> str:
        left = self._parse_factor()
        while True:
            self._skip_ws()
            if self.pos < self.n and self.text[self.pos] == "*":
                self.pos += 1
                right = self._parse_factor()
                a, b = sorted((left, right))
                left = f"({a}*{b})"
            else:
                break
        return left

    def _parse_factor(self) -> str:
        self._skip_ws()
        if self.pos >= self.n:
            raise ValueError("Unexpected end of expression")
        ch = self.text[self.pos]
        if ch == "(":
            self.pos += 1
            inner = self._parse_expr()
            self._skip_ws()
            if self.pos >= self.n or self.text[self.pos] != ")":
                raise ValueError("Missing closing parenthesis")
            self.pos += 1
            return inner
        start = self.pos
        if ch == "-":
            self.pos += 1
            if self.pos >= self.n or not ("0" <= self.text[self.pos] <= "9"):
                raise ValueError("Unary minus must immediately precede ASCII digits")
        elif not ("0" <= ch <= "9"):
            raise ValueError(f"Unexpected character in expression: {ch!r}")
        while self.pos < self.n and "0" <= self.text[self.pos] <= "9":
            self.pos += 1
        return str(int(self.text[start:self.pos]))


def expr_fingerprint(expr: str) -> str:
    """Trả biểu thức chuẩn hóa dưới dạng chuỗi, xem slide 88.

    Nhận chuỗi gồm literal số nguyên thập phân ASCII, dấu âm liền trước
    literal, phép nhị phân +, - và *, ngoặc tròn và khoảng trắng. Áp thứ tự
    ưu tiên thông thường, kết hợp trái (left-associative). Chuẩn hóa literal qua giá trị nguyên.
    Bao mỗi nút nhị phân bằng ngoặc, bỏ khoảng trắng, sắp từ điển hai chuỗi
    con đã chuẩn hóa với + và *, giữ thứ tự với -. Giữ nguyên cấu trúc cây
    và không rút gọn giá trị. Chuỗi sai cú pháp hoặc toán tử ngoài miền
    gây ValueError, đối số không phải str gây TypeError.
    Ví dụ 3*(4+7) và (7+4)*3 đều cho ((4+7)*3).
    """
    if not isinstance(expr, str):
        raise TypeError("expr must be str")
    return _ExprParser(expr).parse()


def build_splits(rows: list[dict], heldout_families: tuple[str, ...]) -> dict[str, list[dict]]:
    """Chia bài theo họ và loại trùng, xem slide 88 và 95.

    Mỗi dict có id và family là str khác rỗng, expr là chuỗi biểu thức,
    prompt là danh sách message và split thuộc train_pool, dev, heldout.
    Trả ba khóa theo thứ tự train_pool, dev, heldout, kể cả split rỗng.
    Họ trong heldout_families luôn vào heldout. Họ khác phải có split
    train_pool hoặc dev. Dữ liệu sai cấu trúc hoặc split sai gây ValueError.
    Duyệt theo id tăng dần. Nếu trùng id, prompt SHA-256 hoặc fingerprint
    với bài đã giữ ở bất kỳ split nào, bỏ bài sau. Với cùng id, ưu tiên
    heldout rồi dev rồi train_pool, sau đó sắp tăng theo JSON chuẩn của cả
    dòng (ensure_ascii=False, sort_keys=True). Bài trả về giữ nguyên các
    trường, gồm cả trường split đầu vào. Không sửa rows.
    Ví dụ hai dòng train có expr 3*4 và 4*3, id a1 và a2, giữ a1.
    """
    if not isinstance(rows, (list, tuple)):
        raise ValueError("rows must be a list of dicts")
    if isinstance(heldout_families, (str, bytes)) or not isinstance(heldout_families, (tuple, list, set, frozenset)):
        raise ValueError("heldout_families must be a collection of strings")
    heldout_set = set()
    for fam in heldout_families:
        if not _is_nonempty_str(fam):
            raise ValueError("Each heldout family must be a non-empty str")
        heldout_set.add(fam)

    prepared = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        for req in ("id", "family", "expr", "prompt", "split"):
            if req not in row:
                raise ValueError(f"Missing required field: {req}")
        row_id = row["id"]
        family = row["family"]
        expr = row["expr"]
        prompt = row["prompt"]
        split = row["split"]
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id and family must be non-empty str")
        if split not in _VALID_SPLITS:
            raise ValueError(f"Invalid split: {split!r}")
        if not isinstance(prompt, list) or not prompt:
            raise ValueError("prompt must be a non-empty list of message dicts")
        for msg in prompt:
            if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
                raise ValueError("Each prompt message must be a dict with str content")
            if "role" in msg and not isinstance(msg["role"], str):
                raise ValueError("Message role must be str")
        if not isinstance(expr, str):
            raise ValueError("expr must be str")
        fp = expr_fingerprint(expr)
        if family in heldout_set:
            target_split = "heldout"
        else:
            if split == "heldout":
                raise ValueError(f"Non-heldout family {family!r} cannot have split 'heldout'")
            target_split = split
        try:
            canonical_json = json.dumps(row, ensure_ascii=False, sort_keys=True)
            p_hash = prompt_hash(prompt)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Row is not JSON-serializable: {exc}") from exc
        prepared.append((row_id, _SPLIT_PRIORITY[target_split], _SPLIT_PRIORITY[split], canonical_json, target_split, p_hash, fp, row))

    prepared.sort(key=lambda item: (item[0], item[1], item[2], item[3]))

    result: dict[str, list[dict]] = {"train_pool": [], "dev": [], "heldout": []}
    seen_ids: set[str] = set()
    seen_prompts: set[str] = set()
    seen_fps: set[str] = set()

    for row_id, _, _, _, target_split, p_hash, fp, row in prepared:
        if row_id in seen_ids or p_hash in seen_prompts or fp in seen_fps:
            continue
        seen_ids.add(row_id)
        seen_prompts.add(p_hash)
        seen_fps.add(fp)
        result[target_split].append(row)

    return result


def zero_std_prob(p: float, G: int) -> float:
    """Trả xác suất cả nhóm là zero-std (mọi completion cùng reward), xem slide 57 và 62.

    p là số hữu hạn trong [0, 1], G là int ít nhất 1. Từ chối bool hoặc
    dữ liệu ngoài miền bằng ValueError. Giả định G lượt Bernoulli độc lập
    có cùng p. Trả float là xác suất toàn đúng cộng xác suất toàn sai.
    p bằng 0 hoặc 1, hoặc G bằng 1, cho 1.0. Với p=0.5 và G=8, trả 0.0078125.
    """
    if not _is_finite_number(p) or not (0.0 <= float(p) <= 1.0):
        raise ValueError("p must be a finite number in [0, 1]")
    if not _is_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    pf = float(p)
    return float((pf ** G) + ((1.0 - pf) ** G))


def _validate_passrates(passrates: list[dict]) -> dict[str, dict]:
    if not isinstance(passrates, (list, tuple)):
        raise ValueError("passrates must be a list of dicts")
    by_id: dict[str, dict] = {}
    for row in passrates:
        if not isinstance(row, dict):
            raise ValueError("Each passrate row must be a dict")
        if "id" not in row or "family" not in row or "c" not in row:
            raise ValueError("Passrate row missing id, family, or c")
        row_id = row["id"]
        family = row["family"]
        c = row["c"]
        if not _is_nonempty_str(row_id) or not _is_nonempty_str(family):
            raise ValueError("id and family must be non-empty str")
        if row_id in by_id:
            raise ValueError(f"Duplicate id in passrates: {row_id!r}")
        if not _is_int(c) or not (0 <= c <= 8):
            raise ValueError(f"Invalid c for {row_id!r}: {c!r}")
        if "n" in row:
            if not _is_int(row["n"]) or row["n"] != 8:
                raise ValueError(f"Invalid n for {row_id!r}: {row['n']!r}")
        by_id[row_id] = row
    return by_id


def select_training_ids(passrates: list[dict], n: int = 240, lo: int = 1, hi: int = 7,
                        per_family: bool = True) -> list[str]:
    """Chọn danh sách ID train DAPO, xem slide 62 và 95.

    Mỗi dòng có id duy nhất và family khác rỗng (str), c là int từ 0
    đến 8; trường "n" của dòng, nếu có, phải bằng 8. Tham số n (số ID cần
    lấy) là int không âm,
    lo và hi là int thỏa 0 ≤ lo ≤ hi ≤ 8, per_family là bool. Giá trị
    bool không hợp lệ ở các trường số nguyên. Dữ liệu sai, ID trùng hoặc
    số dòng đủ điều kiện nhỏ hơn n gây ValueError. n=0 trả danh sách rỗng.
    Giữ lo ≤ c ≤ hi, xếp tăng theo (abs(c-4), id). Nếu per_family=True,
    duyệt luân phiên (round-robin) các họ theo tên tăng dần, lấy một ID đứng đầu mỗi họ
    trong mỗi vòng, bỏ qua họ đã hết. Giữ thứ tự lấy trong kết quả.
    Ví dụ họ a có a1 c=5 và a2 c=4, họ b có b1 c=1 và b2 c=4.
    Với n=4 và cân bằng theo họ, trả [a2, b2, a1, b1].
    """
    if not _is_int(n) or n < 0:
        raise ValueError("n must be a non-negative int")
    if not _is_int(lo) or not _is_int(hi) or not (0 <= lo <= hi <= 8):
        raise ValueError("lo and hi must satisfy 0 <= lo <= hi <= 8")
    if not isinstance(per_family, bool):
        raise ValueError("per_family must be bool")

    by_id = _validate_passrates(passrates)
    eligible = [row for row in by_id.values() if lo <= row["c"] <= hi]
    if len(eligible) < n:
        raise ValueError(f"Not enough eligible rows: {len(eligible)} < {n}")
    if n == 0:
        return []

    eligible.sort(key=lambda row: (abs(row["c"] - 4), row["id"]))
    if not per_family:
        return [row["id"] for row in eligible[:n]]

    queues: dict[str, deque[str]] = {}
    for row in eligible:
        fam = row["family"]
        if fam not in queues:
            queues[fam] = deque()
        queues[fam].append(row["id"])

    active = [queues[fam] for fam in sorted(queues)]
    selected: list[str] = []
    while len(selected) < n:
        next_active = []
        for q in active:
            if len(selected) == n:
                break
            if q:
                selected.append(q.popleft())
                if q:
                    next_active.append(q)
        active = next_active
    return selected


def predict_zero_std(passrates: list[dict], ids: list[str], G: int = 8) -> float:
    """Trả trung bình dự đoán zero-std theo ID, xem slide 57.

    Dùng id, family, c và n tùy chọn như select_training_ids, G như
    zero_std_prob. Chuyển c thành p=c/8 và gán cùng trọng số cho mỗi ID
    được yêu cầu. ID thiếu, ID lặp trong bất kỳ đầu vào nào hoặc dữ liệu
    ngoài miền gây ValueError. Danh sách ID rỗng trả 0.0.
    Ví dụ một ID có c=4 với G=8 cho 0.0078125.
    """
    if not _is_int(G) or G < 1:
        raise ValueError("G must be an int >= 1")
    by_id = _validate_passrates(passrates)
    if not isinstance(ids, (list, tuple)):
        raise ValueError("ids must be a list of strings")

    seen: set[str] = set()
    total = 0.0
    for task_id in ids:
        if not _is_nonempty_str(task_id):
            raise ValueError("Each requested id must be a non-empty str")
        if task_id in seen:
            raise ValueError(f"Duplicate id in ids: {task_id!r}")
        if task_id not in by_id:
            raise ValueError(f"Missing id in passrates: {task_id!r}")
        seen.add(task_id)
        total += zero_std_prob(by_id[task_id]["c"] / 8.0, G)

    if not ids:
        return 0.0
    return total / len(ids)
