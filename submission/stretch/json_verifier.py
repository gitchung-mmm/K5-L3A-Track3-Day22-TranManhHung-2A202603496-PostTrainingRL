"""Bonus S3: Strict JSON verifier for `net_quantity` outputs.

Chặn các lỗi phổ biến khi chấm đầu ra JSON:
- Khóa trùng (duplicate keys) ở bất kỳ cấp nào (dùng object_pairs_hook).
- Giá trị bool (True/False vốn là subclass của int trong Python).
- Số thực (float), chuỗi số ("12"), null, NaN/Infinity.
- Completion bị cắt ngang (truncated=True) hoặc có văn bản rác ngoài đối tượng JSON.
"""

import json
import re

_CANONICAL_INT_RE = re.compile(r"(?:0|-?[1-9][0-9]*)", re.ASCII)


class _DuplicateKeyError(ValueError):
    pass


def _no_duplicate_pairs_hook(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise _DuplicateKeyError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_constant(token: str) -> None:
    raise ValueError(f"Non-standard JSON constant not allowed: {token!r}")


def parse_json_net_quantity(text: str) -> int | None:
    """Parse đầu ra JSON và trả int từ khóa `net_quantity`, hoặc None nếu vi phạm hợp đồng."""
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped.startswith("{") or not stripped.endswith("}"):
        return None
    try:
        data = json.loads(
            stripped,
            object_pairs_hook=_no_duplicate_pairs_hook,
            parse_constant=_reject_constant,
        )
    except (json.JSONDecodeError, ValueError):
        return None

    if not isinstance(data, dict) or "net_quantity" not in data:
        return None
    value = data["net_quantity"]
    # Quan trọng: bool là subclass của int trong Python, phải loại tường minh.
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Chấm đầu ra JSON có trường `net_quantity` so với đáp án số nguyên chuẩn C0."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or _CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0
    parsed = parse_json_net_quantity(text)
    if parsed is None:
        return 0.0
    return 1.0 if str(parsed) == answer else 0.0
