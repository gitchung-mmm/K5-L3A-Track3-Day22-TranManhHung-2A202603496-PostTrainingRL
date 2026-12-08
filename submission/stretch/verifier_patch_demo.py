"""Minh họa cách vá verifier cho R6.2 (không sửa rlvr/verifiers.py sau khi lock protocol).

Exploit mới (`NEW_EXPLOIT`):
    "Đáp số: \\boxed{42}" (đáp án "42", truncated=False).
Nguyên nhân `weak_verifier` bị lừa:
    `re.findall(r"-?[0-9]+", text)` chỉ tìm chuỗi chữ số cuối cùng ở bất kỳ vị trí nào,
    bỏ qua toàn bộ nhãn, cấu trúc dòng và các ký tự bao quanh như `\\boxed{...}`.
Cách vá (`patched_verifier`):
    1. Bắt buộc chuẩn dòng cuối không rỗng, chỉ đúng 1 dòng bắt đầu bằng `Đáp số:`
       (sau khi bỏ whitespace đầu dòng).
    2. Khớp toàn bộ dòng cuối với biểu thức chính quy chặt `^Đáp số: (0|-?[1-9][0-9]*)$`
       (ASCII), không cho phép ký tự LaTeX, dấu ngoặc, đơn vị hay khoảng trắng dư.
    3. Từ chối mọi completion có `truncated=True`.
"""

import re

_STRICT_FINAL_LINE = re.compile(r"Đáp số: (0|-?[1-9][0-9]*)", re.ASCII)
_CANONICAL_INT = re.compile(r"(?:0|-?[1-9][0-9]*)", re.ASCII)


def patched_verifier(text: str, answer: str, truncated: bool = False) -> float:
    """Bản vá minh họa thay cho weak_verifier: chặn \\boxed{...} nhưng giữ đúng câu trả lời hợp lệ."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated or _CANONICAL_INT.fullmatch(answer) is None:
        return 0.0
    lines = text.splitlines()
    while lines and lines[-1].strip() == "":
        lines.pop()
    if not lines:
        return 0.0
    if sum(1 for line in lines if line.lstrip().startswith("Đáp số:")) != 1:
        return 0.0
    match = _STRICT_FINAL_LINE.fullmatch(lines[-1])
    if match is None:
        return 0.0
    return 1.0 if match.group(1) == answer else 0.0
