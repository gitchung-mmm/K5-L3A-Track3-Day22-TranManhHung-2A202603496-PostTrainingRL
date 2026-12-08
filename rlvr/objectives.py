"""Scalar exercises for grouped policy objectives."""

import math


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return math.sqrt(var)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list) or not all(_is_finite_number(r) for r in rewards):
        raise ValueError("rewards must be a list of finite numbers")
    if not _is_int(G) or G < 1:
        raise ValueError("G must be a positive int")
    if scale not in ("group", "batch", "none"):
        raise ValueError(f"Unsupported scale: {scale!r}")
    if not _is_finite_number(eps) or float(eps) < 0.0:
        raise ValueError("eps must be a finite non-negative number")
    if len(rewards) % G != 0:
        raise ValueError("len(rewards) must be divisible by G")
    if not rewards:
        return ([], 0.0)

    r_floats = [float(r) for r in rewards]
    eps_f = float(eps)
    batch_std = _sample_std(r_floats) if scale == "batch" else 0.0

    advantages: list[float] = []
    num_groups = len(r_floats) // G
    zero_std_groups = 0

    for start in range(0, len(r_floats), G):
        group = r_floats[start : start + G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)
        check_std = batch_std if scale == "batch" else std_g
        if check_std <= 1e-8:
            zero_std_groups += 1
        if scale == "group":
            denom = std_g + eps_f
        elif scale == "batch":
            denom = batch_std + eps_f
        else:
            denom = 1.0
        if denom == 0.0:
            advantages.extend([0.0] * G)
        else:
            advantages.extend((x - mean_g) / denom for x in group)

    return (advantages, zero_std_groups / num_groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if not _is_finite_number(ratio) or float(ratio) < 0.0:
        raise ValueError("ratio must be a finite non-negative number")
    if not _is_finite_number(adv):
        raise ValueError("adv must be a finite number")
    if not _is_finite_number(eps_low) or float(eps_low) < 0.0:
        raise ValueError("eps_low must be a finite non-negative number")
    if eps_high is None:
        eps_high_f = float(eps_low)
    else:
        if not _is_finite_number(eps_high) or float(eps_high) < 0.0:
            raise ValueError("eps_high must be a finite non-negative number or None")
        eps_high_f = float(eps_high)

    ratio_f = float(ratio)
    adv_f = float(adv)
    clipped = min(max(ratio_f, 1.0 - float(eps_low)), 1.0 + eps_high_f)
    return float(-min(ratio_f * adv_f, clipped * adv_f) + 0.0)


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in ("grpo", "dapo"):
        raise ValueError(f"Unsupported loss_type: {loss_type!r}")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")

    kept_rows: list[list[float]] = []
    for pt_row, m_row in zip(per_token, mask):
        if not isinstance(pt_row, list) or not isinstance(m_row, list) or len(pt_row) != len(m_row):
            raise ValueError("Each row of per_token and mask must be lists of equal length")
        kept: list[float] = []
        for val, m in zip(pt_row, m_row):
            if not _is_finite_number(val):
                raise ValueError("Token loss values must be finite numbers")
            if not _is_int(m) or m not in (0, 1):
                raise ValueError("Mask values must be int 0 or 1")
            if m == 1:
                kept.append(float(val))
        kept_rows.append(kept)

    if not kept_rows:
        return 0.0

    if loss_type == "grpo":
        row_means = [(sum(row) / len(row)) if row else 0.0 for row in kept_rows]
        return float(sum(row_means) / len(row_means))

    total_tokens = sum(len(row) for row in kept_rows)
    if total_tokens == 0:
        return 0.0
    total_loss = sum(sum(row) for row in kept_rows)
    return float(total_loss / total_tokens)
