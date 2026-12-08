"""Bonus S4: Policy objective variants with hand-worked scalar implementations.

Cài đặt hai biến thể tiêu biểu sau GRPO/DAPO (thuần thư viện chuẩn Python):
1. Dr. GRPO (Liu et al., 2025):
   - Bỏ chia cho std trong advantage (tránh difficulty bias): A_i = r_i - mean(r_group).
   - Chuẩn hóa loss theo hằng số max_completion_len thay vì độ dài từng completion
     (tránh length bias khiến completion sai dài bị phạt nhẹ hơn completion sai ngắn).
2. Sequence-level Importance Sampling (GSPO-style, Zheng et al., 2025):
   - Tính tỷ số xác suất ở mức chuỗi theo trung bình hình học các tỷ số token:
     s_i = exp((1 / |o_i|) * sum_{t in o_i} log(r_{i,t}))
   - Áp dụng clip đối xứng hoặc Clip-Higher trực tiếp lên s_i rồi lấy trung bình theo chuỗi.
"""

import math


def dr_grpo_advantages(rewards: list[float], G: int) -> list[float]:
    """Dr. GRPO advantage: chỉ trừ trung bình nhóm, không chia cho std."""
    if not isinstance(rewards, list) or not isinstance(G, int) or isinstance(G, bool) or G < 1:
        raise ValueError("Invalid rewards or G")
    if len(rewards) % G != 0:
        raise ValueError("len(rewards) must be divisible by G")
    out: list[float] = []
    for start in range(0, len(rewards), G):
        group = [float(r) for r in rewards[start : start + G]]
        mean_g = sum(group) / G
        out.extend(r - mean_g for r in group)
    return out


def dr_grpo_aggregate_loss(
    per_token: list[list[float]],
    mask: list[list[int]],
    max_completion_len: int,
) -> float:
    """Dr. GRPO loss: tổng token loss được giữ chia cho (số completion * max_completion_len)."""
    if not isinstance(max_completion_len, int) or isinstance(max_completion_len, bool) or max_completion_len < 1:
        raise ValueError("max_completion_len must be a positive int")
    if len(per_token) != len(mask):
        raise ValueError("per_token and mask must have equal length")
    if not per_token:
        return 0.0
    total = 0.0
    for pt_row, m_row in zip(per_token, mask):
        if len(pt_row) != len(m_row):
            raise ValueError("Row length mismatch")
        for val, m in zip(pt_row, m_row):
            if m == 1:
                total += float(val)
    return total / (len(per_token) * max_completion_len)


def gspo_sequence_loss(
    token_ratios: list[list[float]],
    mask: list[list[int]],
    advantages: list[float],
    eps_low: float = 0.2,
    eps_high: float | None = None,
) -> float:
    """GSPO sequence-level importance sampling loss với trung bình hình học theo token."""
    if eps_high is None:
        eps_high = eps_low
    if not (len(token_ratios) == len(mask) == len(advantages)):
        raise ValueError("Batch lengths must match")
    if not token_ratios:
        return 0.0

    seq_losses: list[float] = []
    for ratios, m_row, adv in zip(token_ratios, mask, advantages):
        if len(ratios) != len(m_row):
            raise ValueError("Row length mismatch")
        kept = [float(r) for r, m in zip(ratios, m_row) if m == 1]
        if not kept:
            seq_losses.append(0.0)
            continue
        if any(r <= 0.0 or not math.isfinite(r) for r in kept):
            raise ValueError("Token ratios must be finite and positive")
        log_geom_mean = sum(math.log(r) for r in kept) / len(kept)
        seq_ratio = math.exp(log_geom_mean)
        clipped = min(max(seq_ratio, 1.0 - eps_low), 1.0 + eps_high)
        seq_losses.append(-min(seq_ratio * float(adv), clipped * float(adv)))

    return sum(seq_losses) / len(seq_losses)
