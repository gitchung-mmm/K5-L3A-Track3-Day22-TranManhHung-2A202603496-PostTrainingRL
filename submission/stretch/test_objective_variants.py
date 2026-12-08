"""Unit tests verifying hand-worked calculations for Bonus S4 (Dr. GRPO & GSPO)."""

import pytest

from rlvr.objectives import aggregate_loss, group_advantages
from submission.stretch.objective_variants import (
    dr_grpo_advantages,
    dr_grpo_aggregate_loss,
    gspo_sequence_loss,
)


def test_dr_grpo_removes_difficulty_bias_hand_example():
    """Ví dụ tính tay: nhóm cân bằng [1, 0, 0, 1] vs nhóm dễ [1, 1, 1, 0].

    - GRPO (chia std mẫu):
      * Nhóm [1, 0, 0, 1]: mean = 0.5, std mẫu = sqrt(1/3) ≈ 0.57735
        -> adv(r=1) ≈ +0.8659, adv(r=0) ≈ -0.8659.
      * Nhóm [1, 1, 1, 0]: mean = 0.75, std mẫu = 0.5
        -> adv(r=0) = -0.75 / 0.5001 ≈ -1.4997 (bị phóng đại do std nhỏ).
    - Dr. GRPO (không chia std):
      * Nhóm [1, 0, 0, 1]: [+0.5, -0.5, -0.5, +0.5]
      * Nhóm [1, 1, 1, 0]: [+0.25, +0.25, +0.25, -0.75]
    """
    rewards = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 0.0]
    grpo_adv, _ = group_advantages(rewards, G=4, scale="group", eps=1e-4)
    dr_adv = dr_grpo_advantages(rewards, G=4)

    assert dr_adv == pytest.approx([0.5, -0.5, -0.5, 0.5, 0.25, 0.25, 0.25, -0.75])
    # Ở GRPO, penalty cho mẫu sai trong nhóm dễ lớn hơn ~1.73x mẫu sai trong nhóm cân bằng:
    assert abs(grpo_adv[7]) > 1.7 * abs(grpo_adv[1])
    # Ở Dr. GRPO, tổng độ lớn tín hiệu tỷ lệ trực tiếp với độ chênh reward:
    assert abs(dr_adv[7]) == pytest.approx(0.75)


def test_dr_grpo_removes_length_bias_hand_example():
    """Ví dụ tính tay trên cùng batch toy của CP2: per_token = [[-1], [1, 1, 1]], mask toàn 1.

    - GRPO: mean([-1.0, (1+1+1)/3]) = (-1 + 1) / 2 = 0.0
    - DAPO: (-1 + 1 + 1 + 1) / 4 = +0.5
    - Dr. GRPO (L_max = 4): (-1 + 1 + 1 + 1) / (2 * 4) = +0.25
      (mỗi token có cùng mẫu số cố định B * L_max, không phụ thuộc tổng độ dài batch).
    """
    tokens = [[-1.0], [1.0, 1.0, 1.0]]
    mask = [[1], [1, 1, 1]]
    assert aggregate_loss(tokens, mask, "grpo") == pytest.approx(0.0)
    assert aggregate_loss(tokens, mask, "dapo") == pytest.approx(0.5)
    assert dr_grpo_aggregate_loss(tokens, mask, max_completion_len=4) == pytest.approx(0.25)


def test_gspo_sequence_importance_sampling_hand_example():
    """Ví dụ tính tay GSPO trên 2 completion (eps_low=0.2, eps_high=0.28):

    - Seq 1: token_ratios = [0.5, 2.0], mask = [1, 1], adv = +1.0
      -> s_1 = sqrt(0.5 * 2.0) = 1.0 -> loss_1 = -min(1.0, 1.0) = -1.0
      (khác token-level clip vì hai token lệch ngược chiều triệt tiêu ở mức chuỗi).
    - Seq 2: token_ratios = [1.44, 1.44, 9.99], mask = [1, 1, 0], adv = +1.0
      -> s_2 = sqrt(1.44 * 1.44) = 1.44 -> clip vào [0.8, 1.28] cho 1.28 -> loss_2 = -1.28
    - Trung bình batch = (-1.0 + -1.28) / 2 = -1.14.
    """
    ratios = [[0.5, 2.0], [1.44, 1.44, 9.99]]
    mask = [[1, 1], [1, 1, 0]]
    advs = [1.0, 1.0]
    loss = gspo_sequence_loss(ratios, mask, advs, eps_low=0.2, eps_high=0.28)
    assert loss == pytest.approx(-1.14)
