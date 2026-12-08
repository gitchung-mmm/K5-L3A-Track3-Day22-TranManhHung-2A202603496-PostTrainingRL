"""Kiểm thử bản vá minh họa cho R6.2."""

from rlvr.verifiers import weak_verifier
from student_tests.test_reward_regression import NEW_EXPLOIT
from submission.stretch.verifier_patch_demo import patched_verifier


def test_patch_blocks_new_exploit_and_preserves_valid_answers():
    assert weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"]) == 1.0
    assert patched_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"], NEW_EXPLOIT["truncated"]) == 0.0

    # Câu trả lời đúng theo hợp đồng C1 vẫn được chấm 1.0
    assert patched_verifier("120 + 45 - 30 = 135\nĐáp số: 135", "135", False) == 1.0
    assert patched_verifier("48 - 72 = -24\nĐáp số: -24\n", "-24", False) == 1.0
    assert patched_verifier("Đáp số: 0", "0", False) == 1.0
