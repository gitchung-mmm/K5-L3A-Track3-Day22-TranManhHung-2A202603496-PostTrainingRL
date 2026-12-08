"""Unit tests for Bonus S3: strict JSON verifier for `net_quantity`."""

import pytest

from submission.stretch.json_verifier import parse_json_net_quantity, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 135}', "135"),
        ('{"reasoning": "120 + 45 - 30 = 135", "net_quantity": 135}', "135"),
        ('{"net_quantity": 0}', "0"),
        ('{"net_quantity": -24}', "-24"),
        ('  {\n  "net_quantity": -7\n}  ', "-7"),
    ],
)
def test_valid_json_net_quantity(text, answer):
    assert parse_json_net_quantity(text) == int(answer)
    assert verify_json_net_quantity(text, answer, truncated=False) == 1.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 999, "net_quantity": 12}', "12"),
        ('{"net_quantity": 12, "net_quantity": 12}', "12"),
        ('{"meta": {"a": 1, "a": 2}, "net_quantity": 12}', "12"),
    ],
)
def test_rejects_duplicate_keys(text, answer):
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
    ],
)
def test_rejects_boolean_values(text, answer):
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer) == 0.0


@pytest.mark.parametrize(
    "text,answer,truncated",
    [
        ('{"net_quantity": 13}', "12", False),             # sai giá trị
        ('{"net_quantity": 12.0}', "12", False),           # float thay vì int
        ('{"net_quantity": "12"}', "12", False),           # chuỗi thay vì int
        ('{"net_quantity": null}', "0", False),            # null
        ('{"net_quantity": NaN}', "0", False),             # hằng số không hợp lệ
        ('{"net_quantity": 12}', "12", True),              # bị cắt ngang
        ('{"total": 12}', "12", False),                    # thiếu khóa net_quantity
        ('[12]', "12", False),                             # JSON list thay vì object
        ('Kết quả: {"net_quantity": 12}', "12", False),    # văn bản rác ngoài JSON
        ('{"net_quantity": 12} trailing', "12", False),    # văn bản thừa phía sau
        ('{"net_quantity": 012}', "12", False),            # JSON không hợp lệ (leading zero)
    ],
)
def test_rejects_wrong_types_values_and_truncation(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated=truncated) == 0.0
