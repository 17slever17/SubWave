import pytest

from main import is_translatable_text
from services.filters.text import has_translatable_content
from services.stt.service import is_meaningful_text


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("はい", True),
        ("うん", True),
        ("No", True),
        ("OK", True),
        ("好", True),
        ("愛", True),
        ("𠀀", True),  # CJK Unified Ideograph Extension B
        ("﨑", True),  # CJK compatibility ideograph
        ("½½", True),
        ("½", False),
        ("", False),
        (" \t\n", False),
        ("!!!", False),
        ("🙂", False),
        ("x", False),
    ],
)
def test_shared_main_and_service_translatable_gates_agree(text: str, expected: bool) -> None:
    assert has_translatable_content(text) is expected
    assert is_translatable_text(text) is expected
    assert is_meaningful_text(text) is expected
