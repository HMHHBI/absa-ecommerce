import pytest

from src.experiments.admin_auth import verify_admin_password


def test_accepts_correct_password():
    assert verify_admin_password("correct-password", "correct-password")


def test_rejects_incorrect_password():
    assert not verify_admin_password("wrong-password", "correct-password")


@pytest.mark.parametrize(
    ("candidate", "configured"),
    [
        ("", "correct-password"),
        ("correct-password", ""),
        (None, "correct-password"),
        ("correct-password", None),
    ],
)
def test_rejects_empty_or_invalid_password(candidate, configured):
    assert not verify_admin_password(candidate, configured)
