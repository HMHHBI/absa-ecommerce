import pytest
from src.preprocessing.text import remove_noise, expand_contractions


def test_remove_noise_strips_html_urls_and_symbols():
    raw = "<b>Great</b> battery! https://example.com \x00\x07"
    assert remove_noise(raw) == "Great battery!"


def test_remove_noise_invalid_type():
    with pytest.raises(TypeError):
        remove_noise(123)


def test_expand_contractions_basic():
    assert expand_contractions("It's good, don't hesitate.") == "it is good, do not hesitate."


def test_expand_contractions_preserves_normal_text():
    assert expand_contractions("Battery life is great.") == "Battery life is great."


def test_remove_noise_preserves_printable_unicode():
    raw = "Café — great €20 battery!\x00\x07"
    assert remove_noise(raw) == "Café — great €20 battery!"
