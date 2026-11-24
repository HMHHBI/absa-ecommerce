import re


def normalize_text(text: str) -> str:
    """
    Normalize text for NLP processing.

    Operations:
    1. Convert text to lowercase.
    2. Remove extra whitespace.
    3. Preserve punctuation and words.

    Note:
        Always retain the original sentence because
        aspect character offsets refer to original text.
    """

    if not isinstance(text, str):
        raise TypeError("Input must be a string")

    text = text.lower()
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_aspect(aspect: str) -> str:
    """
    Normalize an aspect term using the same rules
    as sentence normalization.
    """

    return normalize_text(aspect)
