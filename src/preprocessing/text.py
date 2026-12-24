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


_CONTRACTIONS = {
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "won't": "will not",
    "wouldn't": "would not",
    "can't": "cannot",
    "couldn't": "could not",
    "shouldn't": "should not",
    "haven't": "have not",
    "hasn't": "has not",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
}


def remove_noise(text: str) -> str:
    """Remove HTML tags, URLs, and non-printable/control symbols while keeping normal punctuation."""
    if not isinstance(text, str):
        raise TypeError("Input must be a string")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[\x00-\x1F\x7F]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def expand_contractions(text: str) -> str:
    """Expand common English contractions for classical NLP preprocessing."""
    if not isinstance(text, str):
        raise TypeError("Input must be a string")
    pattern = re.compile(
        r"\b(" + "|".join(re.escape(k) for k in _CONTRACTIONS) + r")\b",
        re.IGNORECASE,
    )
    return pattern.sub(lambda m: _CONTRACTIONS[m.group(0).lower()], text)
