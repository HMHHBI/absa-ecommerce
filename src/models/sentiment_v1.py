import re

import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, FeatureUnion
from sklearn.preprocessing import FunctionTransformer


TOKEN_PATTERN = re.compile(r"\w+(?:['’]\w+)?|[^\w\s]")


def _select_column(X, column):
    return X[column].tolist()


def prepare_features_v1(df, context_window=5):
    """
    Build separate aspect-aware feature channels.

    Character offsets always refer to the original sentence.
    """
    features = []

    for _, row in df.iterrows():
        sentence = str(row["Sentence"])
        start = int(row["from"])
        end = int(row["to"])

        if start < 0 or end > len(sentence) or start >= end:
            raise ValueError(
                f"Invalid aspect offsets ({start}, {end}) "
                f"for sentence of length {len(sentence)}"
            )

        aspect = sentence[start:end]

        marked_sentence = (
            sentence[:start]
            + " [ASP] "
            + aspect
            + " [/ASP] "
            + sentence[end:]
        )

        tokens = [
            (match.start(), match.end())
            for match in TOKEN_PATTERN.finditer(sentence)
        ]

        overlapping = [
            i for i, (token_start, token_end) in enumerate(tokens)
            if token_start < end and token_end > start
        ]

        if overlapping:
            first = overlapping[0]
            last = overlapping[-1]

            left_tokens = tokens[max(0, first - context_window):first]
            right_tokens = tokens[last + 1:last + 1 + context_window]

            local_start = tokens[max(0, first - context_window)][0]
            local_end = tokens[
                min(len(tokens) - 1, last + context_window)
            ][1]

            left_context = " ".join(
                sentence[a:b] for a, b in left_tokens
            )
            right_context = " ".join(
                sentence[a:b] for a, b in right_tokens
            )
            local_context = sentence[local_start:local_end]
        else:
            # Fallback for annotations that do not overlap tokenizer spans.
            left_context = sentence[max(0, start - 80):start]
            right_context = sentence[end:end + 80]
            local_context = (
                left_context + " " + aspect + " " + right_context
            )

        features.append({
            "full_sentence": marked_sentence,
            "aspect": aspect,
            "left_context": left_context,
            "right_context": right_context,
            "local_context": local_context,
        })

    return pd.DataFrame(features)


def _word_vectorizer():
    return TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=20000,
        sublinear_tf=True,
    )


def _char_vectorizer():
    return TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(3, 5),
        min_df=2,
        max_features=30000,
        sublinear_tf=True,
    )


def _channel(column, vectorizer):
    return Pipeline([
        (
            "select",
            FunctionTransformer(
                _select_column,
                kw_args={"column": column},
                validate=False,
            ),
        ),
        ("tfidf", vectorizer),
    ])


def train_sentiment_v1(train_df):
    X_train = prepare_features_v1(train_df)
    y_train = train_df["polarity"]

    features = FeatureUnion([
        (
            "full_word",
            _channel("full_sentence", _word_vectorizer()),
        ),
        (
            "full_char",
            _channel("full_sentence", _char_vectorizer()),
        ),
        (
            "aspect_word",
            _channel("aspect", _word_vectorizer()),
        ),
        (
            "left_context",
            _channel("left_context", _word_vectorizer()),
        ),
        (
            "right_context",
            _channel("right_context", _word_vectorizer()),
        ),
        (
            "local_context",
            _channel("local_context", _word_vectorizer()),
        ),
    ])

    model = Pipeline([
        ("features", features),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=42,
            ),
        ),
    ])

    model.fit(X_train, y_train)

    return model
