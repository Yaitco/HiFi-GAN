import pysbd
import re

segmenter = pysbd.Segmenter(
    language="en",
    clean=False,
)


def split_sentences(text: str) -> list[str]:
    text = text.strip()

    assert text

    return [
        sentence.strip()
        for sentence in segmenter.segment(text)
        if sentence.strip()
    ]

def split_long_sentence(text: str) -> tuple[str, str]:
    text = text.strip()
    midpoint = len(text) // 2

    separators = (";", ":", "—", "–", ",")

    for separator in separators:
        matches = list(
            re.finditer(re.escape(separator) + r"\s+", text)
        )

        if matches:
            match = min(
                matches,
                key=lambda m: abs(m.start() - midpoint),
            )

            left = text[:match.end()].strip()
            right = text[match.end():].strip()

            if left and right:
                return left, right

    matches = list(re.finditer(r"\s+", text))

    if not matches:
        raise ValueError(
            "Cannot split sentence: no word boundary found"
        )

    match = min(
        matches,
        key=lambda m: abs(m.start() - midpoint),
    )

    left = text[:match.start()].strip()
    right = text[match.end():].strip()

    if not left or not right:
        raise ValueError("Cannot split sentence into two parts")

    if left[-1] not in ",;:—–":
        left += ","

    return left, right