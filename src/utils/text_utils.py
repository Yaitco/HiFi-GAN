import pysbd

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