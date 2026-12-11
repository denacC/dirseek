MIN_LINES = 200
MIN_SINGLE_WORD_RATIO = 0.9
SAMPLE_CHARS = 200_000


def is_word_list(text: str) -> bool:
    lines = [words for line in text[:SAMPLE_CHARS].splitlines() if (words := line.split())]
    if len(lines) < MIN_LINES:
        return False
    single = sum(len(words) == 1 for words in lines)
    return single / len(lines) >= MIN_SINGLE_WORD_RATIO
