import re
import unicodedata
from itertools import product

_WORD = re.compile(r"[^\W_]+", flags=re.UNICODE)

STOPWORDS = frozenset({
    "i", "u", "je", "se", "da", "na", "za", "od", "do", "su", "a", "ili",
    "ne", "što", "sta", "sa", "s", "kao", "to", "biti", "bi", "koji", "koja",
    "koje", "ali", "po", "iz", "ako", "o", "ti", "mi", "vi", "oni", "ona",
    "ono", "nije", "sam", "smo", "ste",
    "the", "of", "and", "in", "is", "for", "that", "on", "with", "as", "are",
    "be", "this", "by", "it", "or", "from", "an",
})

_TECH_TERMS = (
    (re.compile(r"(?<![\w+#.])c\+\+(?![+#]|[^\W\d_])"), " cpp "),
    (re.compile(r"(?<![\w+#.])c#(?![+#]|[^\W\d_])"), " csharp "),
    (re.compile(r"(?<![\w+#.])f#(?![+#]|[^\W\d_])"), " fsharp "),
    (re.compile(r"(?<![\w.])\.net(?!\w)"), " dotnet "),
)

SUFFIXES = sorted(
    {
        "ovima", "evima", "ijama", "anjem", "enjem", "skoga", "skome", "skima",
        "ovi", "eva", "ova", "ove", "ama", "ima", "ijom", "skog", "skom", "skoj",
        "skih", "skim", "ski", "ska", "ske", "sku", "sko", "anje", "enje", "ati",
        "iti", "ica", "ice", "ici", "icu", "oga", "ome", "omu", "emu", "ega",
        "om", "em", "og", "oj", "ih", "im", "ah", "ju", "ma", "mi",
        "ies", "ing", "ed", "es",
        "a", "e", "i", "o", "u", "s",
    },
    key=len,
    reverse=True,
)

MIN_STEM = 4
MIN_PREFIX = 3
MAX_VARIANT_COMBINATIONS = 8

CANONICAL_TERMS = {"cpp": "C++", "csharp": "C#", "fsharp": "F#", "dotnet": ".NET"}


def fold(text: str) -> str:
    lowered = text.casefold().replace("đ", "d")
    for pattern, replacement in _TECH_TERMS:
        lowered = pattern.sub(replacement, lowered)
    decomposed = unicodedata.normalize("NFKD", lowered)
    return "".join(char for char in decomposed if not unicodedata.combining(char))


QUERY_STOPWORDS = frozenset(fold(word) for word in STOPWORDS | {
    "kako", "gdje", "sta", "sto", "koje", "neki", "neka", "neko", "moj", "moja",
    "moje", "svoj", "nesto", "ovo", "taj", "ta", "te", "uz", "pri", "kod",
    "about", "how", "what", "where", "my", "into", "at",
})


def stem(word: str) -> str:
    for suffix in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= MIN_STEM:
            return word[: -len(suffix)]
    return word


def has_content(text: str) -> bool:
    return any(word not in QUERY_STOPWORDS for word in _WORD.findall(fold(text)))


def query_terms(query: str) -> list[str]:
    words = _WORD.findall(fold(query))
    content = [word for word in words if word not in QUERY_STOPWORDS] or words
    return list(dict.fromkeys(stem(word) for word in content))


def phrase_terms(phrase: str) -> list[str]:
    return [
        word if word in QUERY_STOPWORDS or word.isdigit() else stem(word)
        for word in _WORD.findall(fold(phrase))
    ]


def is_keyword(terms: list[str]) -> bool:
    return len(terms) == 1 and not terms[0].isdigit()


def dj_variant(word: str) -> str:
    return word.replace("dj", "d")


def term_variants(term: str) -> tuple[str, ...]:
    variant = dj_variant(term)
    return (term,) if variant == term else (term, variant)


def is_prefix(term: str) -> bool:
    return len(term) >= MIN_PREFIX and not term.isdigit()


def _fts_literal(term: str) -> str:
    return f'"{term}"*' if is_prefix(term) else f'"{term}"'


def fts_token(term: str) -> str:
    tokens = [_fts_literal(variant) for variant in term_variants(term)]
    return tokens[0] if len(tokens) == 1 else "(" + " OR ".join(tokens) + ")"


def _combinations(terms: list[str]) -> list[tuple[str, ...]]:
    combos = list(product(*(term_variants(term) for term in terms)))
    return list(dict.fromkeys([combos[0], combos[-1], *combos]))[:MAX_VARIANT_COMBINATIONS]


def fts_phrase(terms: list[str]) -> str:
    phrases = [" + ".join(_fts_literal(term) for term in combo) for combo in _combinations(terms)]
    return phrases[0] if len(phrases) == 1 else " OR ".join(f"({phrase})" for phrase in phrases)


def fts_near(terms: list[str], window: int) -> str:
    return " OR ".join(
        "NEAR(" + " ".join(_fts_literal(term) for term in combo) + f", {window})"
        for combo in _combinations(terms)
    )


def word_matches(word: str, term: str) -> bool:
    return any(
        candidate.startswith(variant) if is_prefix(variant) else candidate == variant
        for candidate in {word, dj_variant(word)}
        for variant in term_variants(term)
    )


def matches_term(text: str, term: str) -> bool:
    return any(word_matches(word, term) for word in _WORD.findall(fold(text)))


def search_text(text: str) -> str:
    folded = fold(text)
    variants = sorted({dj_variant(word) for word in _WORD.findall(folded) if "dj" in word})
    return f"{folded}\n{' '.join(variants)}" if variants else folded
