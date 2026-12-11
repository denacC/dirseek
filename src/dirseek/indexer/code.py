import re

SAMPLE_CHARS = 200_000
MIN_SCORE = 4

_I = re.IGNORECASE

SIGNATURES: dict[str, list[tuple[re.Pattern[str], int]]] = {
    "java": [
        (re.compile(r"\bimport\s+(?:static\s+)?javax?\.[\w.]+(?:\.\*)?\s*;"), 3),
        (re.compile(r"\bpackage\s+[a-z]\w*(?:\.[a-z]\w*)+\s*;"), 2),
        (re.compile(r"\bpublic\s+static\s+void\s+main\s*\(\s*(?:final\s+)?String\s*(?:\[\]|\.\.\.)"), 3),
        (re.compile(r"\bSystem\.(?:out|err)\.print(?:ln|f)?\s*\("), 3),
        (re.compile(r"\bnew\s+(?:ArrayList|HashMap|HashSet|LinkedList|TreeMap|Scanner)\s*<"), 2),
        (re.compile(r"\bnew\s+Scanner\s*\(\s*System\.in\s*\)"), 3),
        (re.compile(r"\bString\s*\[\]\s+\w+"), 1),
        (re.compile(r"@Override\b"), 1),
        (re.compile(r"\bthrows\s+\w+(?:Exception|Error)\b"), 2),
        (re.compile(r"\b(?:public|private|protected)\s+(?:static\s+)?(?:final\s+)?(?:class|interface|enum)\s+\w+"), 1),
        (re.compile(r"\b(?:public|private|protected)\s+(?:static\s+)?(?:final\s+)?(?:void|int|boolean|double|long|String)\s+\w+\s*\("), 1),
        (re.compile(r"\bextends\s+(?:Application|JFrame|Thread|Exception|RuntimeException)\b"), 2),
    ],
    "python": [
        (re.compile(r"\bdef\s+\w+\s*\([^)]*\)\s*(?:->\s*[\w\[\], .|]+)?:"), 3),
        (re.compile(r"if\s+__name__\s*==\s*['\"]__main__['\"]"), 3),
        (re.compile(r"\bdef\s+__\w+__\s*\(\s*self"), 3),
        (re.compile(r"\bfrom\s+[\w.]+\s+import\s+(?:\*|\w+(?:\s*,\s*\w+)*)"), 2),
        (re.compile(r"\bimport\s+(?:os|sys|re|json|math|random|time|datetime|numpy|pandas|requests)\b(?![.;])"), 1),
        (re.compile(r"\bclass\s+\w+(?:\([\w., =]*\))?:"), 2),
        (re.compile(r"\bself\.\w+"), 2),
        (re.compile(r"\b(?:elif\s[^:\n]{1,80}|for\s+\w+(?:\s*,\s*\w+)*\s+in\s[^:\n]{1,80}|except(?:\s+\w+(?:\s+as\s+\w+)?)?):"), 2),
        (re.compile(r"\bprint\s*\(\s*f?['\"]"), 1),
        (re.compile(r"\bis\s+(?:not\s+)?None\b|\breturn\s+(?:None|True|False)\b"), 1),
        (re.compile(r"\b(?:range|len|enumerate)\s*\(\s*\w+"), 1),
    ],
    "javascript": [
        (re.compile(r"\bconsole\.(?:log|error|warn)\s*\("), 3),
        (re.compile(r"\bdocument\.(?:getElementById|querySelector(?:All)?|createElement)\s*\("), 3),
        (re.compile(r"\brequire\s*\(\s*['\"][\w@./-]+['\"]\s*\)"), 3),
        (re.compile(r"\bimport\s+[\w{}*,\s]+?\s+from\s+['\"][^'\"]+['\"]"), 3),
        (re.compile(r"\b(?:module\.exports|export\s+(?:default|const|function|class))\b"), 2),
        (re.compile(r"\b(?:const|let)\s+\w+\s*=\s*"), 1),
        (re.compile(r"\bfunction\s+\w*\s*\([^)$]*\)\s*\{"), 1),
        (re.compile(r"\([\w\s,]*\)\s*=>"), 1),
        (re.compile(r"\b(?:addEventListener|JSON\.(?:parse|stringify))\s*\("), 3),
        (re.compile(r"===|!=="), 1),
    ],
    "typescript": [
        (re.compile(r"[\w)]\s*:\s*(?:string|number|boolean|any|unknown|void)(?:\[\])?\s*[;,)=]"), 3),
        (re.compile(r"\b(?:export\s+)?interface\s+\w+\s*\{"), 2),
        (re.compile(r"\btype\s+\w+\s*=\s*[{\w'\"]"), 2),
        (re.compile(r"\b(?:private|public|readonly)\s+\w+\s*:\s*\w+"), 2),
    ],
    "csharp": [
        (re.compile(r"\bConsole\.(?:WriteLine|ReadLine|Write|ReadKey)\s*\("), 3),
        (re.compile(r"\busing\s+System(?:\.[\w.]+)?\s*;"), 3),
        (re.compile(r"\{\s*get;\s*(?:private\s+|init;\s*)?(?:set;)?\s*\}"), 3),
        (re.compile(r"\bstatic\s+(?:async\s+)?(?:void|int|Task)\s+Main\s*\("), 3),
        (re.compile(r"\bstring\s*\[\]\s+args\b"), 2),
        (re.compile(r"\bnamespace\s+[\w.]+\s*[{;]"), 1),
        (re.compile(r"\bvar\s+\w+\s*=\s*new\s+\w+"), 1),
        (re.compile(r"\bList<(?:string|int|double|bool)>"), 2),
    ],
    "cpp": [
        (re.compile(r"#include\s*<(?:iostream|vector|string|map|set|algorithm|memory|fstream|sstream)>"), 3),
        (re.compile(r"\bstd::\w+"), 3),
        (re.compile(r"\b(?:cout|cerr)\s*<<|\bcin\s*>>"), 3),
        (re.compile(r"\busing\s+namespace\s+std\s*;"), 3),
        (re.compile(r"\btemplate\s*<\s*(?:typename|class)\b"), 2),
    ],
    "c": [
        (re.compile(r"#include\s*<(?:stdio|stdlib|string|math|stdbool|stdint|ctype|time)\.h>"), 3),
        (re.compile(r"\bscanf\s*\(\s*\""), 3),
        (re.compile(r"\bprintf\s*\(\s*\""), 2),
        (re.compile(r"\bint\s+main\s*\(\s*(?:void|int\s+argc[^)]*)?\s*\)"), 2),
        (re.compile(r"\b(?:malloc|calloc|realloc)\s*\("), 2),
    ],
    "sql": [
        (re.compile(r"\bSELECT\s+(?:DISTINCT\s+)?[\w*.,\s()]+?\s+FROM\s+\w+"), 3),
        (re.compile(r"\bINSERT\s+INTO\s+\w+", _I), 3),
        (re.compile(r"\bCREATE\s+(?:TABLE|VIEW|INDEX|DATABASE)\s+\w+", _I), 3),
        (re.compile(r"\bUPDATE\s+\w+\s+SET\s+\w+\s*="), 2),
        (re.compile(r"\bDELETE\s+FROM\s+\w+"), 2),
        (re.compile(r"\b(?:INNER|LEFT|RIGHT|FULL)\s+(?:OUTER\s+)?JOIN\b"), 2),
        (re.compile(r"\bWHERE\s+[\w.]+\s*(?:=|<>|!=|<|>|LIKE|IN|IS)\s"), 1),
        (re.compile(r"\b(?:PRIMARY|FOREIGN)\s+KEY\b", _I), 2),
        (re.compile(r"\b(?:GROUP|ORDER)\s+BY\b"), 1),
    ],
    "php": [
        (re.compile(r"<\?php"), 4),
        (re.compile(r"\bfunction\s+\w+\s*\(\s*\$\w+"), 2),
        (re.compile(r"\$\w+\s*=\s*[^=]"), 1),
        (re.compile(r"\becho\s+['\"$]"), 1),
        (re.compile(r"\$this->\w+"), 2),
    ],
    "html": [
        (re.compile(r"<!DOCTYPE\s+html", _I), 4),
        (re.compile(r"</(?:div|body|html|head|span|script|table|form|ul|li)>", _I), 2),
        (re.compile(r"<(?:div|span|form|table|input|button)\b[^>]*\b(?:class|id|type|name)\s*=", _I), 2),
        (re.compile(r"<(?:meta|link)\s[^>]*>", _I), 1),
    ],
    "css": [
        (re.compile(r"\b(?:color|background(?:-color)?|margin|padding|font-size|font-family|display|border(?:-radius)?|width|height)\s*:\s*[^;{}]+;"), 2),
        (re.compile(r"@media\s*[\w(]"), 3),
        (re.compile(r"[.#][\w-]+\s*\{\s*[\w-]+\s*:"), 2),
        (re.compile(r"\b\d+(?:px|rem|em|vh|vw)\b"), 1),
    ],
    "kotlin": [
        (re.compile(r"\bfun\s+\w+\s*\([^)]*\)\s*(?::\s*\w+\??\s*)?[{=]"), 3),
        (re.compile(r"\bval\s+\w+\s*(?::\s*\w+\??)?\s*="), 1),
        (re.compile(r"\bvar\s+\w+\s*:\s*\w+\??\s*="), 2),
        (re.compile(r"(?<![.\w])println\s*\("), 1),
        (re.compile(r"\bdata\s+class\s+\w+"), 3),
    ],
    "go": [
        (re.compile(r"\bpackage\s+main\b(?!\s*;)"), 3),
        (re.compile(r"\bfunc\s+(?:\([^)]*\)\s*)?\w+\s*\("), 3),
        (re.compile(r"\bfmt\.(?:Print|Sprint|Fprint|Errorf)\w*\s*\("), 3),
        (re.compile(r"\w\s*:=\s*"), 1),
        (re.compile(r"\bif\s+err\s*!=\s*nil\b"), 3),
    ],
    "rust": [
        (re.compile(r"\b(?:pub\s+)?fn\s+\w+\s*(?:<[^>]*>)?\s*\("), 3),
        (re.compile(r"\blet\s+mut\s+\w+"), 3),
        (re.compile(r"\b(?:println|vec|format|panic)!\s*[(\[]"), 3),
        (re.compile(r"\bimpl(?:<[^>]*>)?\s+\w+(?:\s+for\s+\w+)?\s*\{"), 2),
        (re.compile(r"\buse\s+(?:std|crate)::"), 3),
    ],
    "bash": [
        (re.compile(r"#!\s*/(?:usr/)?bin/(?:env\s+)?(?:ba|z)?sh\b"), 4),
        (re.compile(r"\$\{?\w+\}?\"?\s*(?:==|!=|-eq|-ne|-lt|-gt)\s"), 1),
        (re.compile(r"\b(?:if|while)\s+\[\[?\s[^\]]+\]\]?\s*;\s*(?:then|do)\b"), 3),
        (re.compile(r";\s*(?:then|do)\b[^;]{0,200};?\s*(?:fi|done)\b"), 2),
        (re.compile(r"\becho\s+\"[^\"]*\$\w+"), 1),
    ],
}

LABELS: dict[str, tuple[str, ...]] = {
    "java": ("java",),
    "python": ("python",),
    "javascript": ("javascript", "js"),
    "typescript": ("typescript", "ts"),
    "csharp": ("csharp", "c#"),
    "cpp": ("cpp", "c++"),
    "c": ("c",),
    "sql": ("sql",),
    "php": ("php",),
    "html": ("html",),
    "css": ("css",),
    "kotlin": ("kotlin",),
    "go": ("go", "golang"),
    "rust": ("rust",),
    "bash": ("bash", "shell"),
}

NAMES: dict[str, str] = {
    "java": "Java",
    "python": "Python",
    "javascript": "JavaScript",
    "typescript": "TypeScript",
    "csharp": "C#",
    "cpp": "C++",
    "c": "C",
    "sql": "SQL",
    "php": "PHP",
    "html": "HTML",
    "css": "CSS",
    "kotlin": "Kotlin",
    "go": "Go",
    "rust": "Rust",
    "bash": "Bash",
}

FENCE_ALIASES: dict[str, str] = {
    "java": "java",
    "py": "python",
    "python": "python",
    "python3": "python",
    "js": "javascript",
    "javascript": "javascript",
    "jsx": "javascript",
    "ts": "typescript",
    "typescript": "typescript",
    "tsx": "typescript",
    "cs": "csharp",
    "csharp": "csharp",
    "c#": "csharp",
    "cpp": "cpp",
    "c++": "cpp",
    "cxx": "cpp",
    "c": "c",
    "sql": "sql",
    "mysql": "sql",
    "postgresql": "sql",
    "sqlite": "sql",
    "php": "php",
    "html": "html",
    "css": "css",
    "kotlin": "kotlin",
    "kt": "kotlin",
    "go": "go",
    "golang": "go",
    "rust": "rust",
    "rs": "rust",
    "bash": "bash",
    "sh": "bash",
    "shell": "bash",
    "zsh": "bash",
}

_FENCE = re.compile(r"(?:```|~~~)([\w#+-]+)")

SUBSUMED = {
    "c": ("cpp",),
}


def detect_code_languages(text: str) -> list[str]:
    sample = text[:SAMPLE_CHARS]
    found = {
        FENCE_ALIASES[tag.casefold()]
        for tag in _FENCE.findall(sample)
        if tag.casefold() in FENCE_ALIASES
    }
    scores = {
        language: sum(weight for pattern, weight in patterns if pattern.search(sample))
        for language, patterns in SIGNATURES.items()
    }
    for language, score in scores.items():
        if score < MIN_SCORE or language in found:
            continue
        stronger = SUBSUMED.get(language, ())
        if any(scores[other] >= max(score, MIN_SCORE) for other in stronger):
            continue
        found.add(language)
    return sorted(found)


def language_names(languages: list[str]) -> str:
    return ", ".join(NAMES.get(language, language) for language in languages)


def language_matches(language: str, term: str) -> bool:
    for label in LABELS.get(language, (language,)):
        if not label.isalnum():
            continue
        if term == label:
            return True
        if len(label) >= 3 and term.startswith(label) and len(term) - len(label) <= 3:
            return True
    return False
