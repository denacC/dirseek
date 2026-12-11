import re

import pytest

from dirseek.indexer.code import detect_code_languages, language_matches

SAMPLES = {
    "java": (
        "public class Main {\n"
        "    public static void main(String[] args) {\n"
        "        Scanner ulaz = new Scanner(System.in);\n"
        "        System.out.println(ulaz.nextLine());\n"
        "    }\n"
        "}"
    ),
    "python": (
        "def pozdrav(ime):\n"
        "    return f\"Zdravo {ime}\"\n\n"
        "if __name__ == \"__main__\":\n"
        "    for ime in [\"Ana\"]:\n"
        "        print(pozdrav(ime))"
    ),
    "javascript": (
        "const fs = require(\"fs\");\n"
        "function f(a) {\n  console.log(a);\n}"
    ),
    "csharp": (
        "using System;\nclass P {\n  static void Main(string[] args) {\n"
        "    Console.WriteLine(\"x\");\n  }\n}"
    ),
    "cpp": "#include <iostream>\nusing namespace std;\nint main() {\n  cout << 1;\n}",
    "c": "#include <stdio.h>\nint main(void) {\n  int x;\n  scanf(\"%d\", &x);\n}",
    "sql": "CREATE TABLE studenti (id INT PRIMARY KEY);\nSELECT id FROM studenti WHERE id = 1;",
    "bash": "#!/bin/bash\nif [ \"$1\" == \"x\" ]; then\n  echo \"da $1\"\nfi",
    "rust": "use std::io;\nfn main() {\n  let mut x = 5;\n  println!(\"{}\", x);\n}",
}


def _reflow(text):
    return re.sub(r"(?<!\n)\n(?!\n)", " ", text)


@pytest.mark.parametrize("language", SAMPLES)
def test_detects_language(language):
    assert detect_code_languages(SAMPLES[language]) == [language]


@pytest.mark.parametrize("language", SAMPLES)
def test_detects_language_after_line_reflow(language):
    assert detect_code_languages(_reflow(SAMPLES[language])) == [language]


def test_markdown_fence_names_language():
    assert detect_code_languages("Primjer:\n```python\nx = 1\n```") == ["python"]


@pytest.mark.parametrize(
    "text",
    [
        (
            "Programiranje je proces pisanja uputa za računar. For petlja služi za ponavljanje, "
            "a def u Pythonu definiše funkciju. Za svaki element u listi: ispiši ga."
        ),
        (
            "For each student in the class: write a report. The function returns None "
            "if nothing is found. Import data from Excel into the system."
        ),
    ],
)
def test_prose_is_not_code(text):
    assert detect_code_languages(text) == []


def test_language_matches_query_terms():
    assert language_matches("java", "java")
    assert language_matches("python", "pythonu")
    assert not language_matches("javascript", "java")
    assert not language_matches("java", "javascript")
    assert language_matches("javascript", "js")
