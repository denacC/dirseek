import hashlib
import re
from pathlib import Path

import numpy as np

from dirseek.indexer.chunker import chunk_words

DIMENSIONS = 256

DOCUMENTS = {
    "ekonomija.pdf": "Inflacija i kamatne stope oblikuju ekonomiju, a centralna banka prati BDP.",
    "mreze.docx": "Računarske mreže koriste TCP protokol, IP adrese i routing između rutera.",
    "kolaci.pptx": "Recepti za kolače: čokoladna torta, šlag i vanilija.",
    "algoritmi.txt": "Python programiranje i algoritmi sortiranja kao quicksort i mergesort.",
}


class HashingEngine:
    def __init__(self, model_name: str) -> None:
        self.model_name = model_name

    def chunk_document(self, text):
        return chunk_words(text)

    def _vector(self, text: str) -> np.ndarray:
        vector = np.zeros(DIMENSIONS, dtype=np.float32)
        for word in re.findall(r"\w+", text.lower()):
            for size in range(4, min(len(word), 6) + 1):
                digest = hashlib.blake2b(word[:size].encode(), digest_size=4).digest()
                vector[int.from_bytes(digest) % DIMENSIONS] += 1.0
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def encode_documents(self, texts):
        return np.stack([self._vector(text) for text in texts])

    def encode_query(self, query):
        return self._vector(query)


def write_pdf(path: Path, text: str) -> None:
    import pymupdf

    document = pymupdf.open()
    document.new_page().insert_text((72, 72), text)
    document.save(path)
    document.close()


def write_docx(path: Path, text: str) -> None:
    import docx

    document = docx.Document()
    document.add_paragraph(text)
    document.save(path)


def write_pptx(path: Path, text: str) -> None:
    from pptx import Presentation
    from pptx.util import Inches

    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[6])
    slide.shapes.add_textbox(Inches(1), Inches(1), Inches(6), Inches(2)).text_frame.text = text
    presentation.save(path)


WRITERS = {".pdf": write_pdf, ".docx": write_docx, ".pptx": write_pptx}


def write_document(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = WRITERS.get(path.suffix)
    if writer is None:
        path.write_text(text, encoding="utf-8")
    else:
        writer(path, text)


def first_result(output: str) -> str:
    match = re.search(r"^\s*1\. (\S+)", output, flags=re.MULTILINE)
    assert match, output
    return match.group(1)
