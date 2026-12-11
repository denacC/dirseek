import pymupdf
import pytest

from dirseek.indexer.extractors import (
    SkipReason,
    extract_text,
    normalize_text,
)

LIMITS = {"max_file_size_mb": 50, "max_pdf_pages": 200}


def _extract(path, **overrides):
    return extract_text(path, **{**LIMITS, **overrides})


def _make_pdf(path, pages, password=None):
    document = pymupdf.open()
    for text in pages:
        page = document.new_page()
        if text:
            page.insert_text((72, 72), text)
    if password:
        document.save(
            path,
            encryption=pymupdf.PDF_ENCRYPT_AES_256,
            owner_pw=password,
            user_pw=password,
        )
    else:
        document.save(path)
    document.close()


def test_normalize_text_collapses_whitespace():
    assert normalize_text("a \n\n b\t\tc  \n d ") == "a\n\n b c\n d"


def test_normalize_text_keeps_lines_and_indentation():
    code = "def f(x):\r\n\tif x:\r\n        return  1\n\n\n\nprint(f(1))"

    assert normalize_text(code) == "def f(x):\n    if x:\n        return 1\n\nprint(f(1))"


def test_extracted_word_list_keeps_one_word_per_line(tmp_path):
    from dirseek.indexer.quality import is_word_list

    path = tmp_path / "rjecnik.txt"
    path.write_text("\n".join(f"riječ{i}" for i in range(300)), encoding="utf-8")

    result = _extract(path)

    assert result.text.count("\n") == 299
    assert is_word_list(result.text)


def test_txt_extraction(tmp_path):
    path = tmp_path / "a.txt"
    path.write_text("Računarske   mreže\n\nTCP/IP", encoding="utf-8")
    result = _extract(path)
    assert result.ok
    assert result.text == "Računarske mreže\n\nTCP/IP"


def test_markdown_is_treated_as_text(tmp_path):
    path = tmp_path / "a.md"
    path.write_text("# Naslov\n\nTekst.", encoding="utf-8")
    assert _extract(path).text == "# Naslov\n\nTekst."


def test_txt_with_bom_is_accepted(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"\xef\xbb\xbfzdravo")
    assert _extract(path).text == "zdravo"


def test_txt_with_invalid_utf8_is_skipped(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"\xff\xfe\x00bad\x80")
    assert _extract(path).skip_reason == SkipReason.ENCODING


@pytest.mark.parametrize("content", ["", "   \n\t  \n"])
def test_empty_text_is_skipped(tmp_path, content):
    path = tmp_path / "a.txt"
    path.write_text(content, encoding="utf-8")
    result = _extract(path)
    assert not result.ok
    assert result.skip_reason == SkipReason.NO_TEXT


def test_unsupported_extension_is_skipped(tmp_path):
    path = tmp_path / "a.xlsx"
    path.write_bytes(b"x")
    assert _extract(path).skip_reason == SkipReason.UNSUPPORTED

def test_extension_check_is_case_insensitive(tmp_path):
    path = tmp_path / "A.TXT"
    path.write_text("tekst", encoding="utf-8")
    assert _extract(path).text == "tekst"


def test_file_over_size_limit_is_skipped(tmp_path):
    path = tmp_path / "a.txt"
    path.write_bytes(b"a" * (1024 * 1024 + 1))
    assert _extract(path, max_file_size_mb=1).skip_reason == SkipReason.TOO_LARGE


def test_missing_file_is_unreadable(tmp_path):
    assert _extract(tmp_path / "nema.txt").skip_reason == SkipReason.UNREADABLE


def test_pdf_with_text(tmp_path):
    path = tmp_path / "a.pdf"
    _make_pdf(path, ["Prva stranica", "Druga stranica"])
    result = _extract(path)
    assert result.ok
    assert "Prva stranica" in result.text
    assert "Druga stranica" in result.text


def test_pdf_without_text_layer_is_skipped(tmp_path):
    path = tmp_path / "a.pdf"
    _make_pdf(path, [None, None])
    assert _extract(path).skip_reason == SkipReason.NO_TEXT


def test_pdf_with_password_is_skipped(tmp_path):
    path = tmp_path / "a.pdf"
    _make_pdf(path, ["tajna"], password="lozinka")
    assert _extract(path).skip_reason == SkipReason.PASSWORD


def test_pdf_over_page_limit_is_skipped(tmp_path):
    path = tmp_path / "a.pdf"
    _make_pdf(path, ["a", "b", "c"])
    assert _extract(path, max_pdf_pages=2).skip_reason == SkipReason.TOO_MANY_PAGES


def test_corrupt_pdf_is_skipped(tmp_path):
    path = tmp_path / "a.pdf"
    path.write_bytes(b"%PDF-1.7\novo nije pravi pdf")
    assert _extract(path).skip_reason == SkipReason.CORRUPT

def test_docx_extraction(tmp_path):
    from docx import Document

    path = tmp_path / "test.docx"

    document = Document()
    document.add_paragraph("Računarske mreže")
    document.add_paragraph("TCP/IP omogućava komunikaciju.")

    table = document.add_table(rows=1, cols=2)
    table.cell(0, 0).text = "Protokol"
    table.cell(0, 1).text = "TCP"

    document.save(path)

    result = _extract(path)

    assert result.ok
    assert "Računarske mreže" in result.text
    assert "TCP/IP omogućava komunikaciju." in result.text
    assert "Protokol" in result.text
    assert "TCP" in result.text

def test_corrupt_docx_is_skipped(tmp_path):
    path = tmp_path / "corrupt.docx"
    path.write_bytes(b"Ovo nije pravi Word dokument")

    result = _extract(path)

    assert result.skip_reason == SkipReason.CORRUPT


def test_pptx_extraction(tmp_path):
    from pptx import Presentation

    path = tmp_path / "test.pptx"
    presentation = Presentation()

    slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    slide.shapes.title.text = "Računarske mreže"
    slide.placeholders[1].text = "TCP/IP i DNS protokoli"

    slide2 = presentation.slides.add_slide(presentation.slide_layouts[5])
    table = slide2.shapes.add_table(
        rows=1, cols=2,
        left=0, top=0,
        width=3000000, height=500000,
    ).table

    table.cell(0, 0).text = "Protokol"
    table.cell(0, 1).text = "HTTP"

    presentation.save(path)

    result = _extract(path)

    assert result.ok
    assert "Računarske mreže" in result.text
    assert "TCP/IP i DNS protokoli" in result.text
    assert "Protokol" in result.text
    assert "HTTP" in result.text


def test_corrupt_pptx_is_skipped(tmp_path):
    path = tmp_path / "corrupt.pptx"
    path.write_bytes(b"Ovo nije prava PowerPoint prezentacija")

    result = _extract(path)

    assert result.skip_reason == SkipReason.CORRUPT


def test_odt_extraction(tmp_path):
    from odf.opendocument import OpenDocumentText
    from odf.text import P

    path = tmp_path / "test.odt"
    document = OpenDocumentText()

    document.text.addElement(P(text="Računarske mreže"))
    document.text.addElement(P(text="TCP/IP omogućava komunikaciju."))

    document.save(str(path))

    result = _extract(path)

    assert result.ok
    assert "Računarske mreže" in result.text
    assert "TCP/IP omogućava komunikaciju." in result.text


def test_corrupt_odt_is_skipped(tmp_path):
    path = tmp_path / "corrupt.odt"
    path.write_bytes(b"Ovo nije pravi ODT dokument")

    result = _extract(path)

    assert result.skip_reason == SkipReason.CORRUPT


def test_odp_extraction(tmp_path):
    from odf.draw import Frame, Page, TextBox
    from odf.opendocument import OpenDocumentPresentation
    from odf.text import P

    path = tmp_path / "test.odp"
    document = OpenDocumentPresentation()

    slide = Page(name="slide1", masterpagename="Default")
    frame = Frame(
        x="1cm",
        y="1cm",
        width="15cm",
        height="3cm",
    )
    textbox = TextBox()
    textbox.addElement(P(text="Operativni sistemi"))
    textbox.addElement(P(text="Linux i Windows"))

    frame.addElement(textbox)
    slide.addElement(frame)
    document.presentation.addElement(slide)
    document.save(str(path))

    result = _extract(path)

    assert result.ok
    assert "Operativni sistemi" in result.text
    assert "Linux i Windows" in result.text


def test_corrupt_odp_is_skipped(tmp_path):
    path = tmp_path / "corrupt.odp"
    path.write_bytes(b"Ovo nije prava ODP prezentacija")

    result = _extract(path)

    assert result.skip_reason == SkipReason.CORRUPT


@pytest.mark.parametrize("suffix", [".odt", ".odp"])
def test_broken_opendocument_xml_is_skipped_as_corrupt(tmp_path, suffix):
    import zipfile

    from dirseek.indexer.extractors import SkipReason, extract_text

    path = tmp_path / f"pokvaren{suffix}"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("mimetype", "application/vnd.oasis.opendocument.text")
        archive.writestr(
            "META-INF/manifest.xml",
            '<?xml version="1.0"?><manifest:manifest'
            ' xmlns:manifest="urn:oasis:names:tc:opendocument:xmlns:manifest:1.0"/>',
        )
        archive.writestr(
            "content.xml",
            '<?xml version="1.0"?><office:document-content'
            ' xmlns:office="urn:oasis:names:tc:opendocument:xmlns:office:1.0"><office:body><nije',
        )

    result = extract_text(path, 50, 200)

    assert not result.ok
    assert result.skip_reason == SkipReason.CORRUPT
