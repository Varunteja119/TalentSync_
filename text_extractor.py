"""Text extraction from resumes; preserve document layout and list boundaries."""
import io
import os
import subprocess

import docx
from docx.table import Table
from docx.text.paragraph import Paragraph
from PIL import Image, ImageFilter, ImageOps
import fitz


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _read_docx(file_path):
    doc = docx.Document(file_path)

    def paragraphs(parent, element):
        for child in element:
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "p":
                para = Paragraph(child, parent)
                text = para.text.strip()
                if not text:
                    continue
                style = (para.style.name or "").lower() if para.style else ""
                numbered = para._p.xpath("./w:pPr/w:numPr")
                # Word list bullets are formatting, not characters in para.text.
                if ("list bullet" in style or "list number" in style or numbered) and not text.startswith(("•", "-", "*")):
                    text = "• " + text
                yield text
            elif tag == "tbl":
                table = Table(child, parent)
                seen = set()
                for row in table.rows:
                    for cell in row.cells:
                        if cell._tc not in seen:
                            seen.add(cell._tc)
                            yield from paragraphs(cell, cell._tc)

    return "\n".join(paragraphs(doc, doc.element.body))


def _read_txt(file_path):
    with open(file_path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def _ocr_image(image):
    grayscale = ImageOps.grayscale(image)
    processed = ImageOps.autocontrast(grayscale).filter(ImageFilter.SHARPEN)
    buffer = io.BytesIO()
    processed.save(buffer, format="PNG")
    # Tesseract is installed via packages.txt on Streamlit Community Cloud.
    # Use in-memory input rather than writing additional resume copies to disk.
    result = subprocess.run(
        ["tesseract", "stdin", "stdout", "--psm", "6"],
        input=buffer.getvalue(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        check=True, timeout=60,
    )
    return result.stdout.decode("utf-8", errors="replace").strip()


def _render_pdf_page(page, zoom=2.0):
    pixmap = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    return Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)


def _looks_meaningful(text):
    return bool(text and len(text.strip()) >= 40 and sum(ch.isalnum() for ch in text) >= 20)


def _read_pdf_text(file_path):
    parts = []
    with fitz.open(file_path) as document:
        for page in document:
            # Spatial ordering restores whitespace between styled PDF spans
            # (e.g. "Python", bold and normal text touching in the PDF stream).
            direct = page.get_text(sort=True).strip()
            if not _looks_meaningful(direct):
                ocr = _ocr_image(_render_pdf_page(page))
                if _looks_meaningful(ocr) or not direct:
                    direct = ocr
            if direct:
                parts.append(direct)
    return "\n".join(parts)


def extract_text(file_path):
    extension = os.path.splitext(file_path)[1].lower()
    if extension == ".docx":
        return _read_docx(file_path)
    if extension == ".pdf":
        return _read_pdf_text(file_path)
    if extension == ".txt":
        return _read_txt(file_path)
    if extension in IMAGE_EXTENSIONS:
        with Image.open(file_path) as image:
            return _ocr_image(image)
    return ""
