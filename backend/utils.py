import logging
from pathlib import Path

import aiofiles
import urllib
import mistune

logger = logging.getLogger(__name__)

# Absolute path to the PDF stylesheet so conversion does not depend on the current
# working directory (backend/styles/pdf_styles.css).
PDF_STYLES_CSS_PATH = Path(__file__).resolve().parent / "styles" / "pdf_styles.css"

async def write_to_file(filename: str, text: str) -> None:
    """Asynchronously write text to a file in UTF-8 encoding.

    Args:
        filename (str): The filename to write to.
        text (str): The text to write.
    """
    # Ensure text is a string
    if not isinstance(text, str):
        text = str(text)

    # Convert text to UTF-8, replacing any problematic characters
    text_utf8 = text.encode('utf-8', errors='replace').decode('utf-8')

    async with aiofiles.open(filename, "w", encoding='utf-8') as file:
        await file.write(text_utf8)

async def write_text_to_md(text: str, filename: str = "") -> str:
    """Writes text to a Markdown file and returns the file path.

    Args:
        text (str): Text to write to the Markdown file.

    Returns:
        str: The file path of the generated Markdown file.
    """
    file_path = f"outputs/{filename[:60]}.md"
    await write_to_file(file_path, text)
    return urllib.parse.quote(file_path)

async def write_md_to_pdf(text: str, filename: str = "") -> str:
    """Converts Markdown text to a PDF file and returns the file path.

    Args:
        text (str): Markdown text to convert.

    Returns:
        str: The encoded file path of the generated PDF, or an empty string when
        the conversion failed (callers treat "" as "no PDF").
    """
    file_path = Path(f"outputs/{filename[:60]}.pdf")

    def remove_incomplete_output() -> None:
        # A partial or empty file would otherwise look like a valid report.
        if not file_path.exists():
            return
        try:
            file_path.unlink()
        except OSError:
            logger.warning("Failed to remove incomplete PDF file %s", file_path)

    try:
        # Kept as a local import: importing md2pdf (weasyprint) at module import time
        # can fail with a missing gobject-2.0 system library.
        from md2pdf.core import md2pdf
        # md2pdf >= 2.0 API: md2pdf(pdf=Path, raw=str, css=Path, base_url=Path|None)
        md2pdf(
            pdf=file_path,
            raw=text,
            css=PDF_STYLES_CSS_PATH,
            base_url=None,
        )
    except Exception:
        logger.exception("Error in converting Markdown to PDF")
        remove_incomplete_output()
        return ""

    if not file_path.is_file() or file_path.stat().st_size == 0:
        logger.error("PDF conversion produced no readable file at %s", file_path)
        remove_incomplete_output()
        return ""

    print(f"Report written to {file_path}")
    encoded_file_path = urllib.parse.quote(str(file_path))
    return encoded_file_path

async def write_md_to_word(text: str, filename: str = "") -> str:
    """Converts Markdown text to a DOCX file and returns the file path.

    Args:
        text (str): Markdown text to convert.

    Returns:
        str: The encoded file path of the generated DOCX.
    """
    file_path = f"outputs/{filename[:60]}.docx"

    try:
        from docx import Document
        from htmldocx import HtmlToDocx
        # Convert report markdown to HTML
        html = mistune.html(text)
        # Create a document object
        doc = Document()
        # Convert the html generated from the report to document format
        HtmlToDocx().add_html_to_document(html, doc)

        # Saving the docx document to file_path
        doc.save(file_path)

        print(f"Report written to {file_path}")

        encoded_file_path = urllib.parse.quote(file_path)
        return encoded_file_path

    except Exception as e:
        print(f"Error in converting Markdown to DOCX: {e}")
        return ""