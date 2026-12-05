"""Offline tests for PDF report generation (no LLM, no network search).

Covers:
- md2pdf >= 2 API is called with the supported kwargs (regression against the
  pre-2.0 signature that raised TypeError and made the PDF silently disappear).
- a real conversion produces a readable %PDF file and returns its encoded path.
- a converter failure returns "" , leaves no partial file behind and does not
  affect the DOCX/MD outputs of generate_report_files.
"""

import importlib
import json
import sys
import types
import urllib.parse
from pathlib import Path

import pytest

from backend.utils import PDF_STYLES_CSS_PATH, write_md_to_pdf, write_md_to_word, write_text_to_md

REPORT_MARKDOWN = "# Deep Research Report\n\nGPT Researcher findings about **PDF generation**.\n"

# Module-level names server_utils expects from the converted Markdown helpers.
SERVER_UTILS_MOCK_NAMES = ["write_md_to_pdf", "write_md_to_word", "write_text_to_md"]


@pytest.fixture
def outputs_cwd(tmp_path, monkeypatch):
    """Run in a temp cwd so report files never touch the repository outputs/ dir."""
    monkeypatch.chdir(tmp_path)
    (tmp_path / "outputs").mkdir()
    return tmp_path


def _install_failing_md2pdf(monkeypatch, error: Exception):
    """Replace md2pdf.core with a stub so the converter is mocked, not skipped."""
    module = types.ModuleType("md2pdf.core")
    module.md2pdf = None  # assigned below, mirrors the real callable
    module.md_file_to_pdf = None

    def failing_md2pdf(*args, **kwargs):
        raise error

    module.md2pdf = failing_md2pdf
    monkeypatch.setitem(sys.modules, "md2pdf.core", module)
    if "md2pdf" not in sys.modules:
        package = types.ModuleType("md2pdf")
        package.core = module
        monkeypatch.setitem(sys.modules, "md2pdf", package)
    return failing_md2pdf


def _load_server_utils(monkeypatch, pdf_impl, docx_impl, md_impl):
    """Import backend/server/server_utils with its heavy non-report dependencies stubbed.

    Only fastapi / gpt_researcher imports are replaced with fakes; the report
    helpers under test are real callables passed in by the caller.
    """
    repo_root = Path(__file__).resolve().parent.parent
    backend_dir = repo_root / "backend"
    if str(backend_dir) not in sys.path:
        sys.path.insert(1, str(backend_dir))

    def fake_module(name: str, **attrs) -> types.ModuleType:
        module = types.ModuleType(name)
        for key, value in attrs.items():
            setattr(module, key, value)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    utils_module = fake_module(
        "utils",
        write_md_to_pdf=pdf_impl,
        write_md_to_word=docx_impl,
        write_text_to_md=md_impl,
    )
    fake_module("fastapi", HTTPException=Exception)
    fake_module(
        "fastapi.responses",
        JSONResponse=object,
        FileResponse=object,
    )
    fake_module("gpt_researcher", GPTResearcher=object)
    fake_module("gpt_researcher.document")
    fake_module("gpt_researcher.document.document", DocumentLoader=object)
    fake_module("gpt_researcher.utils")
    fake_module(
        "gpt_researcher.utils.budget",
        ResearchBudgetError=RuntimeError,
        find_budget_error=lambda *_a, **_kw: None,
    )
    fake_module(
        "gpt_researcher.utils.budget_scope",
        verify_budget_start=lambda *_a, **_kw: None,
    )
    fake_module(
        "gpt_researcher.credentials",
        find_credential_error=lambda *_a, **_kw: None,
        find_in_chain=lambda *_a, **_kw: None,
        start_error=lambda *_a, **_kw: None,
    )

    try:
        module = importlib.import_module("backend.server.server_utils")
    except ModuleNotFoundError as error:  # pragma: no cover - environment gap
        pytest.skip(f"backend/server/server_utils is not importable in this environment: {error}")

    # Keep the module itself under monkeypatch control too, so the stub-backed
    # import does not leak into other test modules through the import cache.
    monkeypatch.setitem(sys.modules, "backend.server.server_utils", module)

    for name in SERVER_UTILS_MOCK_NAMES:
        monkeypatch.setattr(module, name, getattr(utils_module, name))
    return module


def test_pdf_styles_css_file_exists():
    assert PDF_STYLES_CSS_PATH.is_file(), "backend/styles/pdf_styles.css must be resolved absolutely"


@pytest.mark.asyncio
async def test_write_md_to_pdf_success(outputs_cwd):
    encoded_path = await write_md_to_pdf(REPORT_MARKDOWN, "deep_research_report")

    assert encoded_path == urllib.parse.quote("outputs/deep_research_report.pdf")
    pdf_path = outputs_cwd / urllib.parse.unquote(encoded_path)
    data = pdf_path.read_bytes()
    assert data.startswith(b"%PDF-"), "converter must produce a real PDF file"
    assert data.rstrip().endswith(b"%%EOF"), "PDF must be a complete document, not a partial file"
    assert len(data) > 1000, "PDF must not be an empty stub"


@pytest.mark.asyncio
async def test_generated_pdf_contains_report_text(outputs_cwd):
    """Readability check: the report text is really rendered into the PDF.

    Requires pypdf (pip install pypdf); skipped with an explicit reason otherwise.
    """
    pypdf = pytest.importorskip(
        "pypdf", reason="text extraction check needs pypdf (pip install pypdf)"
    )

    encoded_path = await write_md_to_pdf(REPORT_MARKDOWN, "deep_research_report")
    pdf_path = outputs_cwd / urllib.parse.unquote(encoded_path)

    reader = pypdf.PdfReader(pdf_path)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert len(reader.pages) >= 1
    lowered = text.lower()
    assert "deep research report" in lowered
    assert "pdf generation" in lowered


@pytest.mark.asyncio
async def test_write_md_to_pdf_failure_returns_empty_and_leaves_no_file(outputs_cwd, monkeypatch):
    _install_failing_md2pdf(monkeypatch, RuntimeError("simulated converter failure"))

    assert await write_md_to_pdf(REPORT_MARKDOWN, "deep_research_report") == ""
    assert not (outputs_cwd / "outputs" / "deep_research_report.pdf").exists()


@pytest.mark.asyncio
async def test_md2pdf_old_signature_regression(outputs_cwd):
    """The pre-2.0 kwargs must fail with the installed md2pdf: that TypeError was the bug."""
    from md2pdf.core import md2pdf

    with pytest.raises(TypeError):
        md2pdf(
            "outputs/deep_research_report.pdf",
            md_content=REPORT_MARKDOWN,
            css_file_path=str(PDF_STYLES_CSS_PATH),
            base_url=None,
        )


@pytest.mark.asyncio
async def test_generate_report_files_keeps_docx_and_md_when_pdf_fails(outputs_cwd, monkeypatch):
    _install_failing_md2pdf(monkeypatch, RuntimeError("simulated converter failure"))
    server_utils = _load_server_utils(
        monkeypatch, write_md_to_pdf, write_md_to_word, write_text_to_md
    )

    file_paths = await server_utils.generate_report_files(REPORT_MARKDOWN, "deep_research_report")

    assert file_paths["pdf"] == ""
    assert file_paths["pdf_status"] == "failed"
    assert file_paths["docx"] == urllib.parse.quote("outputs/deep_research_report.docx")
    assert file_paths["md"] == urllib.parse.quote("outputs/deep_research_report.md")
    assert (outputs_cwd / "outputs" / "deep_research_report.docx").read_bytes().startswith(b"PK")
    assert "Deep Research Report" in (outputs_cwd / "outputs" / "deep_research_report.md").read_text()


@pytest.mark.asyncio
async def test_generate_report_files_reports_pdf_ok_on_success(outputs_cwd, monkeypatch):
    server_utils = _load_server_utils(
        monkeypatch, write_md_to_pdf, write_md_to_word, write_text_to_md
    )

    file_paths = await server_utils.generate_report_files(REPORT_MARKDOWN, "deep_research_report")

    assert file_paths["pdf_status"] == "ok"
    assert (outputs_cwd / urllib.parse.unquote(file_paths["pdf"])).read_bytes().startswith(b"%PDF-")


class _FakeWebSocket:
    """Transport double: records every json event, sends nothing real."""

    def __init__(self):
        self.messages: list[dict] = []

    async def send_json(self, message):
        self.messages.append(message)

    def published_paths(self) -> dict:
        for message in reversed(self.messages):
            if message.get("type") == "path":
                return message["output"]
        raise AssertionError("handler never published a file path event")


class _FakeManager:
    """Research double: start_streaming returns a canned report, no LLM/search."""

    def __init__(self, report: str):
        self.report = report

    async def start_streaming(self, *args, **kwargs):
        return self.report


async def _run_start_command(server_utils, report: str) -> _FakeWebSocket:
    """Execute the real handle_start_command body with real report file helpers."""
    websocket = _FakeWebSocket()
    payload = {
        "task": "offline lifecycle report",
        "report_type": "deep",
        "report_source": "web",
        "tone": "Objective",
        "headers": {},
    }
    await server_utils.handle_start_command(
        websocket, "start " + json.dumps(payload), _FakeManager(report)
    )
    return websocket


def _published_exist(outputs_cwd, published: dict) -> dict:
    return {
        key: (outputs_cwd / urllib.parse.unquote(published[key])).is_file()
        for key in ("pdf", "docx", "md", "json")
        if published.get(key)
    }


@pytest.mark.asyncio
async def test_ws_start_command_keeps_published_files_readable(outputs_cwd, monkeypatch):
    """B01 lifecycle: after handle_start_command returns, the client's URLs still resolve.

    The full handler runs with a fake manager/websocket but the real md2pdf/DOCX/MD
    helpers and the real path publication. The emitted PDF must still be readable.
    """
    pypdf = pytest.importorskip(
        "pypdf", reason="text extraction check needs pypdf (pip install pypdf)"
    )
    server_utils = _load_server_utils(
        monkeypatch, write_md_to_pdf, write_md_to_word, write_text_to_md
    )

    websocket = await _run_start_command(server_utils, REPORT_MARKDOWN)
    published = websocket.published_paths()

    assert published["pdf_status"] == "ok"
    existence = _published_exist(outputs_cwd, published)
    assert existence == {"pdf": True, "docx": True, "md": True, "json": True}, (
        "published report files must remain on disk after the handler returns"
    )

    pdf_path = outputs_cwd / urllib.parse.unquote(published["pdf"])
    reader = pypdf.PdfReader(pdf_path)
    text = "\n".join(page.extract_text() or "" for page in reader.pages)
    assert "deep research report" in text.lower()
    assert "pdf generation" in text.lower()


@pytest.mark.asyncio
async def test_ws_start_command_on_pdf_failure_keeps_other_formats(outputs_cwd, monkeypatch):
    """B01 lifecycle on converter failure: failed status, no partial PDF, other formats survive."""
    _install_failing_md2pdf(monkeypatch, RuntimeError("simulated converter failure"))
    server_utils = _load_server_utils(
        monkeypatch, write_md_to_pdf, write_md_to_word, write_text_to_md
    )

    websocket = await _run_start_command(server_utils, REPORT_MARKDOWN)
    published = websocket.published_paths()

    assert published["pdf_status"] == "failed"
    assert published["pdf"] == ""
    assert not list((outputs_cwd / "outputs").glob("*.pdf")), (
        "no partial PDF may be left behind"
    )
    existence = _published_exist(outputs_cwd, published)
    assert existence == {"docx": True, "md": True, "json": True}, (
        "DOCX/MD/JSON must remain available after the handler returns"
    )
    md_path = outputs_cwd / urllib.parse.unquote(published["md"])
    assert "Deep Research Report" in md_path.read_text()
