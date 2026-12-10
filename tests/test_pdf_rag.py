import glob
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pdf_rag  # noqa: E402
from htmlTemplates import bot_template  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PAPER = glob.glob(os.path.join(ROOT, "data", "*.pdf"))[0]


def test_reads_every_page_of_the_sample_paper():
    text = pdf_rag.get_pdf_text([PAPER])
    assert "Design Science Research" in text
    assert "Fahd" in text
    assert len(text) > 50_000


def test_page_without_text_layer_does_not_crash(monkeypatch):
    class FakePage:
        def __init__(self, text):
            self._text = text

        def extract_text(self):
            return self._text

    class FakeReader:
        def __init__(self, _pdf):
            self.pages = [FakePage("first page"), FakePage(None), FakePage("third page")]

    monkeypatch.setattr(pdf_rag, "PdfReader", FakeReader)
    assert pdf_rag.get_pdf_text(["scan.pdf"]) == "first pagethird page"


def test_chunks_are_at_most_1000_chars_and_overlap():
    lines = [f"Line {i:04d} of a long document about student success." for i in range(400)]
    chunks = pdf_rag.get_text_chunks("\n".join(lines))
    assert len(chunks) > 1
    assert all(len(c) <= 1000 for c in chunks)
    # The last line of one chunk appears again at the start of the next.
    assert chunks[0].splitlines()[-1] in chunks[1]


def test_empty_text_is_refused_with_a_clear_reason():
    with pytest.raises(ValueError, match="No text was found in the PDFs"):
        pdf_rag.get_vectorstore([], embeddings=object())


def test_message_html_is_escaped():
    out = pdf_rag.render_message(bot_template, '<img src=x onerror="alert(1)">')
    assert "<img src=x" not in out
    assert "&lt;img src=x onerror=&quot;alert(1)&quot;&gt;" in out


def test_models_can_be_chosen_with_environment_variables(monkeypatch):
    monkeypatch.delenv("LLM_MODEL", raising=False)
    assert pdf_rag.llm_model_name() == "google/flan-t5-base"
    monkeypatch.setenv("LLM_MODEL", "google/flan-t5-large")
    assert pdf_rag.llm_model_name() == "google/flan-t5-large"


@pytest.mark.skipif(not os.environ.get("RUN_MODEL_TESTS"), reason="set RUN_MODEL_TESTS=1 to download and run the models")
def test_end_to_end_answer_from_the_sample_paper():
    text = pdf_rag.get_pdf_text([PAPER])
    store = pdf_rag.get_vectorstore(pdf_rag.get_text_chunks(text))
    chain = pdf_rag.get_conversation_chain(store)
    answer = chain.invoke({"question": "Which journal published this article?"})["answer"]
    assert "Journal of Big Data" in answer
