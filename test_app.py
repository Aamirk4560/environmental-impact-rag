import gradio as gr
import numpy as np
import pytest

import app
import retrieval

TYPES = ["Residential", "Institutional", "Industrial", "Commercial", "Infrastructure"]


def fake_embed(texts):
    """Embed texts by the project types they mention, so no model is downloaded."""
    return np.array([[float(name.lower() in text.lower()) for name in TYPES] for text in texts], np.float32)


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.setattr(retrieval, "embed", fake_embed)
    retrieval.load_index.cache_clear()
    yield
    retrieval.load_index.cache_clear()


def test_search_finds_similar_projects():
    results = retrieval.search("a new residential area", count=3)
    assert len(results) == 3
    assert all(result.startswith("Residential") for result in results)


def test_report_uses_the_references(monkeypatch):
    prompts = []
    monkeypatch.setattr(app, "ask", lambda prompt, system: prompts.append(prompt) or "Report")
    report, references = app.generate_report("a residential tower")
    assert report == "Report"
    assert references in prompts[0] and "a residential tower" in prompts[0]


def test_empty_input():
    with pytest.raises(gr.Error):
        app.generate_report("  ")
