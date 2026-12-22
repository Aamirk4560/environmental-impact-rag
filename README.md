# 🌍 Environmental Impact Assistant

A Gradio app that drafts an environmental impact assessment for a project, using retrieval-augmented generation (RAG).

## Features

- Finds the most similar projects in a dataset of 80 assessments
- Writes a structured report with impacts, mitigation measures and missing information
- Shows which reference projects were used

## How it works

1. Each project in the dataset is turned into a sentence and embedded with `all-MiniLM-L6-v2`.
2. FAISS finds the 5 projects closest to your description.
3. A language model on Groq writes the report from your description and those projects.

## Getting started

You need Python 3.11 or newer.

```bash
git clone https://github.com/Aamirk4560/environmental-impact-rag.git
cd environmental-impact-rag
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env      # then add your API key to .env
python app.py
```

The app opens at http://localhost:7860.

## API key

The key is read from an environment variable and is never stored in the code.

| Variable | Required | Description |
|---|---|---|
| `GROQ_API_KEY` | Yes | Create one at https://console.groq.com/keys |
| `GROQ_MODEL` | No | Another [Groq model](https://console.groq.com/docs/models). The default is `openai/gpt-oss-20b` |

- **On your computer:** put the key in `.env`. Git ignores this file, so it is not uploaded.
- **On Hugging Face Spaces:** open the Space's **Settings**, then **Variables and secrets**, and add a **secret** named `GROQ_API_KEY`.

## Project structure

| File | Purpose |
|---|---|
| `app.py` | Gradio interface and prompt |
| `retrieval.py` | Embeddings and search |
| `llm.py` | Groq API wrapper |
| `data/environmental_impact_assessment_dataset.csv` | Reference projects |
| `test_app.py`, `test_llm.py` | Tests |
| `.env.example` | Template for the API key |

## Tests

```bash
pip install pytest
python -m pytest
```

The tests need no API key and make no paid requests.

## Limitations

- The report is a first draft. An expert has to review it.

## Author

Aamir Ali ([@Aamirk4560](https://github.com/Aamirk4560))
