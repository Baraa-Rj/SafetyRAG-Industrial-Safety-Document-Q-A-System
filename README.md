# SafetyRAG

**Ask a question across a project's code, reports and safety documents, and get an answer with numbered sources.**

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&logoColor=white)
![Retrieval: BM25 + embeddings](https://img.shields.io/badge/retrieval-BM25%20%2B%20embeddings-6f42c1)
![Works offline](https://img.shields.io/badge/API%20key-optional-2ea44f)

```console
$ safety-rag ask "how is a worker identified?" -k 2
- WorkerIdentifier reads QR badges from the cropped person region using OpenCV's
  multi-code detector, which proved markedly more reliable than the single-code decoder. [1]
- Figure shows a worker identified from the QR badge on their vest, the decoded
  identifier displayed alongside the worker's compliance state. [1]
- Implemented in `pipeline.py › SafetyPipeline`. [2]

Sources (extractive):
  [1] implementation.tex › Implementation › … › Worker Identification
  [2] pipeline.py › SafetyPipeline
```

*A real answer, assembled without a language model. Source paths are shortened.*

I built it to answer questions about my graduation project, [Safety Vision](https://github.com/Baraa-Rj/safety-vision), whose knowledge is spread over Python code, a LaTeX report, Word requirements and PDF procedures. It works on any folder of those file types.

- **Hybrid retrieval, written by hand:** a BM25 index and dense embeddings, joined with reciprocal rank fusion. No vector database and no RAG framework.
- **Finds code as well as prose:** identifiers are indexed whole and in parts, so "PPE detection" finds `ppe_detector.py`.
- **Works without an API key:** it then answers with sentences taken from the sources. With a key, a language model writes the answer from the same passages.
- **42 tests**, including one that checks every citation points to a passage that was actually retrieved.

## Try it on your own documents

```bash
git clone https://github.com/Baraa-Rj/SafetyRAG-Industrial-Safety-Document-Q-A-System safety-rag
cd safety-rag
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dense,docx]"        # leave out "dense" for keyword search only
```

PDFs also need poppler (`sudo apt install poppler-utils`).

Describe your documents in a small file, `my-corpus.json`:

```json
{
  "sources": [
    { "label": "docs", "root": "~/my-project", "kind": "prose", "include": ["README.md", "docs/**/*.md", "*.pdf"] },
    { "label": "code", "root": "~/my-project", "kind": "code",  "include": ["src/**/*.py"] }
  ]
}
```

Then index it and ask:

```bash
safety-rag --corpus my-corpus.json index
safety-rag ask "how do I configure the camera?"
safety-rag search "QR badge" -k 5 --label code
```

The [`corpus.json`](corpus.json) in this repository points to folders on my own machine. It is there as an example, so pass your own file with `--corpus`.

## How it works

```mermaid
flowchart LR
    S[".py .md .tex .pdf .docx"] --> L[Loaders] --> C["Chunking<br/>by heading or function"]
    C --> B[BM25 index]
    C --> E["Embeddings<br/>all-MiniLM-L6-v2"]
    Q([Question]) --> B & E
    B & E --> F["Reciprocal<br/>rank fusion"]
    F --> G["Cutoffs and<br/>near-duplicate filter"]
    G --> A["Answer with<br/>numbered sources"]
```

**Why two retrievers.** BM25 is exact: it finds `mAP@50`, `SR1.2` or a function name. Embeddings handle the opposite case, where the question and the document share no words. Rank fusion combines the two lists without having to calibrate their scores against each other.

**Why it sometimes returns fewer results.** A small corpus always has a "best" match, even when nothing is relevant. Chunks below a cosine floor are treated as unrelated, and results far weaker than the top hit are dropped instead of filling up to `top_k`. When nothing is left, it says so. The same index of the Safety Vision code and report, asked something it cannot know:

```console
$ safety-rag ask "what is the capital of France?"
No indexed passage matches that question.
```

**What I removed.** An earlier version pushed for diverse results. It demoted the group of passages that held the right evidence, so only near-duplicates are filtered now.

**Structure is kept.** Code is split at functions and classes. Prose is split at headings, and LaTeX is flattened so that chapters split by section. That is why a citation can name the exact section.

## Every dependency is optional

| Missing | What happens instead |
|---|---|
| `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` | Answers are assembled from source sentences instead of being written by a model. Retrieval is identical. |
| `sentence-transformers` | Keyword search only |
| `pdftotext` | PDFs are skipped |
| `python-docx` | Word files are skipped |

`safety-rag doctor` reports what is available before you rely on an answer:

```console
$ safety-rag doctor
ingestion:
  [ok] pdftotext: /usr/local/bin/pdftotext
  [ok] python-docx: available
retrieval:
  [--] sentence-transformers: missing — lexical-only retrieval
generation:
  [--] llm key: none set — extractive answers
index:
  [ok] index: 216 chunks, built 2026-12-27T00:52:36
  [ok] freshness: up to date
```

## Commands

| Command | What it does |
|---|---|
| `index` | Build the index. `--check` lists documents that changed since the build, `--no-dense` skips embeddings. |
| `ask "…"` | Answer with citations. `--show-context` prints the passages, `--mode` forces `llm` or `extractive`. |
| `search "…"` | Show ranked passages with their scores. `-k` sets how many, `--label` limits the source. |
| `stats`, `doctor` | Describe the index; check the environment. |

`--corpus` and `--index-dir` go before the command.

## Tests

```bash
pip install -e ".[dev]"
pytest
```

They cover tokenisation, BM25 ranking, chunk structure, LaTeX clean-up, loader failures, index round trips, retrieval filters and citation integrity.

## Limitations

- **Retrieval quality has not been measured.** There is no labelled question set yet, so this README makes no accuracy claim.
- Without a key, answers quote the sources; they do not combine them.
- Indexing is a full rebuild each time.
- Scanned PDFs yield nothing, because there is no OCR. Tables in PDFs lose their columns.
