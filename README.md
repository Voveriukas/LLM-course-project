# LLM Course Materials RAG Assistant

Knowledge Assistant / RAG project for the Large Language Models course.

Authors - Evelina Vaitkevičiūtė, Dominykas Vilčinskas, Lukas Voveris
## Research question

Does hybrid dense + BM25 retrieval improve retrieval and answer quality over a simple dense RAG baseline for questions about the course materials?

The current version contains the dense baseline. Hybrid retrieval is the next controlled change.

## Current pipeline

```text
Course PDFs
  -> text extraction
  -> one cleaned page/slide per chunk
  -> EmbeddingGemma document embeddings
  -> dense top-4 retrieval
  -> Qwen3:8b
  -> answer with [S1], [S2], ... source labels
```

Current corpus: 21 PDFs, 626 extracted pages, 573 indexed chunks.

## Baseline configuration

| Component | Setting |
|---|---|
| Generator | `qwen3:8b` |
| Runtime | Ollama, local |
| Embeddings | `embeddinggemma` |
| Retrieval | Dense semantic retrieval |
| Chunking | One cleaned PDF page/slide per chunk |
| Top-k | 4 |
| Temperature | 0 |
| Seed | 2026 |
| Context size | 8192 |
| Max output tokens | 500 |

EmbeddingGemma inputs use retrieval prefixes:

```text
Document: title: <source> | text: <chunk text>
Query:    task: search result | query: <question>
```

## Project structure

```text
llm-rag/
|-- data/
|   |-- raw/                 # course PDFs
|   `-- processed/
|       |-- pages.jsonl
|       |-- chunks.jsonl
|       `-- embeddings.npy
|-- evaluation/
|   |-- dev_questions.json
|   `-- test_questions.json
|-- outputs/
|-- src/
|   |-- ingest.py
|   |-- chunking.py
|   |-- embeddings.py
|   |-- retrieval.py
|   |-- rag.py
|   `-- evaluate.py
|-- requirements.txt
|-- README.md
```

## Dependencies
The project requires the following dependencies:

- Ollama: 0.40.19
- PyMuPDF: 1.26.5
- NumPy: 2.2.6
  
## Setup

1. Install Ollama and pull the models:

```powershell
ollama pull qwen3:8b
ollama pull embeddinggemma
```

2. Create and activate a virtual environment:

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

3. Put the course PDFs in `data/raw/`.

4. Build the index:

```powershell
python src/ingest.py
python src/chunking.py
python src/embeddings.py
```

5. Run retrieval or the full RAG assistant:

```powershell
python src/retrieval.py
python src/rag.py
```

6. Run development evaluation:

```powershell
python src/evaluate.py --set dev --name baseline_dense
```

## Evaluation

The development set contains five questions used during implementation. The held-out test set contains 30 questions and is reserved for the final dense versus hybrid comparison.

| Test category | Count |
|---|---:|
| Direct factual | 8 |
| Paraphrased | 7 |
| Exact identifiers / numbers | 5 |
| Difficult / multi-concept | 4 |
| Misleading / robustness | 3 |
| Unanswerable | 3 |
| Total | 30 |

Retrieval metrics: Hit@4 and MRR@4.

Answer scoring:

- Content 2: all required facts correct, or correct refusal.
- Content 1: mostly correct but incomplete.
- Content 0: key fact wrong, invented, or incorrect refusal.
- Support true: cited passages support all factual claims.

Task success requires content 2 and support true.

## Preliminary baseline result

An earlier run, produced:

| Metric | Result |
|---|---:|
| Retrieval Hit@4 | 4/5 (80%) |
| MRR@4 | 0.80 |
| Valid citation labels | 5/5 (100%) |

The main observed failure was a paraphrased question about whether few-shot examples change model weights. Dense retrieval missed the relevant few-shot slides and returned material about attention weights and LoRA. Qwen then produced a wrong answer with an unsupported citation. This is why retrieval and answer support are scored separately.

## Planned comparison

The next system adds BM25 and combines keyword and dense retrieval. Everything else stays fixed: corpus, chunks, generator, prompt, top-k, generation settings, evaluation cases, and scoring rubric.

The development set is used to choose the hybrid settings. After that choice is frozen, dense and hybrid systems will be run on the same 30 held-out questions.
