# LLM Course Materials RAG Assistant

Knowledge Assistant / RAG project for the Large Language Models course.

Authors - Evelina Vaitkevičiūtė, Dominykas Vilčinskas, Lukas Voveris
## Research question

Does hybrid dense + BM25 retrieval improve retrieval and answer quality over a simple dense RAG baseline for questions about the course materials?

The final comparison uses a dense baseline and a frozen hybrid retriever with 80% dense score and 20% BM25 score.

## Final pipeline

```text
Course PDFs
  -> text extraction
  -> one cleaned page/slide per chunk
  -> 573 chunks
  -> EmbeddingGemma document embeddings

User question
  -> EmbeddingGemma query embedding
  -> dense score
  -> BM25 score
  -> min-max score normalization
  -> 0.8 * dense + 0.2 * BM25
  -> top 4 chunks
  -> Qwen3:8b
  -> answer with [S1], [S2], ... source labels
```

## Final configuration

| Component | Setting |
|---|---|
| Generator | `qwen3:8b` |
| Runtime | Ollama, local |
| Embeddings | `embeddinggemma` |
| Baseline retrieval | Dense semantic retrieval |
| Final retrieval | 80% dense + 20% BM25 |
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
|   |-- raw/                         # local course PDFs
|   `-- processed/
|       |-- pages.jsonl
|       |-- chunks.jsonl
|       |-- embeddings.npy
|-- evaluation/
|   |-- dev_questions.json           # 15 development questions
|   `-- test_questions.json          # 30 held-out questions
|-- outputs/
|-- src/
|   |-- ingest.py
|   |-- chunking.py
|   |-- embeddings.py
|   |-- retrieval.py
|   |-- bm25_retrieval.py
|   |-- hybrid_retrieval.py
|   |-- rag.py
|   |-- hybrid_rag.py
|   |-- evaluate.py
|   |-- evaluate_hybrid.py
|   |-- evaluate_retrieval.py
|-- requirements.txt
`-- README.md
```

## Dependencies
The project requires the following dependencies:

- Ollama: 0.40.19
- PyMuPDF: 1.26.5
- NumPy: 2.2.6
  
## Setup

### 1. Install Ollama and pull the models

```powershell
ollama pull qwen3:8b
ollama pull embeddinggemma
ollama list
```

### 2. Create and activate a Python environment

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Add the course PDFs

Place the 21 course PDFs in:

```text
data/raw/
```

The raw course PDFs are kept local and are not required in Git.

### 4. Build the processed corpus and embeddings

```powershell
python src/ingest.py
python src/chunking.py
python src/embeddings.py
```

Expected processed sizes for the final corpus:

```text
626 extracted PDF pages
573 indexed chunks
573 x 768 dense embedding matrix
```

## Run the systems

Dense retrieval:

```powershell
python src/retrieval.py
```

Dense RAG assistant:

```powershell
python src/rag.py
```

Hybrid RAG assistant:

```powershell
python src/hybrid_rag.py
```

The final hybrid retriever uses:

```text
alpha = 0.8
80% dense score
20% BM25 score
top_k = 4
```

## Evaluation design

The development set contains 15 questions used for system selection and tuning.

The final test set contains 30 questions:

| Test category | Count |
|---|---:|
| Direct factual | 8 |
| Paraphrased | 7 |
| Exact identifiers / numbers | 5 |
| Difficult / multi-concept | 4 |
| Misleading / robustness | 3 |
| Unanswerable | 3 |
| Total | 30 |

Retrieval metrics:

- Hit@4
- first gold rank
- reciprocal rank
- MRR@4
- per-category retrieval counts

Answer scoring:

- Content 2: all required facts correct, or correct refusal
- Content 1: mostly correct but incomplete
- Content 0: a key fact is wrong, invented, or refused incorrectly
- Support true: cited passages support all factual claims

Task success requires content 2 and support true.

## Development experiments

| Method | Hit@4 | MRR@4 |
|---|---:|---:|
| Dense baseline | 14/15, 93.3% | 0.900 |
| Hybrid 90/10 | 15/15, 100% | 0.883 |
| Hybrid 80/20 | 15/15, 100% | 0.900 |
| Hybrid 70/30 | 15/15, 100% | 0.900 |
| Hybrid 50/50 | 15/15, 100% | 0.850 |
| BM25 only | 13/15, 86.7% | 0.789 |

The final 80/20 hybrid setting tied the best development Hit@4 and MRR@4 while keeping the dense component dominant.

## Final held-out results

### Retrieval and refusal behavior

| Metric | Dense | Hybrid 80/20 |
|---|---:|---:|
| Hit@4 on 27 answerable questions | 23/27, 85.2% | 24/27, 88.9% |
| MRR@4 | 0.750 | 0.781 |
| Exact refusals on 3 unanswerable questions | 2/3, 66.7% | 3/3, 100% |
| Valid citation labels | 30/30, 100% | 30/30, 100% |

### Manual answer scoring

| Metric | Dense | Hybrid 80/20 |
|---|---:|---:|
| Content score 2 | 24/30, 80.0% | 27/30, 90.0% |
| Source support true | 23/30, 76.7% | 26/30, 86.7% |
| Task success | 23/30, 76.7% | 26/30, 86.7% |

The hybrid system improved held-out retrieval and end-to-end task success. The improvement was not uniform across every category. Direct and identifier questions were already strong. Larger task-success gains appeared in difficult, misleading, and unanswerable cases.

## Run the final evaluation

Dense system:

```powershell
python src/evaluate.py --set test --name baseline_dense
```

Hybrid system:

```powershell
python src/evaluate_hybrid.py --set test
```

Development retrieval comparison:

```powershell
python src/evaluate_retrieval.py
```

## Main findings

The simple dense baseline was already strong. The final 80/20 hybrid method produced a modest retrieval improvement on the held-out set and a larger improvement under manual answer-and-support scoring.

The evaluation also showed why retrieval and generation need separate metrics. Some failures occurred because correct evidence never reached the prompt. Other failures occurred after correct evidence was already present, because Qwen ignored, misread, or contradicted the supplied passages.

The repository is available at:

```text
https://github.com/Voveriukas/LLM-course-project
```
