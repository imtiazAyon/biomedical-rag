# Biomedical QA with Retrieval-Augmented Generation (RAG)

A RAG pipeline for biomedical yes/no question answering evaluated on **PubMedQA** (890 questions). Compares three retrieval strategies against a no-retrieval baseline using Llama 3.2-1B-Instruct as the reader.

## Results

| Setup | F1 Score | Document Retrieval Accuracy |
|---|---|---|
| Baseline (no retrieval) | 0.600 | — |
| RAG (similarity search, k=1) | 0.681 | 98.2% |
| **RAG (ParentDocumentRetriever)** | **0.711** | 97.5% |

RAG with parent document retrieval improves F1 by **+18.5%** over the no-retrieval baseline.

## Architecture

```
Question
    ↓
sentence-transformers/all-mpnet-base-v2   (768-dim embedding)
    ↓
ChromaDB similarity search
    ↓
ParentDocumentRetriever                    (child chunks for retrieval,
    ↓                                       parent docs for context)
meta-llama/Llama-3.2-1B-instruct          (constrained: YES or NO only)
    ↓
F1 Score evaluation
```

## Tech Stack

- Python 3.10+
- LangChain (`langchain-huggingface`, `langchain-chroma`)
- ChromaDB
- `sentence-transformers/all-mpnet-base-v2`
- `meta-llama/Llama-3.2-1B-instruct` (requires HF access)
- Hugging Face `transformers`

## Setup

```bash
pip install langchain-huggingface langchain-chroma sentence-transformers \
            huggingface_hub transformers torch jupyter
```

Set your HuggingFace token (requires access to `meta-llama/Llama-3.2-1B-instruct`):

```bash
export HUGGINGFACE_TOKEN=hf_your_token_here
```

Request access at: https://huggingface.co/meta-llama/Llama-3.2-1B-Instruct

## Run

> **GPU recommended.** Originally run on Google Colab with T4 GPU.

```bash
jupyter notebook biomedical_rag.ipynb
```

The PubMedQA dataset (`ori_pqal.json`, ~2.5 MB) is downloaded automatically at runtime via `wget`.

## Dataset

**PubMedQA** — 890 expert-annotated biomedical yes/no questions with supporting abstracts.

Source: [https://github.com/pubmedqa/pubmedqa](https://github.com/pubmedqa/pubmedqa)

## Key Design Decisions

| Decision | Rationale |
|---|---|
| `chunk_size=1000, overlap=200` for standard RAG | Balances context completeness vs. retrieval precision |
| `chunk_size=500, overlap=100` child chunks for ParentDocumentRetriever | Smaller chunks give more precise embedding matches |
| Constrained prompt (`ANSWER WITH ONLY YES OR NO`) | Prevents the 1B-param model from hallucinating long outputs |
| k=1 retrieval | Single most-relevant document outperformed k=3 in preliminary tests |
