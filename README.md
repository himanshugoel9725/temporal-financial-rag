# Temporal Contamination in Financial RAG

This repository accompanies the research paper **"Temporal Contamination in Financial Retrieval-Augmented Generation"**.

It implements a temporally-aware RAG pipeline for regulatory documents (Reserve Bank of India circulars) and evaluates the effect of temporal filtering on retrieval quality using a novel metric — **Temporal Retrieval Contamination Rate (TRCR)**.

## Key Idea

Standard RAG systems retrieve semantically similar chunks regardless of whether they have been superseded by newer regulations. This causes **temporal contamination** — outdated information leaks into the generated answer. Our pipeline adds a temporal filtering layer that removes superseded chunks before they reach the language model.

## Repository Structure

```
src/                        Core pipeline modules
  chunk_documents.py          Chunk raw documents
  prepare_chunks_with_metadata.py
  prepare_temporal_chunks.py  Attach temporal metadata
  prepare_supersession_chunks.py
  index_chunks.py             Build FAISS indices
  query_vanilla.py            Baseline query (no filtering)
  query_enhanced_temporal.py  Temporal-aware query
  query_supersession_aware.py Supersession-aware query
  query_temporeg.py           TempoReg query variant
  query_gpt_answer.py         GPT-4 answer generation
  utils.py                    Shared helpers

scripts/                    Evaluation & analysis
  run_eval.py                 Evaluation harness (temporal ON)
  run_eval_no_temporal.py     Ablation (temporal OFF)
  compare_ablation.py         Side-by-side ablation comparison
  compare_results.py          Result comparison utilities
  run_baseline_eval.py        Baseline evaluation
  generate_paper_figures.py   Generate figures & LaTeX tables
  semantic_chunker.py         Semantic chunking utilities

notebooks/                  Exploratory visualisations
metadata/                   Document metadata (dates, supersession)
artifacts/                  LaTeX tables for the paper
test_queries_eval.json      Evaluation test cases
```

## Setup

```bash
# 1. Create environment
conda create -n graph-env python=3.10 -y
conda activate graph-env

# 2. Install dependencies
pip install -r requirements.txt
pip install openai python-dotenv

# 3. Set your OpenAI API key
echo "OPENAI_API_KEY=sk-..." > .env
```

## Running the Pipeline

```bash
# Build chunks and indices (requires source PDFs in data/)
python src/chunk_documents.py
python src/prepare_chunks_with_metadata.py
python src/prepare_temporal_chunks.py
python src/index_chunks.py

# Run evaluation
python scripts/run_eval.py                # Temporal filtering ON
python scripts/run_eval_no_temporal.py    # Temporal filtering OFF (ablation)
python scripts/compare_ablation.py        # Compare results

# Generate paper figures
python scripts/generate_paper_figures.py
```

## Metrics

| Metric | Description |
|--------|-------------|
| **Keyword Coverage** | Fraction of expected keywords in GPT-4 answer |
| **TRCR-K** | Temporal contamination in full top-K retrieval |
| **TRCR-N** | Temporal contamination in top-N chunks sent to GPT-4 |

## License

[MIT](LICENSE)
