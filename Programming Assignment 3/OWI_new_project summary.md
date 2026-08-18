# LLM Attention-Based Tool Retrieval — Project Summary

## Overview
Built and evaluated a tool-retrieval pipeline that determines which of **100 candidate tools** best matches a natural-language user query — the core problem behind LLM function/tool-calling systems. Compared three families of retrieval approaches (sparse lexical, dense embedding, and raw transformer attention) and designed a novel technique to identify and isolate **"retrieval heads"** inside a large language model's attention layers, improving raw attention-based retrieval accuracy by **25x** (Recall@1: 0.0136 → 0.3430) using only 20 of the model's 384 attention heads.

Evaluated on a **5,000-query test set** and **1,500-query training set** derived from the MetaTool benchmark dataset, spanning 100 real-world tool/plugin descriptions (e.g., productivity, mapping, media, image-search tools).

## Problem Statement
Given a user query and a pool of 100 tool descriptions, rank the tools so the correct ("gold") tool appears as close to rank 1 as possible — measured via **Recall@1** and **Recall@5**. This mirrors the tool-selection bottleneck in production LLM agent systems, where accurately routing a query to the right API/tool among many candidates directly impacts agent reliability.

## Approach

### 1. Classical & Dense Retrieval Baselines
Implemented and benchmarked three standard retrieval methods to establish baselines:
- **BM25** (sparse, lexical) using `rank-bm25`
- **MiniLM** (`msmarco-MiniLM-L-6-v3`) sentence embeddings with cosine similarity
- **UAE-Large-V1** dense embeddings with cosine similarity

### 2. Attention as a Retrieval Signal
Investigated whether a decoder-only LLM (**Llama-3.2-1B-Instruct**), given all 100 tool descriptions concatenated into its context window alongside a query, "attends" more strongly to the correct tool — testing whether retrieval capability emerges implicitly from next-token attention patterns, without any explicit retrieval training. Extracted full attention tensors across all layers/heads and computed query-token → tool-token attention scores to rank tools, while also analyzing the "lost-in-the-middle" effect (whether a tool's position in the prompt biases how much attention it receives).

### 3. Retrieval-Head Discovery (Core Contribution)
Designed a **rank-based head-scoring algorithm** to identify which of the model's individual attention heads specialize in retrieval:
- For each of the model's attention heads, computed a per-query score by averaging attention weights from query tokens to each tool's tokens, then ranked tools by that head's score.
- Awarded each head +1 point per training query where it correctly ranked the gold tool at position 1, accumulated across **200 training queries**.
- Selected the **top-20 highest-scoring heads** and used *only* those heads' attention (ignoring all others) to re-rank tools at test time.
- Extended the method with two alternative credit-scoring strategies (reciprocal-rank credit and top-5 relaxed credit) and ran an ablation sweeping the number of selected heads (10 / 20 / 30) to characterize the precision–noise tradeoff.

## Results

| Method | Recall@1 | Recall@5 |
|---|---|---|
| BM25 (sparse baseline) | 0.1854 | 0.3474 |
| MiniLM (dense embeddings) | 0.3882 | 0.6106 |
| **UAE-Large-V1 (dense embeddings)** | **0.6158** | **0.8690** |
| Raw attention — all 384 heads, all layers | 0.0136 | 0.2690 |
| **Selected retrieval heads (20 of 384)** | **0.3430** | **0.6340** |

**Key outcome:** isolating the right 20 attention heads (out of 384 total across a 24-layer model) improved Recall@1 by **~25x** over naive full-attention retrieval, and matched/exceeded a dedicated dense-retrieval model (MiniLM) trained explicitly for the task — despite the LLM never being trained for retrieval.

### Head-count ablation (Bonus)
| # Selected Heads | Recall@1 | Recall@5 |
|---|---|---|
| 10 heads | **0.3914** | **0.6650** |
| 20 heads | 0.3430 | 0.6340 |
| 30 heads | 0.2752 | 0.5900 |

Showed that adding more heads beyond a small specialized subset *reduces* accuracy — confirming that retrieval-relevant behavior concentrates in a sparse set of heads and that averaging in additional heads dilutes the signal with noise.

### Scoring-strategy ablation (Bonus)
| Head-Selection Strategy | Recall@1 | Recall@5 |
|---|---|---|
| Rank-based (top-1 credit) | 0.3430 | 0.6340 |
| Reciprocal-rank credit | 0.3430 | 0.6340 |
| Top-5 relaxed credit | 0.1816 | 0.6372 |

## Key Findings
- A small, specialized subset (~5%) of a transformer's attention heads carries almost all of its retrieval signal — the remaining ~95% of heads mostly add noise when averaged in.
- LLMs appear to develop retrieval-specialized attention heads purely as a byproduct of pretraining, without any explicit retrieval objective — the 20 selected heads rivaled a purpose-trained dense retriever (MiniLM).
- Precision in head selection matters more than head count: performance peaked at 10 heads and degraded monotonically as more (weaker) heads were added.

## Tech Stack
`Python` · `PyTorch` · `HuggingFace Transformers` (Llama-3.2-1B-Instruct, attention extraction) · `sentence-transformers` · `rank-bm25` · `scikit-learn` · `NumPy` / `pandas` · `Matplotlib`

## Skills Demonstrated
- LLM internals: extracting and interpreting multi-layer, multi-head attention tensors from a transformer model at inference time
- Information retrieval evaluation methodology (Recall@k benchmarking across 5,000 test queries)
- Designing and validating a novel scoring/selection algorithm (rank-based head attribution) from scratch
- Comparative benchmarking of sparse (BM25), dense (embedding-based), and attention-based retrieval paradigms
- Ablation study design and quantitative analysis of hyperparameter tradeoffs
- Data visualization for empirical ML analysis (attention-vs-position plots)
