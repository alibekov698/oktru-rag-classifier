<div align="center">

# Classifying Millions of Products into a 99k-Class Taxonomy

**Hybrid retrieval → reranker → LLM picks → other models verify**

**English** · [Русский](README.ru.md)

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![vLLM](https://img.shields.io/badge/vLLM-Qwen2.5--7B-6E4AFF)
![RAG](https://img.shields.io/badge/RAG-classification-0A7BBB)
![License](https://img.shields.io/badge/license-MIT-green)

</div>

---

## At a glance

| | |
|---|---|
| **Task** | Assign an OKTRU code (Kazakhstan's national classifier of goods, works and services, ~99,000 classes) to millions of product listings |
| **Approach** | RAG for classification: retrieval narrows 99k classes to 10, an LLM picks one by number, independent sources confirm |
| **Rule** | Only confirmed answers go to the database. When in doubt, a human decides |
| **Scale** | **~6M products** — three files of 2M each, plus works and services |
| **Result** | **~4.9M (82%)** labelled automatically (79–84% per file), the rest sent to moderators with ready suggestions |
| **Compute** | Free only: Kaggle GPU (2×T4), Colab, free API tiers |

> 🔒 No data in this repository — no products, no labelling results. Method and code only.

## Pipeline

```mermaid
flowchart TD
    A[Products: name + attributes] --> B[Text cleanup<br/>abbreviations, synonyms]
    B --> C[Group near-duplicates<br/>one T-shirt in 10 colours = 1 request]
    C --> D1[Semantic search<br/>bge-m3, top-150]
    C --> D2[Lexical search<br/>char TF-IDF, top-150]
    D1 --> E[RRF + category boost<br/>− medical penalty → 50]
    D2 --> E
    E --> F[Reranker bge-reranker-v2-m3 → 10]
    F --> G[Qwen2.5-7B picks a number out of 10<br/>or 0 — nothing fits]
    G --> H{Matches reranker?}
    H -- yes --> P{Medicine?}
    H -- no --> I[Second model Qwen3-8B]
    I --> J{Agrees?}
    J -- yes --> P
    J -- no --> K[API judges<br/>Gemini · Groq · Mistral]
    K --> L{≥ 2 votes from different<br/>model families?}
    L -- yes --> P
    L -- no --> M[👤 Moderator<br/>class + 2 alternatives + model opinions]
    P -- no --> DB[(✅ Database)]
    P -- yes --> M
```

Detailed diagram (draw.io, in Russian): [docs/pipeline.drawio](docs/pipeline.drawio)

## How it works

### 1 · Groups instead of items — [`01_prepare.py`](pipeline/01_prepare.py)
Sellers list the same product dozens of times: colours, SKUs, models. The group key is normalised text with colours and SKUs removed; size, gender and age stay because they change the class. One decision per group means roughly **half as many model calls**.

### 2 · Hybrid candidate retrieval — [`02_retrieve.py`](pipeline/02_retrieve.py)
- **Semantic** — `BAAI/bge-m3` embeddings know that "hoodie" ≈ "sweatshirt".
- **Lexical** — TF-IDF on character 3–5-grams catches exact terms, typos and word forms.
- **Reciprocal Rank Fusion** — classes found by both searches rise to the top.
- **Category boost** — classes from the 3 nearest categories (category centroids) get +50%.
- **Medical penalty** — a quarter of the taxonomy is medical and flooded results for everyday goods; for non-medical items those classes are scaled by 0.35.
- **Synonym dictionary** — built by analysing misses: sellers write "longsleeve", the taxonomy says "T-shirts".

### 3 · Reranker — [`03_rerank.py`](pipeline/03_rerank.py)
Cross-encoder `BAAI/bge-reranker-v2-m3` scores the item against each of the 50 candidates and keeps 10. Class labels are tokenised once, pairs are assembled from cached tokens, batches are sorted by length.

### 4 · LLM choice — [`04_llm_select.py`](pipeline/04_llm_select.py)
`Qwen2.5-7B-Instruct-AWQ` on vLLM sees the item and 10 numbered options and answers with three numbers. `max_tokens=12` plus prefix caching of the shared prompt give hundreds of groups per second on a T4. A second model, `Qwen3-8B`, runs only on disputed groups.

### 5 · Judges — [`05_judges.py`](pipeline/05_judges.py)
Gemini, Groq and Mistral on free API tiers review the remaining disputed groups, largest groups first. The script survives daily limits and network drops and resumes where it stopped.

### 6 · Decision — [`06_export.py`](pipeline/06_export.py)

| Confirmation | Example | To database? |
|---|---|:---:|
| A different method | choice matches the reranker | ✅ |
| A different model | Qwen3-8B picked the same | ✅ |
| Two judges from **different** families | Gemini + Mistral | ✅ |
| One judge, or two from the same family | Gemini + Gemini | 👤 |
| Medicine | tablets, syrups with dosage | 👤 |

Models from one family make the same mistakes, so their agreement adds little. Measured on samples: one weak vote ≈ **20%** errors, two votes from different families ≈ **10%**.

## Lessons learned

1. **Let the model choose, not generate.** A number from a list can never be a non-existent code, and quality depends on retrieval, which can be measured on its own.
2. **Trust agreement between independent methods, not model confidence.** The first version filtered by the model's self-reported `confidence ≥ 90`; the final one accepts only what another method or model confirmed.
3. **"Nothing fits" is often wrong.** In about half of those answers a suitable class was in the list, so they go to the judges too.
4. **Validate by data, not by file names.** A chunk can be written partially — check the row count against the expected range.
5. **Free compute is enough for millions of items** if work is split into resumable chunks: Kaggle works from the top, Colab from the bottom, judges run in the background.

## Running it

```bash
pip install -r requirements.txt
cp .env.example .env              # API keys for the judges (optional)
```

Put into `data/`:
- `products.csv` — columns `id`, `name`, `attributes_dict` (see [examples/products_sample.csv](examples/products_sample.csv));
- `oktru.xlsx` — the OKTRU classifier export, sheet «Товары» with category / group / class / kind names, «Код ОКТРУ вида», «ID вида».

```bash
python pipeline/01_prepare.py data/products.csv      # CPU
python pipeline/02_retrieve.py                       # GPU
python pipeline/03_rerank.py                         # GPU
python pipeline/04_llm_select.py --mode main         # GPU, vLLM
python pipeline/04_llm_select.py --mode second --model Qwen/Qwen3-8B-AWQ
python pipeline/05_judges.py                         # API
python pipeline/06_export.py                         # CPU
```

With two GPUs, steps 3–4 run one shard per card: `CUDA_VISIBLE_DEVICES=k python ... --shard k --nshards 2`.
Throughput on Kaggle 2×T4: about 1 GPU-hour per 10,000 groups.

<sub>The code is a cleaned-up version of the working scripts: data paths and keys removed, stages split into files. Prompts and code comments are in Russian, matching the taxonomy language.</sub>

## Stack
`Python` · `pandas` · `pyarrow` · `scikit-learn` · `sentence-transformers` · `PyTorch` · `transformers` · `vLLM` · `Kaggle / Colab GPU` · `Gemini / Groq / Mistral API`

## License
[MIT](LICENSE)
