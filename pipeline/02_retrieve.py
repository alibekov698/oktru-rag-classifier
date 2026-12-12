"""Шаг 2. Поиск кандидатов (R в RAG): из ~99 000 видов ОКТРУ — 50 на группу.

Два поиска и слияние:
  * по смыслу — эмбеддинги BAAI/bge-m3 («худи» ≈ «толстовка»), top-150;
  * по словам — TF-IDF на символьных n-граммах, устойчив к опечаткам и формам слов, top-150;
  * Reciprocal Rank Fusion: наверх уходят виды, которые нашли оба поиска;
  * буст видам из 3 ближайших категорий (центроиды категорий в том же пространстве);
  * штраф медицинским видам, если сам товар не медицинский.

Нужен GPU (на Kaggle T4 — около 1,5 ч на 2 млн товаров). Прогресс сохраняется,
после обрыва сессии запуск продолжается с места.

    python pipeline/02_retrieve.py

Выход: work/cands.npy — (число групп × 50) индексов видов, -1 = пусто.
"""
import json
import os

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from common import MED_ITEM, MED_VID, WORK, load_ref

TOP_K, SEM_K, LEX_K, RRF_K = 50, 150, 150, 60
TOP_CATS, CAT_BOOST, MED_PENALTY = 3, 0.5, 0.35
EMB_BATCH, BATCH, SAVE_EVERY = 64, 2000, 20
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    ref = load_ref()
    groups = pd.read_parquet(WORK / "groups.parquet")
    texts = groups["search_text"].tolist()

    model = SentenceTransformer("BAAI/bge-m3", device=DEVICE)
    model.max_seq_length = 512           # у отдельных товаров характеристики на тысячи слов

    # индексы справочника — считаются один раз
    emb_path = WORK / "ref_emb_bge-m3.npy"
    if not emb_path.exists():
        e = model.encode(ref["doc"].tolist(), batch_size=256, normalize_embeddings=True, show_progress_bar=True)
        np.save(emb_path, np.asarray(e, dtype="float32"))
    vid_emb = np.load(emb_path)
    assert len(vid_emb) == len(ref), "эмбеддинги не от этого справочника — удалите ref_emb_bge-m3.npy"
    vid_emb_t = torch.tensor(vid_emb, device=DEVICE)

    cat_id = ref["cat"].astype("category").cat.codes.to_numpy()
    cent = np.stack([vid_emb[cat_id == c].mean(axis=0) for c in range(cat_id.max() + 1)])
    cent /= np.linalg.norm(cent, axis=1, keepdims=True) + 1e-9
    cent_t = torch.tensor(cent, device=DEVICE)
    is_med = np.array([bool(MED_VID.search(d)) for d in ref["doc"]])

    lex = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=400_000, sublinear_tf=True)
    lex_mat = normalize(lex.fit_transform(ref["doc"])).tocsr()

    # продолжение после обрыва
    out_path, state_path = WORK / "cands.npy", WORK / "cands_progress.json"
    if out_path.exists() and state_path.exists():
        cands = np.load(out_path)
        start = json.load(open(state_path))["done_upto"]
    else:
        cands, start = np.full((len(texts), TOP_K), -1, dtype="int32"), 0
    print(f"групп {len(texts):,}, начинаем с {start:,}", flush=True)

    def batch(lo, hi):
        t = texts[lo:hi]
        q = model.encode(t, batch_size=EMB_BATCH, normalize_embeddings=True, convert_to_tensor=True).float()
        sem_top = torch.topk(q @ vid_emb_t.T, SEM_K, dim=1).indices.cpu().numpy()
        top_cats = torch.topk(q @ cent_t.T, TOP_CATS, dim=1).indices.cpu().numpy()
        sim = (normalize(lex.transform(t)) @ lex_mat.T).toarray()
        lex_top = np.argpartition(-sim, LEX_K, axis=1)[:, :LEX_K]

        res = np.full((hi - lo, TOP_K), -1, dtype="int32")
        for i in range(hi - lo):
            sc = {}
            for r, ix in enumerate(sem_top[i]):
                sc[int(ix)] = sc.get(int(ix), 0.0) + 1.0 / (RRF_K + r)
            for r, ix in enumerate(lex_top[i][np.argsort(-sim[i, lex_top[i]])]):
                sc[int(ix)] = sc.get(int(ix), 0.0) + 1.0 / (RRF_K + r)
            good = set(top_cats[i].tolist())
            med_item = bool(MED_ITEM.search(t[i]))
            for ix in sc:
                if cat_id[ix] in good:
                    sc[ix] *= 1.0 + CAT_BOOST
                if is_med[ix] and not med_item:
                    sc[ix] *= MED_PENALTY
            top = sorted(sc, key=sc.get, reverse=True)[:TOP_K]
            res[i, :len(top)] = top
        return res

    for n, lo in enumerate(range(start, len(texts), BATCH), 1):
        hi = min(lo + BATCH, len(texts))
        cands[lo:hi] = batch(lo, hi)
        if n % SAVE_EVERY == 0 or hi == len(texts):
            np.save(out_path, cands)
            json.dump({"done_upto": hi}, open(state_path, "w"))
            print(f"{hi:,}/{len(texts):,} ({hi / len(texts):.1%})", flush=True)
    print("готово:", out_path)


if __name__ == "__main__":
    main()
