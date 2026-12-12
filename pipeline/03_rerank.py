"""Шаг 3. Reranker: 50 кандидатов → 10.

Cross-encoder BAAI/bge-reranker-v2-m3 читает товар и вид вместе и оценивает пару.
Его №1 — «выбор reranker»: независимое от языковой модели мнение, которое потом
служит самым сильным подтверждением.

Ускорение: подписи видов токенизируются один раз, пары склеиваются из готовых
токенов, батчи сортируются по длине. На двух T4 запускается по шарду на карту:

    CUDA_VISIBLE_DEVICES=0 python pipeline/03_rerank.py --shard 0 --nshards 2 &
    CUDA_VISIBLE_DEVICES=1 python pipeline/03_rerank.py --shard 1 --nshards 2

Выход: work/rerank_<shard>.parquet — gid, top10, score10.
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import WORK, item_text, load_ref

MODEL = "BAAI/bge-reranker-v2-m3"
QMAX, LMAX, MAXLEN, BS, ITEMS, KEEP = 128, 64, 192, 384, 64, 10


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()

    labels = load_ref()["label"].tolist()
    groups = pd.read_parquet(WORK / "groups.parquet")
    cands = np.load(WORK / "cands.npy", mmap_mode="r")
    part = groups.iloc[a.shard::a.nshards]

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
    pad, cls, sep = tok.pad_token_id, tok.cls_token_id, tok.sep_token_id

    need = sorted({int(j) for g in part["gid"] for j in cands[g] if j >= 0})
    lab_ids = dict(zip(need, tok([labels[j] for j in need], add_special_tokens=False,
                                 truncation=True, max_length=LMAX)["input_ids"]))

    @torch.inference_mode()
    def score(seqs):
        out = np.empty(len(seqs), "float32")
        order = np.argsort([len(x) for x in seqs])
        for s in range(0, len(seqs), BS):
            idx = order[s:s + BS]
            L = max(len(seqs[i]) for i in idx)
            ids = torch.full((len(idx), L), pad, dtype=torch.long)
            att = torch.zeros((len(idx), L), dtype=torch.long)
            for r, i in enumerate(idx):
                ids[r, :len(seqs[i])] = torch.tensor(seqs[i])
                att[r, :len(seqs[i])] = 1
            out[idx] = model(input_ids=ids.cuda(), attention_mask=att.cuda()).logits[:, 0].float().cpu().numpy()
        return out

    path = WORK / f"rerank_{a.shard}.parquet"
    rows, t0 = [], time.time()
    for s in range(0, len(part), ITEMS):
        chunk = part.iloc[s:s + ITEMS]
        qs = tok([item_text(n, at)[:600] for n, at in zip(chunk["name"], chunk["attrs"])],
                 add_special_tokens=False, truncation=True, max_length=QMAX)["input_ids"]
        seqs, owner, cl = [], [], []
        for k, (g, q) in enumerate(zip(chunk["gid"], qs)):
            c = [int(j) for j in cands[g] if j >= 0]
            cl.append(c)
            for j in c:
                seqs.append(([cls] + q + [sep, sep] + lab_ids[j] + [sep])[:MAXLEN])
                owner.append(k)
        sc, owner = score(seqs), np.array(owner)
        for k, g in enumerate(chunk["gid"]):
            v = sc[owner == k]
            o = np.argsort(-v)[:KEEP]
            rows.append((int(g), [cl[k][x] for x in o], [round(float(v[x]), 3) for x in o]))
        if len(rows) % 5000 < ITEMS or s + ITEMS >= len(part):
            pd.DataFrame(rows, columns=["gid", "top10", "score10"]).to_parquet(path, index=False)
            print(f"shard {a.shard}: {len(rows):,}/{len(part):,}  {len(rows) / (time.time() - t0):.1f} групп/с", flush=True)


if __name__ == "__main__":
    main()
