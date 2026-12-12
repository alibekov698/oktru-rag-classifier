"""Шаг 1. Товары → группы почти одинаковых товаров.

Та же футболка в десяти цветах и с разными артикулами — одна группа: дальше всё
решается один раз на группу, а ответ раздаётся всем её товарам.

    python pipeline/01_prepare.py data/products.csv

Вход: CSV с колонками id, name, attributes_dict (JSON характеристик).
Выход: work/items.parquet (id → gid), work/groups.parquet (по строке на группу).
"""
import argparse

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from common import WORK, attrs_text, group_key, search_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("products", help="CSV: id, name, attributes_dict")
    ap.add_argument("--chunk", type=int, default=100_000)
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)

    key2gid, reps, writer, n = {}, [], None, 0
    for ch in pd.read_csv(a.products, usecols=["id", "name", "attributes_dict"], chunksize=a.chunk):
        names = ch["name"].fillna("").astype(str).tolist()
        attrs = ch["attributes_dict"].map(attrs_text).tolist()
        gids = np.empty(len(ch), dtype="int32")
        for i, (nm, at) in enumerate(zip(names, attrs)):
            k = group_key(nm, at)
            g = key2gid.get(k)
            if g is None:
                g = key2gid[k] = len(reps)
                reps.append((g, nm, at, search_text(nm, at)))
            gids[i] = g
        tbl = pa.table({"id": pa.array(ch["id"].astype(str).tolist(), pa.string()),
                        "name": pa.array(names, pa.string()),
                        "gid": pa.array(gids, pa.int32())})
        writer = writer or pq.ParquetWriter(WORK / "items.parquet", tbl.schema)
        writer.write_table(tbl)
        n += len(ch)
        print(f"товаров {n:,} | групп {len(reps):,}", flush=True)
    if writer:
        writer.close()

    pd.DataFrame(reps, columns=["gid", "name", "attrs", "search_text"]).to_parquet(WORK / "groups.parquet", index=False)
    print(f"готово: {n:,} товаров → {len(reps):,} групп ({len(reps) / max(n, 1):.1%} запросов к моделям)")


if __name__ == "__main__":
    main()
