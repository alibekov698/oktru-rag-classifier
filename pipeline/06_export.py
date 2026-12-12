"""Шаг 6. Решение: в базу или человеку.

Главное правило — в базу идёт только ответ основной модели, который кто-то
независимо подтвердил:
  * сильное подтверждение: reranker (другой метод, не языковая модель)
    или вторая модель выбрали то же самое — достаточно одного;
  * слабое подтверждение: судья через API. Модели одного семейства ошибаются
    одинаково, поэтому нужно минимум два судьи из РАЗНЫХ семейств.
    Замер на выборках: один слабый голос ≈ 20% ошибок, два разных ≈ 10%.
  * лекарства в базу не идут вообще: поиск путает их с тарой и бытовой химией.

Если основная модель сказала «ничего не подходит», но два независимых источника
(хотя бы один — языковая модель) сошлись на одном виде, он предлагается модератору.

Всё, что не прошло, уходит модератору в Excel: предложенный вид, два запасных,
мнения всех моделей и причина, почему это не попало в базу.

    python pipeline/06_export.py

Выход: work/export/to_db_*.csv и work/export/moderation_*.xlsx.
"""
import json

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from common import LLM_NONE, NO_ANSWER, WORK, load_ref, load_results

DB_ROWS, MOD_ROWS = 50_000, 100_000
STRONG = {"reranker", "second_model"}
FAMILY = {"gemini": "gemini", "groq": "groq", "mistral": "mistral"}   # судья → семейство моделей

PHARMA_FORM = (r"(?:таб\.|табл\.|таблетк|капс\.|капсул|ампул|суспензи|сироп|мазь|суппозитор|лиофилизат|"
               r"раствор для (?:инъекц|инфузий)|капли (?:глазн|ушн|назальн)|спрей назальн)")
PHARMA_DOSE = r"(?:\d+\s?(?:мг|мкг|ме|ед)|№\s?\d+|n\d{1,3}|\d+\s?мл)"
PHARMA_EXCL = r"(?:кофе|посудомоеч|для стирк|унитаз|бассейн|чистящ|отбеливат|шоколад|конфет|чай|игрушк)"


def load_judges():
    """gid → {судья: индекс вида}."""
    op = {}
    for f in sorted(WORK.glob("judge_*.jsonl")):
        tag = f.stem.replace("judge_", "")
        for line in open(f, encoding="utf-8"):
            r = json.loads(line)
            if r["n1"] >= 0:
                op.setdefault(r["gid"], {})[tag] = r["n1"]
    return op


def confirmed(who):
    """Хватает ли подтверждений: один сильный источник или два разных семейства слабых."""
    if set(who) & STRONG:
        return True
    return len({FAMILY.get(x, x) for x in who}) >= 2


def vote_when_none(judges, rer1, m2):
    """Основная модель: «ничего не подходит». Ищем вид, на котором сошлись ≥2 источника,
    среди которых есть языковая модель (один reranker не в счёт)."""
    votes = {}
    for m, k in judges.items():
        votes.setdefault(k, []).append(m)
    if m2 >= 0:
        votes.setdefault(m2, []).append("second_model")
    votes.setdefault(rer1, []).append("reranker")
    k, who = max(votes.items(), key=lambda x: len(x[1]))
    return (k, who) if len(who) >= 2 and any(w != "reranker" for w in who) else (LLM_NONE, [])


class Chunked:
    """Пишет таблицу файлами ровно по size строк."""

    def __init__(self, folder, prefix, size, excel):
        self.folder, self.prefix, self.size, self.excel = folder, prefix, size, excel
        self.buf, self.nfiles, self.rows = [], 0, 0

    def add(self, df, final=False):
        if len(df):
            self.buf.append(df)
            self.rows += len(df)
        pending = sum(len(x) for x in self.buf)
        if not pending or (pending < self.size and not final):
            return
        df = pd.concat(self.buf)
        self.buf = []
        cut = len(df) if final else len(df) // self.size * self.size
        for s in range(0, cut, self.size):
            self.nfiles += 1
            f = self.folder / f"{self.prefix}_{self.nfiles:04d}"
            part = df.iloc[s:s + self.size]
            part.to_excel(f"{f}.xlsx", index=False) if self.excel else part.to_csv(f"{f}.csv", index=False)
        if cut < len(df):
            self.buf = [df.iloc[cut:]]


def decide(row, judges):
    """→ (вид, в базу?, причина, кто подтвердил)."""
    k = row.n1
    if row.pharma:
        return (k if k >= 0 else row.rer1), False, "лекарство: нужна проверка", ""
    if k == LLM_NONE:
        v, who = vote_when_none(judges, row.rer1, row.m2)
        if v >= 0:
            return v, False, f"модель: ничего не подходит; источники ({','.join(who)}) предложили вид", ""
        return row.rer1, False, "модель: ничего не подходит", ""
    if k == NO_ANSWER:
        return row.rer1, False, "нет ответа модели", ""
    who = [m for m, v in judges.items() if v == k]
    if k == row.rer1:
        who.append("reranker")
    if k == row.m2:
        who.append("second_model")
    if confirmed(who):
        return k, True, "", ",".join(who)
    reason = f"подтверждение слабое ({','.join(who)})" if who else "выбор никто не подтвердил"
    return k, False, reason, ",".join(who)


def main():
    ref = load_ref()
    VID_ID, CODE, NAME, PATH = (ref[c].to_numpy() for c in ("vid_id", "code", "vid", "path"))
    res = load_results().set_index("gid")
    judges = load_judges()

    out = WORK / "export"
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*"):
        f.unlink()
    db = Chunked(out, "to_db", DB_ROWS, excel=False)
    mod = Chunked(out, "moderation", MOD_ROWS, excel=True)

    def pick(arr, k):
        return arr[k] if k >= 0 else ""

    for b in pq.ParquetFile(WORK / "items.parquet").iter_batches(batch_size=200_000):
        it = b.to_pandas()
        it = it[it["gid"].isin(res.index)]
        if not len(it):
            continue
        it = it.join(res[["n1", "n2", "n3", "m2", "rer1"]], on="gid")
        nm = it["name"].str.lower()
        it["pharma"] = (nm.str.contains(PHARMA_FORM, na=False) & nm.str.contains(PHARMA_DOSE, na=False)
                        & ~nm.str.contains(PHARMA_EXCL, na=False))
        dec = [decide(r, judges.get(r.gid, {})) for r in it.itertuples()]
        it["k"], it["to_db"], it["reason"], it["confirmed_by"] = zip(*dec)

        d = it[it["to_db"]]
        db.add(pd.DataFrame({"id": d["id"], "vid_id": VID_ID[d["k"]], "oktru_code": CODE[d["k"]],
                             "vid": NAME[d["k"]], "confirmed_by": d["confirmed_by"]}))

        m = it[~it["to_db"]]
        mod.add(pd.DataFrame({
            "id": m["id"], "name": m["name"], "reason": m["reason"],
            "proposed_vid_id": VID_ID[m["k"]], "proposed_code": CODE[m["k"]], "proposed_vid": NAME[m["k"]],
            "full_path": PATH[m["k"]],
            "alt2_vid": [pick(NAME, k) for k in m["n2"]], "alt3_vid": [pick(NAME, k) for k in m["n3"]],
            "reranker_choice": [pick(NAME, k) for k in m["rer1"]],
            "second_model_choice": [pick(NAME, k) for k in m["m2"]],
            "judges": [";".join(f"{j}:{NAME[v]}" for j, v in judges.get(g, {}).items()) for g in m["gid"]],
            "decision": "", "moderator_vid_id": "", "comment": ""}))

    db.add(pd.DataFrame(), final=True)
    mod.add(pd.DataFrame(), final=True)
    total = max(db.rows + mod.rows, 1)
    print(f"в базу:      {db.rows:>10,} ({db.rows / total:.1%})")
    print(f"модератору:  {mod.rows:>10,} ({mod.rows / total:.1%})")


if __name__ == "__main__":
    main()
