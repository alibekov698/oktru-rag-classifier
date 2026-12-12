"""Шаг 5. Судьи: внешние модели через бесплатные API разбирают спорные группы.

Спорная группа — выбор основной модели не подтвердили ни reranker, ни вторая модель,
либо основная модель сказала «ничего не подходит» (замер: в половине таких случаев
подходящий вид в списке всё же был).

Каждый судья видит те же 10 вариантов и называет свой номер. Группы идут от самых
массовых: одна группа закрывает сразу много товаров. Дневные лимиты и обрывы сети
переживаются: ответы дописываются в work/judge_<имя>.jsonl, при перезапуске
разобранное пропускается.

Ключи берутся из переменных окружения (см. .env.example); судья без ключа пропускается.

    python pipeline/05_judges.py                 # все судьи, у которых есть ключ
    python pipeline/05_judges.py gemini,groq     # только часть
"""
import json
import os
import sys
import threading
import time

import pandas as pd
import requests

from common import LLM_NONE, SYSTEM, WORK, load_ref, load_results, parse_choices, user_prompt

GEMINI_KEY = os.getenv("GEMINI_API_KEY")
GROQ_KEY = os.getenv("GROQ_API_KEY")
MISTRAL_KEY = os.getenv("MISTRAL_API_KEY")


def ask_openai_compatible(url, key):
    def ask(model, system, user):
        r = requests.post(url, headers={"Authorization": "Bearer " + key}, timeout=90,
                          json={"model": model, "temperature": 0, "max_tokens": 400,
                                "messages": [{"role": "system", "content": system},
                                             {"role": "user", "content": user}]})
        r.raise_for_status()
        m = r.json()["choices"][0]["message"]
        return (m.get("content") or m.get("reasoning") or "").strip()
    return ask


def ask_gemini(model, system, user):
    r = requests.post(f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                      headers={"x-goog-api-key": GEMINI_KEY}, timeout=90,
                      json={"system_instruction": {"parts": [{"text": system}]},
                            "contents": [{"parts": [{"text": user}]}],
                            "generationConfig": {"temperature": 0, "maxOutputTokens": 400}})
    r.raise_for_status()
    return " ".join(p.get("text", "") for p in r.json()["candidates"][0]["content"].get("parts", []))


# имя, функция, модель, запросов в минуту (бесплатные лимиты), нужный ключ
JUDGES = [
    ("gemini", ask_gemini, "gemini-flash-lite-latest", 13, GEMINI_KEY),
    ("groq", ask_openai_compatible("https://api.groq.com/openai/v1/chat/completions", GROQ_KEY or ""),
     "openai/gpt-oss-120b", 8, GROQ_KEY),
    ("mistral", ask_openai_compatible("https://api.mistral.ai/v1/chat/completions", MISTRAL_KEY or ""),
     "ministral-8b-latest", 60, MISTRAL_KEY),
]


def limiter(rpm):
    lock, nxt = threading.Lock(), [0.0]

    def wait():
        with lock:
            now = time.time()
            w = nxt[0] - now
            nxt[0] = max(now, nxt[0]) + 60.0 / rpm
        if w > 0:
            time.sleep(w)
    return wait


def worker(tag, fn, model, rpm, tasks):
    path = WORK / f"judge_{tag}.jsonl"
    done = set()
    if path.exists():
        for line in open(path, encoding="utf-8"):
            try:
                done.add(json.loads(line)["gid"])
            except (json.JSONDecodeError, KeyError):
                pass
    todo = [t for t in tasks if t[0] not in done]
    print(f"[{tag}] уже разобрано {len(done):,}, в очереди {len(todo):,}", flush=True)
    wait, ok = limiter(rpm), 0
    with open(path, "a", encoding="utf-8") as f:
        for gid, user, top10 in todo:
            txt = ""
            for attempt in range(1, 201):
                try:
                    wait()
                    txt = fn(model, SYSTEM, user)
                    break
                except Exception as e:                       # noqa: BLE001 — сеть/лимиты: ждём и повторяем
                    if "429" in str(e):                      # сначала минутный лимит, потом дневной
                        time.sleep(20 if attempt <= 5 else (60 if attempt <= 12 else 600))
                    else:
                        time.sleep(min(2 ** min(attempt, 6) * 5, 120))
            if not txt:
                continue                                     # не вышло — попадёт в следующий запуск
            f.write(json.dumps({"gid": int(gid), "n1": int(parse_choices(txt, top10, k=1)[0])}) + "\n")
            f.flush()
            ok += 1
            if ok % 100 == 0:
                print(f"[{tag}] {ok:,}/{len(todo):,}", flush=True)
    print(f"[{tag}] завершено: {ok:,}", flush=True)


def main():
    only = sys.argv[1].split(",") if len(sys.argv) > 1 else None
    labels = load_ref()["label"].tolist()
    res = load_results()
    sporn = res[((res.n1 >= 0) & (res.n1 != res.rer1) & (res.n1 != res.m2)) | (res.n1 == LLM_NONE)]
    size = pd.read_parquet(WORK / "items.parquet", columns=["gid"])["gid"].value_counts()
    sporn = sporn.assign(n=sporn.gid.map(size).fillna(1)).sort_values("n", ascending=False)
    print(f"спорных групп: {len(sporn):,} (товаров в них: {int(sporn.n.sum()):,})", flush=True)

    groups = pd.read_parquet(WORK / "groups.parquet").set_index("gid")
    tasks = [(g, user_prompt(groups.at[g, "name"], groups.at[g, "attrs"], [labels[j] for j in t]), list(t))
             for g, t in zip(sporn.gid, sporn.top10)]

    jobs = [j for j in JUDGES if j[4] and (only is None or j[0] in only)]
    if not jobs:
        sys.exit("нет ни одного ключа API — см. .env.example")
    threads = [threading.Thread(target=worker, args=(t, fn, m, rpm, tasks)) for t, fn, m, rpm, _ in jobs]
    for th in threads:
        th.start()
    for th in threads:
        th.join()


if __name__ == "__main__":
    main()
