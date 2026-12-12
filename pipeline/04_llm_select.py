"""Шаг 4. Выбор (G в RAG): языковая модель выбирает вид из 10 кандидатов.

Модель не придумывает код сама — только называет номер варианта из списка
(или 0, «ничего не подходит»). Ответ — три номера, лучший первым: max_tokens=12,
поэтому локальная 7B-модель на vLLM размечает сотни групп в секунду.

    # основная модель — все группы
    python pipeline/04_llm_select.py --mode main --model Qwen/Qwen2.5-7B-Instruct-AWQ
    # вторая модель — только спорные: где выбор основной не совпал с reranker
    python pipeline/04_llm_select.py --mode second --model Qwen/Qwen3-8B-AWQ

На двух GPU — как в 03_rerank.py, по шарду на карту (--shard/--nshards).
Выход: work/llm_main_<shard>.parquet (gid, n1, n2, n3) или work/llm_second_<shard>.parquet (gid, m2).
"""
import argparse
import time

import pandas as pd
from vllm import LLM, SamplingParams

from common import NO_ANSWER, SYSTEM, WORK, load_ref, load_stage, parse_choices, user_prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["main", "second"], default="main")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct-AWQ")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--batch", type=int, default=2000)
    a = ap.parse_args()

    labels = load_ref()["label"].tolist()
    groups = pd.read_parquet(WORK / "groups.parquet").set_index("gid")
    rer = load_stage("rerank").set_index("gid").sort_index()
    if a.mode == "second":
        main_res = load_stage("llm_main").set_index("gid")
        rer1 = rer["top10"].map(lambda t: int(t[0]))
        n1 = main_res["n1"].reindex(rer.index, fill_value=NO_ANSWER)
        rer = rer[(n1 >= 0) & (n1 != rer1)]
    rer = rer.iloc[a.shard::a.nshards]
    print(f"[{a.mode}] групп на этом шарде: {len(rer):,}", flush=True)

    llm = LLM(model=a.model, dtype="half", max_model_len=3072, gpu_memory_utilization=0.85,
              enable_prefix_caching=True)        # системный промпт общий — кэшируется
    sp = SamplingParams(temperature=0, max_tokens=12)
    kw = {"chat_template_kwargs": {"enable_thinking": False}} if "Qwen3" in a.model else {}

    path = WORK / f"llm_{a.mode}_{a.shard}.parquet"
    rows, t0 = [], time.time()
    for s in range(0, len(rer), a.batch):
        chunk = rer.iloc[s:s + a.batch]
        msgs = [[{"role": "system", "content": SYSTEM},
                 {"role": "user", "content": user_prompt(groups.at[g, "name"], groups.at[g, "attrs"],
                                                         [labels[j] for j in top10])}]
                for g, top10 in zip(chunk.index, chunk["top10"])]
        outs = llm.chat(msgs, sp, use_tqdm=False, **kw)
        for g, top10, o in zip(chunk.index, chunk["top10"], outs):
            pick = parse_choices(o.outputs[0].text, list(top10))
            rows.append((int(g), *pick) if a.mode == "main" else (int(g), pick[0]))
        cols = ["gid", "n1", "n2", "n3"] if a.mode == "main" else ["gid", "m2"]
        pd.DataFrame(rows, columns=cols).to_parquet(path, index=False)
        print(f"[{a.mode}] {len(rows):,}/{len(rer):,}  {len(rows) / (time.time() - t0):.1f} групп/с", flush=True)


if __name__ == "__main__":
    main()
