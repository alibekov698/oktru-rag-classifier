"""Общие части пайплайна: пути, подготовка текста товара, справочник, промпт."""
import json
import os
import re
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.getenv("OKTRU_DATA", ROOT / "data"))
WORK = Path(os.getenv("OKTRU_WORK", ROOT / "work"))
REF_XLSX = Path(os.getenv("OKTRU_REF", DATA / "oktru.xlsx"))

# коды ответа: >=0 — индекс вида в справочнике
NO_ANSWER = -1   # модель не ответила / ответ не разобран
LLM_NONE = -3    # модель сказала «ничего не подходит»

# ------------------------------------------------------------------ текст товара
# сокращения продавцов → полные слова
ABBR = {
    r"\bд/кош\w*": "для кошек", r"\bд/соб\w*": "для собак", r"\bд/дет\w*": "для детей",
    r"\bкош\.": "кошек", r"\bсоб\.": "собак", r"\bстерил\w*": "стерилизованных",
    r"\bмуж\b|\bмужск\.": "мужской", r"\bжен\b|\bженск\.": "женский",
    r"\bмал\b": "мальчиковый", r"\bдев\b": "девичий", r"\bдет\b|\bдетск\.": "детский",
    r"\bподр\b": "подростковый", r"\bкомн\w*": "комнатный", r"\bн/ж\b": "нержавеющий",
    r"\bх/б\b": "хлопчатобумажный", r"\bэл\.": "электрический", r"\bавт\.": "автомобильный",
}
ABBR_RE = [(re.compile(k, re.I), v) for k, v in ABBR.items()]

# товар говорит одним словом, справочник — другим. Словарь собран из разбора товаров,
# для которых модель не нашла вид, и сопоставлен с реальными видами справочника.
SYN = {
    r"\bхуди\b|\bсвитшот\w*|\bолимпийк\w*|\bтолстовк\w*": "худи свитшот футболки и толстовки",
    r"\bполо\b": "поло футболка",
    r"\bлонгслив\w*": "лонгслив лонгсливы футболка",
    r"\bтоп\b|\bтопик\w*": "топ топы футболка майка",
    r"\bмайка\b|\bмайки\b": "майка футболка топы",
    r"\bкофт\w*": "кофта джемперы кардиганы",
    r"\bсвитер\w*|\bпуловер\w*": "свитеры и пуловеры",
    r"\bблузк\w*|\bблузон\w*": "блузы женские блузка рубашка",
    r"\bтуник\w*": "туника блузы женские платья",
    r"\bбомбер\w*|\bветровк\w*|\bанорак\w*|\bпарк[аи]\b": "куртки верхняя одежда",
    r"\bжилетк\w*": "жилеты",
    r"\bлегинсы\b|\bлеггинсы\b|\bлосины\b|\bкапри\b": "трико лосины леггинсы брюки",
    r"\bштан\w*|\bштанишк\w*": "брюки штаны",
    r"\bджинс\w*": "джинсы брюки",
    r"\bтрус\w*|\bслип\w*|\bбоксер\w*": "трусы нижнее бельё",
    r"\bноск[иа]\b|\bподноск\w*": "носки носочно-чулочные изделия",
    r"\bколготк\w*|\bчулк\w*": "колготки чулки носочно-чулочные изделия",
    r"\bкепк\w*|\bбейсболк\w*": "шапки и кепки бейсболки головные уборы",
    r"\bшапк\w*|\bбини\b": "шапки и кепки головные уборы",
    r"\bпижам\w*|\bночнушк\w*": "пижама одежда для сна ночнушки",
    r"\bкпб\b|\bпостельное бель\w*": "комплект постельного белья принадлежности постельные",
    r"\bмормышк\w*": "мормышка блесны приманки и снасти рыболовные",
    r"\bвнутренний блок\b": "внутренний блок кондиционера сплит-система",
    r"\bнаружный блок\b|\bвнешний блок\b": "наружный блок кондиционера сплит-система",
    r"\bчехол\w*": "чехол футляр",
}
SYN_RE = [(re.compile(k, re.I), v) for k, v in SYN.items()]

# медицинских видов в справочнике около четверти, и они забивали поиск обычным товарам
MED_VID = re.compile(r"медицин|хирург|пациент|эндоскоп|катетер|имплант|стомат|офтальм|протез|"
                     r"инъекц|шприц|стерилиз|реаним|диализ|рентген|ультразвук|томограф|"
                     r"лаборатор|диагностич|терапевт|ортопед|инфузи|внутрисосуд|донор", re.I)
MED_ITEM = re.compile(r"медицин|хирург|стомат|ортопед|шприц|катетер|бинт|пластыр|ингалят|"
                      r"тонометр|глюкометр|небулайзер|ортез|бандаж|костыл", re.I)


def expand_abbr(s):
    for rx, rep in ABBR_RE:
        s = rx.sub(rep, s)
    return s


def expand_syn(s):
    for rx, rep in SYN_RE:
        s = rx.sub(rep, s)
    return s


def attrs_text(raw, limit=15):
    """JSON характеристик → «Имя: значение, ...». Пустые и да/нет отбрасываются."""
    if not isinstance(raw, str) or not raw.strip():
        return ""
    try:
        d = json.loads(raw)
    except (json.JSONDecodeError, TypeError):
        return ""
    out = []
    for v in (d.values() if isinstance(d, dict) else []):
        if not isinstance(v, dict):
            continue
        n = str(v.get("name", {}).get("ru", "")).strip()
        val = str(v.get("value", {}).get("ru", "")).strip()
        if n and val and val.lower() not in {"да", "нет", "есть", "-", "0", "1"}:
            out.append(f"{n}: {val}")
    return ", ".join(out[:limit])


def item_text(name, attrs):
    return (f"{name}. {attrs}" if attrs else name).strip()


def search_text(name, attrs):
    """Текст для поиска кандидатов: сокращения раскрыты, синонимы добавлены."""
    return expand_syn(expand_abbr(item_text(name, attrs)))


# Ключ группы: убираем артикулы и цвета; размеры, пол и возраст остаются в ключе.
COLORS = re.compile(r"черн\w*|бел\w*|красн\w*|син\w*|сер\w*|зелен\w*|бежев\w*|розов\w*|коричн\w*|"
                    r"голуб\w*|фиолет\w*|желт\w*|оранж\w*|бордов\w*|хаки|мультиколор|цвет\w*")
ART = re.compile(r"арт\.?\s*[\w-]+|модель:?\s*[\w-]+")
MIXED = re.compile(r"\b(?=\w*[a-zа-я])(?=\w*\d)[\w-]+\b")   # токены из букв и цифр = артикулы


def group_key(name, attrs):
    s = expand_abbr(item_text(name, attrs)).lower()
    s = ART.sub("", s)
    s = MIXED.sub("", s)
    s = COLORS.sub("", s)
    s = re.sub(r"[^\w\s.,]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


# ------------------------------------------------------------------ справочник
def load_ref(path=REF_XLSX):
    """Справочник ОКТРУ, лист «Товары». Порядок строк = индекс вида во всём пайплайне."""
    ren = {"Наименование категории": "cat", "Наименование группы": "grp", "Наименование класса": "cls",
           "Наименование вида": "vid", "Код ОКТРУ вида": "code", "ID вида": "vid_id"}
    ref = pd.read_excel(path, sheet_name="Товары", dtype=str).rename(columns=ren)
    ref = ref[["vid_id", "code", "cat", "grp", "cls", "vid"]].fillna("")
    ref = ref.drop_duplicates("code").reset_index(drop=True)

    def join(cols):
        return (ref[list(cols)].agg(" > ".join, axis=1)
                .str.replace(r"( > )+", " > ", regex=True).str.strip(" >"))

    ref["label"] = join(("grp", "cls", "vid"))            # так кандидат показывается модели
    ref["path"] = join(("cat", "grp", "cls", "vid"))      # так — модератору
    # документ для поиска: вид повторён дважды, чтобы он весил больше родительских уровней
    ref["doc"] = ref["vid"] + ". " + ref["vid"] + ". " + ref["cls"] + ". " + ref["grp"] + ". " + ref["cat"]
    return ref


# ------------------------------------------------------------------ промпт
SYSTEM = ("Ты — эксперт по классификации товаров по справочнику ОКТРУ Казахстана.\n"
          "Выбирай ТОЛЬКО из пронумерованного списка. Классифицируй по сути товара, а не по совпадению слов.\n"
          "Бытовой матрас — мебель, не медизделие. Праздничная маска — карнавал, не медицина.\n"
          "Учитывай пол, возраст, размер (детские размеры 16–35 → детская обувь).\n"
          "Ответ: только номера трёх лучших вариантов через запятую, лучший первым. "
          "Если ничего не подходит — 0.")


def user_prompt(name, attrs, labels):
    lst = "\n".join(f"{i + 1}. {lab}" for i, lab in enumerate(labels))
    return (f"ТОВАР: {str(name)[:300]}\nХАРАКТЕРИСТИКИ: {(attrs or 'не указаны')[:700]}"
            f"\n\nВАРИАНТЫ:\n{lst}\n\nОтвет:")


def parse_choices(text, cands, k=3):
    """«3, 1, 7» → индексы видов. 0 → LLM_NONE, мусор → NO_ANSWER."""
    nums = [int(v) for v in re.findall(r"\d+", (text or "").split("</think>")[-1])[:k]]
    out = [cands[v - 1] if 1 <= v <= len(cands) else (LLM_NONE if v == 0 else NO_ANSWER) for v in nums]
    return out + [NO_ANSWER] * (k - len(out))


# ------------------------------------------------------------------ результаты GPU-этапов
def load_stage(prefix):
    files = sorted(WORK.glob(f"{prefix}_*.parquet"))
    return pd.concat([pd.read_parquet(f) for f in files]).drop_duplicates("gid") if files else None


def load_results():
    """gid, top10 (reranker), n1..n3 (основная модель), m2 (вторая модель)."""
    rer, main = load_stage("rerank"), load_stage("llm_main")
    assert rer is not None and main is not None, "сначала 03_rerank.py и 04_llm_select.py --mode main"
    res = rer.merge(main, on="gid")
    second = load_stage("llm_second")
    res = res.merge(second, on="gid", how="left") if second is not None else res.assign(m2=NO_ANSWER)
    res["m2"] = res["m2"].fillna(NO_ANSWER).astype(int)
    res["rer1"] = res["top10"].map(lambda t: int(t[0]))
    return res
