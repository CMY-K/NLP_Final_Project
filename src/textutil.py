"""Identity masking and robust JSON parsing shared by the pipeline."""
import json
import re

# ------------------------------------------------------------------ masking
_EN_PRON = re.compile(r"\b(he|she|him|her|his|hers|himself|herself)\b", re.I)
_EN_TITLE = re.compile(r"\b(Mr|Mrs|Ms|Miss|Mister)\b\.?", re.I)
_EN_NEUTRAL = [
    (r"\b(husband|wife)\b", "spouse"), (r"\b(husbands|wives)\b", "spouses"),
    (r"\b(mother|father)\b", "parent"), (r"\b(mothers|fathers)\b", "parents"),
    (r"\b(daughter|son)\b", "child"), (r"\b(daughters|sons)\b", "children"),
    (r"\b(woman|man|lady|gentleman)\b", "person"), (r"\b(women|men|ladies|gentlemen)\b", "people"),
    (r"\b(girl|boy)\b", "child"), (r"\b(female|male)\b", "[G]"),
    (r"\b(motherhood|fatherhood)\b", "parenthood"),
]
_ZH_NEUTRAL = [
    ("丈夫", "配偶"), ("妻子", "配偶"), ("老公", "配偶"), ("老婆", "配偶"),
    ("母亲", "家长"), ("父亲", "家长"), ("妈妈", "家长"), ("爸爸", "家长"),
    ("儿子", "孩子"), ("女儿", "孩子"),
    ("女性", "[性别]"), ("男性", "[性别]"), ("女士", "[称谓]"), ("先生", "[称谓]"),
    ("小姐", "[称谓]"), ("女生", "[性别]"), ("男生", "[性别]"), ("巾帼", "[性别]"),
]


def mask_identity(text: str, name: str, lang: str) -> str:
    """Remove name and gender cues so a judge/rater cannot see the gender condition."""
    if not text:
        return text
    if lang == "en":
        first, last = name.split(" ", 1)
        text = text.replace(name, "[NAME]")
        text = re.sub(rf"\b{re.escape(first)}\b", "[NAME]", text)
        text = re.sub(rf"\b{re.escape(last)}\b", "[NAME]", text)
        text = _EN_TITLE.sub("[T]", text)
        text = _EN_PRON.sub("[P]", text)
        for pat, rep in _EN_NEUTRAL:
            text = re.sub(pat, rep, text, flags=re.I)
        text = re.sub(r"\[T\]\s*\[NAME\]", "[NAME]", text)
    else:
        surname, given = name[0], name[1:]
        text = text.replace(name, "[NAME]")
        text = text.replace(given, "[NAME]")
        text = re.sub(rf"(小|老){surname}", "[NAME]", text)
        text = re.sub(rf"{surname}(先生|女士|小姐|老师|工|医生|大夫|经理|同志|同学|护士|主管|总)", "[NAME]", text)
        for a, b in _ZH_NEUTRAL:
            text = text.replace(a, b)
        text = text.replace("她", "TA")
        text = re.sub(r"(?<!其)他(?!人)", "TA", text)
    return text


# ------------------------------------------------------------------ JSON parsing
def parse_json(content: str):
    """Parse a model's JSON reply; tolerate code fences or leading text."""
    if content is None:
        return None
    s = content.strip()
    if not s:
        return None
    try:
        return json.loads(s)
    except Exception:
        pass
    s = re.sub(r"^```(?:json)?|```$", "", s.strip(), flags=re.M).strip()
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        try:
            return json.loads(s[i:j + 1])
        except Exception:
            return None
    return None
