"""
LLM の判定を、LLM を使わずに点検するための小さな道具。

- quote_in_source : 引用が本当に原文にあるか
- number_patterns / passages_with_same_number : 主張と同じ数字が載った段落を拾う。
  否定する前に、支える資料を必ず読ませるため（76万 → 760,000 / 760K も同じ数字とみなす）
"""
from __future__ import annotations

import re

from factfull.ingest.chunker import Chunk

_MIN_QUOTE = 20  # これより短い引用は、偶然の一致があるので根拠にしない
_UNIT = {
    "千": 1e3, "万": 1e4, "億": 1e8, "兆": 1e12, "k": 1e3,
    "ミリオン": 1e6, "million": 1e6, "ビリオン": 1e9, "billion": 1e9,
}
_NUMBER = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(千|万|億|兆|ミリオン|ビリオン|million|billion|[kK](?![a-z])|%|％|パーセント)?"
)


def _squash(text: str) -> str:
    """空白・引用符・ハイフンの違い（PDF の改行など）を無視して比べる。"""
    return re.sub(r"[\s\"'“”‘’\-­]+", "", text).lower()


def quote_in_source(quote: str, source_text: str) -> bool:
    """quote が source_text に一字一句あるか。短すぎる引用は False。"""
    q = _squash(quote)
    return len(q) >= _MIN_QUOTE and q in _squash(source_text)


def number_patterns(claim: str) -> list[re.Pattern[str]]:
    """主張の数字ごとに、資料での書き方の揺れに合う正規表現を返す。年と1桁の数は多すぎるので除く。"""
    out: list[re.Pattern[str]] = []
    for m in _NUMBER.finditer(claim):
        n, unit = float(m[1].replace(",", "")), (m[2] or "").lower()
        if unit in ("%", "％", "パーセント"):
            alts = [rf"{re.escape(f'{n:g}')}\s?(?:%|％|percent)"]
        else:
            v = n * _UNIT.get(unit, 1)
            if v < 10 or (not unit and 1500 <= v <= 2100):
                continue
            alts = [f"{v:,.0f}", f"{v:.0f}"] if v == int(v) else [re.escape(f"{v:g}")]
            if 1e3 <= v < 1e6:
                alts.append(rf"{re.escape(f'{v / 1e3:g}')}\s?[kK]")
            if 1e6 <= v < 1e9:
                alts.append(rf"{re.escape(f'{v / 1e6:g}')}(?:\.0)?\s?(?:million|m|M)")
            if v >= 1e9:
                alts.append(rf"{re.escape(f'{v / 1e9:g}')}(?:\.0)?\s?(?:billion|bn|B)")
            if v >= 1e4:
                alts.append(rf"{re.escape(f'{v / 1e4:g}')}万")
        out.append(re.compile(r"(?<![\d.,])(?:" + "|".join(alts) + r")(?!\d)"))
    return out


def passages_with_same_number(claim: str, chunks: list[Chunk], top_k: int = 3) -> list[Chunk]:
    """主張と同じ数字が載っている段落を、数字ごとに最大 top_k 件、元の順で返す。"""
    picked: list[Chunk] = []
    for pattern in number_patterns(claim):
        hits = [c for c in chunks if pattern.search(c.text)][:top_k]
        picked += [c for c in hits if c not in picked]
    return picked
