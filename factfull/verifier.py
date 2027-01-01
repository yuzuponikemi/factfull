"""
クレームと証拠パッセージを照合して判定を下す。
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from enum import Enum
from .evidence import quote_in_source
from .indexer import Chunk
from . import llm


class Verdict(str, Enum):
    SUPPORTED = "supported"       # ✅ 支持されている
    CONTRADICTED = "contradicted" # ❌ 矛盾している
    PARTIAL = "partial"           # ⚠️ 部分的に正しい / 誇張
    UNVERIFIABLE = "unverifiable" # ❓ 証拠なし


VERDICT_EMOJI = {
    Verdict.SUPPORTED: "✅",
    Verdict.CONTRADICTED: "❌",
    Verdict.PARTIAL: "⚠️",
    Verdict.UNVERIFIABLE: "❓",
}

VERDICT_SCORE = {
    Verdict.SUPPORTED: 1.0,
    Verdict.PARTIAL: 0.5,
    Verdict.CONTRADICTED: 0.0,
    Verdict.UNVERIFIABLE: None,  # スコア計算から除外
}


@dataclass
class VerificationResult:
    claim: str
    verdict: Verdict
    reason: str
    evidence: list[str]  # 使用した証拠パッセージ
    quote: str = ""  # 決め手の引用（require_quote=True で、原文にあると確かめたものだけ）


_PROMPT_TEMPLATE = """\
あなたはファクトチェッカーです。以下のクレームが、提示された証拠に基づいて正しいかどうか判定してください。

## クレーム
{claim}

## 証拠パッセージ（Truth ソースから取得）
{evidence}

## 判定ルール
証拠に基づいて以下のいずれかを選択してください：
- supported: クレームは証拠によって明確に支持されている
- contradicted: クレームは証拠と明確に矛盾している
- partial: クレームは部分的に正しいが、誇張・誤記・欠落がある
- unverifiable: 証拠が不十分でクレームの真偽を判定できない

## 出力形式（JSON のみ出力、他のテキストは不要）
{{"verdict": "supported|contradicted|partial|unverifiable", "reason": "1〜2文で判定理由"}}
"""


_QUOTE_PROMPT = """
## 追加の指示
JSON に "quote" を加えてください。判定の決め手になる1文を、証拠パッセージから一字一句そのまま（訳さない・省略しない）。
{{"verdict": "...", "reason": "...", "quote": "..."}}
"""


def verify(
    claim: str,
    evidence_chunks: list[Chunk],
    require_quote: bool = False,
) -> VerificationResult:
    """クレームを証拠と照合して VerificationResult を返す。

    require_quote=True のとき、決め手の引用を出させて証拠の原文と機械で照合する。
    引用が原文に無ければ、どんな判定でも unverifiable に落とす。
    """
    if not evidence_chunks:
        return VerificationResult(
            claim=claim,
            verdict=Verdict.UNVERIFIABLE,
            reason="関連する証拠が見つかりませんでした。",
            evidence=[],
        )

    evidence_texts = [c.text for c in evidence_chunks]
    evidence_block = "\n\n---\n\n".join(
        f"[{c.source}]\n{c.text}" for c in evidence_chunks
    )

    prompt = _PROMPT_TEMPLATE.format(claim=claim, evidence=evidence_block)
    if require_quote:
        prompt += _QUOTE_PROMPT.format()
    raw = llm.call(prompt, num_ctx=8192)

    verdict, reason = _parse_verdict(raw)
    quote = ""
    if require_quote and verdict is not Verdict.UNVERIFIABLE:
        quote = _parse_quote(raw)
        if not any(quote_in_source(quote, t) for t in evidence_texts):
            reason = f"（引用が原文に無いため {verdict.value} を取り消し）{reason}"
            verdict, quote = Verdict.UNVERIFIABLE, ""
    return VerificationResult(
        claim=claim,
        verdict=verdict,
        reason=reason,
        evidence=evidence_texts,
        quote=quote,
    )


def _parse_quote(text: str) -> str:
    import json as _json

    m = re.search(r"\{.*\}", text, re.DOTALL)
    try:
        return str(_json.loads(m.group()).get("quote") or "") if m else ""
    except (_json.JSONDecodeError, AttributeError):
        return ""


def _parse_verdict(text: str) -> tuple[Verdict, str]:
    import json as _json

    m = re.search(r"\{.*?\}", text, re.DOTALL)
    if m:
        try:
            data = _json.loads(m.group())
            verdict_str = data.get("verdict", "").lower()
            reason = data.get("reason", "")
            if verdict_str in Verdict._value2member_map_:
                return Verdict(verdict_str), reason
        except _json.JSONDecodeError:
            pass

    # フォールバック: 壊れた JSON からは "verdict": "..." の形だけを読む。
    # 文中の単語で決めると「contradicted ではない」を contradicted と読んでしまう。
    m = re.search(r"""["']?verdict["']?\s*[:：]\s*["']?([a-z]+)""", text, re.IGNORECASE)
    value = m.group(1).lower() if m else ""
    verdict = Verdict(value) if value in Verdict._value2member_map_ else Verdict.UNVERIFIABLE

    # reason は最初の文を使う
    first_sentence = text.split("。")[0].strip() if "。" in text else text[:100]
    return verdict, first_sentence
