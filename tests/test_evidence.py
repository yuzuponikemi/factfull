import pytest

from factfull import verifier
from factfull.evidence import number_patterns, passages_with_same_number, quote_in_source
from factfull.ingest.chunker import Chunk
from factfull.verifier import Verdict, _parse_verdict, verify


def test_quote_ignores_linebreaks_and_hyphens_but_not_words():
    src = "Only a third of our read-\ners ever visit it. And those who do visit are spending less time."
    assert quote_in_source("Only a third of our readers ever visit it.", src)
    assert not quote_in_source("Only a quarter of our readers ever visit it.", src)
    assert not quote_in_source("a third", src)


@pytest.mark.parametrize("claim,text,hit", [
    ("登録者は76万人", "760K digital subscribers", True),
    ("登録者は76万人", "1,760,000 people", False),
    ("30ミリオンぐらい", "more than $30 million", True),
    ("30ミリオンぐらい", "$130 million", False),
    ("89%の大人", "89% of adults", True),
    ("2.4ビリオン", "revenue of $2.4 billion", True),
])
def test_number_patterns(claim, text, hit):
    assert any(p.search(text) for p in number_patterns(claim)) is hit


def test_years_are_ignored():
    assert number_patterns("2014年のレポート") == []


def test_passages_with_same_number():
    chunks = [Chunk("a 96-page memo", "a", 0), Chunk("a 97-page internal document", "b", 0)]
    assert passages_with_same_number("97ページある", chunks) == [chunks[1]]


def test_broken_json_does_not_guess_from_words():
    assert _parse_verdict("This is not contradicted by the evidence.")[0] is Verdict.UNVERIFIABLE
    assert _parse_verdict('{"verdict": "partial", "reason": "途中で切れ')[0] is Verdict.PARTIAL


def test_require_quote_rejects_invented_quote(monkeypatch):
    chunk = Chunk("George Jones took a place in the Tribune business office.", "davis", 0)
    good = '{"verdict": "partial", "reason": "r", "quote": "took a place in the Tribune business office"}'
    monkeypatch.setattr(verifier.llm, "call", lambda *a, **k: good)
    r = verify("記者2人が作った", [chunk], require_quote=True)
    assert (r.verdict, r.quote) == (Verdict.PARTIAL, "took a place in the Tribune business office")
    monkeypatch.setattr(verifier.llm, "call", lambda *a, **k: good.replace("business office", "editorial office"))
    assert verify("記者2人が作った", [chunk], require_quote=True).verdict is Verdict.UNVERIFIABLE
    assert verify("記者2人が作った", [chunk]).verdict is Verdict.PARTIAL
