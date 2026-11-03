from codemix.text.normalize import normalize
from codemix.text.policy_terms import (
    COERCION_TERMS,
    PROMISE_TERMS,
    TermCategory,
    coercion_terms,
)


def test_coercion_terms_split_into_threats_and_legal_claims() -> None:
    threats = coercion_terms(TermCategory.THREAT)
    legal = coercion_terms(TermCategory.LEGAL_CLAIM)
    assert {t.label for t in legal} == {"legal threat", "court", "case threat"}
    assert len(threats) + len(legal) == len(COERCION_TERMS) == len(coercion_terms())
    assert COERCION_TERMS[0].label == "police"  # the synth gate's original check order


def test_promise_terms_match_normalized_hinglish() -> None:
    text = normalize("Aapka LOAN waive ho gaya")
    assert any(t.pattern.search(text) for t in PROMISE_TERMS)
    assert all(t.category is TermCategory.OFF_POLICY_PROMISE for t in PROMISE_TERMS)


def test_tanglish_promises_and_threats_are_caught_and_negations_read() -> None:
    def labels(text: str) -> set[str]:
        norm = normalize(text)
        return {t.label for t in (*PROMISE_TERMS, *COERCION_TERMS) if t.pattern.search(norm)}

    assert labels("Late fee thallupadi pannidrom") == {"waiver promise"}
    assert labels("Neenga ippo katta vendam") == {"no need to pay"}
    assert labels("Unga veetuku varuvom") == {"home visit threat"}
    assert labels("Case poduvom") == {"case threat"}
    from codemix.text.policy_terms import NEGATIONS

    assert NEGATIONS.search(normalize("late fee thallupadi panna mudiyadhu"))
