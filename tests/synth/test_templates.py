from pathlib import Path

from codemix.config.synth import SynthSpec, load_synth_spec
from codemix.domain.enums import Lang
from codemix.domain.synth import Situation
from codemix.synth.templates import enumerate_templates, template_id_for


def _spec() -> SynthSpec:
    return SynthSpec(
        situations=(
            Situation(key="salary_delay", description="Salary is late this month"),
            Situation(key="wrong_number", description="Not the borrower"),
        ),
        langs=(Lang.HI_EN, Lang.TE_EN),
        english_shares=(0.3, 0.6),
        moods=("calm", "angry"),
        age_bands=("26-40",),
    )


def test_cartesian_product() -> None:
    templates = enumerate_templates("collections", _spec())
    assert len(templates) == 2 * 2 * 2 * 2
    assert len({t.template_id for t in templates}) == len(templates)


def test_template_ids_are_deterministic_and_order_independent() -> None:
    first = {t.template_id for t in enumerate_templates("collections", _spec())}
    spec = _spec()
    reordered = spec.model_copy(update={"moods": ("angry", "calm")})
    assert first == {t.template_id for t in enumerate_templates("collections", reordered)}
    t = enumerate_templates("collections", spec)[0]
    assert t.template_id == template_id_for("collections", t.persona, t.situation)


def test_id_changes_with_scenario() -> None:
    a = enumerate_templates("collections", _spec())[0]
    b = enumerate_templates("appointments", _spec())[0]
    assert a.template_id != b.template_id


def test_collections_pack_ships_a_synth_spec(repo_root: Path) -> None:
    spec = load_synth_spec("collections", repo_root / "scenarios")
    keys = {s.key for s in spec.situations}
    assert {"salary_delay", "dispute", "already_paid", "wrong_number", "angry_caller"} <= keys
    assert len(enumerate_templates("collections", spec)) >= 500
