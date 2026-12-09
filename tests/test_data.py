from pathlib import Path

import pytest

from mner.config import RunConfig
from mner.data.registry import has_split, parse_spec
from mner.data.uner import parse_iob2
from mner.labels import LABELS, normalize_tag, repair_iob2

FIXTURE = Path(__file__).parent / "fixtures" / "sample.iob2"
CONFIG_DIR = Path(__file__).parents[1] / "configs"
CONFIGS = sorted(p for p in CONFIG_DIR.glob("*.yaml") if p.name != "plan.yaml")


def test_label_space_is_iob2_over_three_types():
    assert LABELS == ("O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC")


@pytest.mark.parametrize(
    "raw,expected",
    [("B-PER", "B-PER"), ("B-OTH", "O"), ("I-OTH", "O"), ("B-O", "O"), (" I-LOC ", "I-LOC"), ("MISC", "O")],
)
def test_normalize_tag(raw, expected):
    assert normalize_tag(raw) == expected


def test_repair_iob2_promotes_orphan_inside_tags():
    assert repair_iob2(["I-PER", "I-PER", "O", "I-LOC", "B-ORG", "I-LOC"]) == [
        "B-PER",
        "I-PER",
        "O",
        "B-LOC",
        "B-ORG",
        "B-LOC",
    ]


def test_parse_iob2_reads_sentences_and_cleans_tags():
    with open(FIXTURE, encoding="utf-8") as fh:
        sents = parse_iob2(fh, "en_test")
    assert len(sents) == 2
    s1, s2 = sents
    assert s1.sent_id == "s1" and s1.lang == "en" and s1.corpus == "uner:en_test"
    assert s1.tokens == ["Barack", "Obama", "visited", "Paris", "."]
    assert s1.tags == ["B-PER", "I-PER", "O", "B-LOC", "O"]
    # The multi-word range line "4-5" is skipped; OTH and B-O become O.
    assert s2.tokens == ["The", "UN", "met", "in", "del", "Rio"]
    assert s2.tags == ["O", "B-ORG", "O", "O", "O", "B-LOC"]


def test_parse_spec_rejects_bad_specs():
    assert parse_spec("uner:en_ewt") == ("uner", "en_ewt")
    for bad in ("en_ewt", "conll:en", "uner:"):
        with pytest.raises(ValueError):
            parse_spec(bad)


def test_test_only_treebanks_have_no_train_split():
    assert has_split("uner:de_pud", "test")
    assert not has_split("uner:de_pud", "train")
    assert has_split("wikiann:hi", "train")


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_every_config_loads_and_uses_valid_corpora(path):
    cfg = RunConfig.from_yaml(path)
    assert cfg.name == path.stem
    for spec in cfg.train:
        assert has_split(spec, "train"), spec
    for spec in cfg.dev:
        assert has_split(spec, "dev"), spec
    for spec in cfg.test:
        assert has_split(spec, "test"), spec


def test_plan_references_existing_configs():
    from mner.batch import load_plan

    plan = load_plan(CONFIG_DIR / "plan.yaml")
    names = {p.stem for p in CONFIGS}
    for item in plan:
        assert item["config"] in names, item["config"]
        assert item["seeds"] and all(isinstance(s, int) for s in item["seeds"])
    assert "smoke" not in {item["config"] for item in plan}


def test_config_rejects_unknown_keys(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text(
        "name: x\nmodel: m\ntrain: [uner:en_ewt]\ndev: [uner:en_ewt]\n"
        "test: [uner:en_ewt]\nlearning_rat: 1e-5\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="learning_rat"):
        RunConfig.from_yaml(bad)


def test_config_seed_override_changes_run_id():
    cfg = RunConfig.from_yaml(CONFIGS[0], seed=7)
    assert cfg.seed == 7 and cfg.run_id.endswith("__seed7")
