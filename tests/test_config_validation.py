"""``config._validate``: one invalid config per check, each rejected with its own message."""

from dataclasses import replace

import pytest

from gridhybrid.config import FactSpec, RuleSpec, _validate, load_config


@pytest.fixture(scope="module")
def cfg():
    return load_config()


def _with_expert(cfg, **changes):
    return replace(cfg, expert=replace(cfg.expert, **changes))


def _bad_split(cfg):
    return replace(cfg, split=replace(cfg.split, train=0.7))


def _leaky_input(cfg):
    return replace(cfg, data=replace(cfg.data, excluded_columns=(*cfg.data.excluded_columns, "tau1")))


def _quantiles_reversed(cfg):
    return _with_expert(cfg, quantile_low=0.7, quantile_high=0.3)


def _quantile_high_is_one(cfg):
    return _with_expert(cfg, quantile_high=1.0)


def _hybrid_band_inverted(cfg):
    return replace(cfg, hybrid=replace(cfg.hybrid, confident_low=0.6))


def _hybrid_high_is_one(cfg):
    return replace(cfg, hybrid=replace(cfg.hybrid, confident_high=1.0))


def _unknown_eda_feature(cfg):
    return replace(cfg, eda=replace(cfg.eda, direction_features=("tau1", "stab")))


def _bad_band(cfg):
    fact = FactSpec("X", "tau1", "middle", "s", "reading")
    return _with_expert(cfg, facts=(*cfg.expert.facts, fact))


def _fact_on_unknown_feature(cfg):
    fact = FactSpec("X", "p1", "high", "s", "reading")
    return _with_expert(cfg, facts=(*cfg.expert.facts, fact))


def _duplicate_rule_ids(cfg):
    return _with_expert(cfg, candidate_rules=(*cfg.expert.candidate_rules, cfg.expert.candidate_rules[0]))


def _bad_conclusion(cfg):
    rule = RuleSpec("R9", ("CONSUMERS_SLOW",), 2, "x")
    return _with_expert(cfg, candidate_rules=(*cfg.expert.candidate_rules, rule))


def _rule_with_unknown_fact(cfg):
    rule = RuleSpec("R9", ("NO_SUCH_FACT",), 1, "x")
    return _with_expert(cfg, candidate_rules=(*cfg.expert.candidate_rules, rule))


def _unknown_aggregate(cfg):
    derived = (replace(cfg.features.derived[0], agg="median"), *cfg.features.derived[1:])
    return replace(cfg, features=replace(cfg.features, derived=derived))


def _with_delay_gain(cfg, **changes):
    ext = cfg.extended
    return replace(cfg, extended=replace(ext, delay_gain=replace(ext.delay_gain, **changes)))


def _stable_grid_above_unstable_cutoff(cfg):
    return _with_delay_gain(cfg, stable_quantile_stop=0.7)


def _zero_patience(cfg):
    ext = cfg.extended
    return replace(cfg, extended=replace(ext, symmetric=replace(ext.symmetric, patience=0)))


CASES = [
    (_bad_split, "split fractions must sum to 1, got 1.0999"),
    (_leaky_input, r"excluded columns used as inputs: \['tau1'\]"),
    (_quantiles_reversed, "expert quantiles must satisfy 0 < low < high < 1"),
    (_quantile_high_is_one, "expert quantiles must satisfy 0 < low < high < 1"),
    (_hybrid_band_inverted, "hybrid thresholds must satisfy 0 < low < class < high < 1"),
    (_hybrid_high_is_one, "hybrid thresholds must satisfy 0 < low < class < high < 1"),
    (_unknown_eda_feature, r"EDA features not among the inputs: \['stab'\]"),
    (_bad_band, "bad fact spec"),
    (_fact_on_unknown_feature, "bad fact spec"),
    (_duplicate_rule_ids, "duplicate rule ids"),
    (_bad_conclusion, "bad rule spec"),
    (_rule_with_unknown_fact, "bad rule spec"),
    (_unknown_aggregate, "unknown aggregate 'median' for tau_c_mean"),
    (_stable_grid_above_unstable_cutoff, "extended.delay_gain: need 0 < start"),
    (_zero_patience, r"extended.symmetric: batch size, epochs and patience must be >= 1"),
]


def test_the_default_config_is_valid(cfg):
    _validate(cfg)


@pytest.mark.parametrize(("break_it", "message"), CASES, ids=[c[0].__name__.strip("_") for c in CASES])
def test_invalid_config_is_rejected_with_its_message(cfg, break_it, message):
    with pytest.raises(ValueError, match=message):
        _validate(break_it(cfg))


def test_load_config_validates_the_file(tmp_path):
    (tmp_path / "configs").mkdir()
    text = (load_config.__globals__["DEFAULT_CONFIG_PATH"]).read_text(encoding="utf-8")
    bad = tmp_path / "configs" / "bad.yaml"
    bad.write_text(text.replace("confident_high: 0.80", "confident_high: 0.40"), encoding="utf-8")
    with pytest.raises(ValueError, match="hybrid thresholds"):
        load_config(bad)
