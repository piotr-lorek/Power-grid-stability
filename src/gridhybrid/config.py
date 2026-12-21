"""Load ``configs/default.yaml`` into typed, frozen dataclasses and seed RNGs.

Every number the library uses comes from the YAML file; this module only
parses and validates it.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "default.yaml"


@dataclass(frozen=True)
class PathsConfig:
    raw_csv: Path
    processed_dir: Path
    outputs_dir: Path
    report_dir: Path


@dataclass(frozen=True)
class DownloadConfig:
    url: str
    member: str
    sha256: str
    timeout_s: float
    max_bytes: int


@dataclass(frozen=True)
class DataConfig:
    expected_n_rows: int
    expected_columns: tuple[str, ...]
    label_source: str
    positive_label: str
    negative_label: str
    excluded_columns: tuple[str, ...]
    raw_inputs: tuple[str, ...]
    energy_balance_tol: float


@dataclass(frozen=True)
class SplitConfig:
    train: float
    val: float
    test: float
    stratify: bool
    class_rate_tolerance_pp: float


@dataclass(frozen=True)
class DerivedFeature:
    name: str
    agg: str
    columns: tuple[str, ...]


@dataclass(frozen=True)
class FeaturesConfig:
    derived: tuple[DerivedFeature, ...]

    @property
    def derived_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.derived)


@dataclass(frozen=True)
class EDAConfig:
    direction_features: tuple[str, ...]
    histogram_bins: int


@dataclass(frozen=True)
class PlotsConfig:
    dpi: int
    figures_dir: Path


@dataclass(frozen=True)
class MLPConfig:
    hidden_width: int
    learning_rate: float
    betas: tuple[float, float]
    epochs: int
    batch_size: int | None  # None = full batch
    early_stopping: bool
    class_threshold: float


@dataclass(frozen=True)
class TuningConfig:
    hidden_widths: tuple[int, ...]
    learning_rates: tuple[float, ...]
    batch_sizes: tuple[int | None, ...]
    selection_metric: str
    selection_threshold: float
    tie_round_decimals: int
    tie_breaks: tuple[str, ...]


@dataclass(frozen=True)
class RuleAcceptanceConfig:
    min_precision: float
    min_support_frac: float
    class0_fallback_min_precision: float
    min_rules_per_class: int
    max_rules: int


@dataclass(frozen=True)
class FactSpec:
    name: str
    feature: str
    band: str        # "low" (<= q_low) or "high" (>= q_high)
    unit: str
    reading: str


@dataclass(frozen=True)
class RuleSpec:
    id: str
    conditions: tuple[str, ...]
    conclusion: int
    description: str


@dataclass(frozen=True)
class ExpertConfig:
    quantile_low: float
    quantile_high: float
    rule_acceptance: RuleAcceptanceConfig
    facts: tuple[FactSpec, ...]
    candidate_rules: tuple[RuleSpec, ...]


@dataclass(frozen=True)
class HybridConfig:
    mlp_class_threshold: float
    confident_high: float
    confident_low: float


@dataclass(frozen=True)
class TrainingConfig:
    """Mini-batch training with early stopping on validation loss."""
    learning_rate: float
    batch_size: int
    max_epochs: int
    patience: int


@dataclass(frozen=True)
class SymmetricConfig(TrainingConfig):
    width: int


@dataclass(frozen=True)
class AugmentedMLPConfig(TrainingConfig):
    hidden: tuple[int, ...]


@dataclass(frozen=True)
class PlainMLPConfig(TrainingConfig):
    hidden: tuple[int, ...]


@dataclass(frozen=True)
class DelayGainConfig:
    quantile_unstable: float
    stable_quantile_start: float
    stable_quantile_stop: float
    stable_quantile_step: float
    min_stable_precision: float

    @property
    def stable_quantiles(self) -> tuple[float, ...]:
        """The grid start, start+step, ..., stop (rounded to avoid float drift)."""
        n = int(round((self.stable_quantile_stop - self.stable_quantile_start) / self.stable_quantile_step))
        return tuple(round(self.stable_quantile_start + k * self.stable_quantile_step, 10) for k in range(n + 1))


@dataclass(frozen=True)
class ExtendedConfig:
    symmetric: SymmetricConfig
    augmented_mlp: AugmentedMLPConfig
    plain_mlp: PlainMLPConfig
    delay_gain: DelayGainConfig


@dataclass(frozen=True)
class BenchmarkConfig:
    seeds: tuple[int, ...]
    workers: int
    torch_threads: int
    tuned_hidden_width: int
    tuned_learning_rate: float
    logreg_c: float
    logreg_max_iter: int
    hgb_max_iter: int
    hgb_learning_rate: float
    hgb_max_leaf_nodes: int
    ece_bins: int
    coverage_start: float
    coverage_stop: float
    coverage_step: float
    boundary_bins: int
    importance_repeats: int

    @property
    def coverages(self) -> tuple[float, ...]:
        """start, start+step, ..., stop (rounded to avoid float drift)."""
        n = int(round((self.coverage_stop - self.coverage_start) / self.coverage_step))
        return tuple(round(self.coverage_start + k * self.coverage_step, 10) for k in range(n + 1))


@dataclass(frozen=True)
class Config:
    seed: int
    paths: PathsConfig
    download: DownloadConfig
    data: DataConfig
    split: SplitConfig
    features: FeaturesConfig
    eda: EDAConfig
    plots: PlotsConfig
    mlp_baseline: MLPConfig
    mlp_freeze_atol: float
    tuning: TuningConfig
    expert: ExpertConfig
    hybrid: HybridConfig
    extended: ExtendedConfig
    benchmark: BenchmarkConfig

    @property
    def mlp_inputs(self) -> tuple[str, ...]:
        """Raw inputs followed by derived features (the MLP column order)."""
        return self.data.raw_inputs + self.features.derived_names


def _tuple(values: Any) -> tuple:
    return tuple(values)


def _build(raw: dict[str, Any], root: Path, output_dir: Path | None = None) -> Config:
    p = raw["paths"]
    if output_dir is None:
        paths = PathsConfig(
            raw_csv=root / p["raw_csv"],
            processed_dir=root / p["processed_dir"],
            outputs_dir=root / p["outputs_dir"],
            report_dir=root / p["report_dir"],
        )
        figures_dir = root / raw["plots"]["figures_dir"]
    else:
        paths = PathsConfig(
            raw_csv=root / p["raw_csv"],
            processed_dir=output_dir / "processed",
            outputs_dir=output_dir / "outputs",
            report_dir=output_dir / "report",
        )
        figures_dir = paths.outputs_dir / "figures"
    dl = raw["download"]
    download = DownloadConfig(url=dl["url"], member=dl["member"], sha256=dl["sha256"].lower(),
                              timeout_s=float(dl["timeout_s"]), max_bytes=int(dl["max_bytes"]))
    d = raw["data"]
    data = DataConfig(
        expected_n_rows=int(d["expected_n_rows"]),
        expected_columns=_tuple(d["expected_columns"]),
        label_source=d["label_source"],
        positive_label=d["positive_label"],
        negative_label=d["negative_label"],
        excluded_columns=_tuple(d["excluded_columns"]),
        raw_inputs=_tuple(d["raw_inputs"]),
        energy_balance_tol=float(d["energy_balance_tol"]),
    )
    s = raw["split"]
    split = SplitConfig(
        train=float(s["train"]),
        val=float(s["val"]),
        test=float(s["test"]),
        stratify=bool(s["stratify"]),
        class_rate_tolerance_pp=float(s["class_rate_tolerance_pp"]),
    )
    features = FeaturesConfig(
        derived=tuple(
            DerivedFeature(name=name, agg=spec["agg"], columns=_tuple(spec["columns"]))
            for name, spec in raw["features"]["derived"].items()
        )
    )
    eda = EDAConfig(
        direction_features=_tuple(raw["eda"]["direction_features"]),
        histogram_bins=int(raw["eda"]["histogram_bins"]),
    )
    plots = PlotsConfig(
        dpi=int(raw["plots"]["dpi"]),
        figures_dir=figures_dir,
    )
    m = raw["mlp"]["baseline"]
    mlp = MLPConfig(
        hidden_width=int(m["hidden_width"]),
        learning_rate=float(m["learning_rate"]),
        betas=(float(m["betas"][0]), float(m["betas"][1])),
        epochs=int(m["epochs"]),
        batch_size=None if m["batch_size"] is None else int(m["batch_size"]),
        early_stopping=bool(m["early_stopping"]),
        class_threshold=float(m["class_threshold"]),
    )
    t = raw["tuning"]
    tuning = TuningConfig(
        hidden_widths=tuple(int(w) for w in t["hidden_widths"]),
        learning_rates=tuple(float(lr) for lr in t["learning_rates"]),
        batch_sizes=tuple(None if b is None else int(b) for b in t["batch_sizes"]),
        selection_metric=t["selection_metric"],
        selection_threshold=float(t["selection_threshold"]),
        tie_round_decimals=int(t["tie_round_decimals"]),
        tie_breaks=_tuple(t["tie_breaks"]),
    )
    e = raw["expert"]
    ra = e["rule_acceptance"]
    expert = ExpertConfig(
        quantile_low=float(e["quantile_low"]),
        quantile_high=float(e["quantile_high"]),
        rule_acceptance=RuleAcceptanceConfig(
            min_precision=float(ra["min_precision"]),
            min_support_frac=float(ra["min_support_frac"]),
            class0_fallback_min_precision=float(ra["class0_fallback_min_precision"]),
            min_rules_per_class=int(ra["min_rules_per_class"]),
            max_rules=int(ra["max_rules"]),
        ),
        facts=tuple(FactSpec(name=n, feature=f["feature"], band=f["band"], unit=f["unit"],
                             reading=f["reading"]) for n, f in e["facts"].items()),
        candidate_rules=tuple(RuleSpec(id=r["id"], conditions=_tuple(r["if"]), conclusion=int(r["then"]),
                                       description=r["description"]) for r in e["candidate_rules"]),
    )
    h = raw["hybrid"]
    hybrid = HybridConfig(
        mlp_class_threshold=float(h["mlp_class_threshold"]),
        confident_high=float(h["confident_high"]),
        confident_low=float(h["confident_low"]),
    )
    x = raw["extended"]
    sym, aug, plain, dg = x["symmetric"], x["augmented_mlp"], x["plain_mlp"], x["delay_gain"]
    extended = ExtendedConfig(
        symmetric=SymmetricConfig(
            learning_rate=float(sym["learning_rate"]), batch_size=int(sym["batch_size"]),
            max_epochs=int(sym["max_epochs"]), patience=int(sym["patience"]), width=int(sym["width"])),
        augmented_mlp=AugmentedMLPConfig(
            learning_rate=float(aug["learning_rate"]), batch_size=int(aug["batch_size"]),
            max_epochs=int(aug["max_epochs"]), patience=int(aug["patience"]),
            hidden=tuple(int(w) for w in aug["hidden"])),
        plain_mlp=PlainMLPConfig(
            learning_rate=float(plain["learning_rate"]), batch_size=int(plain["batch_size"]),
            max_epochs=int(plain["max_epochs"]), patience=int(plain["patience"]),
            hidden=tuple(int(w) for w in plain["hidden"])),
        delay_gain=DelayGainConfig(
            quantile_unstable=float(dg["quantile_unstable"]),
            stable_quantile_start=float(dg["stable_quantile_start"]),
            stable_quantile_stop=float(dg["stable_quantile_stop"]),
            stable_quantile_step=float(dg["stable_quantile_step"]),
            min_stable_precision=float(dg["min_stable_precision"])),
    )
    b = raw["benchmark"]
    benchmark = BenchmarkConfig(
        seeds=tuple(int(v) for v in b["seeds"]), workers=int(b["workers"]),
        torch_threads=int(b["torch_threads"]),
        tuned_hidden_width=int(b["tuned_mlp"]["hidden_width"]),
        tuned_learning_rate=float(b["tuned_mlp"]["learning_rate"]),
        logreg_c=float(b["logistic_regression"]["c"]), logreg_max_iter=int(b["logistic_regression"]["max_iter"]),
        hgb_max_iter=int(b["hist_gradient_boosting"]["max_iter"]),
        hgb_learning_rate=float(b["hist_gradient_boosting"]["learning_rate"]),
        hgb_max_leaf_nodes=int(b["hist_gradient_boosting"]["max_leaf_nodes"]),
        ece_bins=int(b["ece_bins"]), coverage_start=float(b["risk_coverage"]["start"]),
        coverage_stop=float(b["risk_coverage"]["stop"]), coverage_step=float(b["risk_coverage"]["step"]),
        boundary_bins=int(b["boundary_bins"]), importance_repeats=int(b["importance_repeats"]),
    )
    return Config(
        seed=int(raw["seed"]),
        paths=paths,
        download=download,
        data=data,
        split=split,
        features=features,
        eda=eda,
        plots=plots,
        mlp_baseline=mlp,
        mlp_freeze_atol=float(raw["mlp"]["freeze_atol"]),
        tuning=tuning,
        expert=expert,
        hybrid=hybrid,
        extended=extended,
        benchmark=benchmark,
    )


def _validate(cfg: Config) -> None:
    total = cfg.split.train + cfg.split.val + cfg.split.test
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"split fractions must sum to 1, got {total}")
    leaked = set(cfg.mlp_inputs) & set(cfg.data.excluded_columns)
    if leaked:
        raise ValueError(f"excluded columns used as inputs: {sorted(leaked)}")
    if not 0.0 < cfg.expert.quantile_low < cfg.expert.quantile_high < 1.0:
        raise ValueError("expert quantiles must satisfy 0 < low < high < 1")
    h = cfg.hybrid
    if not 0.0 < h.confident_low < h.mlp_class_threshold < h.confident_high < 1.0:
        raise ValueError("hybrid thresholds must satisfy 0 < low < class < high < 1")
    x = cfg.extended
    for name, t in (("symmetric", x.symmetric), ("augmented_mlp", x.augmented_mlp),
                    ("plain_mlp", x.plain_mlp)):
        if min(t.batch_size, t.max_epochs, t.patience) < 1 or t.learning_rate <= 0:
            raise ValueError(f"extended.{name}: batch size, epochs and patience must be >= 1, lr > 0")
    d = x.delay_gain
    grid = d.stable_quantiles
    if not (0.0 < d.stable_quantile_start <= d.stable_quantile_stop < d.quantile_unstable < 1.0
            and d.stable_quantile_step > 0 and 0.0 < d.min_stable_precision <= 1.0 and grid):
        raise ValueError("extended.delay_gain: need 0 < start <= stop < quantile_unstable < 1, step > 0")
    b = cfg.benchmark
    if (not b.seeds or len(set(b.seeds)) != len(b.seeds) or min(b.workers, b.torch_threads, b.ece_bins,
                                                                 b.importance_repeats) < 1 or b.boundary_bins < 2):
        raise ValueError("benchmark: need distinct seeds, workers/threads/bins/repeats >= 1, boundary_bins >= 2")
    if not (0.0 < b.coverage_start <= b.coverage_stop <= 1.0 and b.coverage_step > 0):
        raise ValueError("benchmark.risk_coverage: need 0 < start <= stop <= 1 and step > 0")
    unknown = set(cfg.eda.direction_features) - set(cfg.mlp_inputs)
    if unknown:
        raise ValueError(f"EDA features not among the inputs: {sorted(unknown)}")
    fact_names = {f.name for f in cfg.expert.facts}
    for f in cfg.expert.facts:
        if f.band not in {"low", "high"} or f.feature not in cfg.mlp_inputs:
            raise ValueError(f"bad fact spec {f}")
    ids = [r.id for r in cfg.expert.candidate_rules]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate rule ids")
    for r in cfg.expert.candidate_rules:
        if r.conclusion not in (0, 1) or not set(r.conditions) <= fact_names:
            raise ValueError(f"bad rule spec {r}")
    for f in cfg.features.derived:
        if f.agg not in {"mean", "max"}:
            raise ValueError(f"unknown aggregate {f.agg!r} for {f.name}")


def _project_root(config_path: Path) -> Path:
    """Folder that relative paths in the YAML refer to.

    A config inside a ``configs/`` folder uses that folder's parent. A copy kept anywhere
    else (for example ``--config my_run.yaml``) uses this repository, so the raw CSV and the
    default folders are still found.
    """
    parent = config_path.resolve().parent
    return parent.parent if parent.name == "configs" else PROJECT_ROOT


def load_config(path: str | Path | None = None, output_dir: str | Path | None = None) -> Config:
    """Read the YAML config, resolve paths against the project root and validate.

    With ``output_dir``, processed data, outputs, figures and the report all go under that
    folder (``processed/``, ``outputs/``, ``outputs/figures/``, ``report/``). The raw CSV stays
    where the YAML says. A relative ``output_dir`` is taken from the current directory.
    """
    path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    out = None if output_dir is None else Path(output_dir).expanduser().resolve()
    cfg = _build(raw, root=_project_root(path), output_dir=out)
    _validate(cfg)
    return cfg


def set_seeds(seed: int) -> None:
    """Seed every random source, as the course training set-up does."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
