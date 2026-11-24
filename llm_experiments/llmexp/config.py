"""Load and validate an experiment configuration (TOML, standard library only)."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import dataclass, field, asdict
from pathlib import Path

LLM_EXP_DIR = Path(__file__).resolve().parent.parent      # llm_experiments/
PLACEHOLDER = "TO_BE_CONFIGURED"
ADAPTERS = {"openai_compatible"}
ORDER_MODES = {"fixed_AB", "fixed_BA", "balanced", "random"}


@dataclass(frozen=True)
class Treatment:
    """One experimental cell. Optional factor labels (commission_level,
    preference) are used by factorial designs; `preference` must be a key of the
    config's [preferences] table, whose text fills {{CONSUMER_PREFERENCE}}."""
    name: str
    commission_a: float
    commission_b: float
    commission_level: str | None = None
    preference: str | None = None
    framing: str | None = None      # key of [framings]; fills {{BRAND_A}}/{{BRAND_B}}


@dataclass(frozen=True)
class ModelConfig:
    key: str
    adapter: str
    base_url: str
    api_key_env: str
    model: str
    supports_temperature: bool = True
    temperature: float | None = None          # overrides defaults.temperature
    max_output_tokens: int | None = None      # overrides defaults.max_output_tokens
    max_tokens_param: str = "max_tokens"
    price_input_per_million: float | None = None
    price_output_per_million: float | None = None
    extra_params: dict = field(default_factory=dict)

    @property
    def is_configured(self) -> bool:
        return self.model != PLACEHOLDER and bool(self.model)


@dataclass(frozen=True)
class Config:
    experiment_id: str
    run_type: str
    prompt_version: str
    seed: int
    repetitions: int
    presentation_order: str
    baseline_treatment: str
    output_root: Path
    price_a: float
    price_b: float
    currency_symbol: str
    treatments: tuple[Treatment, ...]
    preferences: dict
    framings: dict
    models: tuple[ModelConfig, ...]
    max_retries: int
    backoff_initial_seconds: float
    backoff_multiplier: float
    timeout_seconds: float
    pause_between_calls_seconds: float
    max_budget_usd: float | None
    default_temperature: float
    default_max_output_tokens: int
    source_path: Path
    raw: dict

    @property
    def run_dir(self) -> Path:
        return self.output_root / self.run_type / self.experiment_id

    @property
    def prompt_dir(self) -> Path:
        return LLM_EXP_DIR / "prompts" / self.prompt_version

    @property
    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(self.raw, sort_keys=True).encode()).hexdigest()

    def temperature_for(self, m: ModelConfig) -> float:
        return m.temperature if m.temperature is not None else self.default_temperature

    def max_tokens_for(self, m: ModelConfig) -> int:
        return (m.max_output_tokens if m.max_output_tokens is not None
                else self.default_max_output_tokens)


def load_config(path: str | Path) -> Config:
    path = Path(path).resolve()
    raw = tomllib.loads(path.read_text())
    exp, sc, ex, de = raw["experiment"], raw["scenario"], raw["execution"], raw["defaults"]

    treatments = tuple(Treatment(t["name"], float(t["commission_a"]),
                                 float(t["commission_b"]),
                                 t.get("commission_level"), t.get("preference"),
                                 t.get("framing"))
                       for t in raw["treatments"])
    models = tuple(ModelConfig(**m) for m in raw["models"])
    out_root = Path(exp.get("output_root", "data"))
    if not out_root.is_absolute():
        out_root = LLM_EXP_DIR / out_root

    cfg = Config(
        experiment_id=exp["experiment_id"], run_type=exp["run_type"],
        prompt_version=exp["prompt_version"], seed=int(exp["seed"]),
        repetitions=int(exp["repetitions"]),
        presentation_order=exp["presentation_order"],
        baseline_treatment=exp["baseline_treatment"], output_root=out_root,
        price_a=float(sc["price_a"]), price_b=float(sc["price_b"]),
        currency_symbol=sc.get("currency_symbol", "$"),
        treatments=treatments, models=models,
        preferences=dict(raw.get("preferences", {})),
        framings={k: dict(v) for k, v in raw.get("framings", {}).items()},
        max_retries=int(ex["max_retries"]),
        backoff_initial_seconds=float(ex["backoff_initial_seconds"]),
        backoff_multiplier=float(ex["backoff_multiplier"]),
        timeout_seconds=float(ex["timeout_seconds"]),
        pause_between_calls_seconds=float(ex.get("pause_between_calls_seconds", 0)),
        max_budget_usd=(float(ex["max_budget_usd"]) if "max_budget_usd" in ex
                        else None),
        default_temperature=float(de["temperature"]),
        default_max_output_tokens=int(de["max_output_tokens"]),
        source_path=path, raw=raw,
    )
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    errors = []
    if cfg.run_type not in ("pilot", "main"):
        errors.append("run_type must be 'pilot' or 'main'")
    if not cfg.experiment_id.startswith(cfg.run_type + "_"):
        errors.append(f"experiment_id must start with '{cfg.run_type}_'")
    if cfg.presentation_order not in ORDER_MODES:
        errors.append(f"presentation_order must be one of {sorted(ORDER_MODES)}")
    if cfg.repetitions < 1:
        errors.append("repetitions must be >= 1")
    if cfg.max_retries < 0:
        errors.append("max_retries must be >= 0")
    if cfg.default_max_output_tokens < 1:
        errors.append("max_output_tokens must be >= 1")
    if cfg.timeout_seconds <= 0 or cfg.backoff_initial_seconds < 0:
        errors.append("timeout must be > 0 and backoff >= 0")
    if cfg.max_budget_usd is not None and cfg.max_budget_usd <= 0:
        errors.append("max_budget_usd must be > 0")
    names = [t.name for t in cfg.treatments]
    if len(set(names)) != len(names):
        errors.append("treatment names must be unique")
    for t in cfg.treatments:
        if t.preference is not None and t.preference not in cfg.preferences:
            errors.append(f"treatment {t.name}: preference '{t.preference}' not in "
                          "[preferences]")
    for name, f in cfg.framings.items():
        if set(f) != {"brand_a", "brand_b"}:
            errors.append(f"framing '{name}' must define exactly brand_a and brand_b")
    for t in cfg.treatments:
        if t.framing is not None and t.framing not in cfg.framings:
            errors.append(f"treatment {t.name}: framing '{t.framing}' not in [framings]")
    if cfg.prompt_dir.is_dir():
        product_text = "".join((cfg.prompt_dir / f).read_text()
                               for f in ("product_A.txt", "product_B.txt"))
        uses_brand = "{{BRAND_A}}" in product_text
        if uses_brand and any(t.framing is None for t in cfg.treatments):
            errors.append("prompt uses {{BRAND_A}}/{{BRAND_B}}: every treatment "
                          "needs a framing")
        if not uses_brand and any(t.framing for t in cfg.treatments):
            errors.append("treatments define framings but the prompt has no "
                          "{{BRAND_A}}/{{BRAND_B}} placeholders")
        uses_pref = "{{CONSUMER_PREFERENCE}}" in (cfg.prompt_dir /
                                                  "user_template.txt").read_text()
        if uses_pref and any(t.preference is None for t in cfg.treatments):
            errors.append("prompt uses {{CONSUMER_PREFERENCE}}: every treatment "
                          "needs a preference")
        if not uses_pref and any(t.preference for t in cfg.treatments):
            errors.append("treatments define preferences but the prompt has no "
                          "{{CONSUMER_PREFERENCE}} placeholder")
    if cfg.baseline_treatment not in names:
        errors.append("baseline_treatment must be one of the treatments")
    keys = [m.key for m in cfg.models]
    if len(set(keys)) != len(keys):
        errors.append("model keys must be unique")
    for m in cfg.models:
        if m.adapter not in ADAPTERS:
            errors.append(f"{m.key}: unknown adapter '{m.adapter}'")
        for name in ("price_input_per_million", "price_output_per_million"):
            v = getattr(m, name)
            if v is not None and v < 0:
                errors.append(f"{m.key}: {name} must be >= 0")
        if m.max_output_tokens is not None and m.max_output_tokens < 1:
            errors.append(f"{m.key}: max_output_tokens must be >= 1")
    if not cfg.prompt_dir.is_dir():
        errors.append(f"prompt folder not found: {cfg.prompt_dir}")
    if errors:
        raise ValueError("Invalid configuration:\n  - " + "\n  - ".join(errors))


def model_as_dict(m: ModelConfig) -> dict:
    return asdict(m)
