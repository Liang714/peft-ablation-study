"""Config-driven experiment settings.

Every run is defined by a YAML file in configs/ that gets *merged on top of*
configs/base.yaml (method-specific overrides win). This module loads that
merged dict into typed dataclasses so that:
  - hyperparameters never get hardcoded inside training/eval scripts
  - every field has a name, a type, and (where sensible) a documented default
  - a missing/misspelled YAML key fails fast instead of silently using None

Usage:
    from src.config import load_config
    cfg = load_config("configs/lora_rank8.yaml")
    cfg.training.learning_rate
    cfg.lora.r
"""

from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Optional, get_type_hints

import yaml

logger = logging.getLogger(__name__)

BASE_CONFIG_PATH = Path(__file__).resolve().parent.parent / "configs" / "base.yaml"


# --------------------------------------------------------------------------- #
# Section dataclasses
# --------------------------------------------------------------------------- #


@dataclass
class ModelConfig:
    name: str
    max_seq_len: int
    trust_remote_code: bool = False


@dataclass
class DataConfig:
    dataset_name: str
    dataset_categories: list[str]
    raw_dir: str
    processed_dir: str
    splits_dir: str
    train_frac: float = 0.8
    val_frac: float = 0.1
    test_frac: float = 0.1


@dataclass
class ComputeBudgetConfig:
    # "total_tokens" (fixed number of training tokens, identical across every
    # run regardless of method) or "gpu_hours" (fixed wall-clock time).
    # We use total_tokens — see README "Fixed Compute Budget" section for the
    # trade-off vs. gpu_hours (reproducibility vs. real-world-cost fidelity).
    definition: str = "total_tokens"
    total_tokens: Optional[int] = None
    gpu_hours: Optional[float] = None

    def __post_init__(self) -> None:
        if self.definition == "total_tokens" and self.total_tokens is None:
            raise ValueError("compute_budget.definition is 'total_tokens' but total_tokens is not set")
        if self.definition == "gpu_hours" and self.gpu_hours is None:
            raise ValueError("compute_budget.definition is 'gpu_hours' but gpu_hours is not set")


@dataclass
class ForgettingEvalConfig:
    benchmark: str
    sample_size: int
    sampling_strategy: str  # "stratified_all_subjects" | "concentrated_subjects"
    seed: int = 42


# Adapter initialisations this project allows, passed straight to peft's
# LoraConfig(init_lora_weights=...). True = the standard LoRA init (B = 0).
# "pissa" / "pissa_niter_<k>" = PiSSA (Meng et al., NeurIPS 2024): start the
# adapter from the top singular vectors of each weight instead of zero.
# "olora" = OLoRA (Buyukakyuz, 2024): orthonormal (QR) initialisation.
LORA_INITS = ("true", "gaussian", "pissa", "olora")


@dataclass
class LoraConfig:
    enabled: bool = False
    r: int = 8
    alpha: int = 16
    dropout: float = 0.05
    # A list of module names, or the string "all-linear" (every linear layer
    # except the output head; the setting the QLoRA paper found necessary to
    # match full fine-tuning).
    target_modules: list[str] | str = field(default_factory=lambda: ["q_proj", "v_proj"])
    bias: str = "none"
    # DoRA (Liu et al., ICML 2024): split each weight into magnitude and
    # direction and apply the low-rank update to the direction only.
    use_dora: bool = False
    # rsLoRA (Kalajdzievski, 2023): scale the update by alpha/sqrt(r) instead
    # of alpha/r, which keeps learning stable as the rank grows.
    use_rslora: bool = False
    init_lora_weights: bool | str = True

    def __post_init__(self) -> None:
        if isinstance(self.target_modules, str) and self.target_modules != "all-linear":
            raise ValueError(f"lora.target_modules must be a list or 'all-linear', got {self.target_modules!r}")
        init = str(self.init_lora_weights).lower()
        if not (init in LORA_INITS or init.startswith("pissa_niter_")):
            raise ValueError(f"lora.init_lora_weights={self.init_lora_weights!r} is not one of {LORA_INITS}")
        if self.r <= 0 or self.alpha <= 0:
            raise ValueError("lora.r and lora.alpha must be positive")

    @property
    def scaling(self) -> float:
        """The factor the low-rank update BA is multiplied by."""
        return self.alpha / (self.r ** 0.5 if self.use_rslora else self.r)

    @property
    def variant(self) -> str:
        """Short human-readable name, used in result tables."""
        parts = ["DoRA" if self.use_dora else "LoRA"]
        if self.use_rslora:
            parts.append("rs")
        init = str(self.init_lora_weights).lower()
        if init.startswith("pissa"):
            parts.append("PiSSA")
        elif init == "olora":
            parts.append("OLoRA")
        return "+".join(parts)


@dataclass
class QuantizationConfig:
    enabled: bool = False
    load_in_4bit: bool = False
    bnb_4bit_quant_type: str = "nf4"
    # No bnb_4bit_compute_dtype field here deliberately — same reasoning as TrainingConfig's
    # missing bf16/fp16: resolved at runtime from actual GPU capability (resolve_dtype), since a
    # static "bfloat16" here would be wrong on Colab's free-tier T4.
    bnb_4bit_use_double_quant: bool = True


@dataclass
class TrainingConfig:
    method: str  # "full_finetune" | "lora" | "qlora"
    learning_rate: float
    per_device_train_batch_size: int
    gradient_accumulation_steps: int
    warmup_ratio: float = 0.03
    weight_decay: float = 0.0
    lr_scheduler_type: str = "cosine"
    gradient_checkpointing: bool = True
    optim: str = "adamw_torch"
    # No bf16/fp16 field here deliberately: mixed-precision dtype is resolved at runtime from
    # actual hardware capability (src/models/loader.py's resolve_dtype), not a config choice —
    # Colab's free-tier T4 doesn't support bf16 despite being a CUDA device, so a static config
    # flag here would be actively wrong on exactly the GPU this project runs on.
    logging_steps: int = 10
    eval_strategy: str = "steps"
    eval_steps: int = 50
    save_strategy: str = "no"


@dataclass
class EvalConfig:
    device: str = "auto"  # "auto" | "cpu" | "cuda" | "mps"
    max_new_tokens: int = 128
    do_sample: bool = False  # greedy decoding — deterministic, reproducible eval
    batch_size: int = 8


@dataclass
class LoggingConfig:
    backend: str = "mlflow"  # local, free — no account needed (see project memory: $0 tooling)
    experiment_name: str = "peft-ablation-study"
    run_name_template: str = "method={method}_seed={seed}"
    tracking_uri: str = "./mlruns"


@dataclass
class ExperimentConfig:
    run_name: str
    seed: int
    model: ModelConfig
    data: DataConfig
    training: TrainingConfig
    lora: LoraConfig
    quantization: QuantizationConfig
    compute_budget: ComputeBudgetConfig
    forgetting_eval: ForgettingEvalConfig
    evaluation: EvalConfig
    logging: LoggingConfig
    checkpoint_dir: str
    results_dir: str


# --------------------------------------------------------------------------- #
# Loading / merging
# --------------------------------------------------------------------------- #


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively merge `override` on top of `base`. `override` wins on conflicts."""
    merged = copy.deepcopy(base)
    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _read_yaml(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r") as f:
        content = yaml.safe_load(f) or {}
    if not isinstance(content, dict):
        raise ValueError(f"Config file {path} did not parse to a mapping at the top level")
    return content


def _build_dataclass(cls: type, data: dict[str, Any], path_hint: str) -> Any:
    """Construct a (possibly nested) dataclass from a dict, failing loudly on
    unknown or missing keys rather than silently dropping/defaulting them."""
    if not is_dataclass(cls):
        raise TypeError(f"{cls} is not a dataclass")

    known_fields = {f.name: f for f in fields(cls)}
    unknown = set(data.keys()) - set(known_fields.keys())
    if unknown:
        raise ValueError(f"Unknown key(s) {unknown} in section '{path_hint}' — check configs/*.yaml for typos")

    # `from __future__ import annotations` makes dataclasses.Field.type a
    # string, not the real type object — resolve actual types explicitly so
    # nested-dataclass detection below works.
    resolved_types = get_type_hints(cls)

    kwargs: dict[str, Any] = {}
    for fname in known_fields:
        if fname not in data:
            continue  # let the dataclass default (or its absence -> TypeError) handle it
        value = data[fname]
        ftype = resolved_types[fname]
        if isinstance(ftype, type) and is_dataclass(ftype):
            value = _build_dataclass(ftype, value, f"{path_hint}.{fname}")
        kwargs[fname] = value
    return cls(**kwargs)


def load_config(method_config_path: str | Path, base_config_path: str | Path = BASE_CONFIG_PATH) -> ExperimentConfig:
    """Load `base_config_path`, merge `method_config_path` on top, and return
    a fully-typed ExperimentConfig.

    Raises:
        FileNotFoundError: if either YAML file is missing.
        ValueError: if the merged config has unknown keys or fails validation
            (e.g. compute_budget.definition mismatched with the value set).
    """
    base = _read_yaml(base_config_path)
    override = _read_yaml(method_config_path)
    merged = _deep_merge(base, override)

    logger.info("Loaded config: base=%s override=%s", base_config_path, method_config_path)

    try:
        cfg = ExperimentConfig(
            run_name=merged["run_name"],
            seed=merged["seed"],
            model=_build_dataclass(ModelConfig, merged["model"], "model"),
            data=_build_dataclass(DataConfig, merged["data"], "data"),
            training=_build_dataclass(TrainingConfig, merged["training"], "training"),
            lora=_build_dataclass(LoraConfig, merged.get("lora", {}), "lora"),
            quantization=_build_dataclass(QuantizationConfig, merged.get("quantization", {}), "quantization"),
            compute_budget=_build_dataclass(ComputeBudgetConfig, merged["compute_budget"], "compute_budget"),
            forgetting_eval=_build_dataclass(ForgettingEvalConfig, merged["forgetting_eval"], "forgetting_eval"),
            evaluation=_build_dataclass(EvalConfig, merged.get("evaluation", {}), "evaluation"),
            logging=_build_dataclass(LoggingConfig, merged.get("logging", {}), "logging"),
            checkpoint_dir=merged["checkpoint_dir"],
            results_dir=merged["results_dir"],
        )
    except KeyError as e:
        raise ValueError(f"Missing required config key {e} while loading {method_config_path} + {base_config_path}") from e

    _validate_method_combination(cfg)
    return cfg


METHODS = ("full_finetune", "lora", "qlora")


def _validate_method_combination(cfg: ExperimentConfig) -> None:
    """Reject settings that would fail late (after a model download) or silently do the wrong thing.

    Everything here is checked at config-load time, on CPU, in a fraction of a second, so a
    typo in a YAML file is caught before a Colab GPU session is spent on it.
    """
    method = cfg.training.method
    if method not in METHODS:
        raise ValueError(f"training.method={method!r} is not one of {METHODS}")
    if (method == "full_finetune") == cfg.lora.enabled:
        raise ValueError(f"training.method={method} needs lora.enabled={method != 'full_finetune'}")
    if (method == "qlora") != cfg.quantization.enabled:
        raise ValueError(f"training.method={method} needs quantization.enabled={method == 'qlora'}")
    init = str(cfg.lora.init_lora_weights).lower()
    if cfg.training.method == "qlora" and init.startswith("pissa"):
        # PiSSA's SVD runs on full-precision weights; on an already-quantised base it needs a
        # separate preprocessing step (peft's pissa_finetuning example), so keep the two apart.
        raise ValueError("PiSSA init is not supported together with method=qlora in this project")
    if cfg.training.method == "full_finetune" and (cfg.lora.use_dora or cfg.lora.use_rslora or init != "true"):
        raise ValueError("DoRA / rsLoRA / adapter-init settings only apply to lora or qlora runs")


def with_seed(cfg: ExperimentConfig, seed: int | None) -> ExperimentConfig:
    """Return a copy of cfg for another seed, with the seed in run_name.

    Used for repeated runs (scripts/train.py --seed / scripts/evaluate.py --seed), so each
    seed writes its own results/<run_name>_seed<k>_*.json file instead of overwriting.
    """
    if seed is None or seed == cfg.seed:
        return cfg
    new = copy.deepcopy(cfg)
    new.seed = seed
    new.run_name = f"{cfg.run_name}_seed{seed}"
    return new
