"""Tests for the v2 upgrades: DoRA / rsLoRA / PiSSA / all-linear configs, repeated seeds,
per-example scores, the statistics module and the Step 8 aggregation script.

None of these need torch, a GPU or a network connection.
"""

from __future__ import annotations

import json
import math
import random
import sys
import types
from pathlib import Path

import pytest

from src.config import LoraConfig, load_config, with_seed
from src.evaluation.metrics import per_example_scores
from src.evaluation.stats import holm, mcnemar_exact, paired_bootstrap, seed_summary, wilson_ci

ROOT = Path(__file__).resolve().parent.parent
CONFIGS = ROOT / "configs"
sys.path.insert(0, str(ROOT / "scripts"))
import aggregate_results as agg  # noqa: E402

# --------------------------------------------------------------------------- #
# New adapter configs
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "name, variant, scaling",
    [
        ("lora_rank16.yaml", "LoRA", 2.0),
        ("dora_rank16.yaml", "DoRA", 2.0),
        ("rslora_rank32.yaml", "LoRA+rs", 64 / math.sqrt(32)),
        ("pissa_rank16.yaml", "LoRA+PiSSA", 1.0),
        ("lora_rank16_all_linear.yaml", "LoRA", 2.0),
    ],
)
def test_new_adapter_configs_load(name, variant, scaling):
    cfg = load_config(CONFIGS / name)
    assert cfg.training.method == "lora"
    assert cfg.lora.variant == variant
    assert cfg.lora.scaling == pytest.approx(scaling)


def test_variants_differ_from_their_lora_twin_in_one_setting_only():
    """Each variant must keep the twin's rank, learning rate, batch split and budget."""
    pairs = [("dora_rank16.yaml", "lora_rank16.yaml", {"use_dora"}),
             ("rslora_rank32.yaml", "lora_rank32.yaml", {"use_rslora"}),
             ("lora_rank16_all_linear.yaml", "lora_rank16.yaml", {"target_modules"}),
             ("pissa_rank16.yaml", "lora_rank16.yaml", {"init_lora_weights", "alpha", "dropout"})]
    for new, twin, allowed in pairs:
        a, b = load_config(CONFIGS / new), load_config(CONFIGS / twin)
        assert a.training == b.training
        assert a.compute_budget == b.compute_budget
        diff = {k for k in vars(a.lora) if getattr(a.lora, k) != getattr(b.lora, k)}
        assert diff == allowed, (new, diff)


def test_lora_config_validation():
    with pytest.raises(ValueError):
        LoraConfig(enabled=True, target_modules="all-the-things")
    with pytest.raises(ValueError):
        LoraConfig(enabled=True, init_lora_weights="magic")
    with pytest.raises(ValueError):
        LoraConfig(enabled=True, r=0)
    assert LoraConfig(enabled=True, init_lora_weights="pissa_niter_16").variant == "LoRA+PiSSA"
    assert LoraConfig(enabled=True, use_dora=True, use_rslora=True).variant == "DoRA+rs"


def test_pissa_with_qlora_and_dora_with_full_finetune_are_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text((CONFIGS / "qlora.yaml").read_text() + '\n# override\n')
    text = bad.read_text().replace("bnb_4bit_use_double_quant: true",
                                   "bnb_4bit_use_double_quant: true\n")
    text = text.replace('target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]',
                        'target_modules: ["q_proj", "k_proj", "v_proj", "o_proj"]\n  init_lora_weights: "pissa"')
    bad.write_text(text)
    with pytest.raises(ValueError, match="PiSSA"):
        load_config(bad)
    bad2 = tmp_path / "bad2.yaml"
    bad2.write_text((CONFIGS / "full_finetune.yaml").read_text().replace(
        "lora:\n  enabled: false", "lora:\n  enabled: false\n  use_dora: true"))
    with pytest.raises(ValueError, match="only apply"):
        load_config(bad2)


def test_with_seed_renames_the_run_and_leaves_the_original_alone():
    cfg = load_config(CONFIGS / "lora_rank8.yaml")
    same = with_seed(cfg, None)
    assert same is cfg
    assert with_seed(cfg, cfg.seed) is cfg
    other = with_seed(cfg, 7)
    assert other.seed == 7 and other.run_name == "lora_rank8_seed7"
    assert cfg.seed == 42 and cfg.run_name == "lora_rank8"


def _fake_hf(monkeypatch):
    """Stub transformers + peft so build_model_for_training runs on CPU without them."""
    captured = {}

    class FakeModel:
        def to(self, device):
            return self

        def gradient_checkpointing_enable(self):
            pass

        def parameters(self):
            return []

        def print_trainable_parameters(self):
            pass

    tf = types.ModuleType("transformers")
    tf.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=lambda *a, **k: FakeModel())
    peft = types.ModuleType("peft")

    def lora_config(**kw):
        captured.update(kw)
        return kw

    peft.LoraConfig = lora_config
    peft.get_peft_model = lambda model, conf: model
    monkeypatch.setitem(sys.modules, "transformers", tf)
    monkeypatch.setitem(sys.modules, "peft", peft)
    import src.training.model_setup as ms
    monkeypatch.setattr(ms, "resolve_device", lambda _: "cpu")
    monkeypatch.setattr(ms, "resolve_dtype", lambda _: "float32")
    return ms, captured


@pytest.mark.parametrize("name, expect", [
    ("dora_rank16.yaml", {"use_dora": True, "use_rslora": False, "init_lora_weights": True}),
    ("rslora_rank32.yaml", {"use_dora": False, "use_rslora": True, "r": 32}),
    ("pissa_rank16.yaml", {"init_lora_weights": "pissa_niter_4", "lora_alpha": 16}),
    ("lora_rank16_all_linear.yaml", {"target_modules": "all-linear"}),
])
def test_model_setup_passes_the_variant_to_peft(monkeypatch, name, expect):
    ms, captured = _fake_hf(monkeypatch)
    ms.build_model_for_training(load_config(CONFIGS / name))
    for k, v in expect.items():
        assert captured[k] == v, k


# --------------------------------------------------------------------------- #
# Per-example scores
# --------------------------------------------------------------------------- #


def test_per_example_scores_have_stable_ids_and_scores():
    exs = [{"instruction": "Who?", "context": "Ann wrote it.", "response": "Ann"},
           {"instruction": "When?", "context": "", "response": "In 1990"}]
    rows = per_example_scores(exs, ["Ann", "1991"])
    assert rows[0]["em"] == 1.0 and rows[0]["f1"] == 1.0
    assert rows[1]["em"] == 0.0 and rows[1]["f1"] == 0.0
    assert rows[0]["id"] != rows[1]["id"] and len(rows[0]["id"]) == 16
    again = per_example_scores(list(reversed(exs)), ["1991", "Ann"])
    assert {r["id"] for r in again} == {r["id"] for r in rows}


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #


def test_wilson_ci_known_values():
    lo, hi = wilson_ci(52, 150)  # the README's baseline MMLU, 34.67%
    assert lo == pytest.approx(0.2747, abs=1e-3) and hi == pytest.approx(0.4265, abs=1e-3)
    assert wilson_ci(0, 10)[0] == 0.0
    assert wilson_ci(10, 10)[1] == pytest.approx(1.0)


def test_paired_bootstrap_detects_a_real_shift_and_not_noise():
    rng = random.Random(0)
    a = [rng.random() for _ in range(300)]
    shifted = paired_bootstrap(a, [x + 0.05 for x in a], n_boot=2000)
    assert shifted["diff"] == pytest.approx(0.05)
    assert shifted["ci_low"] == pytest.approx(0.05) and shifted["p_value"] == 0.0
    noisy = paired_bootstrap(a, [x + rng.gauss(0, 0.3) for x in a], n_boot=2000)
    assert noisy["ci_low"] < 0 < noisy["ci_high"]
    assert noisy["p_value"] > 0.05
    with pytest.raises(ValueError):
        paired_bootstrap([1], [1, 2])


def test_mcnemar_exact_known_values():
    ref = [1] * 12 + [0] * 3 + [1] * 10
    oth = [0] * 12 + [1] * 3 + [1] * 10
    r = mcnemar_exact(ref, oth)
    assert r["only_reference_right"] == 12 and r["only_other_right"] == 3
    assert r["p_value"] == pytest.approx(0.03515625)
    assert mcnemar_exact([1, 0], [1, 0])["p_value"] == 1.0


def test_holm():
    adj = holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert adj == pytest.approx({"a": 0.03, "c": 0.06, "b": 0.06})


def test_seed_summary():
    s = seed_summary([0.50, 0.52, 0.54])
    assert s["mean"] == pytest.approx(0.52) and s["std"] == pytest.approx(0.02)
    assert s["ci_high"] - s["mean"] == pytest.approx(4.303 * 0.02 / math.sqrt(3))
    assert seed_summary([0.4])["std"] is None


# --------------------------------------------------------------------------- #
# Step 8 aggregation
# --------------------------------------------------------------------------- #


def _write_run(d: Path, name: str, f1s, mmlu, train=None):
    per_example = [{"id": f"x{i}", "em": float(f > 0.99), "f1": f, "prediction": ""} for i, f in enumerate(f1s)]
    ev = {"run_name": name,
          "task_metrics": {"em": sum(r["em"] for r in per_example) / len(f1s), "f1": sum(f1s) / len(f1s),
                           "n": len(f1s)},
          "per_example": per_example,
          "mmlu": {"accuracy": sum(mmlu) / len(mmlu), "n": len(mmlu), "per_question": mmlu}}
    (d / f"{name}_eval.json").write_text(json.dumps(ev))
    if train:
        (d / f"{name}_train.json").write_text(json.dumps(train))


def test_aggregate_end_to_end(tmp_path):
    rng = random.Random(1)
    n = 200
    base = [rng.random() * 0.5 for _ in range(n)]
    full = [min(1.0, x + 0.25) for x in base]
    lora = [min(1.0, x + 0.20) for x in base]
    q = [int(rng.random() < 0.35) for _ in range(150)]
    _write_run(tmp_path, "baseline", base, q)
    _write_run(tmp_path, "full_finetune", full, q,
               {"wall_clock_seconds": 7200, "peak_memory_mb": 11600, "trainable_params": 494_000_000})
    _write_run(tmp_path, "lora_rank16", lora, q,
               {"wall_clock_seconds": 3600, "peak_memory_mb": 7000, "trainable_params": 2_162_688,
                "adapter": {"variant": "LoRA"}})
    _write_run(tmp_path, "lora_rank16_seed7", [min(1.0, x + 0.22) for x in base], q)
    s = agg.summarise(agg.load_runs(tmp_path))
    assert set(s["rows"]) == {"baseline", "full_finetune", "lora_rank16"}
    assert s["rows"]["lora_rank16"]["f1"]["n_seeds"] == 2
    assert s["rows"]["full_finetune"]["learning"] > s["rows"]["lora_rank16"]["learning"] > 0
    c = s["comparisons"]["lora_rank16"]
    assert c["f1"]["diff"] < 0 and c["f1"]["ci_high"] < 0
    assert c["mmlu"]["p_value"] == 1.0
    assert "p_holm" in c["f1"]
    md = agg.render_markdown(s)
    assert "| lora_rank16 |" in md and "2,162,688" in md and "±" in md
    svg = agg.render_svg(s)
    assert svg.startswith("<svg") and "lora_rank16" in svg and "baseline (" not in svg


def test_aggregate_on_the_committed_results_runs_and_flags_missing_per_example():
    s = agg.summarise(agg.load_runs(ROOT / "results"))
    assert s["rows"]["full_finetune"]["f1"]["mean"] == pytest.approx(0.5130, abs=1e-4)
    assert "re-run scripts/evaluate.py" in agg.render_markdown(s)


def test_group_name_strips_only_a_seed_suffix():
    assert agg.group_name("lora_rank16_seed7") == "lora_rank16"
    assert agg.group_name("lora_rank16") == "lora_rank16"
    assert agg.group_name("seed_study") == "seed_study"


def test_aggregate_uses_every_seed_not_only_the_first(tmp_path):
    """The paired test and the learning column must match the seed-mean F1 column."""
    rng = random.Random(2)
    base = [rng.random() * 0.5 for _ in range(120)]
    q = [int(rng.random() < 0.4) for _ in range(150)]
    _write_run(tmp_path, "baseline", base, q)
    _write_run(tmp_path, "full_finetune", [x + 0.25 for x in base], q)
    _write_run(tmp_path, "lora_rank16", [x + 0.20 for x in base], q)
    _write_run(tmp_path, "lora_rank16_seed7", [x + 0.22 for x in base], q)
    s = agg.summarise(agg.load_runs(tmp_path))
    c = s["comparisons"]["lora_rank16"]
    assert c["test"] == "bootstrap_over_seed_means"
    assert c["f1"]["diff"] == pytest.approx(-0.04)
    assert s["rows"]["lora_rank16"]["learning"] == pytest.approx(0.21)


def test_single_seed_comparison_keeps_mcnemar(tmp_path):
    rng = random.Random(3)
    base = [rng.random() * 0.5 for _ in range(50)]
    q_ref = [1] * 12 + [0] * 3 + [1] * 10
    q_oth = [0] * 12 + [1] * 3 + [1] * 10
    _write_run(tmp_path, "full_finetune", base, q_ref)
    _write_run(tmp_path, "lora_rank8", base, q_oth)
    c = agg.summarise(agg.load_runs(tmp_path))["comparisons"]["lora_rank8"]
    assert c["test"] == "mcnemar"
    assert c["mmlu"]["p_value"] == pytest.approx(0.03515625)


def test_lr_sweep_picks_by_validation_loss_only(tmp_path):
    rng = random.Random(4)
    base = [rng.random() * 0.5 for _ in range(40)]
    q = [1, 0] * 75
    for name, vl, lr, gain in [("lora_rank16", 0.95, 2e-4, 0.10), ("lora_rank16_lr1e-4", 0.99, 1e-4, 0.30),
                               ("lora_rank16_lr4e-4", 0.90, 4e-4, 0.05)]:
        _write_run(tmp_path, name, [x + gain for x in base], q,
                   {"val_loss": vl, "learning_rate": lr, "wall_clock_seconds": 1})
    s = agg.summarise(agg.load_runs(tmp_path))
    # Lowest val loss wins even though another rate has the best TEST score.
    assert s["lr_sweep"]["lora_rank16"]["best"] == "lora_rank16_lr4e-4"
    md = agg.render_markdown(s)
    assert "Learning-rate sweep" in md and "0.0004" in md


def test_recall_metric_ignores_extra_words():
    from src.evaluation.metrics import answer_contained, compute_em_f1, token_recall

    assert token_recall("The answer is Paris, France.", "Paris") == 1.0
    assert answer_contained("It was built in 1991.", "1991") == 1.0
    assert answer_contained("19910", "1991") == 0.0
    m = compute_em_f1(["It was built in 1991."], ["1991"])
    assert m["f1"] < m["recall"] == m["contains"] == 1.0


def test_shipped_mmlu_cache_of_another_size_is_resampled(tmp_path, monkeypatch):
    from src.config import load_config
    from src.evaluation import forgetting

    cfg = load_config(ROOT / "configs" / "full_finetune.yaml").forgetting_eval
    assert cfg.sample_size == 1000
    cache = tmp_path / "mmlu.jsonl"
    cache.write_text("\n".join(json.dumps({"subject": "x", "question": "q", "choices": list("abcd"), "answer": 0})
                               for _ in range(150)) + "\n")
    called = {}

    def fake_sample(examples, sample_size, seed):
        called["n"] = sample_size
        return [{"subject": "x"}] * sample_size

    monkeypatch.setattr(forgetting, "stratified_sample_by_subject", fake_sample)
    import sys
    import types

    fake_ds = types.SimpleNamespace(load_dataset=lambda *a, **k: {"test": [{"subject": "x"}]})
    monkeypatch.setitem(sys.modules, "datasets", fake_ds)
    out = forgetting.load_mmlu_subset(cfg, cache)
    assert called["n"] == 1000 and len(out) == 1000
