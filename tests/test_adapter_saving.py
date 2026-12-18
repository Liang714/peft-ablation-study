"""PiSSA / OLoRA checkpoints must load correctly onto the ORIGINAL base model.

These inits rewrite the base weights at the start of training. A checkpoint saved the
ordinary way only works on the rewritten base, so scripts/evaluate.py (which loads the
adapter onto the original model) would silently score the wrong weights. This test trains
a tiny random Qwen2 for a few steps on CPU, saves it the way src/training/trainer.py does,
reloads it onto an untouched copy of the base and checks the logits match.
"""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("peft")
pytest.importorskip("transformers")

from peft import LoraConfig as PeftLoraConfig  # noqa: E402
from peft import PeftModel, get_peft_model  # noqa: E402
from transformers import Qwen2Config, Qwen2ForCausalLM  # noqa: E402

from src.config import LoraConfig  # noqa: E402
from src.training.model_setup import weight_dtype_for_training  # noqa: E402
from src.training.trainer import (  # noqa: E402
    needs_weight_conversion,
    save_converted_adapter,
    snapshot_initial_adapter,
)


def _tiny_model():
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64)
    return Qwen2ForCausalLM(cfg).eval()


def _cfg(init):
    return SimpleNamespace(training=SimpleNamespace(method="lora"),
                           lora=LoraConfig(enabled=True, r=4, alpha=4, init_lora_weights=init))


def _train(model, x):
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-2)
    for _ in range(5):
        model(input_ids=x, labels=x).loss.backward()
        opt.step()
        opt.zero_grad()
    model.eval()


@pytest.mark.parametrize("init", ["pissa_niter_4", "olora"])
def test_converted_checkpoint_reproduces_the_trained_model_on_the_original_base(tmp_path, init):
    base = _tiny_model()
    original = copy.deepcopy(base)
    x = torch.randint(0, 64, (2, 10))
    model = get_peft_model(base, PeftLoraConfig(r=4, lora_alpha=4, target_modules=["q_proj", "v_proj"],
                                                init_lora_weights=init))
    cfg = _cfg(init)
    assert needs_weight_conversion(cfg)

    init_dir = snapshot_initial_adapter(model, cfg, tmp_path)
    assert model.peft_config["default"].init_lora_weights == init  # restored after the snapshot
    _train(model, x)
    with torch.no_grad():
        trained = model(input_ids=x).logits

    model.save_pretrained(str(tmp_path / "naive"))  # what the trainer used to do
    save_converted_adapter(model, tmp_path / "converted", init_dir)
    assert not init_dir.exists()

    def reload(name):
        m = PeftModel.from_pretrained(copy.deepcopy(original), str(tmp_path / name)).eval()
        with torch.no_grad():
            return m(input_ids=x).logits

    assert (reload("converted") - trained).abs().max().item() < 1e-4
    if init.startswith("pissa_niter"):
        # The naive save really is wrong: on reload peft re-runs a randomized SVD on the
        # original weights, which does not reproduce the residual the adapter was trained on.
        # (OLoRA's QR is deterministic, so its naive save happens to reload correctly, but only
        # by recomputing the init at load time; the converted adapter needs no such luck.)
        assert (reload("naive") - trained).abs().max().item() > 1e-3


def test_plain_lora_and_dora_need_no_conversion():
    assert not needs_weight_conversion(_cfg(True))
    assert not needs_weight_conversion(_cfg("gaussian"))
    full = SimpleNamespace(training=SimpleNamespace(method="full_finetune"), lora=LoraConfig())
    assert not needs_weight_conversion(full)


def test_full_finetune_keeps_fp32_master_weights():
    """fp16 weights crash under AMP; bf16 weights silently round small updates away."""
    assert weight_dtype_for_training("full_finetune", torch.float16) is torch.float32
    assert weight_dtype_for_training("full_finetune", torch.bfloat16) is torch.float32
    assert weight_dtype_for_training("full_finetune", torch.float32) is torch.float32
    assert weight_dtype_for_training("lora", torch.float16) is torch.float16
    assert weight_dtype_for_training("qlora", torch.float16) is torch.float16
    assert weight_dtype_for_training("lora", torch.bfloat16) is torch.bfloat16


def test_bf16_really_rounds_away_a_typical_full_finetune_update():
    """The reason for fp32 master weights, shown on numbers."""
    w = torch.tensor(0.02, dtype=torch.bfloat16)
    assert (w + 2e-5) == w  # the update is lost in bf16
    assert (w.float() + 2e-5) != w.float()  # and kept in fp32


@pytest.mark.parametrize("capability,expected", [((7, 5), "float16"), ((8, 0), "bfloat16"), ((8, 9), "bfloat16")])
def test_resolve_dtype_asks_the_hardware_not_the_emulation_flag(monkeypatch, capability, expected):
    """A T4 (7.5) must get fp16 even though torch reports emulated bf16 as 'supported'."""
    from src.models import loader

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda *a, **k: capability)
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *a, **k: True)
    assert loader.resolve_dtype("cuda") is getattr(torch, expected)
    assert loader.resolve_dtype("cpu") is torch.float32
