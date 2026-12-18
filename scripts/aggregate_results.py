#!/usr/bin/env python
"""Step 8: collect every results/*_eval.json and *_train.json into one comparison.

Writes
  results/summary.md    the tables for the README
  results/summary.json  the same numbers, machine-readable
  results/learn_forget.svg  learning (task F1 gain) against forgetting (MMLU change),
                            the view used by Biderman et al. (TMLR 2024), "LoRA Learns
                            Less and Forgets Less"

Each run is compared with full fine-tuning (the reference) on the SAME test examples and
MMLU questions: paired bootstrap for F1, exact McNemar for EM and MMLU, Holm-corrected over
all runs. Runs evaluated before per-example scores were saved only get their averages and a
Wilson interval; the table says so instead of guessing.

No GPU or torch needed:  python scripts/aggregate_results.py [--results-dir results]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.evaluation.stats import holm, mcnemar_exact, paired_bootstrap, seed_summary, wilson_ci  # noqa: E402

REFERENCE = "full_finetune"
BASELINE = "baseline"
SEED_RE = re.compile(r"_seed(\d+)$")
LR_RE = re.compile(r"_lr[0-9.e+-]+$")


def group_name(run_name: str) -> str:
    return SEED_RE.sub("", run_name)


def load_runs(results_dir: Path) -> dict[str, list[dict]]:
    """{group: [run, ...]} where run = {"name", "eval", "train" (or None)}."""
    groups: dict[str, list[dict]] = {}
    for f in sorted(results_dir.glob("*_eval.json")):
        name = f.name[: -len("_eval.json")]
        ev = json.loads(f.read_text())
        tr_path = results_dir / f"{name}_train.json"
        tr = json.loads(tr_path.read_text()) if tr_path.exists() else None
        groups.setdefault(group_name(name), []).append({"name": name, "eval": ev, "train": tr})
    return groups


def _pct(x: float | None, signed: bool = False) -> str:
    if x is None:
        return "—"
    return f"{100 * x:+.2f}" if signed else f"{100 * x:.2f}"


def _p(x: float | None) -> str:
    if x is None:
        return "—"
    return "<0.001" if x < 0.001 else f"{x:.3f}"


def _per_example(run: dict) -> dict[str, dict] | None:
    rows = run["eval"].get("per_example")
    return {r["id"]: r for r in rows} if rows else None


def _per_question(run: dict) -> list[int] | None:
    return run["eval"].get("mmlu", {}).get("per_question")


def _mean_by_id(runs: list[dict], key: str) -> dict[str, float] | None:
    """Per-example score averaged over a group's seeds (None if any seed lacks per-example scores)."""
    tables = [_per_example(r) for r in runs]
    if not tables or not all(tables):
        return None
    ids = set.intersection(*(set(t) for t in tables))
    return {i: sum(float(t[i][key]) for t in tables) / len(tables) for i in ids}


def _mean_by_question(runs: list[dict]) -> list[float] | None:
    qs = [_per_question(r) for r in runs]
    if not qs or not all(qs) or len({len(q) for q in qs}) != 1:
        return None
    return [sum(col) / len(col) for col in zip(*qs, strict=True)]


def compare(ref_runs: list[dict], other_runs: list[dict]) -> dict:
    """Paired comparison of one run group against the reference group, on the same items.

    With one seed on each side, EM and MMLU are 0/1 per item and get the exact McNemar test.
    With several seeds, each item's score is first averaged over that group's seeds (so the
    test uses every seed, not only the first one), the scores are no longer 0/1, and all three
    metrics get the paired bootstrap instead.
    """
    out: dict = {}
    single = len(ref_runs) == 1 and len(other_runs) == 1
    a_f1, b_f1 = _mean_by_id(ref_runs, "f1"), _mean_by_id(other_runs, "f1")
    a_em, b_em = _mean_by_id(ref_runs, "em"), _mean_by_id(other_runs, "em")
    if a_f1 and b_f1:
        ids = sorted(set(a_f1) & set(b_f1))
        out["f1"] = paired_bootstrap([a_f1[i] for i in ids], [b_f1[i] for i in ids])
        ea, eb = [a_em[i] for i in ids], [b_em[i] for i in ids]
        out["em"] = mcnemar_exact([int(x) for x in ea], [int(y) for y in eb]) if single else paired_bootstrap(ea, eb)
    qa, qb = _mean_by_question(ref_runs), _mean_by_question(other_runs)
    if qa and qb and len(qa) == len(qb):
        out["mmlu"] = mcnemar_exact([int(x) for x in qa], [int(y) for y in qb]) if single else paired_bootstrap(qa, qb)
    out["test"] = "mcnemar" if single else "bootstrap_over_seed_means"
    return out


def summarise(groups: dict[str, list[dict]]) -> dict:
    base_mmlu = None
    if BASELINE in groups:
        base_mmlu = groups[BASELINE][0]["eval"]["mmlu"]["accuracy"]
    base_f1 = groups[BASELINE][0]["eval"]["task_metrics"]["f1"] if BASELINE in groups else None

    rows = {}
    for g, runs in groups.items():
        f1s = [r["eval"]["task_metrics"]["f1"] for r in runs if "task_metrics" in r["eval"]]
        ems = [r["eval"]["task_metrics"]["em"] for r in runs if "task_metrics" in r["eval"]]
        recs = [r["eval"]["task_metrics"]["recall"] for r in runs if "recall" in r["eval"].get("task_metrics", {})]
        vls = [r["train"]["val_loss"] for r in runs if r["train"] and r["train"].get("val_loss") is not None]
        mm = [r["eval"]["mmlu"]["accuracy"] for r in runs]
        n_mmlu = runs[0]["eval"]["mmlu"]["n"]
        first_tr = runs[0]["train"] or {}
        row = {
            "runs": [r["name"] for r in runs],
            "f1": seed_summary(f1s) if f1s else None,
            "em": seed_summary(ems) if ems else None,
            "recall": seed_summary(recs) if recs else None,
            "val_loss": sum(vls) / len(vls) if vls else None,
            "learning_rate": first_tr.get("learning_rate"),
            "mmlu": seed_summary(mm),
            "mmlu_wilson": wilson_ci(round(mm[0] * n_mmlu), n_mmlu),
            "n_test": runs[0]["eval"].get("task_metrics", {}).get("n"),
            # Seed means, so these agree with the F1 / MMLU columns of the same table.
            "learning": (sum(f1s) / len(f1s) - base_f1) if (f1s and base_f1 is not None) else None,
            "forgetting": (sum(mm) / len(mm) - base_mmlu) if base_mmlu is not None else None,
            "train_hours": first_tr.get("wall_clock_seconds", 0) / 3600 if first_tr else None,
            "peak_memory_gb": (first_tr.get("peak_memory_mb") or 0) / 1000 if first_tr.get("peak_memory_mb") else None,
            "trainable_params": first_tr.get("trainable_params"),
            "adapter": (first_tr.get("adapter") or {}).get("variant"),
            "has_per_example": bool(_per_example(runs[0])),
        }
        rows[g] = row

    comparisons: dict[str, dict] = {}
    if REFERENCE in groups:
        ref = groups[REFERENCE]
        for g, runs in groups.items():
            if g == REFERENCE:
                continue
            comparisons[g] = compare(ref, runs)
        for metric in ("f1", "em", "mmlu"):
            adj = holm({g: c[metric]["p_value"] for g, c in comparisons.items() if metric in c})
            for g, p in adj.items():
                comparisons[g][metric]["p_holm"] = p
    return {"rows": rows, "comparisons": comparisons, "reference": REFERENCE, "baseline": BASELINE,
            "lr_sweep": lr_sweep(rows)}


def lr_sweep(rows: dict) -> dict[str, dict]:
    """{family: {"runs": {group: val_loss}, "best": group}} for every family run at >1 learning rate.

    A family is a run name without its "_lr<rate>" suffix (lora_rank16, lora_rank16_lr1e-4, ...).
    The best rate is chosen by VALIDATION loss only, so the test split never influences the choice.
    """
    fams: dict[str, dict[str, float]] = {}
    for g, r in rows.items():
        if r.get("val_loss") is not None:
            fams.setdefault(LR_RE.sub("", g), {})[g] = r["val_loss"]
    return {f: {"runs": runs, "best": min(runs, key=runs.get)} for f, runs in fams.items() if len(runs) > 1}


def _order(names) -> list[str]:
    first = [n for n in (BASELINE, REFERENCE) if n in names]
    return first + sorted(n for n in names if n not in first)


def render_markdown(s: dict) -> str:
    rows, comps = s["rows"], s["comparisons"]
    L = ["## Results by run", "",
         "| Run | Task F1 % | Task EM % | MMLU % [95% CI] | F1 gain vs baseline (pts) | MMLU change vs baseline (pts) "
         "| Seeds | Train time (h) | Peak GPU memory (GB) | Trainable params |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for g in _order(rows):
        r = rows[g]

        def m(stat):
            if not stat:
                return "—"
            if stat["n_seeds"] > 1:
                return f"{100 * stat['mean']:.2f} ± {100 * stat['std']:.2f}"
            return f"{100 * stat['mean']:.2f}"

        lo, hi = r["mmlu_wilson"]
        hours = "—" if r["train_hours"] is None else f"{r['train_hours']:.2f}"
        mem = "—" if r["peak_memory_gb"] is None else f"{r['peak_memory_gb']:.1f}"
        params = "—" if r["trainable_params"] is None else f"{r['trainable_params']:,}"
        learn = "—" if g == BASELINE else _pct(r["learning"], True)
        forget = "—" if g == BASELINE else _pct(r["forgetting"], True)
        L.append(
            f"| {g} | {m(r['f1'])} | {m(r['em'])} | {m(r['mmlu'])} [{100 * lo:.1f}–{100 * hi:.1f}] | "
            f"{learn} | {forget} | {len(r['runs'])} | {hours} | {mem} | {params} |"
        )
    L += ["", "MMLU intervals are Wilson 95% intervals for one run. ± is the standard deviation over seeds.", ""]
    if comps:
        L += [f"## Paired comparison with {s['reference']} (same test examples and MMLU questions)", "",
              "| Run | Δ F1 (pts) [95% CI] | p (Holm) | Δ EM (pts) | p (Holm) | Δ MMLU (pts) | p (Holm) |",
              "|---|---|---|---|---|---|---|"]
        for g in _order(comps):
            c = comps[g]
            f1 = c.get("f1")
            em = c.get("em")
            mm = c.get("mmlu")
            L.append(
                f"| {g} | "
                + (f"{_pct(f1['diff'], True)} [{_pct(f1['ci_low'], True)}, {_pct(f1['ci_high'], True)}] | "
                   f"{_p(f1.get('p_holm'))} | " if f1 else "needs re-evaluation with per-example scores | — | ")
                + (f"{_pct(em['diff'], True)} | {_p(em.get('p_holm'))} | " if em else "— | — | ")
                + (f"{_pct(mm['diff'], True)} | {_p(mm.get('p_holm'))} |" if mm else "— | — |")
            )
        L += ["", "Δ = run minus reference. F1: paired bootstrap (10,000 resamples). EM and MMLU: exact McNemar "
                  "for single-seed runs; when a run has several seeds, each item is averaged over seeds first and "
                  "the paired bootstrap is used. p-values are Holm-corrected over all runs compared with the "
                  "reference.", ""]
    if s.get("lr_sweep"):
        L += ["## Learning-rate sweep (chosen on validation loss)", "",
              "| Method | Run | Learning rate | Val loss | Chosen |", "|---|---|---|---|---|"]
        for fam, d in sorted(s["lr_sweep"].items()):
            for g, vl in sorted(d["runs"].items(), key=lambda kv: kv[1]):
                lr = rows[g].get("learning_rate")
                L.append(f"| {fam} | {g} | {'—' if lr is None else f'{lr:g}'} | {vl:.4f} | "
                         f"{'yes' if g == d['best'] else ''} |")
        L += ["", "Compare methods at their chosen rate. Task recall (share of gold-answer words in the "
                  "prediction) is shown beside F1 because F1 also rewards learning the terse answer style.", ""]
    rec_rows = [g for g in _order(rows) if rows[g].get("recall")]
    if rec_rows:
        L += ["## Format-insensitive task score", "", "| Run | Task F1 % | Task recall % |", "|---|---|---|"]
        for g in rec_rows:
            r = rows[g]
            L.append(f"| {g} | {100 * r['f1']['mean']:.2f} | {100 * r['recall']['mean']:.2f} |")
        L.append("")
    missing = [g for g, r in rows.items() if not r["has_per_example"]]
    if missing:
        L += [f"Evaluated before per-example scores were saved (re-run scripts/evaluate.py to enable paired "
              f"tests): {', '.join(_order(missing))}."]
    return "\n".join(L) + "\n"


def render_svg(s: dict, width: int = 560, height: int = 400) -> str:
    """Scatter of learning (x) against forgetting (y), one labelled point per run."""
    pts = [(g, r["learning"], r["forgetting"]) for g, r in s["rows"].items()
           if g != BASELINE and r["learning"] is not None and r["forgetting"] is not None]
    pad = 60
    xs = [0.0] + [x for _, x, _ in pts]
    ys = [0.0] + [y for _, _, y in pts]
    x0, x1 = min(xs) - 0.02, max(xs) + 0.05
    y0, y1 = min(ys) - 0.05, max(ys) + 0.05

    def sx(x):
        return pad + (x - x0) / (x1 - x0) * (width - 2 * pad)

    def sy(y):
        return height - pad - (y - y0) / (y1 - y0) * (height - 2 * pad)

    el = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" font-family="sans-serif" '
          f'font-size="12">',
          f'<rect width="{width}" height="{height}" fill="white"/>',
          f'<line x1="{pad}" y1="{sy(0):.1f}" x2="{width - pad}" y2="{sy(0):.1f}" stroke="#999" stroke-dasharray="4"/>',
          f'<line x1="{pad}" y1="{height - pad}" x2="{width - pad}" y2="{height - pad}" stroke="#333"/>',
          f'<line x1="{pad}" y1="{pad}" x2="{pad}" y2="{height - pad}" stroke="#333"/>',
          f'<text x="{width / 2}" y="{height - 20}" text-anchor="middle">Learning: task F1 gain over the base model (pts)</text>',
          f'<text x="18" y="{height / 2}" text-anchor="middle" transform="rotate(-90 18 {height / 2})">'
          f'Forgetting: MMLU change (pts)</text>']
    for g, x, y in pts:
        el.append(f'<circle cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="5" fill="#1f6feb"/>')
        el.append(f'<text x="{sx(x) + 8:.1f}" y="{sy(y) - 6:.1f}">{g} ({100 * x:+.1f}, {100 * y:+.1f})</text>')
    el.append("</svg>")
    return "\n".join(el) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    d = Path(args.results_dir)
    s = summarise(load_runs(d))
    (d / "summary.md").write_text(render_markdown(s))
    (d / "summary.json").write_text(json.dumps(s, indent=2))
    (d / "learn_forget.svg").write_text(render_svg(s))
    print(render_markdown(s))


if __name__ == "__main__":
    main()
