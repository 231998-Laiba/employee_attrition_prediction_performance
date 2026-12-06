"""Write the key results of docs/model_report.json as a GitHub Actions job summary (Markdown)."""
import json
import os
from pathlib import Path

r = json.loads((Path(__file__).resolve().parent.parent / "docs" / "model_report.json").read_text(encoding="utf-8"))
c = r["models"][r["champion"]]
n = r["novelty"]
pp = r["paper_protocol"]
lines = [
    "## RetainIQ - training results",
    f"Champion **{r['champion']}** v{r['model_version']}: test accuracy **{c['accuracy']:.1%}**, ROC-AUC {c['roc_auc']:.3f}, "
    f"nested-CV accuracy {r['nested_cv'][r['champion']]['accuracy']['mean']:.1%}",
    "",
    "### Paper protocol search",
    "| Protocol | RF dept-mean acc | LR dept-mean acc | Gap to paper |",
    "|---|---|---|---|",
    f"| Paper (published) | {r['paper']['headline_accuracy']['Random Forest']:.3f} | {r['paper']['headline_accuracy']['Logistic Regression']:.3f} | - |",
    *[f"| {k} | {v['rf_department_mean_accuracy']:.3f} | {v['lr_department_mean_accuracy']:.3f} | {v['mean_abs_gap']:.3f} |"
      for k, v in pp["protocols"].items()],
    "",
    f"### Novelty: {n['name']} ({n['n_models']} plausible models)",
    "| Budget | Single-model worst 5% | P(loss) | Robust worst 5% | P(loss) |",
    "|---|---|---|---|---|",
    *[f"| ${p['budget']:,} | ${p['naive']['cvar05']:,.0f} | {p['naive']['probability_of_loss']:.1%} | "
      f"**${p['robust']['cvar05']:,.0f}** | {p['robust']['probability_of_loss']:.1%} |" for p in n["budget_curve"]],
]
text = "\n".join(lines) + "\n"
target = os.environ.get("GITHUB_STEP_SUMMARY")
if target:
    with open(target, "a", encoding="utf-8") as fh:
        fh.write(text)
print(text)
