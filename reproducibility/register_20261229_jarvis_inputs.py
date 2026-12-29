"""Record the writer of collaborator/jarvis_evaluation/results/normalized_mae_summary.csv in the four claims
that read it (GM, 2026-12-29). make_normalized_mae_summary.py, run on results/summary_metrics_10k.csv,
data/locked_subset_jids.json and the JARVIS-DFT CSV of LARGE_DATA.md, regenerates the file to 2e-16.
Run from the repository root:  python reproducibility/register_20261229_jarvis_inputs.py
"""
from pathlib import Path

TOML = Path(__file__).resolve().parents[1] / "reproducibility" / "claims.toml"
IDS = ["jarvis_table_aamd", "jarvis_table_baselines", "jarvis_n_configs", "jarvis_gain_classical"]
SCRIPT = 'script = "collaborator/jarvis_evaluation/make_normalized_mae_summary.py"'
RUN = ('run = "python collaborator/jarvis_evaluation/make_normalized_mae_summary.py; inputs results/summary_metrics_10k.csv '
       '(collaborator/jarvis_evaluation/run_e6_sweep_10k.py), data/locked_subset_jids.json and the JARVIS-DFT CSV (LARGE_DATA.md)"')
OLD_NOTE = " No script in the repository writes normalized_mae_summary.csv."

blocks = TOML.read_text().split("[[claim]]")
done = []
for i, b in enumerate(blocks):
    cid = next((l.split('"')[1] for l in b.splitlines() if l.startswith("id = ")), None)
    if cid not in IDS:
        continue
    lines = b.split("\n")
    for j, l in enumerate(lines):
        if l.startswith("script = "):
            lines[j] = SCRIPT
        elif l.startswith("run = "):
            lines[j] = RUN
    blocks[i] = "\n".join(lines).replace(OLD_NOTE, "")
    done.append(cid)
TOML.write_text("[[claim]]".join(blocks))
print("updated", done)
