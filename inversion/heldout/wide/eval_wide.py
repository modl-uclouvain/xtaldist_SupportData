"""T2 wrapper around eval_pipeline_pruned.py (unchanged) that keeps --top_n classes of N and --top_sg classes
of SG. The shared pipeline calls phase1_nsg(..., top_k=args.top_n) for both heads, so --top_sg has no effect
there; this wrapper replaces phase1_nsg before the pipeline imports it. All other arguments pass through.
"""
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # xtaldist_inv/
sys.path.insert(0, str(ROOT))
import eval_pipeline  # noqa: E402

_orig = eval_pipeline.phase1_nsg
TOP_SG = int(sys.argv[sys.argv.index("--top_sg") + 1])


def phase1_nsg(nsg_model, r_vector, lattice_params, device, top_k=5):
    """top_k classes of N (from --top_n) and TOP_SG classes of SG; same return format as the original."""
    top_n, _, p_n = _orig(nsg_model, r_vector, lattice_params, device, top_k=top_k)
    _, top_sg, p_sg = _orig(nsg_model, r_vector, lattice_params, device, top_k=TOP_SG)
    return top_n, top_sg, {"n_probs": p_n["n_probs"], "sg_probs": p_sg["sg_probs"]}


eval_pipeline.phase1_nsg = phase1_nsg
sys.argv[0] = str(ROOT / "eval_pipeline_pruned.py")
runpy.run_path(sys.argv[0], run_name="__main__")
