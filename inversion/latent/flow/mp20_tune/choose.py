"""Selection steps of the MP-20 flow tuning (tune.sh); writes the decisions as JSON next to this file.

arch: lowest best validation loss over the sweep (latent/flow/ckpt_mp20_tune/*/done.json) and the existing 1024x6
      run without dropout (latent/flow/ckpt_mp20/train_log.csv, best.pt), -> arch_selection.json.
temp TAG: among latent/l3/flow_mp20tune_<TAG>_t{1.0,0.8,0.6,0.4}/flow_diagnostics.json, the temperature whose
      d_nn_ratio_median is closest to 1 in log ratio -> temp_selection_<TAG>.json. Other diagnostics are recorded.
"""
import csv
import json
import math
import sys
from pathlib import Path

RUN = Path("/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv")
HERE = RUN / "latent/flow/mp20_tune"


def arch():
    rows = []
    for d in sorted((RUN / "latent/flow/ckpt_mp20_tune").glob("*/done.json")):
        j = json.loads(d.read_text())
        rows.append(dict(dir=str(d.parent), best_val_loss=j["best_val_loss"], best_step=j["best_step"],
                         last_step=j["last_step"], width=int(j["args"]["width"]), blocks=int(j["args"]["blocks"]),
                         dropout=float(j["args"]["dropout"])))
    log = list(csv.DictReader(open(RUN / "latent/flow/ckpt_mp20/train_log.csv")))
    b = min(log, key=lambda r: float(r["val_loss_ema"]))
    rows.append(dict(dir=str(RUN / "latent/flow/ckpt_mp20"), best_val_loss=float(b["val_loss_ema"]),
                     best_step=int(b["step"]), last_step=int(log[-1]["step"]), width=1024, blocks=6, dropout=0.0))
    assert len(rows) == 12, f"{len(rows)} of 12 configurations finished"
    sel = min(rows, key=lambda r: r["best_val_loss"])
    out = dict(rule="lowest best validation loss (EMA network, MP-20 validation split)", configs=rows,
               selected_dir=sel["dir"], selected=sel)
    (HERE / "arch_selection.json").write_text(json.dumps(out, indent=1))
    for r in sorted(rows, key=lambda r: r["best_val_loss"]):
        print(f"{r['width']:5d}x{r['blocks']} d{r['dropout']:.1f}  best {r['best_val_loss']:.4f} at {r['best_step']}"
              f" (last {r['last_step']})")
    print("selected", sel["dir"])


def temp(tag):
    rows = []
    for t in ("1.0", "0.8", "0.6", "0.4"):
        j = json.loads((RUN / f"latent/l3/flow_mp20tune_{tag}_t{t}/flow_diagnostics.json").read_text())
        rows.append(dict(temp=float(t), d_nn_ratio_median=j["d_nn_ratio_median"], no_cell=j["no_cell"],
                         samples=j["samples"], lat_residual_median=j["lat_residual_median"],
                         ref_lat_residual_median=j["test_ref_lat_residual_median"], ref_no_cell=j["test_ref_no_cell"],
                         d_nn_below_ref_p05=j["d_nn_below_test_p05"], ckpt_step=j["ckpt_step"]))
    sel = min(rows, key=lambda r: abs(math.log(r["d_nn_ratio_median"])))
    out = dict(rule="d_nn_ratio_median closest to 1 (|log ratio|); reference = MP-20 validation vectors",
               temps=rows, selected_temp=sel["temp"])
    (HERE / f"temp_selection_{tag}.json").write_text(json.dumps(out, indent=1))
    for r in rows:
        print(r)
    print("selected temperature", sel["temp"])


if __name__ == "__main__":
    arch() if sys.argv[1] == "arch" else temp(sys.argv[2])
