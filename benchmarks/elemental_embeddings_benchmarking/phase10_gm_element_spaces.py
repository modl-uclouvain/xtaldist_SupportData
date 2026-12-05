#!/usr/bin/env python3
"""Phase 10: RQ1-RQ4 for the learned element spaces (DESIGN_element_spaces.md, T1).

Runs the four tests of phase1_representational_quality.py (linear probing, k-NN Jaccard, UMAP
trustworthiness, analogies) on the 84 well-determined elements of the GM spaces (Z = 1-94 without
He, Ne, Ar, Po, At, Rn, Fr, Ra, Kr, Xe), for
  G4 G8 G12 (structural network U), G4c G8c G12c (centred), C4 C8 C12 (composition Z),
  P4 P8 P12 (MatterVial PCA), S4 S8 S12 (substitution PCA),
  MatterVial-832, Substitution-98, Pettifor-1, Random-832, Random-4/8/12 (seed 42).
Every embedding is restricted to the same 84 elements, so the baseline rows differ from the v5
table (89 elements). RQ1-RQ4 are invariant to a common translation of the vectors (RQ1 standardises,
RQ2-RQ4 use differences), so the centred rows are expected to equal the delivered ones up to the
UMAP seed behaviour; they are kept as a check.

Usage (xtaldist_env)
  python phase10_gm_element_spaces.py [--out elemental_embeddings/phase10_gm_rq.json]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
import phase1_representational_quality as p1  # noqa: E402
from utils.embedding_utils import get_element_info, load_embeddings_h5  # noqa: E402
from xtaldist.embeddings import (GM_UNDETERMINED, Embedding, _pettifor,  # noqa: E402
                                 _substitution, load_embeddings)

DIMS = (4, 8, 12)


def embeddings_84():
    gm = load_embeddings(Embedding.GM_ELEMENT_SPACE, route="net", dim=8)
    els = sorted(s for s in gm if s not in GM_UNDETERMINED)
    E = {}
    for d in DIMS:
        E[f"G{d}"] = load_embeddings(Embedding.GM_ELEMENT_SPACE, route="net", dim=d)
    for d in DIMS:
        E[f"G{d}c"] = load_embeddings(Embedding.GM_ELEMENT_SPACE, route="net", dim=d, centre=True)
    for d in DIMS:
        E[f"C{d}"] = load_embeddings(Embedding.GM_ELEMENT_SPACE, route="comp", dim=d)
    for d in DIMS:
        E[f"P{d}"] = load_embeddings(Embedding.MATTERVIAL_PCA, pca_dim=d)
    for d in DIMS:
        E[f"S{d}"] = load_embeddings(Embedding.SUBSTITUTION_PCA, pca_dim=d)
    E["MatterVial-832"] = load_embeddings_h5(_HERE / "elemental_embeddings" / "global_mean_embeddings.h5")
    E["Substitution-98"] = _substitution()
    E["Pettifor-1"] = _pettifor()
    for name, dim in (("Random-832", 832), *((f"Random-{d}", d) for d in DIMS)):
        R = np.random.default_rng(42).standard_normal((len(els), dim))
        R /= np.linalg.norm(R, axis=1, keepdims=True)
        E[name] = dict(zip(els, R))
    out = {}
    for name, emb in E.items():
        miss = [s for s in els if s not in emb]
        if miss:
            raise SystemExit(f"{name}: no vector for {miss}")
        out[name] = {s: np.asarray(emb[s], float) for s in els}
    return out, els


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=_HERE / "elemental_embeddings" / "phase10_gm_rq.json")
    ap.add_argument("--figures-dir", type=Path, default=_HERE / "figures" / "phase10")
    ap.add_argument("--skip-rq3", action="store_true", help="debug only")
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    args.figures_dir.mkdir(parents=True, exist_ok=True)
    embs, els = embeddings_84()
    info = get_element_info()
    res = {"config": {"elements": els, "n_elements": len(els),
                      "element_set": "GM 86 elements without Kr and Xe (not well determined)",
                      "random_seed": 42, "rq2_k": 5, "rq3_k_values": [5, 10, 20],
                      "embeddings": list(embs)}}
    res["rq1"] = p1.rq1_linear_probing(embs, info, args.figures_dir, prefix="phase10_")
    res["rq2"] = p1.rq2_knn_jaccard(embs, info, args.figures_dir, prefix="phase10_")
    res["rq2_mean_over_properties"] = {k: float(np.nanmean(list(v.values()))) for k, v in res["rq2"].items()}
    res["rq3"] = {} if args.skip_rq3 else p1.rq3_trustworthiness(embs, args.figures_dir, prefix="phase10_")
    res["rq4"] = p1.rq4_analogy(embs, args.figures_dir, prefix="phase10_")
    dropped = [a[4] for a in p1.ANALOGY_PAIRS if not all(s in els for s in a[:4])]
    res["rq4_dropped_analogies"] = {"n": len(dropped), "which": dropped,
                                    "n_total": len(p1.ANALOGY_PAIRS)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1, default=float))
    print(f"wrote {args.out}")
    for name in embs:
        r1 = res["rq1"][name]
        print(f"{name:16s} RQ1 {np.nanmean(list(r1.values())):.3f}  RQ2 {res['rq2_mean_over_properties'][name]:.3f}"
              f"  RQ3(k=5) {res['rq3'].get(name, {}).get('trustworthiness', [np.nan])[0]:.3f}"
              f"  RQ4 {res['rq4'][name]['top1_accuracy']:.3f} ({res['rq4'][name]['answered']})")


if __name__ == "__main__":
    main()
