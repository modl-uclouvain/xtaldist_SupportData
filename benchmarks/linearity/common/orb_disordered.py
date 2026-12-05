#!/usr/bin/env python3
"""
Disorder-capable ORB v3 structure embedding (baseline for E9-E11).

Standard ORB requires ordered structures: MoleculeGNS.featurize_nodes does

    atom_emb(batch.node_features["atomic_numbers"].long())  ==  W[Z]

i.e. a plain embedding-table lookup.  For disordered sites we instead feed
a SOFT one-hot occupancy vector S_i (S_i[Z] = occupancy of element Z at
site i) through the SAME embedding matrix:

    h_i = S_i @ W[:118]  ==  sum_Z occ_Z * W[Z]

At full occupancy S_i is a one-hot row, so h_i = W[Z] exactly — this is
the endpoint regression test: the soft path on an ordered structure must
reproduce stock ORB outputs to numerical precision.

The graph geometry is built from majority-species atomic numbers (they are
not used by the encoder once featurize_nodes is patched); the soft one-hot
is injected via atoms.info["node_features"]["atomic_numbers_embedding"],
which ase_atoms_to_atom_graphs honors as an override.

Pooled representation (like MatterVial's ORBFeaturizer): mean over nodes of
  - initial atom embedding (computed by us: S @ W)
  - encoder node-MLP output
  - every GNN-stack node-MLP output
concatenated into one flat vector.

Environment: orb_env (torch 2.7, orb-models, pymatgen, ase).
Weights: cached in ~/.cache/cached_path (offline OK).

CLI self-test:
    python common/orb_disordered.py
runs the endpoint regression test (ordered NaCl/KCl, stock vs soft path)
and a NaCl -> KCl alchemical midpoint sanity check.
"""

from __future__ import annotations

import logging

import numpy as np

logger = logging.getLogger("orb_disordered")

N_ELEMENTS = 118  # one-hot dim used by ORB featurization (index = Z)


def load_model(device: str = "cpu", precision: str = "float32-high"):
    """Load pretrained ORB v3 conservative (inf, OMat) and patch featurize_nodes
    for soft (occupancy-weighted) atom embeddings."""
    import torch
    from orb_models.forcefield import pretrained

    orbff = pretrained.orb_v3_conservative_inf_omat(
        device=torch.device(device), precision=precision, compile=False)
    gns = orbff.model

    W = gns.atom_emb.embeddings.weight  # (119, emb_size); row Z = embedding of Z

    def featurize_nodes_soft(batch):
        one_hot = batch.node_features["atomic_numbers_embedding"]
        atomic_embedding = one_hot.to(W.dtype) @ W[:N_ELEMENTS]
        feature_names = [k for k in gns.node_feature_names if k != "feat"]
        return torch.cat(
            [atomic_embedding,
             *[batch.node_features[k] for k in feature_names]], dim=-1)

    gns.featurize_nodes = featurize_nodes_soft
    return orbff


def soft_onehot(structure, dtype=np.float32) -> np.ndarray:
    """(n_sites, 118) occupancy-weighted soft one-hot: S[i, Z] = occ_Z(site i)."""
    n = len(structure)
    S = np.zeros((n, N_ELEMENTS), dtype=dtype)
    for i, site in enumerate(structure):
        for el, occ in site.species.items():
            S[i, el.Z] += float(occ)
    return S


def structure_to_graph(structure, orbff):
    """pymatgen Structure (possibly disordered) -> ORB AtomGraphs with the
    soft one-hot node feature override."""
    import torch
    from ase import Atoms
    from orb_models.forcefield import atomic_system

    # Majority species only for atoms.numbers (geometry/topology bookkeeping;
    # the encoder input comes from the soft one-hot override below).
    numbers = np.array([
        max(site.species.items(), key=lambda kv: kv[1])[0].Z
        for site in structure
    ], dtype=int)
    atoms = Atoms(numbers=numbers,
                  positions=np.asarray(structure.cart_coords),
                  cell=np.asarray(structure.lattice.matrix),
                  pbc=True)
    atoms.info["node_features"] = {
        "atomic_numbers_embedding": torch.from_numpy(soft_onehot(structure))
    }
    return atomic_system.ase_atoms_to_atom_graphs(
        atoms, orbff.system_config, device=None)


def orb_embedding(structure, orbff) -> np.ndarray:
    """Mean-pooled node embeddings from atom_emb + encoder + each GNN stack,
    concatenated into one flat vector."""
    import torch

    gns = orbff.model
    W = gns.atom_emb.embeddings.weight

    graph = structure_to_graph(structure, orbff)

    pooled = {}
    hooks = []

    def make_hook(name):
        def hook(module, args, output):
            if isinstance(output, torch.Tensor) and output.numel() > 0:
                pooled[name] = output.detach().mean(dim=0).cpu().numpy()
        return hook

    hooks.append(gns._encoder._node_fn.mlp.register_forward_hook(
        make_hook("encoder")))
    for i, stack in enumerate(gns.gnn_stacks):
        hooks.append(stack._node_mlp.mlp.register_forward_hook(
            make_hook(f"gnn_{i}")))
    try:
        with torch.no_grad():
            gns(graph)
    finally:
        for h in hooks:
            h.remove()

    # Initial atom embedding: computed directly (featurize_nodes is patched,
    # so atom_emb itself never fires)
    S = torch.from_numpy(soft_onehot(structure)).to(W.dtype)
    init = (S @ W[:N_ELEMENTS]).mean(dim=0).cpu().numpy()

    parts = [init] + [pooled["encoder"]] + \
        [pooled[f"gnn_{i}"] for i in range(len(gns.gnn_stacks))]
    return np.concatenate(parts)


# ---------------------------------------------------------------- self test

def _self_test():
    """Endpoint regression test + alchemical midpoint sanity check."""
    import numpy as np
    from pymatgen.core import Lattice, Structure

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s")

    lat = Lattice.cubic(5.64)  # NaCl
    s0 = Structure(lat, ["Na", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    s1 = Structure(lat, ["K", "Cl"], [[0, 0, 0], [0.5, 0.5, 0.5]])
    sx = Structure(lat, [{"Na": 0.5, "K": 0.5}, "Cl"],
                   [[0, 0, 0], [0.5, 0.5, 0.5]])

    logger.info("Loading ORB v3 (cpu) ...")
    orbff = load_model()

    # --- stock (unpatched) reference on ordered structures ---
    from orb_models.forcefield import atomic_system
    from pymatgen.io.ase import AseAtomsAdaptor
    import torch

    gns = orbff.model
    soft_fn = gns.featurize_nodes  # patched

    def stock_embedding(structure):
        gns.featurize_nodes = type(gns).featurize_nodes.__get__(gns)
        pooled = {}
        hooks = [gns._encoder._node_fn.mlp.register_forward_hook(
            lambda m, a, o: pooled.__setitem__("enc", o.detach()))]
        try:
            atoms = AseAtomsAdaptor().get_atoms(structure)
            graph = atomic_system.ase_atoms_to_atom_graphs(
                atoms, orbff.system_config, device=None)
            with torch.no_grad():
                gns(graph)
        finally:
            for h in hooks:
                h.remove()
            gns.featurize_nodes = soft_fn  # restore patched version
        return pooled["enc"].mean(dim=0).cpu().numpy()

    def soft_embedding_encoder(structure):
        graph = structure_to_graph(structure, orbff)
        pooled = {}
        hooks = [gns._encoder._node_fn.mlp.register_forward_hook(
            lambda m, a, o: pooled.__setitem__("enc", o.detach()))]
        try:
            with torch.no_grad():
                gns(graph)
        finally:
            for h in hooks:
                h.remove()
        return pooled["enc"].mean(dim=0).cpu().numpy()

    print("=" * 60)
    print("Endpoint regression test: stock vs soft path (ordered structures)")
    for name, s in [("NaCl", s0), ("KCl", s1)]:
        ref = stock_embedding(s)
        soft = soft_embedding_encoder(s)
        diff = np.abs(ref - soft).max()
        print(f"  {name}: max |stock - soft| = {diff:.3e}  "
              f"({'PASS' if diff < 1e-5 else 'FAIL'})")

    print("=" * 60)
    print("Alchemical midpoint sanity check (Na0.5K0.5Cl)")
    v0 = orb_embedding(s0, orbff)
    vx = orb_embedding(sx, orbff)
    v1 = orb_embedding(s1, orbff)
    assert np.isfinite(vx).all(), "non-finite embedding at midpoint!"
    lin = 0.5 * v0 + 0.5 * v1
    delta = np.linalg.norm(vx - lin) / np.linalg.norm(v1 - v0)
    print(f"  embedding dim: {len(vx)}")
    print(f"  delta_orb(0.5) = {delta:.4f}")
    print("=" * 60)
    print("Self-test done.")


if __name__ == "__main__":
    _self_test()
