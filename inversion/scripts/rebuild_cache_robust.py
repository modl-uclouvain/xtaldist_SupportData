"""rebuild_cache.py with a pool that survives worker deaths (v6 MP-20 cache, 2026-12-02).

AlexandriaDataset._populate_indices uses multiprocessing.Pool.imap_unordered; when a worker dies inside a task (killed,
segfault in a C extension) the pool replaces it, the task's result never arrives and the main process waits forever
(mp20_cache jobs 17217812 and 17229117 hung on the MP-20 val split, 322 entries left, all processes idle). This script
replaces only that method: every structure is computed in its own forked child (features identical: same
_worker_init / _compute_features_worker, same h5 fields), with a per-structure timeout. A child that dies or times out
is recorded in --failures (index, exit code or timeout) and its row stays uncached; everything else is written.
Arguments as rebuild_cache.py plus --timeout and --failures.
"""
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "common"))

import multiprocessing as mp

import h5py

import alexandria_dataset as ad

FIELDS = ("r_vector", "amd_geom", "amd_chem", "amd_lat", "lattice_params", "pymatgen_prim_params", "wyckoff_hist",
          "chem_emb", "occupation", "sg", "count", "composition_histogram", "assignment_matrix")
TIMEOUT, FAILURES = 600.0, None


def _child(task, conn):
    try:
        conn.send(ad._compute_features_worker(task))
    finally:
        os._exit(0)


def _populate_indices(self, indices, initial, total):
    if not indices:
        return
    ad._worker_init(self.element_dict, self.k, self.k_lat, self.chem_dim, self.pca_dim, self.embedding,
                    self.embedding_composition, self.embedding_h5_path, self.element_to_idx, self.comp_element_dict)
    df, cols = self.df, [self.df.columns.get_loc(c) for c in ("cell", "positions", "atomic_numbers")]
    ctx, pending, running, failed, done = mp.get_context("fork"), list(indices), {}, [], 0
    t_start = time.time()
    with h5py.File(self.cache_path, "a") as h5f:
        while pending or running:
            while pending and len(running) < self.n_workers:
                i = pending.pop(0)
                r, w = ctx.Pipe(False)
                p = ctx.Process(target=_child, args=((i, *(df.iat[i, c] for c in cols)), w))
                p.start()
                w.close()
                running[i] = (p, r, time.time())
            busy = True
            for i, (p, r, t0) in list(running.items()):
                res = None
                if r.poll():
                    try:
                        res = r.recv()
                    except EOFError:
                        res = "died"
                elif not p.is_alive():
                    res = "died"
                elif time.time() - t0 > TIMEOUT:
                    p.kill()
                    res = "timeout"
                if res is None:
                    continue
                busy = False
                p.join()
                r.close()
                del running[i]
                if isinstance(res, str):
                    failed.append(dict(index=int(i), reason=res, exitcode=p.exitcode, seconds=round(time.time() - t0, 1)))
                    print(f"FAILED index {i}: {res} exitcode {p.exitcode}", flush=True)
                elif res[1] is None:
                    failed.append(dict(index=int(i), reason="error", error=str(res[2])))
                    print(f"Error building structure {i}: {res[2]}", flush=True)
                else:
                    for k, v in zip(FIELDS, res[1:]):
                        h5f[k][i] = v
                    h5f["cached"][i] = True
                done += 1
                if done % 512 == 0:
                    h5f.flush()
                    print(f"{self.cache_path.name}: {initial + done}/{total} ({time.time() - t_start:.0f}s)", flush=True)
            if busy:
                time.sleep(0.05)
        h5f.flush()
    print(f"{self.cache_path.name}: processed {done}, failed {len(failed)}", flush=True)
    if FAILURES:
        old = json.loads(Path(FAILURES).read_text()) if Path(FAILURES).exists() else {}
        old[self.cache_path.name] = failed
        Path(FAILURES).write_text(json.dumps(old, indent=1))


if __name__ == "__main__":
    argv = sys.argv[1:]
    for flag in ("--timeout", "--failures"):
        if flag in argv:
            j = argv.index(flag)
            val = argv[j + 1]
            del argv[j:j + 2]
            if flag == "--timeout":
                TIMEOUT = float(val)
            else:
                FAILURES = val
    sys.argv = [sys.argv[0]] + argv
    ad.AlexandriaDataset._populate_indices = _populate_indices
    import rebuild_cache
    rebuild_cache.main()
