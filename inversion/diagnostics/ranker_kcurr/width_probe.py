"""Run train_wyckoff_ranker.main() unchanged, recording the candidate width of the first batch
each loader yields per epoch (true + K negatives -> width K+1 when the K schedule reaches workers)."""
import sys, time
sys.path.insert(0, "/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv")
sys.path.insert(0, "/path/to/xtaldist_workspace/xtaldist_development/xtaldist_inv/wyckoff")
import wyckoff.train_wyckoff_ranker as T
orig = T.run_epoch
def probe(model, loader, *a, **kw):
    first = next(iter(loader))
    t0 = time.time()
    out = orig(model, loader, *a, **kw)
    print(f"PROBE split={'train' if a[3] else 'eval'} width={first['candidates'].shape[1]} "
          f"n_batches={len(loader)} seconds={time.time()-t0:.1f}", flush=True)
    return out
T.run_epoch = probe
# --limit is ignored when the negative cache pickle exists; subset rows here instead.
import os
LIM = int(os.environ.get("PROBE_LIMIT", "0"))
if LIM:
    orig_init = T.WyckoffNegativeSamplingDataset.__init__
    def init(self, *a, **kw):
        orig_init(self, *a, **kw)
        self.indices = self.indices[:LIM]
    T.WyckoffNegativeSamplingDataset.__init__ = init
sys.argv = ["train_wyckoff_ranker.py"] + sys.argv[1:]
T.main()
