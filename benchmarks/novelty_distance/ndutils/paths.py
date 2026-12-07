"""Common paths for the novelty-distance benchmarks (N1-N8).

Each root can be overridden by an environment variable; the defaults are the Lucia layout.
See the "Paths" section of the repository README.
"""

import os
from pathlib import Path


def _env(name, default):
    return Path(os.environ.get(name, default))


SCRATCH = _env("XTALDIST_SCRATCH", "/path/to/xtaldist_workspace")
DEV = _env("XTALDIST_DEV", SCRATCH / "xtaldist_development")
XTALDIST = _env("XTALDIST_REPO", DEV / "xtaldist-dev")
INV = _env("XTALDIST_INV", DEV / "xtaldist_inv")
EXPERIMENTS = _env("XTALDIST_EXPERIMENTS", DEV / "xtaldist_experiments")
DATA_ROOT = _env("XTALDIST_DATA", DEV / "data")
ALEXANDRIA = _env("XTALDIST_ALEXANDRIA", SCRATCH / "alexandria_full_db" / "alexandria_mv1_featurized")
EXTERNAL = _env("XTALDIST_EXTERNAL_CODE", DEV / "external")

# datasets
ALEX_MP20_DIR = INV / "data" / "alex_mp_20"
MP20_DIR = DATA_ROOT / "mp20"
XTALMET_DIR = DATA_ROOT / "xtalmet_models"
ALEX_PARQUET_DIR = ALEXANDRIA / "alexandria_parquet"
ATOMIC_FEATURES_DIR = ALEXANDRIA / "alexandria_atomic_features"
POLYMORPH_CACHE = (
    EXPERIMENTS / "elemental_embeddings_pipeline"
    / "elemental_embeddings" / "polymorph_metadata_cache.parquet"
)
T5_FIGURES = XTALDIST / "benchmarks" / "elemental_embeddings_benchmarking" / "figures"
STATIC_EMB_H5 = (
    EXPERIMENTS / "elemental_embeddings_pipeline"
    / "elemental_embeddings" / "global_mean_embeddings.h5"
)

# external code (cloned)
CFTD_REPO = EXTERNAL / "cftd"
TNOVD_REPO = EXTERNAL / "TransportNoveltyDistance"
PETTIFOR_JSON = CFTD_REPO / "CFTD" / "files" / "mod_petti.json"
CFTD_GNN_CKPT = CFTD_REPO / "checkpoints" / "gcn_mp20_petti.pt"
TNOVD_GNN_CKPT = TNOVD_REPO / "checkpoints" / "gcn_mp20_hidden32.pt"

# benchmark-local output
BASE = XTALDIST / "benchmarks" / "novelty_distance"
DATA_DIR = BASE / "data"
FEATURES_DIR = DATA_DIR / "features"
FIG_DIR = XTALDIST / "figures"
LOG_DIR = BASE / "logs"

for _d in (DATA_DIR, FEATURES_DIR, FIG_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)
