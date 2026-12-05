# Coordinate diffusion prior for the free Wyckoff parameters

Learned initialiser for the geometric fit of the tripartite decoder (N/SG → Wyckoff ranker → transport →
**geometry fit** → chemistry). It proposes free Wyckoff parameters conditioned on R_ext. The existing
L-BFGS polish refines the proposals, and selection is unchanged (lowest geometric AMD residual). This follows
DiffCSP (Jiao et al. 2023, wrapped-normal score matching on fractional coordinates) and DiffCSP++ (Jiao et al.
2024, diffusion restricted to the free Wyckoff parameters of a template). Here the conditioning is R_ext.

## Why a generative prior

These are the diagnostics behind the design, from `diagnostics/recon_fit/`.

- **The search is the bottleneck (D1, D3).** For the coords failures the pipeline cell is exact (relative error
  about 1e-8). The true parameters fit exactly at that cell and polish to a full match.
- **Required accuracy (D3).** Polishing from the true parameters plus noise N(0, σ²) recovers the structure for
  σ ≤ 0.02–0.05 and fails at σ ≥ 0.1, with 14–18 free parameters. A proposal has to land within about 0.05
  (max-abs, periodic) of one equivalent representation.
- **The target is multimodal.** Each orbit has several representative sites (site-symmetry cosets) and the cell
  has equivalent origins. Retrieved neighbours that polish to the correct structure often sit about 0.5 away
  from the extracted true parameters. Regression would average these modes, while a generative model represents
  them.
- **Budget alone stalls.** With 10× the random seeds and restarts (D1 x10), only 3 of the 60 coords rows with
  ≥ 12 free coordinates are recovered.

## Components

| file | role |
|---|---|
| `wyckoff_params.py` | free parameters of a structure in the pipeline's Wyckoff DB setting (spglib refined ITA cell, origin-shift fallback, each orbit verified by rebuilding it) |
| `extract_dataset.py` | labels for train/val/test (rows aligned with the k = 50 R_ext cache): all origin frames t ∈ {0, ¼, ½, ¾}³ that reproduce every orbit, and per orbit every representative site |
| `data.py` | samples one frame and, independently per orbit, one representative per item (symmetry augmentation); element tokens dropped with p = 0.3 |
| `diffusion.py` | VE wrapped-normal diffusion on the torus, σ ∈ [0.005, 0.5], score normalised by E\|score\|² |
| `model.py` | transformer over orbit tokens (letter, element, slot mask, log multiplicity, sin/cos of the noisy parameters), no positional encoding, so it is permutation-equivariant; global conditioning on R_ext (standardised), conventional lattice (shape) and space group |
| `sampler.py` | predictor-corrector sampler (reverse VE + Langevin), as in DiffCSP |
| `train.py` | denoising score matching; validation loss and within-basin rate (≥ 1 of M samples within 0.05 of an equivalent representation) |
| `gen_seeds.py` / `d4_eval.py` | D4: seeds for the true candidate of the D1/D1b rows (with and without elements), polished by the pipeline fit (GPU / CPU) |

## Plan and success criteria

1. Labels: extraction success ≥ 99 % on every split (checked: 300/300 train, 100/100 val, rebuild AMD residual
   at most 0.014).
2. Training (gpu partition, 1 A100). Model selection by validation loss, then by within-basin rate on 200 val
   structures.
3. D4 on the D1 rows (134 coords + 30 controls) and the D1b rows (stopped/select), compared with the D1 wide
   and x10 search and the D3 retrieval seeds. The questions are the recovered fraction, its dependence on the
   number of free parameters, the ablation with and without elements, and control harm.
4. Pipeline integration (if D4 adds rows over x10 and retrieval): seeds for the evaluated candidates are
   generated in a GPU pre-pass, cached per row and passed to `optimize_wyckoff_params` as extra starting points
   (Tier-1 pool). Then the 950-row rerun with S1b + S2 + the prior.

Leakage: trained on the train split only. Validation is used for model selection. The test rows (D1, D4 and the
950-row benchmark) are not used in training or selection.
