"""
Generate an interactive Plotly architecture flowchart for the Tripartite
Discrete Profiler — the new three-model architecture.

Three independently-trained models:
  1. NSGModel      (n_sg/)         — predicts atom count N and space group SG
  2. WyckoffRanker (wyckoff/)      — scores enumerated Wyckoff candidates
  3. TransportModel(transport/)    — assigns elements to Wyckoff sites

At inference, the models are chained in a 4-stage pruned pipeline:
  Stage 1: NSG prediction + lattice pruning
  Stage 2: Wyckoff enumeration + ranking (dynamic budget)
  Stage 3: Transport prediction + calibrated joint log-likelihood
  Stage 4: 3D reconstruction (top-K only)

Design follows the original generate_architecture_flowchart.py:
  - Solid arrows = forward data flow
  - Dashed arrows = gradient backpropagation (loss feedback)
  - Filled annotation boxes for nodes, invisible scatter for hover
"""

import plotly.graph_objects as go


def create_tripartite_flowchart():
    """Create the tripartite architecture flowchart."""

    # ── Color palette ──
    C_INPUT   = "#1f77b4"   # blue — shared inputs
    C_ENCODER = "#7d3c98"   # purple — shared encoder architecture
    C_LATENT  = "#e67e22"   # orange — latent / conditioning
    C_NSG     = "#2980b9"   # blue-strong — N/SG model
    C_WYCK    = "#27ae60"   # green — Wyckoff model
    C_TRANS   = "#c0392b"   # red — Transport model
    C_CONST   = "#8e44ad"   # dark purple — constraints / Sinkhorn
    C_OUTPUT  = "#16a085"   # teal — outputs
    C_LOSS    = "#e74c3c"   # red-orange — loss nodes
    C_PIPELINE= "#2c3e50"   # dark slate — pipeline stages
    C_RECON   = "#d4ac0d"   # gold — reconstruction

    # ── Node definitions ──
    # Each: x, y, label, color, description (hover text)
    nodes = [
        # ════════════════════════════════════════════════════════════════════
        # SHARED INPUTS (x=1)
        # ════════════════════════════════════════════════════════════════════
        {"x": 1, "y": 14, "label": "r_vector", "color": C_INPUT,
         "desc": "<b>Invariant Representation Vector (r_vector)</b><br>"
                 "Shape: [Batch, ~1232] (variable due to gauss_dim)<br>"
                 "Structure:<br>"
                 "&nbsp;&nbsp;[0]: lc_geo = (V/N)^(1/3)<br>"
                 "&nbsp;&nbsp;[1:201]: geometric AMD (k=200)<br>"
                 "&nbsp;&nbsp;[201:401]: chemical AMD (k=200)<br>"
                 "&nbsp;&nbsp;[401]: lc_lat = V_prim^(1/3)<br>"
                 "&nbsp;&nbsp;[402:602]: lattice AMD (k=200)<br>"
                 "&nbsp;&nbsp;[602:642]: composition descriptor (PCA d=40)<br>"
                 "&nbsp;&nbsp;[642:...]: Gaussian descriptors (variable)<br>"
                 "Extracted once from XTALDIST and cached in HDF5."},

        {"x": 1, "y": 12.5, "label": "Lattice Params [6]", "color": C_INPUT,
         "desc": "<b>Recovered Lattice Parameters</b><br>"
                 "Shape: [Batch, 6]<br>"
                 "Standard-setting [a, b, c, α, β, γ]<br>"
                 "Recovered from lattice AMD fingerprint via XTALDIST.<br>"
                 "Used as conditioning input to all three models."},

        {"x": 1, "y": 11, "label": "Composition Hist [89]", "color": C_INPUT,
         "desc": "<b>Composition Histogram (inference-time)</b><br>"
                 "Shape: [Batch, 89]<br>"
                 "Recovered from composition descriptor via NNLS:<br>"
                 "&nbsp;&nbsp;min ||E × h − D||²  s.t.  h ≥ 0<br>"
                 "E: [832, 89] elemental embedding matrix<br>"
                 "D: composition descriptor from r_vector<br>"
                 "Used as column marginals for Sinkhorn."},

        # ════════════════════════════════════════════════════════════════════
        # SHARED ENCODER (x=3) — same architecture, independently trained
        # ════════════════════════════════════════════════════════════════════
        {"x": 3, "y": 14, "label": "1D ResNet Encoder<br>(shared arch., separate weights)", "color": C_ENCODER,
         "desc": "<b>AMDEncoder (common/model.py)</b><br>"
                 "<i>Same architecture used by all 3 models, but each has<br>"
                 "independently trained weights.</i><br><br>"
                 "Input: [Batch, 2, 200] (stacked geo + chem AMD)<br>"
                 "Architecture:<br>"
                 "&nbsp;&nbsp;Conv1d(2→64, k=7, s=2) + BN + ReLU<br>"
                 "&nbsp;&nbsp;ResidualBlock1D(64→64, s=2)<br>"
                 "&nbsp;&nbsp;ResidualBlock1D(64→128, s=2)<br>"
                 "&nbsp;&nbsp;ResidualBlock1D(128→256, s=2)<br>"
                 "&nbsp;&nbsp;ResidualBlock1D(256→512, s=1)<br>"
                 "&nbsp;&nbsp;Conv1d(512→512, k=3, s=1) + Dropout<br>"
                 "Output: [Batch, 512 × 13] = [Batch, 6656]<br>"
                 "Preserves spatial ordering via strided convolutions."},

        # ════════════════════════════════════════════════════════════════════
        # MODEL 1: N/SG (x=5, upper)
        # ════════════════════════════════════════════════════════════════════
        {"x": 5, "y": 15.5, "label": "NSG: Context Proj", "color": C_NSG,
         "desc": "<b>NSG Model — Context Projection</b><br>"
                 "Input: [encoder(6656) + lattice(6) + comp_desc(40) + gauss]<br>"
                 "= [Batch, ~6702]<br>"
                 "Linear(6702 → 512) → LayerNorm → ReLU → Dropout<br>"
                 "Output: z_nsg [Batch, 512]<br>"
                 "<i>File: n_sg/train_n_sg.py → NSGModel</i>"},

        {"x": 7, "y": 16.5, "label": "Count Head", "color": C_NSG,
         "desc": "<b>Atom Count Prediction Head</b><br>"
                 "Input: z_nsg [Batch, 512]<br>"
                 "MLP: Linear(512→128) → ReLU → Dropout → Linear(128→20)<br>"
                 "Output: logits_count [Batch, 20] (1–20 atoms)<br>"
                 "Loss: Cross-entropy<br>"
                 "Accuracy: top-1 ~98%, top-3 ~99%"},

        {"x": 7, "y": 15, "label": "Space Group Head", "color": C_NSG,
         "desc": "<b>Space Group Prediction Head</b><br>"
                 "Input: z_nsg [Batch, 512]<br>"
                 "MLP: Linear(512→256) → ReLU → Dropout → Linear(256→230)<br>"
                 "Output: logits_sg [Batch, 230] (SG 1–230)<br>"
                 "Loss: Cross-entropy<br>"
                 "Accuracy: top-1 ~93%, top-5 ~98%"},

        {"x": 9, "y": 16.5, "label": "Top-5 N predictions", "color": C_OUTPUT,
         "desc": "<b>Top-K N Output</b><br>"
                 "argmax + topk(5) over logits_count<br>"
                 "Returns top-5 atom counts with probabilities<br>"
                 "Used to condition Wyckoff and Transport models."},

        {"x": 9, "y": 15, "label": "Top-5 SG predictions", "color": C_OUTPUT,
         "desc": "<b>Top-K SG Output</b><br>"
                 "argmax + topk(5) over logits_sg<br>"
                 "Returns top-5 space groups with probabilities<br>"
                 "Used to condition Wyckoff and Transport models."},

        # ════════════════════════════════════════════════════════════════════
        # MODEL 2: WYCKOFF RANKER (x=5, middle)
        # ════════════════════════════════════════════════════════════════════
        {"x": 5, "y": 12.5, "label": "Wyckoff: Context Proj", "color": C_WYCK,
         "desc": "<b>WyckoffRanker — Context Projection</b><br>"
                 "Input: [encoder(6656) + lattice(6) + comp_desc(40) + gauss]<br>"
                 "Linear(~6702 → 512) → LayerNorm → ReLU → Dropout<br>"
                 "Output: z_wyck [Batch, 512]<br>"
                 "<i>File: wyckoff/wyckoff_ranker.py → WyckoffRanker</i>"},

        {"x": 5, "y": 11, "label": "Wyckoff<br>Enumerator", "color": C_CONST,
         "desc": "<b>Wyckoff Candidate Enumeration</b><br>"
                 "<i>wyckoff_enumerator.py</i><br>"
                 "Input: (N, SG) pair<br>"
                 "Enumerates all valid distributions of N atoms<br>"
                 "across 27 Wyckoff position types for the given SG.<br>"
                 "Respects: Σ(orbit_count × multiplicity) = N × centering<br>"
                 "Max 50,000 candidates, 30s timeout per pair.<br>"
                 "Output: candidates [num_cand, 27] integer histograms"},

        {"x": 7, "y": 12.5, "label": "Candidate Encoder<br>+ Scorer", "color": C_WYCK,
         "desc": "<b>Wyckoff Candidate Scoring</b><br>"
                 "Candidate encoder: Linear(27→128) → ReLU → Linear(128→128)<br>"
                 "Count embedding: Embedding(20, 32)<br>"
                 "SG embedding: Embedding(230, 64)<br>"
                 "Concat: [z_wyck(512) + cand_enc(128) + count_emb(32) + sg_emb(64)]<br>"
                 "= [Batch, num_cand, 736]<br>"
                 "Scorer: Linear(736→256) → LN → GELU → Linear(256→128) → GELU → Linear(128→1)<br>"
                 "Output: scores [Batch, num_cand] (higher = more likely)<br>"
                 "Loss: Margin ranking (correct Wyckoff vs. negatives)"},

        {"x": 9, "y": 12.5, "label": "Top-K Wyckoff<br>per (N,SG) pair", "color": C_OUTPUT,
         "desc": "<b>Ranked Wyckoff Candidates</b><br>"
                 "Dynamic budget: min(300, 30 + N×10)<br>"
                 "Top-K per pair by WyckoffRanker score<br>"
                 "Each candidate: {n, sg, wyckoff_hist[27], score}<br>"
                 "Calibrated via log-softmax with temperature τ in Stage 3."},

        # ════════════════════════════════════════════════════════════════════
        # MODEL 3: TRANSPORT (x=5, lower)
        # ════════════════════════════════════════════════════════════════════
        {"x": 5, "y": 8.5, "label": "Transport: Context Proj", "color": C_TRANS,
         "desc": "<b>TransportModel — Context Projection</b><br>"
                 "Input: [encoder(6656) + lattice(6) + comp_desc(40) + gauss]<br>"
                 "Linear(~6702 → 512) → LayerNorm → ReLU → Dropout<br>"
                 "Output: z_trans [Batch, 512]<br>"
                 "<i>File: transport/transport_model.py → TransportModel</i>"},

        {"x": 7, "y": 9.5, "label": "Conditioning<br>Concat", "color": C_TRANS,
         "desc": "<b>Transport Conditioning</b><br>"
                 "z_trans [512] + count_emb(32) + sg_emb(64) = z_core [608]<br>"
                 "z_core + wyckoff_enc(64) = z_transport [672]<br>"
                 "Wyckoff encoder: Linear(27→64) → ReLU → Linear(64→64)<br>"
                 "Composition encoder: Linear(89→128) → ReLU → Linear(128→128)<br>"
                 "Site embedding: Embedding(27, 32)"},

        {"x": 7, "y": 8, "label": "Transport Head<br>(per-site MLP)", "color": C_TRANS,
         "desc": "<b>Transport Head MLP</b><br>"
                 "Input per site: [z_transport(672) + site_emb(32) + comp_enc(128)] = [832]<br>"
                 "LayerNorm(832)<br>"
                 "Linear(832→1024) → LN → GELU → Dropout<br>"
                 "Linear(1024→512) → LN → GELU → Dropout<br>"
                 "Linear(512→89)<br>"
                 "Output: transport_logits [Batch, 27, 89]<br>"
                 "One 89-dim logit vector per Wyckoff site."},

        {"x": 9, "y": 9.5, "label": "Row Marginals<br>(Wyckoff × Mult.)", "color": C_CONST,
         "desc": "<b>Row Marginals (Site Atom Counts)</b><br>"
                 "Computed from Wyckoff histogram and SG:<br>"
                 "&nbsp;&nbsp;row_i = wyckoff_hist[i] × multiplicity[sg, i]<br>"
                 "multiplicity_table: [230, 27] precomputed from Wyckoff DB<br>"
                 "Gives expected atom count per Wyckoff site.<br>"
                 "Clamped to ≥ 0, rescaled to match composition total."},

        {"x": 9, "y": 8, "label": "Sinkhorn Layer", "color": C_CONST,
         "desc": "<b>Sinkhorn Optimal Transport Layer</b><br>"
                 "<i>common/model.py → SinkhornLayer</i><br>"
                 "Input: transport_logits [B, 27, 89]<br>"
                 "Row marginals: site atom counts [B, 27]<br>"
                 "Col marginals: composition_histogram [B, 89]<br>"
                 "Iterations: 20, Epsilon: 1e-6<br>"
                 "Process:<br>"
                 "&nbsp;&nbsp;1. softmax(logits) × row_marginals → initial M<br>"
                 "&nbsp;&nbsp;2. Iteratively normalize rows and columns<br>"
                 "Output: transport_matrix [B, 27, 89]<br>"
                 "Row sums = site atom counts (exact)<br>"
                 "Column sums = composition histogram (exact)"},

        {"x": 11, "y": 8, "label": "Transport Matrix<br>[27 × 89]", "color": C_OUTPUT,
         "desc": "<b>Transport Matrix Output</b><br>"
                 "Shape: [Batch, 27, 89]<br>"
                 "Row i: element distribution for Wyckoff site i<br>"
                 "Column j: total count of element j across all sites<br>"
                 "Row sums = site atom counts (exact)<br>"
                 "Col sums = composition histogram (exact)<br>"
                 "Multi-element site occupancy preserved (e.g. {Mg: 0.5, Zn: 0.5})<br>"
                 "Loss: KL divergence vs true assignment matrix"},

        # ════════════════════════════════════════════════════════════════════
        # LOSS NODES (x=11, upper)
        # ════════════════════════════════════════════════════════════════════
        {"x": 11, "y": 16.5, "label": "Loss: Count (CE)", "color": C_LOSS,
         "desc": "<b>Count Loss (NSGModel)</b><br>"
                 "Type: Cross-entropy<br>"
                 "Targets: true atom count (1–20)<br>"
                 "Predictions: logits_count [Batch, 20]<br>"
                 "Weight: λ_count = 1.0<br>"
                 "<i>Trained independently in n_sg/</i>"},

        {"x": 11, "y": 15, "label": "Loss: SG (CE)", "color": C_LOSS,
         "desc": "<b>Space Group Loss (NSGModel)</b><br>"
                 "Type: Cross-entropy<br>"
                 "Targets: true space group (1–230)<br>"
                 "Predictions: logits_sg [Batch, 230]<br>"
                 "Weight: λ_sg = 1.0<br>"
                 "<i>Trained independently in n_sg/</i>"},

        {"x": 11, "y": 12.5, "label": "Loss: Wyckoff<br>(Margin Ranking)", "color": C_LOSS,
         "desc": "<b>Wyckoff Ranking Loss</b><br>"
                 "Type: Margin ranking / Cross-entropy over candidates<br>"
                 "Targets: true Wyckoff histogram (positive example)<br>"
                 "Predictions: scores [Batch, num_cand]<br>"
                 "Weight: λ_wyckoff = 1.0<br>"
                 "<i>Trained independently in wyckoff/</i>"},

        {"x": 11, "y": 9.5, "label": "Loss: Transport (KL)", "color": C_LOSS,
         "desc": "<b>Transport Matrix Loss</b><br>"
                 "Type: KL divergence<br>"
                 "Targets: true assignment_matrix [Batch, 27, 89]<br>"
                 "Predictions: transport_logits [Batch, 27, 89]<br>"
                 "Weight: λ_transport = 1.0<br>"
                 "Gradient flows through Sinkhorn to transport head.<br>"
                 "<i>Trained independently in transport/</i>"},

        # ════════════════════════════════════════════════════════════════════
        # INFERENCE PIPELINE (x=1–11, bottom)
        # ════════════════════════════════════════════════════════════════════
        {"x": 1, "y": 5.5, "label": "Stage 1:<br>N/SG + Lattice Pruning", "color": C_PIPELINE,
         "desc": "<b>Pipeline Stage 1: N/SG Prediction + Lattice Pruning</b><br>"
                 "<i>eval_pipeline_pruned.py</i><br><br>"
                 "1. NSGModel predicts top-5 N × top-5 SG = 25 pairs<br>"
                 "2. For each unique SG, run lattice optimization:<br>"
                 "&nbsp;&nbsp;Grid search over free lattice params<br>"
                 "&nbsp;&nbsp;Objective: match lattice AMD to r_vector target<br>"
                 "&nbsp;&nbsp;Cached per SG (volume-invariant error)<br>"
                 "3. Prune pairs with lattice AMD L-inf error > 0.05<br>"
                 "Typically 40–60% of pairs eliminated.<br>"
                 "Output: 1–15 surviving (N, SG) pairs with dynamic budgets"},

        {"x": 3.5, "y": 5.5, "label": "Stage 2:<br>Dynamic Wyckoff Enum.", "color": C_PIPELINE,
         "desc": "<b>Pipeline Stage 2: Dynamic Wyckoff Enumeration</b><br>"
                 "<i>eval_pipeline_pruned.py → phase2_wyckoff_pruned()</i><br><br>"
                 "For each surviving (N, SG) pair:<br>"
                 "1. Enumerate all valid Wyckoff combinations<br>"
                 "2. Score with WyckoffRanker (batched, GPU)<br>"
                 "3. Keep top-K per pair, where K = min(300, 30 + N×10)<br>"
                 "Dynamic budget scales with structure complexity.<br>"
                 "Output: ~500–2000 ranked Wyckoff candidates"},

        {"x": 6, "y": 5.5, "label": "Stage 3:<br>Calibrated Joint Score", "color": C_PIPELINE,
         "desc": "<b>Pipeline Stage 3: Calibrated Joint Log-Likelihood</b><br>"
                 "<i>eval_pipeline_pruned.py → compute_calibrated_joint_scores()</i><br><br>"
                 "For each candidate, compute:<br>"
                 "&nbsp;&nbsp;log P(Cand) = log P(N) + log P(SG)<br>"
                 "&nbsp;&nbsp;&nbsp;&nbsp;+ log P(W|N,SG) + log P(Chem|W)<br><br>"
                 "Wyckoff calibration: log-softmax with temperature τ<br>"
                 "&nbsp;&nbsp;within each (N,SG) pair<br>"
                 "Transport log-prob: Σ log-softmax at argmax per active site<br>"
                 "&nbsp;&nbsp;(sum, not mean — joint probability)<br>"
                 "Global ranking across all candidates.<br>"
                 "Output: globally ranked candidate list"},

        {"x": 8.5, "y": 5.5, "label": "Stage 4:<br>3D Reconstruction (top-3)", "color": C_PIPELINE,
         "desc": "<b>Pipeline Stage 4: 3D Reconstruction</b><br>"
                 "<i>eval_pipeline_pruned.py → reconstruct_candidate()</i><br>"
                 "<i>reconstruct_optimize.py → optimize_wyckoff_params()</i><br><br>"
                 "Only top-3 candidates by joint score are reconstructed.<br>"
                 "For each candidate:<br>"
                 "1. Build orbit specs from Wyckoff + transport matrix<br>"
                 "2. Optimize free Wyckoff params (discrete grid + L-BFGS-B)<br>"
                 "&nbsp;&nbsp;Phase 1: 40 samples from crystallographic fractions<br>"
                 "&nbsp;&nbsp;Phase 2: 1 L-BFGS-B restart (maxiter=200)<br>"
                 "3. Build conventional structure via SG symmetry ops<br>"
                 "4. Compute geometric AMD error vs target<br>"
                 "Output: 3D pymatgen Structure + AMD error"},

        {"x": 11, "y": 5.5, "label": "Final Structure<br>(lowest AMD error)", "color": C_RECON,
         "desc": "<b>Final Predicted Crystal Structure</b><br>"
                 "Among the 3 reconstructed candidates,<br>"
                 "select the one with the lowest geometric AMD error.<br><br>"
                 "Output: pymatgen Structure object<br>"
                 "&nbsp;&nbsp;Full conventional cell with atomic positions<br>"
                 "&nbsp;&nbsp;Mixed-occupancy sites via Composition<br>"
                 "&nbsp;&nbsp;Lattice parameters from Stage 1 cache<br>"
                 "Compared to ground truth via StructureMatcher"},

        # ════════════════════════════════════════════════════════════════════
        # RECONSTRUCTION DETAIL (x=3.5–8.5, y=3.5)
        # ════════════════════════════════════════════════════════════════════
        {"x": 3.5, "y": 3.5, "label": "Lattice Optimization<br>(Stage 1, cached per SG)", "color": C_RECON,
         "desc": "<b>Lattice Optimization (reconstruct_optimize.py)</b><br>"
                 "Grid search + L-BFGS-B over free lattice params:<br>"
                 "&nbsp;&nbsp;Cubic: 0 free params (volume determines all)<br>"
                 "&nbsp;&nbsp;Tetragonal/Hexagonal: 1 free (c/a ratio)<br>"
                 "&nbsp;&nbsp;Orthorhombic: 2 free (b/a, c/a)<br>"
                 "&nbsp;&nbsp;Monoclinic: 3 free (b/a, c/a, β)<br>"
                 "&nbsp;&nbsp;Triclinic: 5 free (b/a, c/a, α, β, γ)<br>"
                 "Objective: match normalized lattice AMD to target<br>"
                 "Error metric: L-infinity distance<br>"
                 "Volume-invariant → cached per unique SG"},

        {"x": 6, "y": 3.5, "label": "Wyckoff Param Optimization<br>(discrete→continuous)", "color": C_RECON,
         "desc": "<b>Wyckoff Free Parameter Optimization</b><br>"
                 "<i>reconstruct_optimize.py → optimize_wyckoff_params()</i><br><br>"
                 "Phase 1 — Discrete crystallographic grid search:<br>"
                 "&nbsp;&nbsp;Grid: {0, 1/8, 1/6, 1/4, 1/3, 3/8, 1/2, 5/8, 2/3, 3/4, 5/6, 7/8}<br>"
                 "&nbsp;&nbsp;40 random samples from this grid<br>"
                 "&nbsp;&nbsp;Distance filter: reject min_interatomic < 0.8 Å<br>"
                 "&nbsp;&nbsp;Objective: match geometric AMD (k=50 shells)<br><br>"
                 "Phase 2 — Continuous relaxation:<br>"
                 "&nbsp;&nbsp;L-BFGS-B from best discrete guess<br>"
                 "&nbsp;&nbsp;1 restart, maxiter=200, ftol=1e-12<br>"
                 "Output: optimized free parameter values"},

        {"x": 8.5, "y": 3.5, "label": "Structure Building<br>+ AMD Evaluation", "color": C_RECON,
         "desc": "<b>Structure Building and Evaluation</b><br>"
                 "<i>reconstruct_optimize.py → build_conventional_structure()</i><br><br>"
                 "1. Apply SG symmetry operations to generate all positions<br>"
                 "2. Mixed-occupancy sites use pymatgen Composition<br>"
                 "&nbsp;&nbsp;(preserves multi-element site assignments)<br>"
                 "3. Convert to primitive via SpacegroupAnalyzer<br>"
                 "4. Compute normalized geometric AMD (k=50)<br>"
                 "5. AMD error = L-inf distance vs target[:50]<br>"
                 "Output: pymatgen Structure + AMD error"},
    ]

    # ── Build figure ──
    fig = go.Figure()

    # Invisible scatter trace for hover
    fig.add_trace(go.Scatter(
        x=[n["x"] for n in nodes],
        y=[n["y"] for n in nodes],
        mode='markers',
        marker=dict(size=30, color='rgba(0,0,0,0)'),
        hoverinfo='text',
        hovertext=[n["desc"] for n in nodes],
        name='',
        showlegend=False,
    ))

    # ── Add node boxes as annotations ──
    for n in nodes:
        fig.add_annotation(
            x=n["x"], y=n["y"],
            text=f"<b>{n['label']}</b>",
            showarrow=False,
            font=dict(size=13, color="white", family="Arial, sans-serif"),
            align="center",
            bgcolor=n["color"],
            bordercolor="#ffffff",
            borderpad=8,
            borderwidth=1,
            width=220,
            height=55,
        )

    # ── Edge definitions ──
    # Node indices:
    #  0: r_vector          1: lattice_params    2: comp_hist
    #  3: encoder           4: NSG context       5: count head      6: SG head
    #  7: top-5 N           8: top-5 SG
    #  9: Wyckoff context  10: enumerator       11: cand encoder+scorer
    # 12: top-K Wyckoff
    # 13: Transport context 14: conditioning     15: transport head
    # 16: row marginals     17: Sinkhorn         18: transport matrix
    # 19: loss count        20: loss SG          21: loss Wyckoff   22: loss transport
    # 23: Stage 1           24: Stage 2          25: Stage 3        26: Stage 4
    # 27: final structure
    # 28: lattice opt       29: wyckoff param opt 30: structure building

    forward_edges = [
        # Inputs → encoder
        (0, 3), (1, 3),
        # Encoder → model contexts
        (3, 4), (3, 9), (3, 13),
        # Lattice/comp → model contexts (bypass encoder)
        (1, 4), (1, 9), (1, 13),
        (2, 13),
        # NSG internal
        (4, 5), (4, 6),
        (5, 7), (6, 8),
        # Wyckoff internal
        (9, 11), (10, 11),
        (11, 12),
        # Transport internal
        (13, 14), (14, 15),
        (15, 17), (16, 17), (2, 16),
        (17, 18),
        # N/SG outputs → Wyckoff/Transport conditioning
        (7, 10), (8, 10),
        (7, 14), (8, 14),
        # Wyckoff output → Transport conditioning
        (12, 14),
        # Pipeline stages (bottom row)
        (23, 24), (24, 25), (25, 26), (26, 27),
        # Pipeline → reconstruction detail
        (23, 28), (26, 29), (29, 30), (30, 27),
        # N/SG → Stage 1
        (7, 23), (8, 23),
        # Wyckoff → Stage 2
        (12, 24),
        # Transport matrix → Stage 3
        (18, 25),
        # Stage 3 → Stage 4
        (25, 26),
    ]

    loss_edges = [
        (5, 19), (6, 20), (11, 21), (18, 22),
    ]

    # Clip arrows to node edges
    def edge_point(source, target, half_width=0.85, half_height=0.30):
        sx, sy = nodes[source]["x"], nodes[source]["y"]
        tx, ty = nodes[target]["x"], nodes[target]["y"]
        dx, dy = tx - sx, ty - sy
        scale = max(abs(dx) / half_width, abs(dy) / half_height, 1e-9)
        return sx + dx / scale, sy + dy / scale

    def add_edge(source, target, color, width=2, head=2, dash=None):
        start_x, start_y = edge_point(target, source)
        end_x, end_y = edge_point(source, target)
        kwargs = dict(
            x=end_x, y=end_y,
            ax=start_x, ay=start_y,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True,
            arrowhead=head,
            arrowsize=1.2,
            arrowwidth=width,
            arrowcolor=color,
        )
        if dash:
            kwargs["standoff"] = 0
        fig.add_annotation(**kwargs)

    for source, target in forward_edges:
        add_edge(source, target, "#4b5563", width=2, head=2)
    for source, target in loss_edges:
        add_edge(source, target, "#a3aab4", width=1.5, head=2, dash="dash")

    # ── Column headers ──
    headers = [
        (1,   "SHARED INPUTS",          C_INPUT),
        (3,   "SHARED ENCODER",         C_ENCODER),
        (5,   "MODEL CONTEXTS",         C_LATENT),
        (7,   "PREDICTION HEADS",       C_NSG),
        (9,   "OUTPUTS / CONSTRAINTS",  C_CONST),
        (11,  "LOSSES / RESULT",        C_LOSS),
    ]
    for x_pos, label, color in headers:
        fig.add_annotation(
            x=x_pos, y=17.3,
            xref="x", yref="y",
            text=f"<b>{label}</b>",
            showarrow=False,
            font=dict(color=color, size=14, family="Arial, sans-serif"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor=color,
            borderwidth=1,
            borderpad=5,
        )

    # ── Model labels (left side) ──
    model_labels = [
        (15.75, "MODEL 1: N/SG", C_NSG, "n_sg/train_n_sg.py"),
        (12.0,  "MODEL 2: WYCKOFF RANKER", C_WYCK, "wyckoff/wyckoff_ranker.py"),
        (8.75,  "MODEL 3: TRANSPORT", C_TRANS, "transport/transport_model.py"),
    ]
    for y_pos, label, color, filename in model_labels:
        fig.add_annotation(
            x=0.3, y=y_pos,
            xref="x", yref="y",
            text=f"<b>{label}</b><br><i>{filename}</i>",
            showarrow=False,
            font=dict(color=color, size=12, family="Arial, sans-serif"),
            bgcolor="rgba(255,255,255,0.9)",
            bordercolor=color,
            borderwidth=2,
            borderpad=6,
            textangle=0,
        )

    # ── Pipeline section label ──
    fig.add_annotation(
        x=0.3, y=4.5,
        xref="x", yref="y",
        text="<b>INFERENCE PIPELINE</b><br><i>eval_pipeline_pruned.py</i><br><i>reconstruct_optimize.py</i>",
        showarrow=False,
        font=dict(color=C_PIPELINE, size=12, family="Arial, sans-serif"),
        bgcolor="rgba(255,255,255,0.9)",
        bordercolor=C_PIPELINE,
        borderwidth=2,
        borderpad=6,
    )

    # ── Separator line between models and pipeline ──
    fig.add_shape(type="line",
                  x0=0.5, y0=6.8, x1=12, y1=6.8,
                  line=dict(color="#bdc3c7", width=2, dash="dot"))

    # ── Footer notes ──
    fig.add_annotation(
        x=0.5, y=0.02,
        xref="paper", yref="paper",
        text=("<b>Tripartite Architecture</b>  ·  Three independently trained models with shared encoder architecture  ·  "
              "Chained at inference via 4-stage pruned pipeline  ·  "
              "Solid arrows = forward data flow  ·  "
              "Dashed arrows = loss gradients  ·  "
              "Hover any node for full technical details"),
        showarrow=False,
        font=dict(color="#374151", size=12, family="Arial, sans-serif"),
        bgcolor="#f0f3f7",
        bordercolor="#bdc3c7",
        borderwidth=1,
        borderpad=8,
        align="center",
    )

    # ── Layout ──
    fig.update_layout(
        title=dict(
            text=("<b>Tripartite Discrete Profiler Architecture</b><br>"
                  "<sup><i>Three independently-trained models (N/SG · Wyckoff Ranker · Transport) "
                  "chained via 4-stage pruned inference pipeline  ·  "
                  "Shared AMDEncoder architecture, separate weights  ·  "
                  "Hover any node for details</i></sup>"),
            x=0.5,
            font=dict(size=22, family="'Segoe UI', Roboto, Helvetica, Arial, sans-serif"),
        ),
        hoverlabel=dict(
            font=dict(size=14, family="'Segoe UI', Roboto, Helvetica, Arial, sans-serif"),
            bgcolor="white",
            bordercolor="#333",
            align="left",
        ),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   range=[-0.8, 12.8]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   range=[0.0, 18.0]),
        margin=dict(t=120, b=80, l=30, r=30),
        showlegend=False,
        plot_bgcolor="#f8f9fa",
        paper_bgcolor="#f8f9fa",
        width=1900,
        height=1400,
        hovermode='closest',
    )

    return fig


if __name__ == "__main__":
    fig = create_tripartite_flowchart()
    fig.write_html("tripartite_architecture_flowchart.html")
    print("Tripartite architecture flowchart saved to tripartite_architecture_flowchart.html")
    fig.show()
