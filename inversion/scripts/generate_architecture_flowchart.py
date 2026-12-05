"""
Generate an interactive Plotly architecture flowchart for the Transport Matrix Discrete Profiler.

Uses annotations for node boxes (proper filled rectangles with text inside)
and arrow annotations for connections. An invisible scatter trace provides hover info.

Key design features:
- Solid arrows = forward data flow
- Dashed arrows = gradient backpropagation (loss feedback)
- The Sinkhorn layer creates a differentiable coupling between the transport head
  and the Wyckoff/occupation heads via shared marginals.
"""

import plotly.graph_objects as go


def create_architecture_flowchart():
    """Create the architecture flowchart with transport matrix updates."""

    # ── Color palette ──
    C_INPUT   = "#1f77b4"   # blue
    C_ENCODER = "#7d3c98"   # purple
    C_LATENT  = "#e67e22"   # orange
    C_HEADS   = "#27ae60"   # green
    C_CONST   = "#c0392b"   # red
    C_OUTPUT  = "#16a085"   # teal
    C_LOSS    = "#8e44ad"   # dark purple (loss nodes)
    C_GRAD    = "#e74c3c"   # red-orange (gradient arrows)

    # ── Node definitions ──
    # Each: x, y, label, color, description (hover text)
    nodes = [
        # ── INPUTS (x=1) ──
        {"x": 1, "y": 10, "label": "Geometric AMD", "color": C_INPUT,
         "desc": "<b>Geometric AMD Input</b><br>Shape: [Batch, 200]<br>Extracted from k=200 nearest neighbors.<br>Hard-sliced to preserve local topology<br>without dragging in continuum noise."},
        {"x": 1, "y": 9, "label": "Chemical AMD", "color": C_INPUT,
         "desc": "<b>Chemical AMD Input (MatterVial PCA)</b><br>Shape: [Batch, 200]<br>Built from 40D MatterVial PCA site embeddings via XTALDIST late-fusion.<br>Pure chemical distance (w_chem=1.0) with spatial neighbor ordering."},
        {"x": 1, "y": 8, "label": "Lattice Params", "color": C_INPUT,
         "desc": "<b>Global Lattice Context</b><br>Shape: [Batch, 6]<br>Recovered lattice parameters: [a, b, c, α, β, γ] from the XTALDIST lattice AMD fingerprint."},
        {"x": 1, "y": 7, "label": "Composition Descriptor (832-D)", "color": C_INPUT,
         "desc": "<b>Composition Descriptor (832-D)</b><br>Shape: [Batch, 832]<br>Weighted sum of MatterVial elemental embeddings.<br>Computed as: D = Σ (count_i × embedding_i)<br>Provides stoichiometric information to the model."},

        # ── ENCODER (x=3) ──
        {"x": 3, "y": 9.5, "label": "1D ResNet Encoder", "color": C_ENCODER,
         "desc": "<b>1D ResNet Encoder</b><br>Input: [Batch, 2, 200] (stacked geo + chem AMD)<br>Architecture: 4 strided residual blocks<br>Base channels: 64, doubling each block<br>Output: [Batch, 6656] (512 × 13)<br>Preserves spatial ordering via strided convolutions (no global pooling)."},

        # ── LATENT SPACE (x=5) ──
        {"x": 5, "y": 9, "label": "Concat & Project → z", "color": C_LATENT,
         "desc": "<b>Lattice Projection</b><br>Input: [encoder(6656) + lattice(6) + comp_desc(832)] = [Batch, 7494]<br>MLP: Linear(7494 → 512) → LayerNorm → ReLU → Dropout<br>Output: z [Batch, 512]<br>Conditions all downstream predictions on composition."},
        {"x": 5, "y": 7.5, "label": "z (core latent)", "color": C_LATENT,
         "desc": "<b>Core Latent Vector z</b><br>Shape: [Batch, 512]<br>Shared representation after incorporating<br>AMD sequences, lattice, and composition.<br>Projected through condition-specific heads."},

        # ── DECODING HEADS (x=7) ──
        {"x": 7, "y": 10, "label": "Count Head", "color": C_HEADS,
         "desc": "<b>Atom Count Prediction</b><br>Input: z [Batch, 512]<br>MLP: Linear(512→128) → ReLU → Dropout → Linear(128→50)<br>Output: logits_count [Batch, 50]<br>Loss: Cross-entropy (1-50 atoms)<br>Condition: None (first in chain)."},
        {"x": 7, "y": 9, "label": "Space Group Head", "color": C_HEADS,
         "desc": "<b>Space Group Prediction</b><br>Input: z [Batch, 512]<br>MLP: Linear(512→128) → ReLU → Dropout → Linear(128→230)<br>Output: logits_sg [Batch, 230]<br>Loss: Cross-entropy (1-230)<br>Condition: Depends on count (teacher forcing)."},
        {"x": 7, "y": 8, "label": "Wyckoff Head", "color": C_HEADS,
         "desc": "<b>Wyckoff Histogram Prediction</b><br>Input: z + count_emb(32) + sg_emb(32) [Batch, 576]<br>MLP: Linear(576→128) → ReLU → Dropout → Linear(128→27)<br>Output: wyckoff_pred [Batch, 27]<br>Loss: MSE (soft histogram over 27 Wyckoff sites)<br><b>Gradient coupling:</b> Transport loss backprops<br>through Sinkhorn row marginals → wyckoff_pred<br>provides additional training signal."},
        {"x": 7, "y": 7, "label": "Occupation Head", "color": C_HEADS,
         "desc": "<b>Occupation Fraction Prediction</b><br>Input: z + count_emb(32) + sg_emb(32) [Batch, 576]<br>MLP: Linear(576→128) → ReLU → Dropout → Linear(128→27)<br>Output: occupation_pred [Batch, 27]<br>Loss: MSE (fraction per Wyckoff site)<br><b>Gradient coupling:</b> Transport loss backprops<br>through Sinkhorn row marginals → occupation_pred<br>provides additional training signal."},
        {"x": 7, "y": 6, "label": "Transport Head", "color": C_HEADS,
         "desc": "<b>Transport Matrix Head (NEW)</b><br>Input: z_expanded + site_emb [Batch, 27, 544]<br>  z_core expanded: [Batch, 27, 512]<br>  site embeddings: [Batch, 27, 32]<br>MLP: Linear(544→128) → LayerNorm → Linear(128→89)<br>Output: transport_logits [Batch, 27, 89]<br>Loss: KL divergence vs true assignment matrix<br>Condition: Depends on count, SG, Wyckoff, occupation."},

        # ── SINKHORN (x=9, y=6) ──
        {"x": 9, "y": 6, "label": "Sinkhorn Layer", "color": C_CONST,
         "desc": "<b>Sinkhorn Optimal Transport (NEW)</b><br>Input: transport_logits [Batch, 27, 89]<br>Row marginals: wyckoff × occupation [Batch, 27]<br>  → atom counts per Wyckoff site<br>Column marginals: composition_histogram [Batch, 89]<br>  → from NNLS decomposition of comp descriptor<br>Iterations: 50, Epsilon: 1e-6<br>Output: transport_matrix [Batch, 27, 89]<br><b>Differentiable:</b> Gradients from transport loss<br>flow back through row marginals to<br>Wyckoff and Occupation heads, coupling them<br>during training via shared marginal constraints."},

        # ── COMPOSITION DECOMPOSITION (x=5, y=5) ──
        {"x": 5, "y": 5, "label": "NNLS Composition Decomposition", "color": C_CONST,
         "desc": "<b>Composition Histogram Recovery (Inference)</b><br>Input: composition_descriptor [Batch, 832]<br>Method: Non-negative Least Squares (NNLS)<br>Solve: min ||E × h − D||²  s.t.  h ≥ 0<br>  E: [832, 89] elemental embedding matrix<br>  D: [832] composition descriptor<br>  h: [89] recovered histogram<br>Output: composition_histogram [Batch, 89]<br>Not cheating — descriptor is part of input R vector."},

        # ── OUTPUTS (x=9) ──
        {"x": 9, "y": 10, "label": "Count Output", "color": C_OUTPUT,
         "desc": "<b>Predicted Atom Count</b><br>Output: argmax(logits_count) + 1<br>Range: 1–50 atoms<br>Used to condition subsequent heads."},
        {"x": 9, "y": 9, "label": "SG Output", "color": C_OUTPUT,
         "desc": "<b>Predicted Space Group</b><br>Output: argmax(logits_sg) + 1<br>Range: 1–230 space groups<br>Used to condition subsequent heads."},
        {"x": 9, "y": 8, "label": "Wyckoff Output", "color": C_OUTPUT,
         "desc": "<b>Predicted Wyckoff Histogram</b><br>Output: wyckoff_pred [Batch, 27]<br>Soft distribution over 27 Wyckoff sites<br>Decoded to integer counts for CIF generation."},
        {"x": 9, "y": 7, "label": "Occupation Output", "color": C_OUTPUT,
         "desc": "<b>Predicted Occupation Fractions</b><br>Output: occupation_pred [Batch, 27]<br>Fraction of each Wyckoff site occupied<br>Multiplied with Wyckoff counts for atom placement."},
        {"x": 9, "y": 4.5, "label": "Transport Matrix Output", "color": C_OUTPUT,
         "desc": "<b>Predicted Transport Matrix (NEW)</b><br>Output: transport_matrix [Batch, 27, 89]<br>Element-to-site assignment probabilities<br>  Row i: element distribution for site i<br>  Column j: total count of element j<br>  Column sums = composition histogram (exact)<br>  Row sums = site atom counts (exact)<br>Used for CIF generation."},

        # ── PHYSICS PIPELINE (x=9, lower) ──
        {"x": 9, "y": 3, "label": "Element Assignment", "color": C_CONST,
         "desc": "<b>Element Assignment per Site</b><br>Input: transport_matrix [Batch, 27, 89]<br>For each Wyckoff site i:<br>  Get element distribution from row i<br>  Select top elements (threshold or argmax)<br>  Assign elements to site positions<br>Output: element_list per Wyckoff site<br>Replaces old NNLS decomposition of chemistry embeddings."},
        {"x": 9, "y": 1.5, "label": "CIF Generation", "color": C_CONST,
         "desc": "<b>Deterministic CIF Generation</b><br>Inputs: SG, Wyckoff, Occupation, Element assignments<br>Process: pyxtal or internal Wyckoff generator<br>  Create Wyckoff positions based on SG<br>  Apply multiplicities and occupations<br>  Place elements at Wyckoff coordinates<br>  Generate CIF file with full structure<br>Output: .cif file for predicted crystal structure."},

        # ── LOSS NODES (x=11) ──
        {"x": 11, "y": 10, "label": "Loss: Count (CE)", "color": C_LOSS,
         "desc": "<b>Count Loss</b><br>Type: Cross-entropy<br>Targets: true atom count (1-50)<br>Predictions: logits_count [Batch, 50]<br>Weight: λ_count (default 1.0)"},
        {"x": 11, "y": 9, "label": "Loss: SG (CE)", "color": C_LOSS,
         "desc": "<b>Space Group Loss</b><br>Type: Cross-entropy<br>Targets: true space group (1-230)<br>Predictions: logits_sg [Batch, 230]<br>Weight: λ_sg (default 1.0)"},
        {"x": 11, "y": 8, "label": "Loss: Wyckoff (MSE)", "color": C_LOSS,
         "desc": "<b>Wyckoff Histogram Loss</b><br>Type: MSE<br>Targets: true Wyckoff histogram [Batch, 27]<br>Predictions: wyckoff_pred [Batch, 27]<br>Weight: λ_wyckoff (default 1.0)<br><b>Also receives gradient from transport loss</b><br>via Sinkhorn row marginals."},
        {"x": 11, "y": 7, "label": "Loss: Occupation (MSE)", "color": C_LOSS,
         "desc": "<b>Occupation Loss</b><br>Type: MSE<br>Targets: true occupation fractions [Batch, 27]<br>Predictions: occupation_pred [Batch, 27]<br>Weight: λ_occupation (default 1.0)<br><b>Also receives gradient from transport loss</b><br>via Sinkhorn row marginals."},
        {"x": 11, "y": 6, "label": "Loss: Transport (KL)", "color": C_LOSS,
         "desc": "<b>Transport Matrix Loss (NEW)</b><br>Type: KL divergence<br>Targets: true assignment_matrix [Batch, 27, 89]<br>Predictions: transport_logits [Batch, 27, 89]<br>Weight: λ_transport (default 1.0)<br><b>Gradient flows back through Sinkhorn</b><br>to Wyckoff & Occupation heads (row marginals)<br>and to Transport Head (logits)."},
        {"x": 11, "y": 4.5, "label": "Total Loss", "color": C_LOSS,
         "desc": "<b>Total Loss</b><br>L = λ_count·CE_count + λ_sg·CE_sg<br>  + λ_wyckoff·MSE_wyckoff<br>  + λ_occupation·MSE_occupation<br>  + λ_transport·KL_transport<br><b>Gradient coupling:</b> The transport KL loss<br>backprops through the differentiable Sinkhorn<br>layer, providing additional training signal<br>to Wyckoff and Occupation heads."},
    ]

    # ── Build figure ──
    fig = go.Figure()

    # Invisible scatter trace for hover (keeps hover working on nodes)
    fig.add_trace(go.Scatter(
        x=[n["x"] for n in nodes],
        y=[n["y"] for n in nodes],
        mode='markers',
        marker=dict(size=30, color='rgba(0,0,0,0)'),  # transparent
        hoverinfo='text',
        hovertext=[n["desc"] for n in nodes],
        name='',
        showlegend=False,
    ))

    # ── Add node boxes as annotations ──
    # Labels stay short and readable; complete technical details remain on hover.
    for n in nodes:
        fig.add_annotation(
            x=n["x"], y=n["y"],
            text=f"<b>{n['label']}</b>",
            showarrow=False,
            font=dict(size=14, color="white", family="Arial, sans-serif"),
            align="center",
            bgcolor=n["color"],
            bordercolor="#ffffff",
            borderpad=10,
            borderwidth=1,
            width=210,
            height=52,
        )

    # ── Edge definitions ──
    forward_edges = [
        (0, 4), (1, 4), (4, 5), (2, 5), (3, 5), (5, 6),
        (5, 7), (5, 8), (6, 9), (6, 10), (6, 11), (3, 13),
        (11, 12), (13, 12), (12, 18), (7, 14), (8, 15),
        (9, 16), (10, 17), (18, 19), (19, 20),
    ]
    loss_edges = [
        (14, 21), (15, 22), (16, 23), (17, 24), (18, 25),
        (21, 26), (22, 26), (23, 26), (24, 26), (25, 26),
    ]

    # Clip each arrow to the outside edges of the rectangular nodes.
    # This keeps arrowheads off the labels and out of the box centers.
    def edge_point(source, target, half_width=0.82, half_height=0.28):
        sx, sy = nodes[source]["x"], nodes[source]["y"]
        tx, ty = nodes[target]["x"], nodes[target]["y"]
        dx, dy = tx - sx, ty - sy
        scale = max(abs(dx) / half_width, abs(dy) / half_height, 1e-9)
        return sx + dx / scale, sy + dy / scale

    def add_edge(source, target, color, width=2, head=2):
        start_x, start_y = edge_point(target, source)
        end_x, end_y = edge_point(source, target)
        fig.add_annotation(
            x=end_x, y=end_y,
            ax=start_x, ay=start_y,
            xref="x", yref="y", axref="x", ayref="y",
            showarrow=True,
            arrowhead=head,
            arrowsize=1.2,
            arrowwidth=width,
            arrowcolor=color,
        )

    for source, target in forward_edges:
        add_edge(source, target, "#4b5563", width=2, head=2)
    for source, target in loss_edges:
        add_edge(source, target, "#a3aab4", width=1.5, head=2)

    # Gradient coupling is explained in a clean footer instead of crossing labels
    # with long diagonal arrows.
    fig.add_annotation(
        x=0.5, y=0.035,
        xref="paper", yref="paper",
        text=("<b>Training-time coupling</b>  ·  "
              "Transport KL gradients pass through differentiable Sinkhorn "
              "and its row marginals to Wyckoff + Occupation"),
        showarrow=False,
        font=dict(color="#b42318", size=13, family="Arial, sans-serif"),
        bgcolor="#fff5f5",
        bordercolor="#f04438",
        borderwidth=1,
        borderpad=8,
        align="center",
    )

    # Column headers replace floating section labels.
    headers = [
        (1, "INPUTS", C_INPUT),
        (3, "ENCODER", C_ENCODER),
        (5, "LATENT", C_LATENT),
        (7, "PREDICTION HEADS", C_HEADS),
        (9, "CONSTRAINTS / OUTPUTS", C_CONST),
        (11, "LOSSES", C_LOSS),
    ]
    for x_pos, label, color in headers:
        fig.add_annotation(
            x=x_pos, y=11.15,
            xref="x", yref="y",
            text=f"<b>{label}</b>",
            showarrow=False,
            font=dict(color=color, size=14, family="Arial, sans-serif"),
            bgcolor="rgba(255,255,255,0.85)",
            bordercolor=color,
            borderwidth=1,
            borderpad=5,
        )

    # Compact legend in the reserved bottom-left area; no unsupported HTML tags.
    fig.add_annotation(
        x=0.02, y=0.035,
        xref="paper", yref="paper",
        text="<b>Legend</b>  ·  dark = forward  ·  light gray = loss  ·  red footer = gradient coupling",
        showarrow=False,
        font=dict(color="#374151", size=11, family="Arial, sans-serif"),
        xanchor="left",
        align="left",
    )

    # ── Layout ──
    fig.update_layout(
        title=dict(
            text=("<b>The Transport Matrix Discrete Profiler Architecture</b><br>"
                  "<sup><i>chem_dim=40 MatterVial PCA · comp_dim=832 MatterVial · "
                  "Dark arrows = forward · Light arrows = loss · "
                  "Footer = gradient coupling · Hover any node for details</i></sup>"),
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
                   range=[-0.5, 12.5]),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False,
                   range=[0.5, 11.5]),
        margin=dict(t=120, b=75, l=30, r=30),
        showlegend=False,
        plot_bgcolor="#f8f9fa",
        paper_bgcolor="#f8f9fa",
        width=1800,
        height=1150,
        hovermode='closest',
    )

    return fig


if __name__ == "__main__":
    fig = create_architecture_flowchart()
    fig.write_html("architecture_flowchart.html")
    print("Architecture flowchart saved to architecture_flowchart.html")
    fig.show()
