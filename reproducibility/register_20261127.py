"""Claims for the final decoder (--lattice_fixes --cell_check_either; full reruns of 2026-11-27).

UPDATE: claims whose number changed because the decoder runs were redone are rewritten in place (data file, printed,
value, expected, run, job); the previous values remain in the git history of claims.toml and in the earlier result
files (results/20261125, results/20261126), which are kept.
ADD: new claims appended under a dated header.
Both refuse if a value extracted from the data differs from the printed one by more than the tolerance; ADD refuses
ids that already exist (rerun after a partial registration skips ids already added by this script).
Run from XTALDIST/: python reproducibility/register_20261127.py
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
EXT = R.parent
TOML = R / "reproducibility" / "claims.toml"
HEADER = "# ───────── 2026-11-27: final decoder (lattice fixes + cell check), full reruns ─────────"

FS = "inversion/results/20261127/final_inversion_summary.json"
SFS = "inversion/scripts/final_summary_20261127.py"
RFS = "python scripts/final_summary_20261127.py results/20261127/final_inversion_summary.json"
JFS = "eval 17175450-54, T3 17176152-56 (xtaldist_inv/final_cc); L1 17177635-38, L2 17177436-40 (latent, _final)"
HS = "inversion/results/20261127/heldout_summary.json"
SHS = "inversion/scripts/heldout_summary_20261126.py"
RHS = ('XTALDIST_INV=<xtaldist_inv> python scripts/heldout_summary_20261126.py results/20261127/heldout_summary.json --search '
       'final_cc/results_heldout_search --retr final_cc/results_heldout_retr --wide "" --eval "final_cc/results_eval_{cfg}/*" --oracle heldout/oracle/t1_fit_final.jsonl')
JHS = "held-out 17175455-59 (xtaldist_inv/final_cc); eval 17175450-54; oracle t1_fit.py --final-cell 17180914"
NS, NR = ("inversion/results/20261127/summary_final_search_nodup.json",
          "inversion/results/20261127/summary_final_retr_nodup.json")
SNS = "inversion/scripts/recon_summary.py"
RNS = ("python inversion/scripts/recon_summary.py inversion/results/raw/final_cc/results_eval_{c} "
       "inversion/results/20261127/summary_final_{c}_nodup.json inversion/results/20261121/test_overlap_flags.npy")
CC = "inversion/diagnostics/cell_check/out/cell_check_summary.json"

# id -> (data, extract (None = keep), printed, tol (None = keep), script, run, job)
UPDATE = {}


def upd(id_, data, printed, script, run, job, extract=None, tol=None, ext=False):
    UPDATE[id_] = dict(data=data, printed=printed, extract=extract, tol=tol, script=script, run=run, job=job, ext=ext)


for k, p in (("inv_final_search_overall", "64.1"), ("inv_final_retr_overall", "80.2"), ("inv_final_retr_gains", "157"),
             ("inv_final_retr_losses", "4"), ("inv_final_search_fail_coords", "12.4"),
             ("inv_final_retr_fail_timeout", "4.1"), ("inv_final_retr_ge12", "52"), ("inv_final_search_ge12", "5"),
             ("inv_L1_sigma0", "187"), ("inv_L1_sigma001", "76.4"), ("inv_L1_sigma003", "70.0"),
             ("inv_L1_sigma01", "50.0"), ("inv_L2_sub_fw_t05", "21"), ("inv_L2_poly_decoded_interior", "11")):
    upd(k, FS, p, SFS, RFS, JFS)
upd("inv_final_search_nodup", NS, "63.6", SNS, RNS.format(c="search"), "17175453")
upd("inv_final_retr_nodup", NR, "80.2", SNS, RNS.format(c="retr"), "17175454")
for k, p in (("ho_test_unseen", "266"), ("ho_test_rare", "1,218"), ("ho_test_rare_lat", "1,142"), ("ho_unseen_lat", "252"),
             ("ho_frac_seen", "99.6"), ("ho_unseen_search", "17.5"), ("ho_unseen_retr", "18.7"),
             ("ho_rare_search", "42.1"), ("ho_rare_retr", "46.0"), ("ho_unseen_exp_search", "58"),
             ("ho_unseen_exp_retr", "76"), ("ho_rare_exp_search", "59"), ("ho_rare_exp_retr", "78"),
             ("ho_unseen_pair25", "131"), ("ho_unseen_wyck", "93"), ("ho_unseen_fail_learned", "156"),
             ("ho_unseen_fails", "205"), ("ho_incl_25", "60"), ("ho_incl_100", "72"), ("ho_incl_400", "87")):
    upd(k, HS, p, SHS, RHS, JHS)

T4F = "inversion/results/raw/repeat_t4/results_final/compare.csv"
ST4, RT4 = "inversion/repeat_t4/compare_t4.py", "recon rerun 17180817 (final_cc/run_staged_cc.sh, RETR=1) + python compare_t4.py results_final ../final_cc/results_eval_retr"
upd("repeat_rows", T4F, "100", ST4, RT4, "17180817")
upd("repeat_same_outcome", T4F, "100", ST4, RT4, "17180817")

ADD = []


def add(id_, sec, q, printed, data, ex, tol, script, run, env="orb_env", job="", ext=False):
    ADD.append(dict(id=id_, section=sec, quantity=q, printed=printed, data=data, extract=ex, tol=tol, script=script,
                    run=run, env=env, job=job, external=ext))


inv = "Inversion / final decoder"
P = "100*d['categories']['{c}']['{k}']/d['n_rows']"
for c, k, p in (("search", "timeout", "7.6"), ("search", "stopped", "7.3"), ("search", "select", "3.5"),
                ("search", "no_lattice", "2.1"), ("retr", "stopped", "4.5"), ("retr", "coords", "3.8"),
                ("retr", "select", "2.1"), ("retr", "no_lattice", "2.1")):
    add(f"fin_{c}_fail_{k}", inv, f"Failures, {k}, {c} (% of 950)", p, FS, P.format(c=c, k=k), 0.051, SFS, RFS, job=JFS)
add("fin_search_fail_other", inv, "Failures, enum + rank + nsg + species, search (%)", "3.1", FS,
    "100*sum(d['categories']['search'].get(k, 0) for k in ('enum','rank','nsg','species'))/d['n_rows']", 0.051, SFS, RFS, job=JFS)
add("fin_retr_fail_other", inv, "Failures, enum + rank + nsg + species, retrieval (%)", "3.2", FS,
    "100*sum(d['categories']['retr'].get(k, 0) for k in ('enum','rank','nsg','species'))/d['n_rows']", 0.051, SFS, RFS, job=JFS)
for c, k, p in (("search", "gained", "5"), ("search", "lost", "4"), ("retr", "gained", "12"), ("retr", "lost", "3")):
    add(f"fin_vs_prev_{c}_{k}", inv, f"Rows {k} against the previous decoder, {c}", p, FS,
        f"d['previous_decoder']['{c}']['{k}']", 0.5, SFS, RFS, job=JFS)
add("fin_vs_prev_search_changed", inv, "Rows with changed outcome against the previous decoder, search", "9", FS,
    "d['previous_decoder']['search']['gained']+d['previous_decoder']['search']['lost']", 0.5, SFS, RFS, job=JFS)
add("fin_vs_prev_retr_changed", inv, "Rows with changed outcome against the previous decoder, retrieval", "15", FS,
    "d['previous_decoder']['retr']['gained']+d['previous_decoder']['retr']['lost']", 0.5, SFS, RFS, job=JFS)
for k, p in (("coords", "81"), ("timeout", "34"), ("stopped", "26"), ("select", "14")):
    add(f"fin_gain_{k}", inv, f"Retrieval gains from {k}", p, FS, f"d['gain_categories']['{k}']", 0.5, SFS, RFS, job=JFS)
add("fin_gain_other", inv, "Retrieval gains from other stages", "2", FS,
    "sum(v for k, v in d['gain_categories'].items() if k not in ('coords','timeout','stopped','select'))", 0.5, SFS, RFS, job=JFS)
for b, s, r in (("0", "114", "115"), ("1-5", "409", "454"), ("6-11", "81", "141")):
    add(f"fin_fc_{b}_search", inv, f"Successes by free coordinates {b}, search", s, FS, f"d['success_by_free_coords']['{b}']['search']", 0.5, SFS, RFS, job=JFS)
    add(f"fin_fc_{b}_retr", inv, f"Successes by free coordinates {b}, retrieval", r, FS, f"d['success_by_free_coords']['{b}']['retr']", 0.5, SFS, RFS, job=JFS)
add("fin_search_n", inv, "Successes, search", "609", FS, "d['success']['search']", 0.5, SFS, RFS, job=JFS)
add("fin_retr_n", inv, "Successes, retrieval", "762", FS, "d['success']['retr']", 0.5, SFS, RFS, job=JFS)
for c, p in (("search", "0.641"), ("retr", "0.802")):
    f = NS if c == "search" else NR
    add(f"fin_table_overall_{c}", inv, f"Per-N table overall, {c}", p, f, "d['overall']['success']", 0.0006, SNS, RNS.format(c=c))
    dd = json.loads((R / f).read_text())["by_n"]
    for n in range(2, 21):
        add(f"fin_table_N{n:02d}_{c}", inv, f"Per-N table N={n}, {c}", f"{dd[str(n)]['success']:.2f}", f,
            f"d['by_n']['{n}']['success']", 0.0051, SNS, RNS.format(c=c))
add("abs_unseen_retr_rounded", "Abstract / Discussion", "Unseen structure types, reconstruction with retrieval (%)", "19",
    HS, "100*d['decoder']['retr']['unseen']['rate']", 0.51, SHS, RHS, job=JHS)
cc = "Inversion / cell check (Methods)"
CCS, CCR = ("inversion/diagnostics/cell_check/cell_check.py",
            "sbatch run_cell_check.sh (17175411; diagnostic, no decoding; truth used only for scoring)")
add("cell_check_val_added", cc, "Validation split: further recovered cells accepted by the 0.1 check", "1,388", CC,
    "d['sets']['val']['either_added_vs_0.01']", 0.5, CCS, CCR)
add("cell_check_val_added_correct", cc, "Validation split: of those, matching the true lattice", "1,319", CC,
    "d['sets']['val']['either_added_correct_l0.02']", 0.5, CCS, CCR)
l1 = "Inversion / latent noise"
for s, k, p in (("0.01", "success", "168"), ("0.03", "success", "154"), ("0.1", "success", "110"),
                ("0.0", "success_n_le6", "96"), ("0.01", "success_n_le6", "90"), ("0.03", "success_n_le6", "86"),
                ("0.1", "success_n_le6", "66"), ("0.0", "success_n_ge7", "91"), ("0.01", "success_n_ge7", "78"),
                ("0.03", "success_n_ge7", "68"), ("0.1", "success_n_ge7", "44"), ("0.0", "joint_ns_correct", "195"),
                ("0.01", "joint_ns_correct", "184"), ("0.03", "joint_ns_correct", "177"), ("0.1", "joint_ns_correct", "157")):
    add(f"l1f_{k}_{s}", l1, f"Noise sigma={s}: {k}", p, FS, f"d['L1']['{s}']['{k}']", 0.5, SFS, RFS, job=JFS)
for s, p in (("0.0", "2"), ("0.01", "10"), ("0.03", "14"), ("0.1", "27")):
    add(f"l1f_nocell_{s}", l1, f"Noise sigma={s}: no cell recovered", p, FS, f"d['L1']['{s}']['categories'].get('no_lattice', 0)", 0.5, SFS, RFS, job=JFS)
add("l1f_coords_0.1", l1, "Noise sigma=0.1: coordinate-search failures", "41", FS, "d['L1']['0.1']['categories']['coords']", 0.5, SFS, RFS, job=JFS)
add("l1f_fails_0.1", l1, "Noise sigma=0.1: failures", "110", FS, "220-d['L1']['0.1']['success']", 0.5, SFS, RFS, job=JFS)
add("l1f_clean_same_rows", l1, "Same 220 rows reconstructed in the evaluation (retrieval)", "190", FS,
    "d['L1']['control_vs_clean']['clean_same_rows']", 0.5, SFS, RFS, job=JFS)
add("l1f_rate_sigma0", l1, "Noise sigma=0 rate (%)", "85.0", FS, "100*d['L1']['0.0']['success']/220", 0.051, SFS, RFS, job=JFS)
l2 = "Inversion / latent interpolation"
for t, p in (("0.25", "27"), ("0.5", "27"), ("0.75", "28")):
    add(f"l2f_sub_decoded_{t}", l2, f"Substitution t={t}: decoded", p, FS, f"d['L2']['substitution']['{t}']['decoded']", 0.5, SFS, RFS, job=JFS)
for t, p in (("0.25", "21"), ("0.75", "21"), ("0.0", "27"), ("1.0", "23")):
    add(f"l2f_sub_fw_{t}", l2, f"Substitution t={t}: parent framework (lowest geometric residual)", p, FS,
        f"d['L2']['substitution']['{t}']['framework_A_geo']", 0.5, SFS, RFS, job=JFS)
for k, p in (("composition_nearest_integer", "90"), ("decoded_geo", "82"), ("disordered_geo", "43")):
    add(f"l2f_sub_int_{k}", l2, f"Substitution interior: {k}", p, FS, f"d['L2']['substitution_interior']['{k}']", 0.5, SFS, RFS, job=JFS)
add("l2f_sub_int_invalid", l2, "Substitution interior decodes failing the minimum-distance criterion", "1", FS,
    "d['L2']['substitution_interior']['decoded_geo']-d['L2']['substitution_interior']['valid_geo']", 0.5, SFS, RFS, job=JFS)
add("l2f_sub_vegard_max_median", l2, "Substitution interior: largest of the per-t median Vegard deviations (%), < 0.1", "0.1", FS,
    "100*max(d['L2']['substitution'][t]['vegard_abs_median_framework'] for t in ('0.25','0.5','0.75'))", 0.02, SFS, RFS, job=JFS)
for k, p, tol in (("valid", "11", 0.5), ("ordered", "11", 0.5), ("distinct", "8", 0.5), ("dE_max", "0.32", 0.006),
                  ("dE_median", "0.08", 0.006)):
    add(f"l2f_poly_int_{k}", l2, f"Polymorph interior: {k}", p, FS, f"d['L2']['polymorph_interior']['{k}']", tol, SFS, RFS, job=JFS)
add("l2f_poly_lat_res_05", l2, "Polymorph t=0.5: median lattice residual", "0.42", FS, "d['L2']['lattice_residual_median']['polymorph_0.5']", 0.006, SFS, RFS)
add("l2f_sub_lat_res_05", l2, "Substitution t=0.5: median lattice residual", "0.02", FS, "d['L2']['lattice_residual_median']['substitution_0.5']", 0.006, SFS, RFS)

add("repeat_final_diff_excl_limit", "Inversion / repeatability", "Rows differing in candidate or residuals, excluding time-limit and no-lattice rows", "0",
    T4F, "int((~df['identical'] & ~df['any_timeout'] & (df['cat_orig'] != 'no_lattice')).sum())", 0.5, ST4, RT4, job="17180817")
T5 = "benchmarks/novelty_distance/data/n25_sm_tolerance.json"
ST5, RT5 = "benchmarks/novelty_distance/b25_sm_tolerance.py", "python b25_sm_tolerance.py (T5, 2026-11-26)"
t5 = "Per-structure evaluation / copy detection, matcher tolerances"
for k, p, ex, tol in (("t5_strict_copies", "4,471", "d['labels']['strict']['copies']", 0.5),
                      ("t5_strict_auc_R", "0.920", "d['auc']['strict']['R']['auc_filtered']", 0.0006),
                      ("t5_strict_auc_PDD", "0.919", "d['auc']['strict']['PDD']['auc_filtered']", 0.0006),
                      ("t5_strict_diff_PDD_lo", "-0.006", "d['auc']['strict']['PDD']['auc_diff_R_minus_ci'][0]", 0.0006),
                      ("t5_strict_diff_PDD_hi", "0.007", "d['auc']['strict']['PDD']['auc_diff_R_minus_ci'][1]", 0.0006),
                      ("t5_loose_copies", "5,626", "d['labels']['loose']['copies']", 0.5),
                      ("t5_loose_auc_R", "0.921", "d['auc']['loose']['R']['auc_filtered']", 0.0006),
                      ("t5_loose_auc_PDD", "0.862", "d['auc']['loose']['PDD']['auc_filtered']", 0.0006),
                      ("t5_others_below_R_min_diff", "0.023", "min(v['auc_diff_R_minus_ci'][0] for t in ('strict','default','loose') for k, v in d['auc'][t].items() if isinstance(v, dict) and k not in ('R','PDD'))", 0.0006)):
    add(k, t5, k.replace("_", " "), p, T5, ex, tol, ST5, RT5, env="novelty_env")
add("disc_chemeleon2_amd_auc", "Discussion", "AMD copy AUC, filtered (Chemeleon2 reward comparison)", "0.867",
    "benchmarks/novelty_distance/data/n21_copy_exhaustive.json", "d['detectors']['AMD']['auc_filtered']", 0.0006,
    "benchmarks/novelty_distance/b21_copy_exhaustive.py", "b21_copy_exhaustive.py analyse --n-boot 1000 (17166650)", env="novelty_env")


# graded recovery of the final decoder runs (near misses)
GR = "inversion/diagnostics/graded_recovery/out_final/graded_summary.json"
SGR = "inversion/diagnostics/graded_recovery/graded_recovery.py"
RGR = "graded_recovery.py --runs final, stages index / sweep / relax / final"
JGR = "17180853 (index), sweep array, 17180855 (relax), 17180856 (final)"
nm = "Inversion / near misses"
for k, p, ex, tol in (
        ("gr_eval_retr_strict", "80.2", "100*d['runs']['eval_retr']['match_curve'][0]", 0.051),
        ("gr_eval_retr_loosest", "86.4", "100*d['runs']['eval_retr']['match_curve'][-1]", 0.051),
        ("gr_eval_search_loosest", "79.2", "100*d['runs']['eval_search']['match_curve'][-1]", 0.051),
        ("gr_heldout_retr_strict", "32.3", "100*d['runs']['heldout_retr']['match_curve'][0]", 0.051),
        ("gr_heldout_retr_loosest", "55.2", "100*d['runs']['heldout_retr']['match_curve'][-1]", 0.051),
        ("gr_eval_retr_failures", "188", "d['runs']['eval_retr']['failures']['n']", 0.5),
        ("gr_eval_retr_fail_framework", "26", "d['runs']['eval_retr']['failures']['framework']", 0.5),
        ("gr_eval_retr_relaxed", "104", "d['runs']['eval_retr']['failures']['relaxed']", 0.5),
        ("gr_eval_retr_match_after_relax", "12", "d['runs']['eval_retr']['failures']['match_after_relax']", 0.5),
        ("gr_eval_search_relaxed", "214", "d['runs']['eval_search']['failures']['relaxed']", 0.5),
        ("gr_eval_search_match_after_relax", "21", "d['runs']['eval_search']['failures']['match_after_relax']", 0.5),
        ("gr_eval_retr_dE", "0.040", "d['runs']['eval_retr']['failures']['dE_relaxed_median']", 0.0006),
        ("gr_eval_search_dE", "0.071", "d['runs']['eval_search']['failures']['dE_relaxed_median']", 0.0006),
        ("gr_eval_controls_min", "50", "min(d['runs'][r]['control_successes']['match_after_relax'] for r in ('eval_retr','eval_search'))", 0.5)):
    add(k, nm, k.replace("_", " "), p, GR, ex, tol, SGR, RGR, job=JGR)

# samplers in R_ext (Gaussian / local), final decoder.
# 2026-11-28: the paper text moved from the 330-vector sets to the 660-vector sets (60 per N) used for the generator;
# the existing l3_* claims are rewritten in place (UPDATE) to latent_sampling_summary_660.json.
LS = "inversion/results/20261127/latent_sampling_summary_660.json"
SLS = "inversion/scripts/latent_sampling_summary_20261127.py"
RLS = ("python scripts/latent_sampling_summary_20261127.py results/20261127/latent_sampling_summary_660.json "
       "gauss660 local660 flow_t0.4 flow_t0.4_s1 flow_t0.4+flow_t0.4_s1")
JLS = ("gauss660 17185565-71, local660 17185696-701 + analysis 17187060, flow_t0.4 (latent/submit_latent_final.sh), "
       "flow_t0.4_s1 17187609-15 (sample 17187576)")
ls_ = "Inversion / latent space, samplers"
for k, p, ex, tol in (
        ("l3_gauss_lat_res", "0.33", "d['gauss660']['lat_residual_median']", 0.006),
        ("l3_gauss_no_cell", "414", "d['gauss660']['no_cell']", 0.5),
        ("l3_gauss_decoded", "234", "d['gauss660']['retr']['decoded']", 0.5),
        ("l3_gauss_nuv", "202", "d['gauss660']['retr']['novel_unique_valid']", 0.5),
        ("l3_gauss_nuv_ordered", "47", "d['gauss660']['retr']['novel_unique_valid_ordered']", 0.5),
        ("l3_gauss_nuv_ehull01", "10", "d['gauss660']['retr']['nuv_ordered_ehull_below_0.1']", 0.5),
        ("l3_gauss_nuv_ehull_med", "0.19", "d['gauss660']['retr']['nuv_ehull_median']", 0.006),
        ("l3_local_lat_res", "7e-5", "d['local660']['lat_residual_median']", 0.5e-5),
        ("l3_local_decoded", "591", "d['local660']['retr']['decoded']", 0.5),
        ("l3_local_training", "296", "d['local660']['retr']['returns_training_structure']", 0.5),
        ("l3_local_nuv", "289", "d['local660']['retr']['novel_unique_valid']", 0.5),
        ("l3_local_nuv_ordered", "80", "d['local660']['retr']['novel_unique_valid_ordered']", 0.5),
        ("l3_local_nuv_ehull01", "41", "d['local660']['retr']['nuv_ordered_ehull_below_0.1']", 0.5),
        ("l3_local_nuv_ehull_med", "0.08", "d['local660']['retr']['nuv_ehull_median']", 0.006),
        ("l3_search_vs_retr_maxdiff", "15", "max(abs(d[s]['search'][k]-d[s]['retr'][k]) for s in ('gauss660','local660') for k in ('decoded','returns_training_structure','novel_unique_valid','novel_unique_valid_ordered','nuv_ordered_ehull_below_0.1'))", 0.5)):
    upd(k, LS, p, SLS, RLS, JLS, extract=ex, tol=tol)

# distance to the training data on one scale (test-crystal reference), 2026-11-28; replaces the within-group ratios
CD = "inversion/results/20261127/common_dnn_ratio.json"
SCD = "inversion/latent/common_dnn_ratio.py"
RCD = ("python latent/common_dnn_ratio.py gauss660 local660 flow_t0.4 (xtaldist_inv; writes latent/l3/common_dnn_ratio.json, "
       "copied to inversion/results/20261127/)")
upd("l3_gauss_dnn_ratio", CD, "2.9", SCD, RCD, "17187441", extract="d['sets']['gauss660']['d_nn_ratio_median']", tol=0.051)
upd("l3_local_dnn_ratio", CD, "0.51", SCD, RCD, "17187441", extract="d['sets']['local660']['d_nn_ratio_median']", tol=0.006)

# generator over R_ext (flow matching, T = 0.4), final decoder. 2026-11-28: the Results text reports the two
# sampling seeds pooled (1,320 vectors); claims of seed-0 values that are no longer printed are rewritten (UPDATE)
# to the pooled set; seed-0 values still printed (20.3, 1.21 sweep, checkpoint) stay as added.
gen = "Inversion / latent space, generator"
F = "d['flow_t0.4']"
P = "d['flow_t0.4+flow_t0.4_s1']"
for k, p, ex, tol in (
        ("l3_flow_per_vector", "20.3", "100*" + F + "['retr']['per_vector_nuv_ordered_ehull_below_0.1']", 0.051),
        ("l3_local_per_vector", "6.2", "100*d['local660']['retr']['per_vector_nuv_ordered_ehull_below_0.1']", 0.051),
        ("l3_gauss_per_vector", "1.5", "100*d['gauss660']['retr']['per_vector_nuv_ordered_ehull_below_0.1']", 0.051),
        ("l3_flow_dnn_ratio_t04", "1.21", F + "['diagnostics']['d_nn_ratio_median']", 0.006),
        ("l3_flow_ckpt_step", "60,000", F + "['diagnostics']['ckpt_step']", 0.5),
        ("l3_flow_s1_per_vector", "16.4", "100*d['flow_t0.4_s1']['retr']['per_vector_nuv_ordered_ehull_below_0.1']", 0.051),
        ("l3_pool_per_vector_lo", "16.3", "100*" + P + "['retr']['per_vector_ci95'][0]", 0.051),
        ("l3_pool_per_vector_hi", "20.5", "100*" + P + "['retr']['per_vector_ci95'][1]", 0.051),
        ("l3_local_per_vector_lo", "4.4", "100*d['local660']['retr']['per_vector_ci95'][0]", 0.051),
        ("l3_local_per_vector_hi", "8.0", "100*d['local660']['retr']['per_vector_ci95'][1]", 0.051),
        ("l3_gauss_per_vector_lo", "0.6", "100*d['gauss660']['retr']['per_vector_ci95'][0]", 0.051),
        ("l3_gauss_per_vector_hi", "2.6", "100*d['gauss660']['retr']['per_vector_ci95'][1]", 0.051),
        ("l3_pool_decoded_frac", "84", "100*" + P + "['retr']['decoded']/" + P + "['samples']", 0.51),
        ("l3_local_decoded_frac", "90", "100*d['local660']['retr']['decoded']/d['local660']['samples']", 0.51),
        ("l3_pool_training_frac", "17", "100*" + P + "['retr']['returns_training_structure']/" + P + "['retr']['decoded']", 0.51),
        ("l3_local_training_frac", "50", "100*d['local660']['retr']['returns_training_structure']/d['local660']['retr']['decoded']", 0.51)):
    add(k, gen, k.replace("_", " "), p, LS, ex, tol, SLS, RLS, job=JLS)
for k, p, ex, tol in (
        ("l3_flow_lat_res", "0.046", P + "['lat_residual_median']", 0.0006),
        ("l3_flow_no_cell", "183", P + "['no_cell']", 0.5),
        ("l3_flow_decoded", "1,111", P + "['retr']['decoded']", 0.5),
        ("l3_flow_decoded_n2", "118", P + "['retr']['by_N_decoded']['2'][0]", 0.5),
        ("l3_flow_decoded_n12", "67", P + "['retr']['by_N_decoded']['12'][0]", 0.5),
        ("l3_flow_training", "186", P + "['retr']['returns_training_structure']", 0.5),
        ("l3_flow_nuv", "893", P + "['retr']['novel_unique_valid']", 0.5),
        ("l3_flow_nuv_ordered", "433", P + "['retr']['novel_unique_valid_ordered']", 0.5),
        ("l3_flow_nuv_ehull01", "242", P + "['retr']['nuv_ordered_ehull_below_0.1']", 0.5),
        ("l3_flow_nuv_ehull_med", "0.08", P + "['retr']['nuv_ehull_median']", 0.006),
        ("l3_flow_search_vs_retr_maxdiff", "6", "max(abs(" + P + "['search'][k]-" + P + "['retr'][k]) for k in ('decoded','returns_training_structure','novel_unique_valid','novel_unique_valid_ordered','nuv_ordered_ehull_below_0.1'))", 0.5),
        ("l3_flow_vs_local_factor", "3", "d['ratios']['flow_t0.4+flow_t0.4_s1/local660/retr']['ratio']", 0.5),
        ("l3_flow_vs_gauss_factor", "12", "d['ratios']['flow_t0.4+flow_t0.4_s1/gauss660/retr']['ratio']", 0.5)):
    upd(k, LS, p, SLS, RLS, JLS, extract=ex, tol=tol)
upd("l3_flow_dnn_ratio_common", CD, "1.20", SCD, RCD.replace("flow_t0.4 (", "flow_t0.4 flow_t0.4_s1 flow_t0.4+flow_t0.4_s1 ("),
    "17192349", extract="d['sets']['flow_t0.4+flow_t0.4_s1']['d_nn_ratio_median']", tol=0.006)
# UMA hull and LeMat-Bulk novelty (xtaldist_inv/latent/uma_lemat.py; summary copied to results/20261128)
UL = "inversion/results/20261128/uma_lemat_summary.json"
SUL = "inversion/latent/uma_lemat.py"
RUL = ("uma_lemat.py collect --sets flow_t0.4 local660 gauss660 flow_t0.4_s1; novelty; control; refs (xtaldist_env); "
       "relax --chunk i --n-chunks 16 (uma_env); hull -> latent/l3/uma_lemat/summary.json, copied to results/20261128")
JUL = "cpu 17187628, relax 17187617/17187629 + fill 17191772, hull 17191773"
Q = "d['sets']['flow_t0.4+flow_t0.4_s1']"
for k, p, ex, tol in (
        ("uma_pool_below01", "207", Q + "['uma_below_0.1']", 0.5),
        ("uma_pool_ordered", "433", Q + "['nuv_ordered']", 0.5),
        ("uma_pool_per_vector", "15.7", "100*" + Q + "['per_vector_uma_below_0.1']", 0.051),
        ("uma_local_below01", "40", "d['sets']['local660']['uma_below_0.1']", 0.5),
        ("uma_gauss_below01", "10", "d['sets']['gauss660']['uma_below_0.1']", 0.5),
        ("uma_pool_spearman", "0.85", Q + "['spearman_uma_mace']", 0.006),
        ("lemat_pool_mace01_known", "53", Q + "['mace_below_0.1_in_lemat']", 0.5),
        ("lemat_pool_mace01_absent", "189", Q + "['mace_below_0.1']-" + Q + "['mace_below_0.1_in_lemat']", 0.5),
        ("lemat_pool_mace01_absent_pct", "14.3", "100*" + Q + "['per_vector_mace_below_0.1_not_in_lemat']", 0.051),
        ("lemat_control_found", "249", "d['lemat_coverage_control']['found']", 0.5),
        ("lemat_control_n", "300", "d['lemat_coverage_control']['n']", 0.5)):
    add(k, "Inversion / latent space, UMA and LeMat", k.replace("_", " "), p, UL, ex, tol, SUL, RUL, job=JUL)
add("l3_flow_dnn_ratio_t10", gen, "generator d_nn ratio at T = 1.0 (sweep)", "1.83",
    "inversion/results/raw/latent/l3/flow_t1.0/flow_diagnostics.json", "d['d_nn_ratio_median']", 0.006,
    "inversion/latent/flow/r_flow.py", "python latent/flow/r_flow.py sample --per-n 60 --nmin 2 --nmax 12 --temp 1.0")

# noise and interpolation without retrieval; N range of the latent tests (2026-11-28)
nr = "Inversion / latent space, without retrieval"
JNR = "L1 search-only 17185555-58, L2 search-only 17185559-63 (latent/submit_latent_final.sh, RETR0=1)"
for k, p, ex, tol in (
        ("inv_L1s_sigma0", "160", "d['L1_search_only']['0.0']['success']", 0.5),
        ("inv_L1s_sigma001", "144", "d['L1_search_only']['0.01']['success']", 0.5),
        ("inv_L1s_sigma003", "138", "d['L1_search_only']['0.03']['success']", 0.5),
        ("inv_L1s_sigma01", "101", "d['L1_search_only']['0.1']['success']", 0.5),
        ("inv_L1s_sigma0_pct", "72.7", "100*d['L1_search_only']['0.0']['success']/220", 0.051),
        ("inv_L1s_sigma001_pct", "65.5", "100*d['L1_search_only']['0.01']['success']/220", 0.051),
        ("inv_L1s_sigma003_pct", "62.7", "100*d['L1_search_only']['0.03']['success']/220", 0.051),
        ("inv_L1s_sigma01_pct", "45.9", "100*d['L1_search_only']['0.1']['success']/220", 0.051),
        ("inv_L1s_clean", "167", "d['L1_search_only']['control_vs_clean']['clean_same_rows']", 0.5),
        ("inv_L2s_fw_t025", "19", "d['L2_search_only']['substitution']['0.25']['framework_A_geo']", 0.5),
        ("inv_L2s_fw_t05", "19", "d['L2_search_only']['substitution']['0.5']['framework_A_geo']", 0.5),
        ("inv_L2s_fw_t075", "20", "d['L2_search_only']['substitution']['0.75']['framework_A_geo']", 0.5),
        ("inv_L2s_sub_decoded_same", "0", "d['L2_search_only']['substitution_interior']['decoded_geo']-d['L2']['substitution_interior']['decoded_geo']", 0.5),
        ("inv_L2s_poly_decoded", "11", "d['L2_search_only']['polymorph_interior']['decoded']", 0.5),
        ("inv_L2s_poly_distinct", "7", "d['L2_search_only']['polymorph_interior']['distinct']", 0.5),
        ("inv_L2s_poly_dE_max", "0.19", "d['L2_search_only']['polymorph_interior']['dE_max']", 0.006),
        ("inv_nle12_retr", "87", "100*d['success_n_le12_vs_13_20']['retr']['2-12']", 0.51),
        ("inv_nle12_search", "78", "100*d['success_n_le12_vs_13_20']['search']['2-12']", 0.51),
        ("inv_n13_20_retr", "71", "100*d['success_n_le12_vs_13_20']['retr']['13-20']", 0.51),
        ("inv_n13_20_search", "45", "100*d['success_n_le12_vs_13_20']['search']['13-20']", 0.51)):
    add(k, nr, k.replace("_", " "), p, FS, ex, tol, SFS, RFS, job=JNR)

# abstract: atom count and space group from the decoder's k = 50 classifier (2026-11-28; replaces 99.0 / 94.8 of
# the k = 200 classifier, so that every inversion number in the abstract comes from the decoder's models)
CS = "inversion/results/20261121/common_subset_eval.json"
for k, p, ex in (("abs_k50_count_top1", "99.7", "100*d['rext_k50']['count_top1']"),
                 ("abs_k50_sg_top1", "94.7", "100*d['rext_k50']['sg_top1']")):
    add(k, "Abstract", k.replace("_", " ") + " (%, common subset of 65,915)", p, CS, ex, 0.051,
        "inversion/n_sg/eval_common_subset.py (copied result)", "inversion/n_sg/submit_eval_common.sh")

# midpoint: geometric paths between interpolation endpoints (supplementary)
MS = "inversion/results/20261127/midpoint_summary.json"
SMS = "inversion/scripts/midpoint_summary_20261127.py"
RMS = "python scripts/midpoint_summary_20261127.py results/20261127/midpoint_summary.json"
JMS = "M1 (xtaldist_inv/midpoint/m1); M2 final 17180942-46 (m2f_nsg/lat/rank/rec/an)"
mp = "Inversion / midpoint (supplementary)"
for k, p, ex, tol in (
        ("mid_poly_stretch", "0.56", "d['M1']['stretch_median']['polymorph']", 0.006),
        ("mid_poly_disp", "1.24", "d['M1']['rms_disp_median']['polymorph']", 0.006),
        ("mid_sub_stretch", "0.066", "d['M1']['stretch_median']['substitution']", 0.0006),
        ("mid_sub_disp", "0.054", "d['M1']['rms_disp_median']['substitution']", 0.0006),
        ("mid_poly_p1", "51", "d['M1']['polymorph']['p1_or_pm1_symprec_0.1']", 0.5),
        ("mid_sub_p1", "6", "d['M1']['substitution']['p1_or_pm1_symprec_0.1']", 0.5),
        ("mid_poly_z_t05", "12.0", "d['M1']['z_all_t05']['polymorph']", 0.051),
        ("mid_poly_zgl_t05", "10.3", "d['M1']['z_geolat_t05']['polymorph']", 0.051),
        ("mid_sub_z_t05", "2.3", "d['M1']['z_all_t05']['substitution']", 0.051),
        ("mid_sub_zgl_t05", "0.23", "d['M1']['z_geolat_t05']['substitution']", 0.006),
        ("mid_poly_nearest_A_025", "19", "d['M1']['polymorph']['nearest_is_A_t025']", 0.5),
        ("mid_poly_nearest_B_075", "18", "d['M1']['polymorph']['nearest_is_B_t075']", 0.5),
        ("mid_poly_nearest_end_05", "10", "d['M1']['polymorph']['nearest_is_endpoint_t05']", 0.5),
        ("mid_poly_nearest_d_05", "6.4", "d['M1']['polymorph']['nearest_d_t05_median']", 0.051),
        ("mid_poly_img_endpoint", "20", "d['M2_final']['polymorph']['rows']-d['M2_final']['polymorph']['interior']", 0.5),
        ("mid_sub_img_endpoint", "30", "d['M2_final']['substitution']['rows']-d['M2_final']['substitution']['interior']", 0.5),
        ("mid_decoded_all", "150", "d['M2_final']['polymorph']['decoded']+d['M2_final']['substitution']['decoded']", 0.5),
        ("mid_poly_interior", "40", "d['M2_final']['polymorph']['interior']", 0.5),
        ("mid_poly_match", "16", "d['M2_final']['polymorph']['interior_match_img']", 0.5),
        ("mid_poly_loose", "19", "d['M2_final']['polymorph']['interior_loose_img']", 0.5),
        ("mid_poly_match_endpoint", "0", "d['M2_final']['polymorph']['interior_match_endpoint']", 0.5),
        ("mid_poly_exact", "18", "d['M2_final']['polymorph']['exact_geometry']", 0.5),
        ("mid_poly_dec_p1", "38", "d['M2_final']['polymorph']['p1_or_pm1']", 0.5),
        ("mid_poly_valid", "59", "d['M2_final']['polymorph']['valid']", 0.5),
        ("mid_sub_exact", "62", "d['M2_final']['substitution']['exact_geometry']", 0.5),
        ("mid_sub_match", "16", "d['M2_final']['substitution']['interior_match_img']", 0.5),
        ("mid_img_dE_025", "0.32", "d['M2_final']['polymorph']['img_dE_sp_median_by_t']['0.25']", 0.006),
        ("mid_img_dE_05", "0.65", "d['M2_final']['polymorph']['img_dE_sp_median_by_t']['0.5']", 0.006),
        ("mid_img_dE_075", "0.34", "d['M2_final']['polymorph']['img_dE_sp_median_by_t']['0.75']", 0.006),
        ("mid_poly_relaxed", "48", "d['M2_final']['polymorph']['relaxed']", 0.5),
        ("mid_poly_dE_relax", "0.006", "d['M2_final']['polymorph']['dE_relax_median']", 0.0006),
        ("mid_poly_dE_le_5meV", "23", "d['M2_final']['polymorph']['dE_relax_le_0.005']", 0.5)):
    add(k, mp, k.replace("_", " "), p, MS, ex, tol, SMS, RMS, job=JMS)


# generated crystals (T3): final decoder and oracle
TO = "inversion/results/20261127/t3_oracle_summary.json"
STO = "inversion/scripts/t3_oracle_summary_20261127.py"
RTO = "python scripts/t3_oracle_summary_20261127.py results/20261127/t3_oracle_summary.json"
JTO = "t3o_fit.py --final-cell 17180915 (test 17180894)"
t3 = "Inversion / generated crystals"
for k, p, ex, tol in (
        ("t3f_rows", "450", "d['T3']['retr']['rows']", 0.5),
        ("t3f_retr_rate", "28.0", "100*d['T3']['retr']['rate']", 0.051),
        ("t3f_search_rate", "27.6", "100*d['T3']['search']['rate']", 0.051),
        ("t3f_retr_N2_6", "98", "d['T3']['retr']['by_N']['2-6'][0]", 0.5),
        ("t3f_N2_6", "124", "d['T3']['retr']['by_N']['2-6'][1]", 0.5),
        ("t3f_retr_N7_12", "24", "d['T3']['retr']['by_N']['7-12'][0]", 0.5),
        ("t3f_N7_12", "144", "d['T3']['retr']['by_N']['7-12'][1]", 0.5),
        ("t3f_retr_N13_20", "4", "d['T3']['retr']['by_N']['13-20'][0]", 0.5),
        ("t3f_N13_20", "182", "d['T3']['retr']['by_N']['13-20'][1]", 0.5),
        ("t3f_retr_p1", "0", "d['T3']['retr']['sg_1_2'][0]", 0.5),
        ("t3f_search_p1", "1", "d['T3']['search']['sg_1_2'][0]", 0.5),
        ("t3f_p1_rows", "122", "d['T3']['retr']['sg_1_2'][1]", 0.5),
        ("t3f_no_lattice", "34", "d['T3']['retr']['categories']['no_lattice']", 0.5)):
    add(k, t3, k.replace("_", " "), p, FS, ex, tol, SFS, RFS, job=JFS)
for k, p, ex, tol in (
        ("t3o_wide", "149", "d['all']['wide_selected_full']", 0.5),
        ("t3o_x10", "163", "d['all']['x10_selected_full']", 0.5),
        ("t3o_wide_p1", "1", "d['sg_1_2']['wide_selected_full']", 0.5),
        ("t3o_polish_fw", "335", "d['all']['polish_true_framework']", 0.5),
        ("t3o_polish_full", "216", "d['all']['polish_true_full']", 0.5),
        ("t3o_polish_fw_p1", "119", "d['sg_1_2']['polish_true_framework']", 0.5),
        ("t3o_polish_full_p1", "31", "d['sg_1_2']['polish_true_full']", 0.5),
        ("t3o_lattice_match", "413", "d['all']['recovered_lattice_matches']", 0.5),
        ("t3o_with_cell", "416", "d['all']['rows']-d['all']['cell_source']['none']", 0.5)):
    add(k, t3, k.replace("_", " "), p, TO, ex, tol, STO, RTO, job=JTO)


# held-out oracle with the final decoder's cell rule (t1_fit.py --final-cell)
for k, p in (("wide", "53"), ("x10", "57"), ("polish", "74")):
    upd(f"ho_oracle_{k}", HS, p, SHS, RHS, JHS, tol=0.51)


# nearest-training control on the decoder's descriptor (k = 50), evaluation set
CB = "inversion/results/20261127/retrieval_baseline_k50.json"
SCB = "inversion/diagnostics/retrieval/inv_retrieval_overlap.py"
RCB = "python inv_retrieval_overlap.py --k50 --n-jobs 32 (inversion/diagnostics/retrieval; XTALDIST_INV must point to the run directory for the caches)"
for k, p, tol in (("count_match", "98", 0.51), ("sg_match", "95", 0.51), ("wyckoff_match", "85", 0.51),
                  ("composition_match", "1", 0.51), ("sm_match", "0.7", 0.051)):
    add(f"ctl_k50_{k}", "Inversion / controls", f"Nearest training structure (k = 50), {k} (% of 950)", p, CB,
        f"100*d['sets']['strat']['overall']['{k}']", tol, SCB, RCB, job="17185554")


def value(data, ex, external=False):
    p = (EXT if external else R) / data
    ctx = {"np": np, "pd": pd}
    if p.suffix == ".json":
        ctx["d"] = json.loads(p.read_text())
    else:
        ctx["df"] = pd.read_csv(p)
    return float(eval(ex, ctx))  # noqa: S307


def num(s):
    return float(s.replace(",", ""))


def main():
    text = TOML.read_text()
    blocks = text.split("\n[[claim]]\n")
    bad, done = [], set()
    for i, b in enumerate(blocks):
        m = re.search(r'^id = "([^"]+)"', b, flags=re.M)
        if not m or m.group(1) not in UPDATE:
            continue
        u = UPDATE[m.group(1)]
        ex = u["extract"] or re.search(r'^extract = "(.*)"$', b, flags=re.M).group(1)
        tol = u["tol"] if u["tol"] is not None else float(re.search(r"^tol = (.*)$", b, flags=re.M).group(1))
        v = value(u["data"], ex, u.get("ext", False))
        if abs(v - num(u["printed"])) > tol:
            bad.append((m.group(1), v, u["printed"]))
        for key, val in (("data", u["data"]), ("printed", u["printed"]), ("value", u["printed"]), ("extract", ex),
                         ("key", ex), ("script", u["script"]), ("run", u["run"]), ("status", "match")):
            b = re.sub(rf'^{key} = .*$', lambda _: f'{key} = {json.dumps(val)}', b, count=1, flags=re.M)
        b = re.sub(r"^expected = .*$", f"expected = {v!r}", b, count=1, flags=re.M)
        b = re.sub(r"^tol = .*$", f"tol = {tol}", b, count=1, flags=re.M)
        if re.search(r"^job = ", b, flags=re.M):
            b = re.sub(r"^job = .*$", lambda _: f'job = {json.dumps(u["job"])}', b, count=1, flags=re.M)
        else:
            b = b.rstrip("\n") + f'\njob = {json.dumps(u["job"])}\n'
        b = re.sub(r"^external = true\n?", "", b, flags=re.M)
        if u.get("ext"):
            b = b.rstrip("\n") + "\nexternal = true\n"
        blocks[i] = b
        done.add(m.group(1))
    missing = set(UPDATE) - done
    if missing:
        raise SystemExit(f"UPDATE ids not found: {sorted(missing)}")
    existing = set(re.findall(r'^id = "([^"]+)"', text, flags=re.M))
    out = ""
    for c in ADD:
        if c["id"] in existing:
            continue
        v = value(c["data"], c["extract"], c["external"])
        if abs(v - num(c["printed"])) > c["tol"]:
            bad.append((c["id"], v, c["printed"]))
        out += (f'\n[[claim]]\nid = "{c["id"]}"\nsection = "{c["section"]}"\nquantity = \'{c["quantity"]}\'\n'
                f'printed = "{c["printed"]}"\nvalue = "{c["printed"]}"\nstatus = "match"\ndata = "{c["data"]}"\n'
                f'key = {json.dumps(c["extract"])}\nextract = {json.dumps(c["extract"])}\ncheck = "approx"\nexpected = {v!r}\n'
                f'tol = {c["tol"]}\nscript = "{c["script"]}"\nrun = {json.dumps(c["run"])}\nenv = "{c["env"]}"\n'
                + (f'job = {json.dumps(c["job"])}\n' if c["job"] else "") + ("external = true\n" if c["external"] else ""))
    if bad:
        raise SystemExit("printed values differ from data:\n" + "\n".join(map(str, bad)))
    new = "\n[[claim]]\n".join(blocks)
    if out:
        if HEADER not in new:
            new = new.rstrip("\n") + "\n\n" + HEADER + "\n"
        new = new.rstrip("\n") + "\n" + out
    TOML.write_text(new)
    print(f"updated {len(done)} claims, added {out.count('[[claim]]')}")


if __name__ == "__main__":
    main()
