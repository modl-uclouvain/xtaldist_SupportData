"""Registers the paper numbers added on 2026-11-26 in claims.toml (appends; refuses if any id already exists or any
value differs from the printed one). Run from XTALDIST/: python reproducibility/register_20261126.py"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
R = Path(__file__).resolve().parents[1]; EXT = R.parent
B = 'benchmarks/novelty_distance/data/'
C = []
def add(id_, sec, q, printed, data, ex, tol, script, run, env, job='', ext=False):
    C.append(dict(id=id_, section=sec, quantity=q, printed=printed, data=data, extract=ex, tol=tol, script=script,
                  run=run, env=env, job=job, external=ext))
S21 = 'benchmarks/novelty_distance/b21_copy_exhaustive.py'
RUN21 = 'run_b21_cpu.sh (labels 17164879) + b21_copy_exhaustive.py analyse --n-boot 1000 (17166650; ecumetric features run_b22_ecu.sh 17166565)'
cd = 'Per-structure evaluation / copy detection'; f = B + 'n21_copy_exhaustive.json'
add('copy_n_copies', cd, 'Copies among 35,000 structures (exhaustive same-formula StructureMatcher)', '5,129', f, "d['n_copies']", 0.5, S21, RUN21, 'novelty_env')
add('copy_n_filtered', cd, 'Structures with a same-formula training structure', '9,284', f, "d['n_has_formula']", 0.5, S21, RUN21, 'novelty_env')
add('copy_frac_no_formula', cd, 'Fraction without same-formula training structure (%)', '73', f, "100*(1-d['n_has_formula']/d['n'])", 0.5, S21, RUN21, 'novelty_env')
add('copy_frac_copies_filtered', cd, 'Fraction of copies among filtered structures (%)', '55', f, "100*d['n_copies']/d['n_has_formula']", 0.5, S21, RUN21, 'novelty_env')
add('copy_filter_only_auc', cd, 'AUC of the same-formula condition alone', '0.93', f, "d['filter_only_auc']", 0.005, S21, RUN21, 'novelty_env')
for det, p_all, p_f, ci in (('R', '0.990', '0.928', ('0.922', '0.933')), ('PDD', '0.985', '0.894', ('0.887', '0.901')),
                            ('AMD', '0.982', '0.867', ('0.860', '0.875')), ('ECU', '0.978', '0.845', ('0.837', '0.854')),
                            ('MACE', '0.976', '0.828', ('0.820', '0.837')), ('GNN', '0.976', '0.825', ('0.816', '0.833'))):
    add(f'copy_auc_all_{det}', cd, f'Copy AUC, all structures, {det}', p_all, f, f"d['detectors']['{det}']['auc_all']", 0.0006, S21, RUN21, 'novelty_env')
    add(f'copy_auc_filt_{det}', cd, f'Copy AUC, filtered structures, {det}', p_f, f, f"d['detectors']['{det}']['auc_filtered']", 0.0006, S21, RUN21, 'novelty_env')
    add(f'copy_auc_filt_ci_lo_{det}', cd, f'Copy AUC filtered, 95% CI low, {det}', ci[0], f, f"d['bootstrap_filtered']['{det}']['auc_ci'][0]", 0.0006, S21, RUN21, 'novelty_env')
    add(f'copy_auc_filt_ci_hi_{det}', cd, f'Copy AUC filtered, 95% CI high, {det}', ci[1], f, f"d['bootstrap_filtered']['{det}']['auc_ci'][1]", 0.0006, S21, RUN21, 'novelty_env')
for det, p in (('R', '0.87'), ('PDD', '0.36'), ('AMD', '0.09'), ('ECU', '0.14'), ('MACE', '0.28'), ('GNN', '0.02')):
    add(f'copy_rec90_{det}', cd, f'Recall at 90% precision, filtered, {det}', p, f, f"d['detectors']['{det}']['recall_at_prec90']", 0.006, S21, RUN21, 'novelty_env')
for t, r_, p_ in (('0.06', '0.87', '0.90'), ('0.04', '0.71', '0.95')):
    add(f'copy_R_t{t}_recall', cd, f'R < {t} recall', r_, f, f"d['detectors']['R']['t{t}']['recall']", 0.006, S21, RUN21, 'novelty_env')
    add(f'copy_R_t{t}_precision', cd, f'R < {t} precision', p_, f, f"d['detectors']['R']['t{t}']['precision']", 0.006, S21, RUN21, 'novelty_env')
for v, a, fl in (('tnovd_gnn_gold', '0.81', '0.75'), ('cftd_gnn_n', '0.85', '0.81'), ('tnovd_gnn_d29', '0.56', None)):
    add(f'copy_auc_all_{v}', cd, f'Memorisation term AUC, all, {v}', a, f, f"d['detectors']['{v}']['auc_all']", 0.006, S21, RUN21, 'novelty_env')
    if fl:
        add(f'copy_auc_filt_{v}', cd, f'Memorisation term AUC, filtered, {v}', fl, f, f"d['detectors']['{v}']['auc_filtered']", 0.006, S21, RUN21, 'novelty_env')
f = B + 'n21_copy_fractions.json'
for s, p in (('gen_adit', '0.54'), ('gen_chemeleon', '0.14'), ('gen_diffcsppp', '0.12'), ('gen_diffcsp', '0.10'),
             ('gen_mattergen', '0.08'), ('gen_cdvae', '0.01'), ('test', '0.04')):
    add(f'copy_fraction_{s}', cd, f'Copy fraction {s}', p, f, f"d['{s}']['copy_fraction']", 0.006, 'benchmarks/novelty_distance/b21_copy_fractions.py', 'python b21_copy_fractions.py', 'novelty_env')
f = B + 'n15_formulations_n21.json'
for F, p in (('F0', '0.928'), ('F1', '0.927'), ('F2', '0.923'), ('F3', '0.933'), ('F4', '0.861'), ('F5', '0.925'),
             ('F6', '0.860'), ('F7', '0.887'), ('F10', '0.903'), ('F9', '0.921')):
    add(f'form_copy_auc_filt_{F}', 'Formulations', f'Same-formula copy AUC, filtered, {F}', p, f, f"d['forms']['{F}']['copy_auc_same_formula_filtered']", 0.0006,
        'benchmarks/novelty_distance/b15_formulations.py', 'sbatch run_b15.sh analyze --forms F0 F1 F2 F3 F4 F5 F6 F7 F9 F10 F9i F9l F9c --labels-n21 --out data/n15_formulations_n21.json', 'novelty_env', '17165079')
f = B + 'n22_ecu_polymorph.json'; SP = 'benchmarks/novelty_distance/b22_ecu_polymorph.py'; RP = 'python b22_ecu_polymorph.py (17166650)'
for k, p, ex, tol in (('poly_ecu_rho', '0.697', "d['correlations']['d_ecumetric']['spearman_rho']", 0.0006),
                      ('poly_ecu_rho_lo', '0.63', "d['correlations']['d_ecumetric']['spearman_ci_95'][0]", 0.006),
                      ('poly_ecu_rho_hi', '0.75', "d['correlations']['d_ecumetric']['spearman_ci_95'][1]", 0.006),
                      ('poly_ecu_r', '0.736', "d['correlations']['d_ecumetric']['pearson_r']", 0.0006),
                      ('poly_ecu_r_lo', '0.67', "d['correlations']['d_ecumetric']['bootstrap_ci_95'][0]", 0.006),
                      ('poly_ecu_r_hi', '0.79', "d['correlations']['d_ecumetric']['bootstrap_ci_95'][1]", 0.006)):
    add(k, 'Polymorph energetics', k.replace('_', ' '), p, f, ex, tol, SP, RP, 'novelty_env')
f = B + 'n23_mixtures.json'; SM = 'benchmarks/novelty_distance/b23_mixtures.py'; RM = 'sbatch run_b23.sh relabel (17166582); sbatch run_b23.sh mix (17166651)'
ms = 'Sets of known composition'
add('mix_n', ms, 'Structures per mixture', '571', f, "d['n_mix']", 0.5, SM, RM, 'novelty_env')
for X, t, c in (('C', '-0.16', '0.11'), ('D', '0.88', '0.98'), ('U', '0.98', '0.96')):
    add(f'mix_{X}_tnovd_rho', ms, f'Spearman(f, TNovD total), added {X}', t, f, f"d['response']['{X}']['tnovd_total']['spearman']", 0.006, SM, RM, 'novelty_env')
    add(f'mix_{X}_cftd_rho', ms, f'Spearman(f, CFTD total), added {X}', c, f, f"d['response']['{X}']['cftd_total']['spearman']", 0.006, SM, RM, 'novelty_env')
for X, sc, a, b, tol in (('C', 'R_copy', '0.02', '0.87', 0.006), ('D', 'R_near_unrelaxed', '0.05', '0.66', 0.006),
                         ('U', 'R_novel_unrelaxed', '0.08', '0.94', 0.006), ('C', 'tnovd_mem', '0.009', '0.019', 0.0006)):
    add(f'mix_{X}_{sc}_f0', ms, f'{sc} at f=0, added {X}', a, f, f"d['response']['{X}']['{sc}']['mean_by_f']['0.0']", tol, SM, RM, 'novelty_env')
    add(f'mix_{X}_{sc}_f1', ms, f'{sc} at f=1, added {X}', b, f, f"d['response']['{X}']['{sc}']['mean_by_f']['1.0']", tol, SM, RM, 'novelty_env')
f = B + 'n23_extras.json'; RE = 'sbatch run_b23.sh extras (17166587)'
for k, p, ex, tol in (('flag_D_tnovd', '14', "100*d['flags']['D']['tnovd_mem>0 (source in 20k ref)']", 0.51),
                      ('flag_D_cftd', '15', "100*d['flags']['D']['cftd_mem>0 (source in 10k ref)']", 0.51),
                      ('flag_D_R', '66', "100*d['flags']['D']['R_near_unrelaxed']", 0.51),
                      ('sun_rho_R', '0.93', "d['spearman_with_SUN']['R_novel_relaxed']", 0.006),
                      ('sun_rho_tnovd_neg', '0.64', "-d['spearman_with_SUN']['tnovd_total']", 0.006),
                      ('sun_rho_cftd_neg', '1.0', "-d['spearman_with_SUN']['cftd_total']", 0.006)):
    add(k, ms, k.replace('_', ' '), p, f, ex, tol, SM, RE, 'novelty_env')
ST = 'benchmarks/novelty_distance/b24_timing.py'
add('time_R_1core', 'Discussion', 'R featurisation, s per structure, one core', '0.45', B + 'n24_timing_cpu.json', "d['R_1core_s_per_structure']", 0.006, ST, 'sbatch run_b24.sh cpu (17166584)', 'novelty_env')
add('time_R_32core', 'Discussion', 'R featurisation, 1,000 structures, 32 cores (s)', '19.5', B + 'n24_timing_cpu.json', "d['R_32core_s_total']", 0.051, ST, 'sbatch run_b24.sh cpu (17166584)', 'novelty_env')
add('time_ecu_ms', 'Discussion', 'ecumetric ms per structure (lower end of 12-32 ms)', '12', B + 'n24_timing_gpu.json', "1000*d['ecumetric']['s_per_structure']", 0.51, ST, 'sbatch run_b24.sh gpu (17166585)', 'novelty_env')
add('time_gnn_mace_ms', 'Discussion', 'GNN + MACE ms per structure (upper end of 12-32 ms)', '32', B + 'n24_timing_gpu.json', "1000*d['gnn_mace']['s_per_structure']", 0.51, ST, 'sbatch run_b24.sh gpu (17166585)', 'novelty_env')
f = 'xtaldist_inv/repeat_t4/results/compare.csv'; SR = 'xtaldist_inv/repeat_t4/compare_t4.py'; RR = 'submit_t4.sh (17171112) + compare_t4.py'
add('repeat_rows', 'Inversion / repeatability', 'Rows rerun', '100', f, "len(df)", 0.5, SR, RR, 'orb_env', ext=True)
add('repeat_same_outcome', 'Inversion / repeatability', 'Rows with the same outcome category', '100', f, "int(df['same_cat'].sum())", 0.5, SR, RR, 'orb_env', ext=True)
f = 'inversion/results/20261126/heldout_summary.json'; SH = 'inversion/scripts/heldout_summary_20261126.py'
RH = 'python scripts/heldout_summary_20261126.py results/20261126/heldout_summary.json (17174772)'; hs = 'Inversion / held-out types'
JH = '17171179 (oracle); 17165046-50 (decoder); 17172664-67 (wide)'
for k, p, ex, tol in (('ho_test_unseen', '266', "d['test_split']['unseen']", 0.5), ('ho_test_rare', '1,218', "d['test_split']['rare_1_10']", 0.5),
                      ('ho_test_rare_lat', '1,142', "d['test_split']['rare_with_lattice']", 0.5), ('ho_unseen_lat', '252', "d['test_split']['unseen_with_lattice']", 0.5),
                      ('ho_frac_seen', '99.6', "100*d['test_split']['frac_seen_types']", 0.051),
                      ('ho_unseen_search', '15.1', "100*d['decoder']['search']['unseen']['rate']", 0.051), ('ho_unseen_retr', '17.1', "100*d['decoder']['retr']['unseen']['rate']", 0.051),
                      ('ho_rare_search', '41.3', "100*d['decoder']['search']['rare']['rate']", 0.051), ('ho_rare_retr', '45.2', "100*d['decoder']['retr']['rare']['rate']", 0.051),
                      ('ho_unseen_exp_search', '58', "100*d['decoder']['search']['unseen']['expected_same_N']", 0.51), ('ho_unseen_exp_retr', '75', "100*d['decoder']['retr']['unseen']['expected_same_N']", 0.51),
                      ('ho_rare_exp_search', '60', "100*d['decoder']['search']['rare']['expected_same_N']", 0.51), ('ho_rare_exp_retr', '77', "100*d['decoder']['retr']['rare']['expected_same_N']", 0.51),
                      ('ho_unseen_pair25', '131', "d['decoder']['retr']['unseen']['true_pair_in_25']", 0.5), ('ho_unseen_wyck', '89', "d['decoder']['retr']['unseen']['true_wyckoff_in_candidates']", 0.5),
                      ('ho_unseen_fail_learned', '160', "d['decoder']['retr']['unseen']['failures_nsg_enum_rank']", 0.5), ('ho_unseen_fails', '209', "d['decoder']['retr']['unseen']['failures']", 0.5),
                      ('ho_incl_25', '60', "100*d['true_pair_inclusion_unseen']['grid_5x5']", 0.51), ('ho_incl_100', '72', "100*d['true_pair_inclusion_unseen']['grid_10x10']", 0.51),
                      ('ho_incl_400', '87', "100*d['true_pair_inclusion_unseen']['grid_20x20']", 0.51),
                      ('ho_oracle_wide', '51', "100*d['oracle']['unseen']['wide_selected_full_rate']", 0.51), ('ho_oracle_x10', '55', "100*d['oracle']['unseen']['x10_selected_full_rate']", 0.51),
                      ('ho_oracle_polish', '71', "100*d['oracle']['unseen']['polish_true_params_full_rate']", 0.51)):
    add(k, hs, k.replace('_', ' '), p, f, ex, tol, SH, RH, 'orb_env', JH)

existing = set(re.findall(r'^id = "([^"]+)"', (R / 'reproducibility/claims.toml').read_text(), flags=re.M))
dup = [c['id'] for c in C if c['id'] in existing]
if dup:
    raise SystemExit(f'ids already registered: {dup}')
out, bad = '', []
for c in C:
    p = (EXT if c['external'] else R) / c['data']
    ctx = {'np': np, 'pd': pd}
    if p.suffix == '.json':
        ctx['d'] = json.loads(p.read_text())
    else:
        ctx['df'] = pd.read_csv(p)
    v = float(eval(c['extract'], ctx))
    if abs(v - float(c['printed'].replace(',', ''))) > c['tol']:
        bad.append((c['id'], v, c['printed']))
    c['expected'] = v
    out += (f'\n[[claim]]\nid = "{c["id"]}"\nsection = "{c["section"]}"\nquantity = \'{c["quantity"]}\'\nprinted = "{c["printed"]}"\n'
            f'value = "{c["printed"]}"\nstatus = "match"\ndata = "{c["data"]}"\nkey = "{c["extract"]}"\nextract = "{c["extract"]}"\n'
            f'check = "approx"\nexpected = {v!r}\ntol = {max(c["tol"], abs(v) * 1e-9)}\nscript = "{c["script"]}"\nrun = "{c["run"]}"\nenv = "{c["env"]}"\n'
            + (f'job = "{c["job"]}"\n' if c['job'] else '') + ('external = true\n' if c['external'] else ''))
if bad:
    raise SystemExit(f'printed values differ from data: {bad}')
with open(R / 'reproducibility/claims.toml', 'a') as fh:
    fh.write('\n# ───────── 2026-11-26: copy detection (exhaustive labels), sets of known composition, timing, repeatability, held-out types ─────────\n' + out)
print(f'registered {len(C)} claims')
