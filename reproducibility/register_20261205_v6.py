"""Register values printed in paper_v6/supplementary_v6 on 2026-12-05.

Run from XTALDIST/: python reproducibility/register_20261205_v6.py [--dry-run]
"""
import json, sys
from pathlib import Path
R=Path(__file__).resolve().parents[1]
TOML=R/'reproducibility'/'claims.toml'
HEADER='# ───────── 2026-12-05: generator comparison, solver, element-space and null-control values ─────────'
entries=[]
def fmt_num(x): return f'{x:,}'
def pct(x): return f'{100*x:.1f}'
def frac3(x): return f'{x:.3f}'
def toml_str(x): return json.dumps(str(x))
def add(id,section,v6,quantity,printed,data,extract,tol,script,run,printed_tex=None):
    entries.append(dict(id=id,section=section,v6=v6,quantity=quantity,printed=printed,value=printed,status='match',
        data=data,key=extract,extract=extract,check='approx',tol=tol,script=script,run=run,env='orb_env',printed_tex=printed_tex))
def emit(e,expected):
    out=['[[claim]]']
    for k in ['id','section','v6','quantity','printed','value','status','data','key','extract']:
        out.append(f'{k} = {toml_str(e[k])}')
    out += ['check = "approx"',f'expected = {expected!r}',f'tol = {e["tol"]!r}',f'script = {toml_str(e["script"])}',
            f'run = {toml_str(e["run"])}',f'env = {toml_str(e["env"])}']
    if e.get('printed_tex'): out.insert(6,'printed_tex = '+toml_str(e['printed_tex']))
    return '\n'.join(out)+'\n'

GEN='inversion/results/20261201/generator_comparison.json'
GSCR='inversion/scripts/generator_comparison_summary_20261201.py'
GRUN='python scripts/generator_comparison_summary_20261201.py results/20261201/generator_comparison.json (+ ext/mp20 follow-up summaries)'
g=json.load(open(R/GEN))
rows=[('mattergen',None,'conditional'),('diffcsp',None,'conditional'),('diffcsppp',None,'conditional'),('cdvae',None,'conditional'),
      ('adit',None,'conditional'),('chemeleon',None,'conditional'),('ext_chemeleon2_mp20',None,'conditional'),
      ('flow_mp20_A_search_t0.6',None,'conditional_valid_ordered'),('ext_mattergen_alex',None,'conditional'),
      ('ext_chemeleon2_alex',None,'conditional'),('flow_search',None,'conditional'),('flow_search','pure','conditional')]
for key,sub,ck in rows:
    b=g[key] if sub is None else g[key][sub]
    base=f"d['{key}']"+(f"['{sub}']" if sub else '')
    stem=key.replace('flow_mp20_A_search_t0.6','flowmp20').replace('ext_','').replace('flow_search','flow')+(('_'+sub) if sub else '')
    sec='Inversion / generation comparison (v6 Table 5)'
    specs=[('n','samples','n_samples',fmt_num(b['n_samples']),0),('vo','valid ordered (%)','valid_ordered_frac',pct(b['valid_ordered_frac']),0.051),
           ('newown','new vs own training (%)','new_own_frac',pct(b['new_own_frac']),0.051),
           ('rate','rate, union novelty (%)','rate_union',pct(b['rate_union']),0.051)]
    # CI and conditional need custom extraction; append explicitly below.
    for suf,q,field,pr,tol in specs:
        ex=f"{base}['{field}']"+('*100' if field!='n_samples' else '')
        add(f'v6t5_{stem}_{suf}',sec,'main',f'{key}: {q}',pr,GEN,ex,tol,GSCR,GRUN)
    for suf,idx,q in [('ratelo',0,'rate lower 95% (%)'),('ratehi',1,'rate upper 95% (%)')]:
        add(f'v6t5_{stem}_{suf}',sec,'main',f'{key}: {q}',pct(b['rate_union_ci'][idx]),GEN,f"100*{base}['rate_union_ci'][{idx}]",0.051,GSCR,GRUN)
    cb=b[ck]
    add(f'v6t5_{stem}_cond',sec,'main',f'{key}: rate among valid ordered (%)',pct(cb['rate_union']),GEN,f"100*{base}['{ck}']['rate_union']",0.051,GSCR,GRUN)
    add(f'v6t5_{stem}_bal',sec,'main',f'{key}: N-balanced rate (%)',pct(b['rate_bal']),GEN,f"100*{base}['rate_bal']",0.051,GSCR,GRUN)

RS='inversion/results/20261201/generator_reward_signals.json'
RSCR='inversion/scripts/generator_reward_signals_20261205.py'
RRUN='python scripts/generator_reward_signals_20261205.py results/20261201/generator_reward_signals.json'
r=json.load(open(R/RS))
sec='Inversion / reward signals (v6)'
add('v6rs_dnn_novel_auc',sec,'main','AUC, distance before decoding predicts novelty','0.77',RS,"d['alex']['before_decoding']['d_nn']['o_novel']['auc']",0.0051,RSCR,RRUN)
add('v6rs_reschem_vo_auc',sec,'main','AUC, chemical residual predicts valid ordered decode','0.74',RS,"d['alex']['after_decoding']['res_chem']['o_vo']['auc']",0.0051,RSCR,RRUN)
add('v6rs_reschem_besthalf_sun',sec,'main','S.U.N. rate in best half by chemical residual (%)','32.3',RS,"100*d['alex']['after_decoding']['res_chem']['best_fraction_all_vectors']['0.5']['sun_rate']",0.051,RSCR,RRUN)

# Solver values printed in main text and SI S5.5.
OR='inversion/results/20261201/stage2_oracle_summary.json'; PI='inversion/results/20261201/stage2_pipeline_summary.json'
OSCR='inversion/scripts/stage2_oracle_summary_20261201.py'; PSCR='inversion/scripts/stage2_pipeline_summary_20261201.py'
ORUN='python scripts/stage2_oracle_summary_20261201.py results/20261201/stage2_oracle_summary.json'
PRUN='python scripts/stage2_pipeline_summary_20261201.py results/20261201/stage2_pipeline_summary.json'
sec='Inversion / stage-2 solver (v6)'
solver_specs=[
 ('oracle_solver','main','unseen oracle solver rate (%)','61.9',OR,"100*d['solver']['S-A1']['Wr']['default']['R>mace']['all']['rate']",0.051,OSCR,ORUN,None),
 ('oracle_solver_strict','si','unseen oracle solver strict rate (%)','56.7',OR,"100*d['solver']['S-A1']['Wr']['strict']['R>mace']['all']['rate']",0.051,OSCR,ORUN,None),
 ('oracle_search_strict','si','unseen oracle search strict rate (%)','46.4',OR,"100*d['ours']['O-A1']['wide_sel']['strict']['all']['rate']",0.051,OSCR,ORUN,None),
 ('oracle_solver_truecell','si','solver rate with true cell/species (%)','86.1',OR,"100*d['solver']['S-A2']['Wr']['default']['R>mace']['all']['rate']",0.051,OSCR,ORUN,None),
 ('oracle_search_truecell','si','search rate with true cell/species (%)','64.7',OR,"100*d['ours']['O-A2']['wide_sel']['default']['all']['rate']",0.051,OSCR,ORUN,None),
 ('pipeline_solver','main','solver through decoder on 950 (%)','74.0',PI,"100*d['B1']['new']['all']['rate']",0.051,PSCR,PRUN,None),
 ('pipeline_solver_frac','main','solver through decoder on 950 (fraction)','0.740',PI,"d['B1']['new']['all']['rate']",0.00051,PSCR,PRUN,None),
 ('pipeline_unseen','main','solver through decoder on unseen types (%)','19.8',PI,"100*d['B2']['unseen']['new']['all']['rate']",0.051,PSCR,PRUN,None),
 ('pipeline_unseen_frac','main','solver through decoder on unseen types (fraction)','0.198',PI,"d['B2']['unseen']['new']['all']['rate']",0.00051,PSCR,PRUN,None),
 ('pipeline_rare_frac','main','solver through decoder on rare types (fraction)','0.444',PI,"d['B2']['rare']['new']['all']['rate']",0.00051,PSCR,PRUN,None),
 ('pipeline_search_oracle_frac','si','coordinate search oracle rows (fraction)','0.528',OR,"d['ours']['O-A1']['wide_sel']['default']['all']['rate']",0.00051,OSCR,ORUN,None),
]
for suf,loc,q,pr,data,ex,tol,scr,run,pt in solver_specs:
    add('v6s2_'+suf,sec,loc,q,pr,data,ex,tol,scr,run,pt)
add('v6s2_oracle_mcnemar',sec,'main','unseen oracle McNemar p','1.9e-4',OR,"d['comparisons']['S-A1_Wr_R>mace_vs_O-A1_wide_sel']['default']['all']['p']",5e-5,OSCR,ORUN,'p=1.9\\times10^{-4}')
add('v6s2_pipeline_mcnemar',sec,'main','950 decoder McNemar p','2e-20',PI,"d['B1']['paired']['all']['p']",1e-20,PSCR,PRUN,'p=2\\times10^{-20}')
add('v6s2_unseen_pipeline_mcnemar',sec,'main','unseen decoder McNemar p','0.24',PI,"d['B2']['unseen']['paired']['all']['p']",0.0051,PSCR,PRUN,'p=0.24')

# Element-space table and Kr/Xe sensitivity.
ES='benchmarks/novelty_distance/data/n15g_formulations.json'; HI='benchmarks/novelty_distance/data/n15g_hierarchy.json'
ESCR='benchmarks/element_spaces/run_si_element_spaces.py'; ERUN='python benchmarks/element_spaces/run_si_element_spaces.py'
forms=['G4','G8','G12','G4c','G8c','G12c','C8','P8','S8','F0','F1','F2']
sec='Embeddings / learned element spaces (v6 SI)'
for fm in forms:
    base=f"d['masks']['primary']['forms']['{fm}']"
    add(f'v6es_{fm}_copy',sec,'si',f'{fm}: copy AUC, filtered',f"{g if False else 0}",ES,base+"['copy_auc_same_formula_filtered']",0.00051,ESCR,ERUN)
    entries[-1]['printed']=entries[-1]['value']=f"{json.load(open(R/ES))['masks']['primary']['forms'][fm]['copy_auc_same_formula_filtered']:.3f}"
    add(f'v6es_{fm}_relabel',sec,'si',f'{fm}: relabelling AUC',f"{json.load(open(R/ES))['masks']['primary']['forms'][fm]['relabel']['auc_relabel_vs_noise003']:.3f}",ES,base+"['relabel']['auc_relabel_vs_noise003']",0.00051,ESCR,ERUN)
    add(f'v6es_{fm}_hier',sec,'si',f'{fm}: hierarchy pass rate (%)',f"{100*json.load(open(R/HI))['forms'][fm]['all']['pass_rate']:.1f}",HI,f"100*d['forms']['{fm}']['all']['pass_rate']",0.051,ESCR,ERUN)
    add(f'v6es_{fm}_dlen',sec,'si',f'{fm}: d-dependent length',str(json.load(open(R/ES))['config']['d_dependent_length'][fm]),ES,f"d['config']['d_dependent_length']['{fm}']",0,ESCR,ERUN)
add('v6es_krxe_maxdiff',sec,'si','largest AUC change after dropping Kr/Xe','1.1e-4','benchmarks/element_spaces/results/si_element_spaces.json',"d['formulations']['kr_xe_sensitivity']['max_abs_diff']",2e-5,ESCR,ERUN,'1.1\\times10^{-4}')

# Null-featuriser control and relaxation check.
sec='Evaluation / null-featuriser control (v6 SI)'
add('v6null_cftd_r_tau',sec,'si','CFTD Kendall tau, R','0.867','benchmarks/novelty_distance/data/n2_cftd_nulls_v2_lc.json',"d['summary']['r_exact']['kendall_tau_generators']",0.00051,'benchmarks/novelty_distance/b2_nulls_v2.py','python b2_nulls_v2.py')
add('v6null_cftd_amd_tau',sec,'si','CFTD Kendall tau, AMD','0.867','benchmarks/novelty_distance/data/n2_cftd_nulls_v2_lc.json',"d['summary']['amd']['kendall_tau_generators']",0.00051,'benchmarks/novelty_distance/b2_nulls_v2.py','python b2_nulls_v2.py')
add('v6null_cftd_comp_tau',sec,'si','CFTD Kendall tau, composition null','1.000','benchmarks/novelty_distance/data/n2_cftd_nulls_v2_lc.json',"d['summary']['comp']['kendall_tau_generators']",0.00051,'benchmarks/novelty_distance/b2_nulls_v2.py','python b2_nulls_v2.py')
add('v6null_tnovd_r_tau',sec,'si','TNovD Kendall tau, R','0.067','benchmarks/novelty_distance/data/n1_tnovd_nulls_v2_lc.json',"d['summary']['exact_gold']['kendall_tau_generators_vs_gnn']",0.00051,'benchmarks/novelty_distance/b1_nulls_v2.py','python b1_nulls_v2.py')
add('v6null_tnovd_amd_tau',sec,'si','TNovD Kendall tau, AMD','-0.200','benchmarks/novelty_distance/data/n1_tnovd_nulls_v2_lc.json',"d['summary']['amd']['kendall_tau_generators_vs_gnn']",0.00051,'benchmarks/novelty_distance/b1_nulls_v2.py','python b1_nulls_v2.py')
add('v6null_tnovd_comp_tau',sec,'si','TNovD Kendall tau, composition null','0.333','benchmarks/novelty_distance/data/n1_tnovd_nulls_v2_lc.json',"d['summary']['comp']['kendall_tau_generators_vs_gnn']",0.00051,'benchmarks/novelty_distance/b1_nulls_v2.py','python b1_nulls_v2.py')
sec='Inversion / relaxation reproducibility (v6 SI)'
add('v6relax_median_de',sec,'si','median absolute relaxation energy difference (meV/atom)','1.8e-12',GEN,"d['relaxcheck']['all']['median_abs_dE_meV_atom']",1e-12,GSCR,GRUN,'1.8\\times10^{-12}')
add('v6relax_label_agree',sec,'si','relaxation hull-label agreement (%)','100',GEN,"100*d['relaxcheck']['all']['label_agreement']",0.051,GSCR,GRUN)

# Evaluate extractions, skip existing ids, append.
text=TOML.read_text()
existing=set(__import__('re').findall(r'^id = "([^"]+)"',text,__import__('re').M))
out=[]; skipped=[]
for e in entries:
    if e['id'] in existing: skipped.append(e['id']); continue
    d=json.load(open(R/e['data']))
    got=eval(e['extract'],{'d':d})
    exp=float(got)
    pr=e['printed']
    # Sanity: formatted values should agree with the extraction before registration.
    if e['tol']==0:
        ok=(exp==float(pr.replace(',','')))
    elif 'e' in pr:
        mant,expo=pr.split('e'); ok=abs(exp-float(mant)*10**float(expo))<=e['tol']
    else:
        ok=abs(exp-float(pr.replace(',','').replace('%','')))<=e['tol']
    if not ok:
        raise SystemExit(f"value mismatch {e['id']}: printed {pr}, extracted {exp}")
    out.append(emit(e,exp))
print('new',len(out),'skipped existing',len(skipped))
if '--dry-run' not in sys.argv and out:
    with TOML.open('a') as fh:
        fh.write('\n'+HEADER+'\n\n'+'\n'.join(out))
