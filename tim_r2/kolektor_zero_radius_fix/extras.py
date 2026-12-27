import pandas as pd,numpy as np,os,json,csv
A=os.environ["SAFERESTORE_ARCHIVE"]+"/tim_rr/wp5"
S=(201,203,207,211,223);R=(0,2,4,6,8,12,16);F=("detector_val","calibration","test")
o=pd.read_csv("out/analysis_corrected/exp_a_per_seed.csv");e=pd.read_csv("out/env_check/analysis_project_env/exp_a_per_seed.csv")
num=[c for c in o if c.startswith("alpha") and o[c].dtype==float]
x=dict(project_env_alpha_star_max_abs_diff=float((o[num]-e[num]).abs().max().max()),project_env_qualification_identical=bool((o[[c for c in o if "qualified" in c or c.startswith(("single_q","marg_pass"))]].fillna("")==e[[c for c in o if "qualified" in c or c.startswith(("single_q","marg_pass"))]].fillna("")).all().all()))
# secondary peak
x["radius0_secondary_peak"]={}
hi=[]
for s in S:
  for f in F:
    a=pd.read_csv(f"{A}/ksdd2_tol0_seed{s}/{f}_records.csv");b=pd.read_csv(f"out/corrected_records/ksdd2_tol0_seed{s}/{f}_records.csv")
    x["radius0_secondary_peak"][f"{s}_{f}"]=dict(rows=len(a),changed=int((a.secondary_peak!=b.secondary_peak).sum()),stored_nonzero=int((a.secondary_peak!=0).sum()),no_call_rows=int((b.active_components==0).sum()))
    for r in R[1:]:
      d=(pd.read_csv(f"{A}/ksdd2_tol{r}_seed{s}/{f}_records.csv").secondary_peak-pd.read_csv(f"out/regenerated_full/ksdd2_tol{r}_seed{s}/{f}_records.csv").secondary_peak).abs(); hi.append(d)
d=pd.concat(hi); x["secondary_peak_above_zero_regenerated_vs_stored"]=dict(rows=len(d),abs_diff_gt_0_001=int((d>1e-3).sum()),abs_diff_gt_0_01=int((d>1e-2).sum()),p99=float(d.quantile(.99)))
# ring-only, all roles
io=pd.read_csv(f"{A}/exp_a_incidence.csv");ic=pd.read_csv("out/analysis_corrected/exp_a_incidence.csv")
k=["radius","seed","role","n_pos"];m=io[k].copy()
for q in ("pos_images_ring_only_excess","strict_act_pos_e","strict_act_clean_e","act_pos_e","act_clean_e"): m[q+"_old"]=io[q];m[q+"_new"]=ic[q]
m["role"]=m.role.replace({"calibration":"qualification split"}); m.to_csv("out/raw_action_counts_old_vs_new.csv",index=False)
print(m[m.role=="qualification split"].to_string())
r8=ic[(ic.radius==8)&(ic.role=="calibration")]; x["qual_8px_means"]={"ring_share_of_off_mask_calls":float(r8.ring_share_of_outside_mask_calls.mean()),"ring_share_of_all_calls":float(r8.ring_share_of_pos_calls.mean()),"tolerant_pos":float((r8.act_pos_e/r8.n_pos).mean()),"strict_pos":float((r8.strict_act_pos_e/r8.n_pos).mean()),"clean":float((r8.act_clean_e/r8.n_clean).mean())}
# three-way
rows=[]
for name,r,l in (("0-px features, strict labels (corrected zero radius)",0,"standard"),("8-px features, strict labels",8,"strict"),("8-px features, tolerant labels",8,"standard")):
  q=o[(o.radius==r)&(o.label==l)]
  rows.append(dict(comparison=name,portfolio=int(q.portfolio_qualified.sum()),tuning_selected=int(q.tuning_selected_qualified.sum()),single_of_40=int(q.n_single_qualified.sum()),marginal_of_40=int(q[[c for c in q if c.startswith("marg_pass")]].sum().sum()),**{f"alpha_{s}":round(float(q[q.seed==s].alpha_star.iloc[0]),4) for s in S}))
pd.DataFrame(rows).to_csv("out/three_way_comparison.csv",index=False);print(pd.DataFrame(rows).to_string())
# all min levels + qualification counts
o["marginal_n"]=o[[c for c in o if c.startswith("marg_pass")]].sum(axis=1)
o[["radius","label","seed","alpha_star","alpha_star_policy","portfolio_qualified","tuning_selected_policy","tuning_selected_qualified","n_single_qualified","single_qualified_policies","marginal_n","portfolio_delta_alloc"]].to_csv("out/min_levels_and_qualification.csv",index=False)
print(o[o.n_single_qualified>0][["radius","seed","label","single_qualified_policies"]])
for r in (12,16):
  j=json.load(open(f"out/analysis_corrected/exp_a_results/r{r}_seed201_standard.json"))["familywise_single_policy"]; print(r,{n:v["test"]["coverage"] for n,v in j.items() if v["certified_threshold"] is not None})
json.dump(x,open("out/extra_checks.json","w"),indent=1); print(json.dumps(x,indent=1))
# figure data
g=[]
for _,r in ic[ic.role=="calibration"].iterrows():
  for q,n,l in (("act_pos_e","n_pos","positive, ring excluded"),("strict_act_pos_e","n_pos","positive, every call outside the mask"),("act_clean_e","n_clean","clean")): g.append(dict(panel="a",radius=r.radius,repetition=r.seed,series=l,numerator=r[q],denominator=r[n],value=r[q]/r[n]))
for _,r in o.iterrows(): g.append(dict(panel="b",radius=r.radius,repetition=r.seed,series={"standard":"tolerant","strict":"strict"}[r.label],numerator="",denominator="",value=r.alpha_star))
pd.DataFrame(g).to_csv("out/fig4_data.csv",index=False)
