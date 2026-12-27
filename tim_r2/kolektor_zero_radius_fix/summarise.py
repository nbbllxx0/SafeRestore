import json,os,csv,glob
import pandas as pd,numpy as np
A=os.environ["SAFERESTORE_ARCHIVE"]+"/tim_rr/wp5"
S="out/analysis_stored";C="out/analysis_corrected";G="out/analysis_regenerated"
def cmp(a,b,path=""):
    if isinstance(a,dict): 
        if set(a)!=set(b): yield path,None
        for k in a:
            if k in b: yield from cmp(a[k],b[k],path+"/"+k)
    elif isinstance(a,list):
        if len(a)!=len(b): yield path,None
        else:
            for i,(x,y) in enumerate(zip(a,b)): yield from cmp(x,y,path)
    elif a!=b: yield path,(abs(a-b) if isinstance(a,(int,float)) and isinstance(b,(int,float)) else None)
j=lambda p:json.load(open(p))
env={};corr={}
for f in sorted(os.listdir(f"{A}/exp_a_results")):
    o=j(f"{A}/exp_a_results/{f}"); env[f]=len(list(cmp(o,j(f"{S}/exp_a_results/{f}")))); corr[f]=len(list(cmp(o,j(f"{C}/exp_a_results/{f}"))))
print("env diffs total",sum(env.values()),"| corrected: unchanged",[f for f in corr if corr[f]==0].__len__(),"changed",[f for f in corr if corr[f]])
st=[f for f in corr if "standard" in f and not f.startswith("r0_")]; print("tolerant R>0 all identical:",all(corr[f]==0 for f in st),len(st))
r0=[len(list(cmp(j(f"{C}/exp_a_results/r0_seed{s}_standard.json"),j(f"{C}/exp_a_results/r0_seed{s}_strict.json")))) for s in (201,203,207,211,223)]; print("r0 std vs strict",r0)
sm={k:pd.read_csv(f"{v}/exp_a_summary.csv") for k,v in (("old",S),("new",C),("regen",G))}
ref=pd.read_csv(f"{A}/exp_a_summary.csv"); print("stored summary reproduced except ring-only:",[c for c in ref if not ref[c].equals(sm["old"][c])])
cols=["portfolio_qualified_reps","single_qualified_total","tuning_selected_qualified","qual_act_pos_e_by_seed","test_act_pos_rate_mean","qual_act_pos_rate_mean","qual_pos_ring_only_excess_by_seed","alpha_star_by_seed","qual_secondary_peak_zero_frac_mean","qual_secondary_peak_auc_act_mean"]
rows=[]
ref["src"]=0
for i in range(len(ref)):
  for c in ref.columns[2:-1]:
    a,b,g=ref[c][i],sm["new"][c][i],sm["regen"][c][i]
    rows.append(dict(radius=ref.radius[i],label=ref.label[i],quantity=c,old=a,new=b,changed=not(a==b or (pd.isna(a) and pd.isna(b))),fully_regenerated=g))
t=pd.DataFrame(rows); t.to_csv("out/old_vs_new.csv",index=False); print(t[t.changed].to_string())
p={k:pd.read_csv(f"{v}/exp_a_per_seed.csv") for k,v in (("old",A),("new",C),("regen",G))}
for k,d in p.items():
  d["marg_n"]=d[[c for c in d if c.startswith("marg_pass")]].sum(axis=1); print(k); print(d.pivot_table(index=["radius","label"],columns="seed",values="alpha_star").round(4).assign(marg=d.groupby(["radius","label"]).marg_n.sum(),single=d.groupby(["radius","label"]).n_single_qualified.sum(),port=d.groupby(["radius","label"]).portfolio_qualified.sum(),ts=d.groupby(["radius","label"]).tuning_selected_qualified.sum()).to_string())
m=[]
for i in range(70):
  for c in p["old"].columns[3:]:
    a,b=p["old"][c][i],p["new"][c][i]
    if not(a==b or (pd.isna(a) and pd.isna(b))): m.append(dict(radius=p["old"].radius[i],seed=p["old"].seed[i],label=p["old"].label[i],quantity=c,old=a,new=b))
pd.DataFrame(m).to_csv("out/old_vs_new_per_repetition.csv",index=False)
json.dump(dict(environment_control_differing_fields=sum(env.values()),files_compared=len(env),tolerant_above_zero_files=len(st),tolerant_above_zero_differing_fields=sum(corr[f] for f in st),radius0_standard_vs_strict_differing_fields=sum(r0),changed_files={f:n for f,n in corr.items() if n}),open("out/analysis_checks.json","w"),indent=1)
