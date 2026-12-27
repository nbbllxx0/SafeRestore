"""Regenerated (this machine) vs stored records, all radii: numerical agreement per column."""
import pandas as pd, numpy as np, os, json
A=os.environ["SAFERESTORE_ARCHIVE"]+"/tim_rr/wp5"; N="out/regenerated_full"
rows=[]
for r in (0,2,4,6,8,12,16):
  for s in (201,203,207,211,223):
    for f in ("detector_val","calibration","test"):
      o=pd.read_csv(f"{A}/ksdd2_tol{r}_seed{s}/{f}_records.csv"); n=pd.read_csv(f"{N}/ksdd2_tol{r}_seed{s}/{f}_records.csv")
      assert list(o.columns)==list(n.columns) and (o[["sample_id","split","severity","method"]]==n[["sample_id","split","severity","method"]]).all().all()
      for c in o.columns[4:]:
        d=(o[c].astype(float)-n[c].astype(float)).abs()
        rows.append(dict(radius=r,seed=s,role=f,column=c,rows=len(o),n_diff=int((d>0).sum()),n_gt_1e4=int((d>1e-4).sum()),max_abs=d.max()))
R=pd.DataFrame(rows); R.to_csv("out/regeneration_agreement.csv",index=False)
R["pos"]=np.where(R.radius>0,"R>0","R=0")
g=R.groupby(["pos","column"]).agg(rows=("rows","sum"),n_diff=("n_diff","sum"),n_gt_1e4=("n_gt_1e4","sum"),max_abs=("max_abs","max")); print(g.to_string())
g.to_csv("out/regeneration_agreement_summary.csv")
