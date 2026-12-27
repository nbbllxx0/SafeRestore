"""Corrected records for the seven radii (primary set).

Radius 0: every row and column comes from the regeneration with the corrected feature, so
that all columns of a file belong to one run.  Radii above 0: every stored column is kept
except strict_clean_fpr / strict_invention_error.  At every radius these two are computed
from the counts of the same row over the full area outside the undilated mask.  Also rebuilds the strict columns of the native-image records.
"""
import csv, json, os
from pathlib import Path
A=Path(os.environ["SAFERESTORE_ARCHIVE"])/"tim_rr/wp5"; N=Path("out/regenerated_full"); O=Path("out/corrected_records")
RADII=(0,2,4,6,8,12,16); SEEDS=(201,203,207,211,223); ROLES=("detector_val","calibration","test")
rd=lambda p:list(csv.DictReader(open(p,encoding="utf-8",newline="")))
def wr(p,rows):
    p.parent.mkdir(parents=True,exist_ok=True)
    with open(p,"w",encoding="utf-8",newline="") as h:
        w=csv.DictWriter(h,list(rows[0]),lineterminator="\n"); w.writeheader(); w.writerows(rows)
def strict(r):
    calls=int(r["clean_calls"])+int(r["ring_calls"]); area=int(r["clean_pixels"])+int(r["ring_pixels"])
    assert area>0 and 500*calls!=area      # no exact tie with the 0.002 limit
    return calls,area,int(500*calls>area)
changes=[]; checks={"strict_labels_radius_independent":True,"strict_equals_radius0_standard_label":True,"tolerant_labels_unchanged":True}
for s in SEEDS:
  for f in ROLES:
    base=None
    for r in RADII:
      rel=f"ksdd2_tol{r}_seed{s}/{f}_records.csv"; rows=rd(A/rel)
      if r==0:
        new=rd(N/rel); assert len(new)==len(rows)
        for o,x in zip(rows,new):
          assert (o["sample_id"],o["method"])==(x["sample_id"],x["method"])
          for k in ("invention_error","deletion_error","strict_invention_error"): assert o[k]==x[k]   # no label differs
        rows=new
      key=[]
      for i,x in enumerate(rows):
        c,a,lab=strict(x); old=int(x["strict_invention_error"])   # radius 0: equal to the stored label, see above
        if lab!=old: changes.append(dict(radius=r,seed=s,role=f,sample_id=x["sample_id"],method=x["method"],has_defect=x["has_defect"],old=old,new=lab,old_rate=x["strict_clean_fpr"],new_rate=c/a))
        key.append((x["sample_id"],x["method"],a,lab))
        if r==0:
          if lab!=int(x["invention_error"]): checks["strict_equals_radius0_standard_label"]=False
        x["strict_clean_fpr"]=repr(c/a); x["strict_invention_error"]=str(lab)
      if base is None: base=key
      elif key!=base: checks["strict_labels_radius_independent"]=False
      wr(O/rel,rows)
wr(Path("out/strict_label_changes.csv"),changes)
from collections import Counter
checks["label_changes_total"]=len(changes); checks["by_radius"]={str(r):Counter(c["radius"] for c in changes)[r] for r in RADII}
checks["directions"]=dict(Counter(f"{c['old']}->{c['new']}" for c in changes)); checks["by_role"]=dict(Counter(c["role"] for c in changes)); checks["raw_action_by_radius"]={str(r):sum(c["radius"]==r and c["method"]=="raw_nearest" for c in changes) for r in RADII}
checks["raw_action_calibration_by_radius"]={str(r):sum(c["radius"]==r and c["method"]=="raw_nearest" and c["role"]=="calibration" for c in changes) for r in RADII}
nat=0;nr=0
for s in SEEDS:
  for f in ROLES:
    rel=f"native_kolektor_sdd2_seed{s}/{f}_records.csv"; rows=rd(A/rel)
    for x in rows:
      c,a,lab=strict(x); nat+=lab!=int(x["strict_invention_error"]); nr+=1; x["strict_clean_fpr"]=repr(c/a); x["strict_invention_error"]=str(lab)
    wr(O/rel,rows)
checks["native_kolektor_sdd2"]={"rows":nr,"strict_label_changes":nat,"note":"columns not used by any reported analysis"}
del checks["tolerant_labels_unchanged"]
json.dump(checks,open("out/strict_rebuild_checks.json","w"),indent=1); print(json.dumps(checks,indent=1))
