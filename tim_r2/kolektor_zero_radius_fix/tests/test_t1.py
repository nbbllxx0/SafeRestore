import csv, importlib.util, sys
from pathlib import Path
import numpy as np, pytest, torch
T1=Path(__file__).resolve().parents[1]; C=T1/"code"
for p in (T1, C, C/"src", C/"tim_upgrade/scripts", C/"tim_rr/wp5"): sys.path.insert(0,str(p))
import wp5_eval as E, run_ksdd2_pipeline as rk, exp_a_analysis as X
spec=importlib.util.spec_from_file_location("m2ad_common",C/"tim_rr/wp6/confirm/common.py"); M=importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
TH=0.5

def multi(p,m): s,c=E.structure_features_multi(torch.tensor(p)[None,None],TH,(m,)); return float(s[m][0]),float(c[0])
def pipe(p,m): s,c=rk._structure_features(torch.tensor(p)[None,None],TH,margin=m); return float(s[0]),float(c[0])
def m2(p,m): return M.structure_features(p,TH,m)
F=pytest.mark.parametrize("f",[multi,pipe,m2],ids=["wp5_eval","pipeline","m2ad"])
def base(v=0.1,n=64): return np.full((n,n),v,np.float32)
def two_peaks():
    p=base(); p[10:14,10:14]=0.9; p[10:12,20:22]=0.8; p[14,10]=0.45   # second peak 7 px away; sub-threshold neighbour
    return p

@F
@pytest.mark.parametrize("m",[0,2,8])
def test_empty_calls(f,m): assert f(base(),m)==(0.0,0.0)
@F
@pytest.mark.parametrize("m",[0,2,8])
def test_full_image_call(f,m): assert f(base(0.9),m)==(0.0,1.0)
@F
def test_zero_radius_uses_undilated_component(f):
    s,c=f(two_peaks(),0); assert c==2 and s==pytest.approx(0.8)
    p=two_peaks(); p[10:12,20:22]=0.1
    assert f(p,0)==(pytest.approx(0.45),1.0)      # adjacent pixel is outside at radius 0 ...
    assert f(p,1)==(pytest.approx(0.1),1.0)       # ... and inside at radius 1
@F
def test_positive_radii(f):
    p=two_peaks()
    assert f(p,6)[0]==pytest.approx(0.8)
    assert f(p,8)[0]==pytest.approx(0.1)          # 21 - 13 = 8 px covers the second peak
@F
def test_negative_radius_rejected(f):
    with pytest.raises(ValueError): f(two_peaks(),-1)
def test_three_implementations_agree():
    rng=np.random.default_rng(0)
    from scipy.ndimage import gaussian_filter
    for _ in range(20):
        p=gaussian_filter(rng.random((64,64)),2).astype(np.float32); p=(p-p.min())/(p.max()-p.min())
        for m in (0,1,2,4,8): assert multi(p,m)==pytest.approx(pipe(p,m)) and multi(p,m)==pytest.approx(m2(p,m))

# ---- strict activation through the evaluation loop, stub detector and loader
class Det(torch.nn.Module):
    def forward(self,x): return torch.where(x>0.5,10.0,-10.0)
def run(monkeypatch,img,mask,radii):
    b={"image":torch.tensor(img)[None,None],"mask":torch.tensor(mask)[None,None],"sample_id":["x"]}
    monkeypatch.setattr(E,"make_loader",lambda *a,**k:[b])
    return E.evaluate("kolektor_sdd2","test",0,Det(),torch.nn.Identity(),0.5,torch.device("cpu"),mode="native",radii=radii)
R=(0,2,4,6,8,12,16)
def test_strict_label_does_not_depend_on_radius(monkeypatch):
    n=100; mask=np.zeros((n,n),np.float32); mask[30:70,30:70]=1
    img=np.zeros((n,n),np.float32); img[30:70,30:70]=1; img[29,30:46]=1    # 16 ring calls
    raw={r:next(x for x in v if x["method"]=="raw_nearest") for r,v in run(monkeypatch,img,mask,R).items()}
    for r in R:
        x=raw[r]; assert x["clean_pixels"]+x["ring_pixels"]==n*n-1600 and x["clean_calls"]+x["ring_calls"]==16
        assert x["strict_clean_fpr"]==pytest.approx(16/8400) and x["strict_invention_error"]==0==raw[0]["invention_error"]
    assert 16/raw[16]["clean_pixels"]>0.002        # the former denominator would have flagged it
    img[29,46]=1                                    # 17/8400 exceeds the limit at every radius
    assert all(next(x for x in v if x["method"]=="raw_nearest")["strict_invention_error"]==1 for v in run(monkeypatch,img,mask,R).values())
def test_strict_empty_full_and_negative(monkeypatch):
    n=64; mask=np.zeros((n,n),np.float32); mask[:8,:8]=1
    for img,lab,rate in ((np.zeros((n,n),np.float32),0,0.0),(np.ones((n,n),np.float32),1,1.0)):
        for v in run(monkeypatch,img,mask,R).values(): assert (v[0]["strict_invention_error"],v[0]["strict_clean_fpr"])==(lab,rate)
    with pytest.raises(ValueError): run(monkeypatch,img,mask,(-1,))
def test_ring_only_uses_full_outside_area():
    assert X.ring_only_excess(17,5000,3400) and not X.ring_only_excess(16,5000,3400)   # 16/5000 > 0.002
    assert not X.ring_only_excess(0,0,0)

# ---- corrected record files
def rd(p): return list(csv.DictReader(open(p,encoding="utf-8")))
@pytest.mark.parametrize("s",[201,203,207,211,223])
@pytest.mark.parametrize("role",["detector_val","calibration","test"])
def test_corrected_records(s,role):
    import os, pandas as pd, consistency as K
    A=Path(os.environ["SAFERESTORE_ARCHIVE"])/"tim_rr/wp5"; O=T1/"out/corrected_records"; G=T1/"out/regenerated_full"; ref=None
    strict={"strict_clean_fpr","strict_invention_error"}; labels=("deletion_error","invention_error","has_defect")
    for r in R:
        rel=f"ksdd2_tol{r}_seed{s}/{role}_records.csv"; o,n=rd((G if r==0 else A)/rel),rd(O/rel); assert len(o)==len(n)
        assert {k for a,b in zip(o,n) for k in a if a[k]!=b[k]}<=strict      # one source per file
        assert all(a[k]==b[k] for a,b in zip(rd(A/rel),n) for k in labels)   # tolerant labels as stored, 0 px included
        lab=[x["strict_invention_error"] for x in n]; ref=ref or lab; assert lab==ref
        if r==0: assert lab==[x["invention_error"] for x in n]==[x["invention_error"] for x in rd(A/rel)]
        assert not K.inconsistent(pd.read_csv(O/rel),r,K.threshold(s)).any()

def test_correction_changes_only_the_zero_radius_peak():
    """Submitted and corrected feature functions on the same maps."""
    import os
    from scipy.ndimage import gaussian_filter
    q=Path(os.environ["SAFERESTORE_ARCHIVE"])/"tim_rr/wp5/wp5_eval.py"; src=q.read_text(encoding="utf-8")
    a=src.index("def structure_features_multi"); b=src.index("\n# ----",a); old={"np":np,"torch":torch,"ndimage":E.ndimage}; exec("from __future__ import annotations\n"+src[a:b],old)
    rng=np.random.default_rng(1); changed=0
    for _ in range(30):
        p=gaussian_filter(rng.random((96,96)),2).astype(np.float32); p=torch.tensor((p-p.min())/(p.max()-p.min()))[None,None]
        (so,co),(sn,cn)=old["structure_features_multi"](p,0.7,R),E.structure_features_multi(p,0.7,R)
        assert (co==cn).all() and all((so[r]==sn[r]).all() for r in R if r) and so[0][0]==0; changed+=sn[0][0]>0
    assert changed==30
