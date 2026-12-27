"""List every field in which the rebuilt analysis differs from the authors' stored results."""
import json, sys, warnings
from collections import Counter
from pathlib import Path
warnings.filterwarnings("ignore", category=FutureWarning)
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "code/tim_rr/wp2"))
import wp2_common as W


def walk(a, b, path=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            yield from walk(a.get(k, "missing"), b.get(k, "missing"), f"{path}/{k}")
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for x, y in zip(a, b):
            yield from walk(x, y, path + "[]")
    elif a != b:
        yield path, a, b


for domain in W.DOMAINS:
    for seed in W.SEEDS:
        res = json.loads(json.dumps(W.reported.json_safe(W.analyze(domain, seed, 0.25, 0.002, 0.15, 0.10)), allow_nan=False))
        ref = json.loads((W.DEFINITIVE_DIR / f"{domain}_seed{seed}_floor0.25.json").read_text(encoding="utf-8"))
        d = list(walk(res, ref))
        fl = [(p, abs(a - b)) for p, a, b in d if isinstance(a, float) and isinstance(b, float)]
        other = [x for x in d if not (isinstance(x[1], float) and isinstance(x[2], float))]
        print(domain, seed, "differences", len(d), "float max", max([v for _, v in fl], default=0), "non-float", other[:6])
        print("   ", Counter(p.rsplit("/", 1)[-1] for p, _, _ in d).most_common(6), sorted(fl, key=lambda t: -t[1])[:2])
