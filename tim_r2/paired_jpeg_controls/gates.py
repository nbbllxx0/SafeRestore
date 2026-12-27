"""Locked score models and gates, refitted and read as in the authors' shift analysis."""
import json
import warnings

from cells import PROJECT

import wp5_analysis as A

warnings.filterwarnings("ignore", category=FutureWarning)
ALPHA, FLOOR = 0.15, 0.25
A.set_domain("carinthia_s")
TARGETS = A.targets(ALPHA, 0.10)
METHODS = A.ORIG_METHODS


class Gates:
    def __init__(self, seed):
        folder = PROJECT / "experiments" / f"v4_carinthia_primary_trainseed{seed}"
        stored = json.loads((A.DEFINITIVE_DIR / f"carinthia_s_seed{seed}_floor{FLOOR:.2f}.json").read_text(encoding="utf-8"))
        self.models = A.reported.fit_risk_models(A._orig_read_rows(folder / "detector_val_records.csv"), seed, FLOOR)
        self.policy = stored["familywise_portfolio"]["selected_policy"]
        self.gate = stored["familywise_portfolio"]["selected_threshold"]
        self.single = {n: p["certified_threshold"] for n, p in stored["familywise_single_policy"].items()
                       if p["certified_threshold"] is not None}

    def arrays(self, rows):
        return A.reported.build_policy_arrays(rows, self.models, TARGETS, FLOOR)
