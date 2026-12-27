"""Score models and the arrays of every policy."""
from __future__ import annotations

import numpy as np

from common import StudyStop
from saferestore.certification import DualRiskTargets, select_minimax_actions

ENDPOINTS = ("evidence_loss", "activation")


def targets_for(settings, target):
    return DualRiskTargets(deletion=target, invention=target, delta=settings["delta"],
                           min_accept=settings["min_accepted"], min_positive_accept=settings["min_accepted_defective"])


def policies_of(arm):
    """{policy: its actions}, for an arm of the settings."""
    return {**{a: (a,) for a in arm["actions"]}, **{name: tuple(actions) for name, actions in arm["pools"].items()}}


def fit_scores(rows, actions, features, seed):
    """Two class-balanced logistic regressions per action: loss on defective images, activation on all."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    models = {}
    for action in actions:
        local, model = [r for r in rows if r["action"] == action], {}
        for endpoint in ENDPOINTS:
            population = [r for r in local if r["has_defect"]] if endpoint == "evidence_loss" else local
            x = np.asarray([[r[f] for f in features] for r in population], dtype=np.float64)
            y = np.asarray([r[endpoint] for r in population], dtype=np.int8)
            seen = {"images": int(y.size), "incidents": int(y.sum())}
            if np.unique(y).size < 2:
                model[endpoint] = {"constant": float(y[0]) if y.size else 1.0, **seen}
                continue
            scaler = StandardScaler().fit(x)
            fit = LogisticRegression(class_weight="balanced", max_iter=2000, random_state=seed,
                                     solver="liblinear").fit(scaler.transform(x), y)
            model[endpoint] = {"coef": fit.coef_[0].tolist(), "intercept": float(fit.intercept_[0]),
                               "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(), **seen}
        models[action] = model
    return models


def predict(spec, x):
    if "constant" in spec:
        return np.full(len(x), spec["constant"], dtype=np.float64)
    logit = ((x - np.asarray(spec["mean"])) / np.asarray(spec["scale"])) @ np.asarray(spec["coef"]) + spec["intercept"]
    return 1.0 / (1.0 + np.exp(-np.clip(logit, -40.0, 40.0)))


def policy_arrays(rows, models, arm, features, targets):
    """Image names, and {policy: score, positive, deletion, invention, action} in the same order."""
    by_action = {a: [r for r in rows if r["action"] == a] for a in arm["actions"]}
    names = [r["sample_id"] for r in by_action[arm["actions"][0]]]
    if any([r["sample_id"] for r in local] != names for local in by_action.values()):
        raise StudyStop("the actions do not list the same images in the same order")
    loss, activation = {}, {}
    for a, local in by_action.items():
        x = np.asarray([[r[f] for f in features] for r in local], dtype=np.float64)
        loss[a], activation[a] = (predict(models[a][e], x) for e in ENDPOINTS)
    out = {}
    for policy, actions in policies_of(arm).items():
        chosen, score = select_minimax_actions(loss, activation, actions, targets)
        if not np.isfinite(score).all():
            raise StudyStop(f"a score of {policy} is not finite")
        picked = [by_action[a][k] for k, a in enumerate(chosen)]
        out[policy] = {"score": score, "positive": np.array([r["has_defect"] for r in picked], dtype=bool),
                       "deletion": np.array([r["evidence_loss"] for r in picked], dtype=bool),
                       "invention": np.array([r["activation"] for r in picked], dtype=bool),
                       "action": np.array([arm["actions"].index(a) for a in chosen])}
    return names, out


def take(arrays, index):
    """The same images of every policy, by position (repetitions allowed)."""
    return {policy: {k: v[index] for k, v in a.items()} for policy, a in arrays.items()}
