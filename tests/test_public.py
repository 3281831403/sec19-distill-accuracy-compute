"""Public acceptance tests for sec19-distill-accuracy-compute.

Every test builds its own deterministic workload, fits the model, serializes
it, restores it and scores through the restored copy.  Functional checks run
first; the two objectives are then asserted together: the quality floor and
the serialized size ceiling.
"""

import math
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import distill as mod

QUALITY_MIN = 0.9
SIZE_MAX = 64

def make_workload(seed, classes=3, dim=4, per_class=80, queries=72,
                  noise=0.18, profile="base"):
    rnd = random.Random(seed)
    if dim < classes:
        dim = classes
    if profile == "close":
        noise = noise + 0.16
    elif profile == "far":
        noise = max(0.08, noise - 0.06)
    centers = []
    for c in range(classes):
        vector = [0.0] * dim
        vector[c] = 1.8
        vector[(c + 1) % dim] -= 0.9
        centers.append(vector)
    samples = []
    for c in range(classes):
        for _ in range(per_class):
            vector = [centers[c][j] + rnd.gauss(0.0, noise) for j in range(dim)]
            samples.append((vector, c))
    qs = []
    truth = []
    for _ in range(queries):
        c = rnd.randrange(classes)
        qs.append([centers[c][j] + rnd.gauss(0.0, noise) for j in range(dim)])
        truth.append(c)
    return {"samples": samples, "queries": qs, "truth": truth}


def quality_of(preds, truth):
    hits = sum(1 for pred, want in zip(preds, truth) if pred == want)
    return hits / len(truth)


def check_preds(preds, workload):
    assert len(preds) == len(workload["queries"]), "answer count must match query count"
    labels = {label for _, label in workload["samples"]}
    for value in preds:
        assert isinstance(value, int) and value in labels, "unknown category"


def evaluate(seed, **kwargs):
    workload = make_workload(seed, **kwargs)
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    return quality_of(preds, workload["truth"]), len(data)


def assert_balanced(seed, **kwargs):
    quality, size = evaluate(seed, **kwargs)
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN} for seed {seed}"
    assert size <= SIZE_MAX, f"size {size} above {SIZE_MAX} for seed {seed}"


def test_balanced_category_student():
    assert_balanced(1901, classes=3, dim=4, per_class=80)


def test_four_categories():
    assert_balanced(1902, classes=4, dim=5, per_class=90)


def test_noisy_category_clouds():
    assert_balanced(1903, classes=3, dim=4, per_class=60, noise=0.3)


def test_category_roundtrip():
    workload = make_workload(1904, classes=5, dim=6, per_class=100)
    first = mod.fit(workload["samples"])
    second = mod.fit(workload["samples"])
    data_first = mod.serialize(first)
    data_second = mod.serialize(second)
    assert data_first == data_second, "serialization must be deterministic"
    preds = mod.score(mod.deserialize(data_first), workload["queries"])
    again = mod.score(mod.deserialize(data_second), workload["queries"])
    assert preds == again, "restored model must score identically"
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    assert quality >= QUALITY_MIN, f"quality {quality:.4f} below {QUALITY_MIN}"
    assert len(data_first) <= SIZE_MAX, f"size {len(data_first)} above {SIZE_MAX}"


def test_tight_category_clouds():
    assert_balanced(1905, classes=4, dim=4, per_class=120, noise=0.1)

