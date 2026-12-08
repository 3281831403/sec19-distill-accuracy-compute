"""Deterministic benchmark for sec19-distill-accuracy-compute.

Runs one workload at the chosen scale, prints the current quality and
serialized size and compares both against the acceptance thresholds.
"""

import argparse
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


SCENES = {
    "small": {'classes': 2, 'dim': 4, 'per_class': 40, 'queries': 48},
    "large": {'classes': 5, 'dim': 6, 'per_class': 160, 'queries': 96},
}


def run(scale, seed):
    workload = make_workload(seed, **SCENES[scale])
    model = mod.fit(workload["samples"])
    data = mod.serialize(model)
    restored = mod.deserialize(data)
    preds = mod.score(restored, workload["queries"])
    check_preds(preds, workload)
    quality = quality_of(preds, workload["truth"])
    size = len(data)
    passed = quality >= QUALITY_MIN and size <= SIZE_MAX
    print("scale=%-5s quality=%.4f (min %.2f) size=%d bytes (max %d) pass=%s"
          % (scale, quality, QUALITY_MIN, size, SIZE_MAX, passed))
    return passed


def main():
    parser = argparse.ArgumentParser(description="run the deterministic benchmark")
    parser.add_argument("--scale", choices=("small", "large", "both"), default="small")
    parser.add_argument("--seed", type=int, default=19)
    args = parser.parse_args()
    scales = ("small", "large") if args.scale == "both" else (args.scale,)
    results = [run(scale, args.seed) for scale in scales]
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
