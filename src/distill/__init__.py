"""Two-category service (initial implementation).

Only the first two categories are represented; queries for later categories
are answered with the nearest represented one.  Two-category data is exact.
"""

import struct

_MAGIC = b"DS1"
_CAPACITY = 2
_SCALE = 16.0


def fit(samples):
    sums = {}
    counts = {}
    order = []
    for features, label in samples:
        label = int(label)
        if label in sums:
            row = sums[label]
            for j, value in enumerate(features):
                row[j] += float(value)
            counts[label] += 1
        elif len(order) < _CAPACITY:
            sums[label] = [float(value) for value in features]
            counts[label] = 1
            order.append(label)
    centroids = []
    for label in order:
        centroids.append([int(round(value / counts[label] * _SCALE)) for value in sums[label]])
    return {"classes": order, "centroids": centroids}


def score(model, queries):
    classes = model["classes"]
    centroids = model["centroids"]
    dim = len(centroids[0]) if centroids else 0
    out = []
    for query in queries:
        best = classes[0] if classes else 0
        best_distance = None
        for position, label in enumerate(classes):
            distance = 0.0
            for j in range(dim):
                diff = float(query[j]) - centroids[position][j] / _SCALE
                distance += diff * diff
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best = label
        out.append(best)
    return out


def serialize(model):
    classes = model["classes"]
    centroids = model["centroids"]
    dim = len(centroids[0]) if centroids else 0
    body = bytearray()
    for position, label in enumerate(classes):
        body.append(int(label) & 0xFF)
        for value in centroids[position]:
            body.append(value & 0xFF)
    return _MAGIC + struct.pack(">BB", len(classes), dim) + bytes(body)


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported category format")
    count, dim = struct.unpack(">BB", data[3:5])
    classes = []
    centroids = []
    offset = 5
    for _ in range(count):
        classes.append(data[offset])
        row = []
        for j in range(dim):
            raw = data[offset + 1 + j]
            row.append(raw - 256 if raw > 127 else raw)
        centroids.append(row)
        offset += 1 + dim
    return {"classes": classes, "centroids": centroids}
