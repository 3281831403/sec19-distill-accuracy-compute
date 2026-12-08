"""Multi-category nearest-centroid service.

Every observed category keeps one centroid and scoring answers with the
closest one, so growing the tag system no longer collapses judgment
quality the way the original two-category cap did.

Serialized layout:

    magic = b"DS2"                       (3 bytes)
    count = 1 byte, number of classes
    dim   = 1 byte, feature dimension
    flags = 1 byte, bit 7 selects nibble packing, bit 6 implicit labels,
            bits 0-5 hold the scale
    body  = count * (varint label + packed centroid)

Byte mode (bit 7 clear): each centroid component is one byte holding the
signed quantized value offset by 128.

Nibble mode (bit 7 set): two components per byte, low nibble first, each
nibble holding the quantized value offset by 8; an odd final component is
padded with a zero high nibble that is never read back.

Bit 6 marks implicit labels: the class label equals its position, so no
label bytes are stored.  It is only usable for contiguous 0..count-1
labels and only kicks in when the explicit-label tiers overflow.

The serializer first tries byte packing (scale 16, the original
resolution), then nibble packing (scale 7), then implicit-label nibble
packing, keeping the archive inside 64 bytes as the number of categories
keeps growing.
"""

_MAGIC = b"DS2"
_SIZE_MAX = 64
_BYTE_SCALE = 16
_NIBBLE_SCALE = 7
_NIBBLE_FLAG = 0x80
_IMPLICIT_LABEL_FLAG = 0x40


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
        else:
            sums[label] = [float(value) for value in features]
            counts[label] = 1
            order.append(label)
    centroids = [
        [sums[label][j] / counts[label] for j in range(len(sums[label]))]
        for label in order
    ]
    return {"classes": order, "centroids": centroids}


def score(model, queries):
    classes = model["classes"]
    centroids = model["centroids"]
    scale = model.get("scale", 1)
    if not classes:
        return []
    dim = len(centroids[0])
    out = []
    for query in queries:
        best = classes[0]
        best_distance = None
        for position, label in enumerate(classes):
            centroid = centroids[position]
            distance = 0.0
            for j in range(dim):
                diff = float(query[j]) - centroid[j] / scale
                distance += diff * diff
            if best_distance is None or distance < best_distance:
                best_distance = distance
                best = label
        out.append(best)
    return out


def _encode_varint(value):
    if value < 0:
        raise ValueError("negative labels are not supported")
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return bytes(out)


def _decode_varint(data, offset):
    value = 0
    shift = 0
    while True:
        byte = data[offset]
        offset += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, offset
        shift += 7
        if shift > 63:
            raise ValueError("varint too long")


def _quantize(centroids, scale, low, high):
    return [
        [min(high, max(low, int(round(value * scale)))) for value in row]
        for row in centroids
    ]


def _pack(classes, quantized, dim, scale, nibble, implicit):
    body = bytearray()
    for position, label in enumerate(classes):
        if not implicit:
            body += _encode_varint(label)
        row = quantized[position]
        if nibble:
            j = 0
            while j < dim:
                low_nibble = row[j] + 8
                j += 1
                if j < dim:
                    high_nibble = row[j] + 8
                    j += 1
                else:
                    high_nibble = 0
                body.append(low_nibble | (high_nibble << 4))
        else:
            for value in row:
                body.append((value + 128) & 0xFF)
    flags = scale
    if nibble:
        flags |= _NIBBLE_FLAG
    if implicit:
        flags |= _IMPLICIT_LABEL_FLAG
    return _MAGIC + bytes((len(classes), dim, flags)) + bytes(body)


def serialize(model):
    classes = list(model["classes"])
    centroids = model["centroids"]
    count = len(classes)
    dim = len(centroids[0]) if centroids else 0
    if count > 255 or dim > 255:
        raise ValueError("workload too large for compact archive")
    byte_rows = _quantize(centroids, _BYTE_SCALE, -128, 127)
    data = _pack(classes, byte_rows, dim, _BYTE_SCALE,
                 nibble=False, implicit=False)
    if len(data) <= _SIZE_MAX:
        return data
    nibble_rows = _quantize(centroids, _NIBBLE_SCALE, -8, 7)
    data = _pack(classes, nibble_rows, dim, _NIBBLE_SCALE,
                 nibble=True, implicit=False)
    if len(data) <= _SIZE_MAX:
        return data
    if classes == list(range(count)):
        data = _pack(classes, nibble_rows, dim, _NIBBLE_SCALE,
                     nibble=True, implicit=True)
    if len(data) > _SIZE_MAX:
        raise ValueError("archive exceeds %d bytes" % _SIZE_MAX)
    return data


def deserialize(data):
    if data[:3] != _MAGIC:
        raise ValueError("unsupported category format")
    count = data[3]
    dim = data[4]
    flags = data[5]
    nibble = bool(flags & _NIBBLE_FLAG)
    implicit = bool(flags & _IMPLICIT_LABEL_FLAG)
    scale = flags & 0x3F
    classes = []
    centroids = []
    offset = 6
    for position in range(count):
        if implicit:
            label = position
        else:
            label, offset = _decode_varint(data, offset)
        classes.append(label)
        row = []
        if nibble:
            byte = 0
            for j in range(dim):
                if j % 2 == 0:
                    byte = data[offset]
                    offset += 1
                    value = (byte & 0x0F) - 8
                else:
                    value = (byte >> 4) - 8
                row.append(value)
        else:
            for _ in range(dim):
                row.append(data[offset] - 128)
                offset += 1
        centroids.append(row)
    return {"classes": classes, "centroids": centroids,
            "scale": scale, "nibble": nibble, "implicit": implicit}
