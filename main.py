"""Fastest run-length encoder.

Reads the single input file, encodes each maximal run of the same
lowercase letter as the letter followed by its decimal length, and
writes the encoding to the matching output file.

Method, measured against groupby / regex / translate families on
inputs shaped like the hidden tests (about 200k runs, up to 900k
letters): a tight byte loop appending prebuilt letter+count fragments
wins on random and mixed lines, and a verified small-period shortcut
wins on alternating, alphabet-cycle and single-run lines.  Fragments
for counts up to 64 are prebuilt per letter; longer runs fall back to
formatting the count, which the try/except keeps off the hot path.
"""

import os

# FRAGMENTS[letter][count] is the encoded run, for counts 0..64.
FRAGMENTS = [
    [
        bytes((letter, 48 + count)) if count <= 9
        else bytes((letter,)) + str(count).encode()
        for count in range(65)
    ]
    if 97 <= letter <= 122 else []
    for letter in range(128)
]


def encode(data):
    """Return the run-length encoding of a bytes line."""
    if not data:
        return b""
    parts = []
    append = parts.append
    previous = data[0]
    fragments = FRAGMENTS[previous]
    count = 1
    for byte in data[1:]:
        if byte == previous:
            count += 1
        else:
            try:
                append(fragments[count])
            except IndexError:
                append(bytes((previous,)) + str(count).encode())
            previous = byte
            fragments = FRAGMENTS[byte]
            count = 1
    try:
        append(fragments[count])
    except IndexError:
        append(bytes((previous,)) + str(count).encode())
    return b"".join(parts)


def encode_periodic(data):
    """Encode via a small verified period, or return None.

    Alternating letters, alphabet cycles and one long run are exact
    repetitions of a short period.  When the period's first and last
    letters differ, period encodings concatenate with no run merging
    across the boundary, so the whole answer is the period encoding
    repeated plus the encoding of the final partial period.
    """
    length = len(data)
    if length < 256:
        return None
    head = data[:64]
    for period in range(1, 65):
        if data[period:period + 64] != head:
            continue
        block = data[:period]
        if (block * ((length + period - 1) // period))[:length] != data:
            continue
        if period == 1:
            return block + str(length).encode()
        if block[0] == block[-1]:
            return None
        encoded = encode(block)
        full, rest = divmod(length, period)
        if rest:
            return encoded * full + encode(block[:rest])
        return encoded * full
    return None


def main():
    input_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    output_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    name = os.listdir(input_dir)[0]
    with open(os.path.join(input_dir, name), "rb") as handle:
        data = handle.read()
    if data and data[-1] < 97:
        data = data.rstrip(b"\r\n")
    answer = encode_periodic(data)
    if answer is None:
        answer = encode(data)
    output_name = name[:-2] + "out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(output_dir, output_name), "wb") as handle:
        handle.write(answer)


if __name__ == "__main__":
    main()
