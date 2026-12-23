"""Speed test on a random-weight model, so nothing has to be downloaded. Standard library only.

    python3 engine/bench.py /tmp/bench.bin engine/engine [more engine binaries to compare]
"""
import array
import os
import random
import subprocess
import sys

from format import header, tensor_names

CFG = {"vocab": 8000, "hidden": 1024, "inter": 3072, "layers": 8, "heads": 8, "kv_heads": 4, "head_dim": 128,
       "tied": True, "rope_theta": 1e6, "rms_eps": 1e-6}


def write(path):
    h, d = CFG["hidden"], CFG["head_dim"]
    q, k, inter = CFG["heads"] * d, CFG["kv_heads"] * d, CFG["inter"]
    layer = [h, q * h, k * h, k * h, h * q, d, d, h, inter * h, inter * h, h * inter]
    sizes = [CFG["vocab"] * h] + layer * CFG["layers"] + [h]
    rng = random.Random(0)
    block = array.array("f", (rng.gauss(0, 0.02) for _ in range(1 << 16))).tobytes()
    with open(path, "wb") as f:
        f.write(header(CFG, "f32"))
        for size, _ in zip(sizes, tensor_names(CFG["layers"], CFG["tied"])):
            left = size * 4
            while left:
                left -= f.write(block[:left])


def main():
    model, engines = sys.argv[1], sys.argv[2:]
    if not os.path.exists(model):
        write(model)
    rng = random.Random(1)
    prompt = " ".join(str(rng.randrange(CFG["vocab"])) for _ in range(256)) + "\n"
    for engine in engines:
        for mode in ([], ["--int8"], ["--int8-acts"]):
            run = subprocess.run([engine, model, "--max", "32", *mode], input=prompt, capture_output=True,
                                 text=True, check=True)
            print(os.path.basename(engine), mode[0][2:] if mode else "float32", "|", run.stderr.strip(), flush=True)


if __name__ == "__main__":
    main()
