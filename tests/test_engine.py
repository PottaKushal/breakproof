"""The C++ engine against a second, deliberately naive implementation of the same maths."""
import math
import pathlib
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "engine"))
from format import header, tensor_names  # noqa: E402

CFG = {"vocab": 23, "hidden": 16, "inter": 24, "layers": 2, "heads": 4, "kv_heads": 2, "head_dim": 6,
       "tied": False, "rope_theta": 10000.0, "rms_eps": 1e-6}


def shapes(cfg):
    h, d = cfg["hidden"], cfg["head_dim"]
    q, k = cfg["heads"] * d, cfg["kv_heads"] * d
    layer = [(h,), (q, h), (k, h), (k, h), (h, q), (d,), (d,), (h,), (cfg["inter"], h), (cfg["inter"], h), (h, cfg["inter"])]
    out = [(cfg["vocab"], h)] + layer * cfg["layers"] + [(h,)]
    return out if cfg["tied"] else out + [(cfg["vocab"], h)]


def make_weights(cfg, seed):
    rng = random.Random(seed)
    out = {}
    for name, shape in zip(tensor_names(cfg["layers"], cfg["tied"]), shapes(cfg)):
        row = lambda n: [rng.gauss(0, 0.5) for _ in range(n)]
        out[name] = row(shape[0]) if len(shape) == 1 else [row(shape[1]) for _ in range(shape[0])]
    return out


def write(path, cfg, weights, dtype="f32"):
    with open(path, "wb") as f:
        f.write(header(cfg, dtype))
        for name in tensor_names(cfg["layers"], cfg["tied"]):
            w = weights[name]
            flat = [x for row in w for x in row] if isinstance(w[0], list) else w
            if dtype == "f32":
                f.write(struct.pack(f"<{len(flat)}f", *flat))
            else:  # bf16: the top half of each float32
                f.write(b"".join(struct.pack("<f", x)[2:] for x in flat))


def reference_logits(cfg, w, ids):
    """Full recomputation, no cache: logits after the last token."""
    mat = lambda m, v: [sum(a * b for a, b in zip(row, v)) for row in m]

    def norm(x, weight):
        k = 1 / math.sqrt(sum(a * a for a in x) / len(x) + cfg["rms_eps"])
        return [a * k * g for a, g in zip(x, weight)]

    def rope(x, pos):
        half = len(x) // 2
        out = list(x)
        for i in range(half):
            angle = pos * cfg["rope_theta"] ** (-2 * i / len(x))
            c, s = math.cos(angle), math.sin(angle)
            out[i] = x[i] * c - x[i + half] * s
            out[i + half] = x[i + half] * c + x[i] * s
        return out

    d = cfg["head_dim"]
    split = lambda v: [v[i:i + d] for i in range(0, len(v), d)]
    states = [w["model.embed_tokens.weight"][i] for i in ids]
    for layer in range(cfg["layers"]):
        p = lambda n: w[f"model.layers.{layer}.{n}.weight"]
        normed = [norm(x, p("input_layernorm")) for x in states]
        q = [[rope(norm(h, p("self_attn.q_norm")), t) for h in split(mat(p("self_attn.q_proj"), x))]
             for t, x in enumerate(normed)]
        k = [[rope(norm(h, p("self_attn.k_norm")), t) for h in split(mat(p("self_attn.k_proj"), x))]
             for t, x in enumerate(normed)]
        v = [split(mat(p("self_attn.v_proj"), x)) for x in normed]
        group = cfg["heads"] // cfg["kv_heads"]
        after = []
        for t, x in enumerate(states):
            mixed = []
            for head in range(cfg["heads"]):
                kv = head // group
                scores = [sum(a * b for a, b in zip(q[t][head], k[s][kv])) / math.sqrt(d) for s in range(t + 1)]
                weights = [math.exp(s - max(scores)) for s in scores]
                mixed += [sum(weights[s] * v[s][kv][j] for s in range(t + 1)) / sum(weights) for j in range(d)]
            x = [a + b for a, b in zip(x, mat(p("self_attn.o_proj"), mixed))]
            n = norm(x, p("post_attention_layernorm"))
            gate = [g / (1 + math.exp(-g)) for g in mat(p("mlp.gate_proj"), n)]
            down = mat(p("mlp.down_proj"), [g * u for g, u in zip(gate, mat(p("mlp.up_proj"), n))])
            after.append([a + b for a, b in zip(x, down)])
        states = after
    final = norm(states[-1], w["model.norm.weight"])
    return mat(w["model.embed_tokens.weight" if cfg["tied"] else "lm_head.weight"], final)


def argmax(v):
    return max(range(len(v)), key=v.__getitem__)


@unittest.skipUnless(shutil.which("g++"), "needs a C++ compiler")
class Engine(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["sh", str(ROOT / "engine" / "build.sh")], check=True)
        cls.dir = tempfile.TemporaryDirectory()
        cls.weights = make_weights(CFG, 0)
        cls.path = f"{cls.dir.name}/tiny.bin"
        write(cls.path, CFG, cls.weights)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def run_engine(self, prompts, *options, path=None):
        out = subprocess.run([str(ROOT / "engine" / "engine"), path or self.path, *options],
                             input="".join(" ".join(map(str, p)) + "\n" for p in prompts),
                             capture_output=True, text=True, check=True).stdout
        return [line.split() for line in out.splitlines()]

    def assertClose(self, got, want, tolerance):
        self.assertEqual(len(got), len(want))
        for a, b in zip(got, want):
            self.assertLess(abs(float(a) - b), tolerance)

    def test_logits_match_reference(self):
        prompt = [3, 7, 1, 19, 4, 4, 11]
        for threads in ("1", "4"):
            got, = self.run_engine([prompt], "--logits", "--threads", threads)
            self.assertClose(got, reference_logits(CFG, self.weights, prompt), 1e-3)

    def test_shapes_that_do_not_fill_the_kernels(self):
        cfg = dict(CFG, vocab=29, hidden=19, inter=27, heads=3, kv_heads=1, head_dim=10, layers=1)
        weights = make_weights(cfg, 2)
        write(f"{self.dir.name}/odd.bin", cfg, weights)
        prompt = [(7 * i + 3) % 29 for i in range(41)]  # odd count, more than one batch of 32
        want = reference_logits(cfg, weights, prompt)
        for mode, tolerance in (([], 1e-3), (["--int8"], 1.0), (["--int8-acts"], 1.0)):
            got, = self.run_engine([prompt], "--logits", *mode, path=f"{self.dir.name}/odd.bin")
            mean_error = sum(abs(float(a) - b) for a, b in zip(got, want)) / len(want)
            self.assertLess(mean_error, tolerance * (1 if not mode else 0.1 * (max(want) - min(want))), mode)

    def test_tied_embeddings(self):
        cfg = dict(CFG, tied=True)
        weights = make_weights(cfg, 1)
        write(f"{self.dir.name}/tied.bin", cfg, weights)
        got, = self.run_engine([[5, 2, 9]], "--logits", path=f"{self.dir.name}/tied.bin")
        self.assertClose(got, reference_logits(cfg, weights, [5, 2, 9]), 1e-3)

    def test_greedy_generation_uses_the_cache_correctly(self):
        ids = [2, 8, 5]
        want = []
        for _ in range(6):
            want.append(argmax(reference_logits(CFG, self.weights, ids + want)))
        got, = self.run_engine([ids], "--max", "6")
        self.assertEqual([int(x) for x in got], want)

    def test_prefix_reuse_changes_nothing(self):
        first, second, third = [1, 2, 3, 4, 5], [1, 2, 3, 9, 9, 9], [1, 2]
        together = self.run_engine([first, second, third], "--logits")
        for prompt, got in zip((first, second, third), together):
            alone, = self.run_engine([prompt], "--logits")
            self.assertEqual(got, alone)

    def test_int8_is_close(self):
        prompt = [3, 7, 1, 19]
        want = reference_logits(CFG, self.weights, prompt)
        for mode in ("--int8", "--int8-acts"):
            got, = self.run_engine([prompt], "--logits", mode)
            mean_error = sum(abs(float(a) - b) for a, b in zip(got, want)) / len(want)
            self.assertLess(mean_error, 0.05 * (max(want) - min(want)), mode)

    def test_int8_copes_with_a_few_large_weights(self):
        # Real checkpoints have outliers. With one scale per row they coarsen every other weight in the row.
        cfg = dict(CFG, hidden=96, inter=128, layers=1)
        weights = make_weights(cfg, 3)
        rng = random.Random(4)
        for name, w in weights.items():
            if isinstance(w[0], list) and "embed" not in name:
                for row in w:
                    row[rng.randrange(len(row))] = 12.0
        write(f"{self.dir.name}/spiky.bin", cfg, weights)
        prompt = [3, 7, 1, 19]
        want = reference_logits(cfg, weights, prompt)
        got, = self.run_engine([prompt], "--logits", "--int8", path=f"{self.dir.name}/spiky.bin")
        mean_error = sum(abs(float(a) - b) for a, b in zip(got, want)) / len(want)
        self.assertLess(mean_error, 0.005 * (max(want) - min(want)))

    def test_bf16_file(self):
        write(f"{self.dir.name}/half.bin", CFG, self.weights, "bf16")
        got, = self.run_engine([[3, 7, 1]], "--logits", path=f"{self.dir.name}/half.bin")
        full, = self.run_engine([[3, 7, 1]], "--logits")
        mean_error = sum(abs(float(a) - float(b)) for a, b in zip(got, full)) / len(full)
        self.assertLess(mean_error, 0.05 * (max(map(float, full)) - min(map(float, full))))


if __name__ == "__main__":
    unittest.main()
