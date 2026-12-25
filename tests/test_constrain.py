"""Constrained output and speculative decoding, checked against Python's JSON parser and
against the engine's own plain greedy output."""
import json
import pathlib
import random
import re
import shutil
import subprocess
import tempfile
import unittest

from tests.test_engine import CFG, ROOT, make_weights, write

import vocab  # engine/ is put on the path by test_engine

TOOLS = ["get_break", "get_rates", "resolve"]
ENGINE = ROOT / "engine" / "engine"


def build(source, out):
    subprocess.run(["g++", "-std=c++17", "-O2", "-Wall", "-Wextra", str(ROOT / "engine" / source), "-o", out],
                   check=True)


def valid_call(text):
    try:
        obj = json.loads(text)
    except ValueError:
        return False
    return (isinstance(obj, dict) and list(obj) == ["tool", "args"] and obj["tool"] in TOOLS
            and isinstance(obj["args"], dict))


def random_value(rng, depth=0):
    kind = rng.randrange(7 if depth < 3 else 5)
    if kind == 0:
        return rng.choice([True, False, None])
    if kind == 1:
        return rng.randrange(-10**9, 10**9)
    if kind == 2:
        return rng.choice([0, -0.5, 3.25, 1e-7, 2.5e+20])
    if kind in (3, 4):
        return "".join(rng.choice('ab 1-:,{}[]"\\/\né€\t') for _ in range(rng.randrange(6)))
    if kind == 5:
        return [random_value(rng, depth + 1) for _ in range(rng.randrange(4))]
    return {f"k{i}": random_value(rng, depth + 1) for i in range(rng.randrange(4))}


@unittest.skipUnless(shutil.which("g++"), "needs a C++ compiler")
class Grammar(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.check = f"{cls.dir.name}/grammar_check"
        build("grammar_check.cpp", cls.check)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def verdicts(self, texts):
        payload = "".join(t.replace("\n", "\x01") + "\n" for t in texts)
        return subprocess.run([self.check], input=payload.encode(), capture_output=True,
                              check=True).stdout.decode().split()

    def calls(self, n=400):
        rng = random.Random(0)
        for _ in range(n):
            args = {f"a{i}": random_value(rng) for i in range(rng.randrange(4))}
            yield json.dumps({"tool": rng.choice(TOOLS), "args": args}, ensure_ascii=rng.random() < 0.5,
                             separators=rng.choice([None, (",", ":")]))

    def test_every_real_call_is_accepted_and_so_are_its_prefixes(self):
        calls = list(self.calls())
        self.assertEqual(set(self.verdicts(calls)), {"done"})
        rng = random.Random(1)
        cut = [c[:rng.randrange(1, len(c))] for c in calls]
        self.assertEqual(set(self.verdicts(cut)), {"prefix"})

    def test_nothing_invalid_is_ever_complete(self):
        rng = random.Random(2)
        broken = []
        for call in self.calls(1500):
            at = rng.randrange(len(call))
            edit = rng.choice(['', '{', '}', '[', ']', '"', ',', ':', '0', '.', ' ', 'x', '\\', 'e', '-'])
            broken.append(call[:at] + edit + call[at + rng.randrange(2):])
        for text, verdict in zip(broken, self.verdicts(broken)):
            if verdict == "done":
                self.assertTrue(valid_call(text), repr(text))

    def test_rejections(self):
        bad = ['{"tool": "delete_ledger", "args": {}}', '{"tool": "resolve", "args": []}', 'Sure! {',
               '{"tool": "resolve", "args": {}} ok', '{"tool": "resolve", "args": {"a": 01}}',
               '{"tool": "resolve", "args": {"a": 1.}}', '{"tool": "resolve", "args": {},',
               '{"tool": "resolve",    "args": {}}',
               '{"tool": "resolve", "args": ' + '{"a":' * 9 + '1' + '}' * 10]
        self.assertEqual(self.verdicts(bad), ["no"] * len(bad))


# A small token set: single bytes, a few longer pieces, and end of text at id 0.
PIECES = [b""] + [bytes([b]) for b in b'{}[]":, abcdefgklorsvt_0123456789.-'] + [
    b'{"tool": "', b"resolve", b"get_", b"break", b'", "args": ', b"}}", b'": ', b', "']


@unittest.skipUnless(shutil.which("g++"), "needs a C++ compiler")
class Generation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        subprocess.run(["sh", str(ROOT / "engine" / "build.sh")], check=True)
        cls.dir = tempfile.TemporaryDirectory()
        cls.check = f"{cls.dir.name}/grammar_check"
        build("grammar_check.cpp", cls.check)
        cls.tokens = f"{cls.dir.name}/tokens.bin"
        vocab.write(cls.tokens, PIECES)
        cfg = dict(CFG, vocab=len(PIECES))
        cls.models = []
        for seed in range(6):
            path = f"{cls.dir.name}/{seed}.bin"
            write(path, cfg, make_weights(cfg, seed))
            cls.models.append(path)

    @classmethod
    def tearDownClass(cls):
        cls.dir.cleanup()

    def generate(self, model, prompt, *options):
        run = subprocess.run([str(ENGINE), model, "--max", "40", "--eos", "0", *options],
                             input=" ".join(map(str, prompt)) + "\n", capture_output=True, text=True, check=True)
        return [int(x) for x in run.stdout.split()], run.stderr

    def constrained(self):
        return ["--vocab", self.tokens, "--json-tools", ",".join(TOOLS)]

    def test_constrained_output_is_always_the_start_of_a_call(self):
        texts = []
        for model in self.models:
            ids, _ = self.generate(model, [1, 5, 9], *self.constrained())
            self.assertTrue(ids)
            texts.append(b"".join(PIECES[i] for i in ids))
        payload = b"".join(t + b"\n" for t in texts)
        verdicts = subprocess.run([self.check], input=payload, capture_output=True, check=True).stdout.split()
        self.assertNotIn(b"no", verdicts)

    def test_speculation_gives_the_same_tokens_in_fewer_passes(self):
        kept = passes = plain_passes = 0
        for extra in ([], self.constrained()):
            for model in self.models:
                for prompt in ([1, 2, 3, 1, 2, 3, 1, 2], [7, 7, 7, 7], [4, 9, 2]):
                    plain, log = self.generate(model, prompt, *extra)
                    fast, fast_log = self.generate(model, prompt, "--speculate", "6", *extra)
                    self.assertEqual(fast, plain)
                    plain_passes += int(re.search(r"(\d+) passes", log).group(1))
                    passes += int(re.search(r"(\d+) passes", fast_log).group(1))
                    kept += int(re.search(r"(\d+) of \d+ drafted", fast_log).group(1))
        self.assertGreater(kept, 0)
        self.assertLess(passes, plain_passes)

    def test_stricter_drafting_keeps_the_same_tokens_and_drafts_less(self):
        loose = strict = 0
        for model in self.models:
            for prompt in ([1, 2, 3, 1, 2, 3, 1, 2], [7, 7, 7, 7], [4, 9, 2]):
                plain, _ = self.generate(model, prompt)
                for match in ("1", "3"):
                    fast, log = self.generate(model, prompt, "--speculate", "6", "--draft-match", match)
                    self.assertEqual(fast, plain)
                    drafted = int(re.search(r"of (\d+) drafted", log).group(1))
                    loose, strict = (loose + drafted, strict) if match == "1" else (loose, strict + drafted)
        self.assertLessEqual(strict, loose)

    def test_token_bytes_from_a_tokenizer_file(self):
        table = {b: c for c, b in vocab.byte_of_character().items()}
        entry = lambda text: "".join(table[b] for b in text.encode())
        tokenizer = {"model": {"vocab": {entry(' {"é'): 0, entry("ok\n"): 1}},
                     "added_tokens": [{"id": 2, "content": "<|im_end|>"}]}
        self.assertEqual(vocab.from_tokenizer(tokenizer), [' {"é'.encode(), b"ok\n", b""])


if __name__ == "__main__":
    unittest.main()
