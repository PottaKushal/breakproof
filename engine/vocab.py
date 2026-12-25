"""Write the bytes of every token for --json-tools. Standard library only.

    python3 engine/vocab.py tokenizer.json tokens.bin

Qwen uses byte-level BPE: each character of a vocabulary entry stands for one byte.
Special and added tokens get no bytes, so constrained output never picks them.
"""
import json
import struct
import sys


def byte_of_character():
    """The inverse of GPT-2's byte-to-character table."""
    printable = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    table = {chr(b): b for b in printable}
    shifted = 0
    for b in range(256):
        if b not in printable:
            table[chr(256 + shifted)] = b
            shifted += 1
    return table


def write(path, tokens):
    """`tokens` is a list of bytes, one for each id."""
    with open(path, "wb") as f:
        f.write(b"BPTK" + struct.pack("<I", len(tokens)))
        for t in tokens:
            f.write(struct.pack("<H", len(t)) + t)


def from_tokenizer(tokenizer):
    """Token bytes from the contents of a tokenizer.json."""
    table = byte_of_character()
    vocab = tokenizer["model"]["vocab"]
    added = {t["id"] for t in tokenizer.get("added_tokens", [])}
    out = [b""] * (max(list(vocab.values()) + list(added)) + 1)
    for text, i in vocab.items():
        if i not in added:
            out[i] = bytes(table[c] for c in text)
    return out


def main():
    with open(sys.argv[1], encoding="utf-8") as f:
        write(sys.argv[2], from_tokenizer(json.load(f)))


if __name__ == "__main__":
    main()
