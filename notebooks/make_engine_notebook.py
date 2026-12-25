"""Build a self-contained Colab notebook (CPU runtime) that checks the engine against Hugging Face.

    python3 notebooks/make_engine_notebook.py [older_engine.cpp]   # optionally time an older engine too
"""
import base64, io, json, pathlib, sys, tarfile

root = pathlib.Path(__file__).resolve().parent.parent
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for name in ("engine.cpp", "constrain.h", "build.sh", "format.py", "vocab.py", "export.py", "verify_hf.py"):
        tar.add(root / "engine" / name, arcname=f"engine/{name}")
    if len(sys.argv) > 1:
        tar.add(sys.argv[1], arcname="engine/old.cpp")
blob = base64.b64encode(buf.getvalue()).decode()

cells = [f'''import base64, io, tarfile
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{blob}")), mode="r:gz").extractall(".", filter="data")
!nproc; free -g | head -2
!python3 engine/verify_hf.py''',
         "!python3 engine/verify_hf.py Qwen/Qwen3-1.7B 2>&1 | grep -a -E 'hugging|prompt|^REAL|Error|Killed'"]
if len(sys.argv) > 1:
    cells.append("!g++ -std=c++17 -O3 -march=native -fno-math-errno -fno-trapping-math -pthread engine/old.cpp -o old\n"
                 "!echo OLD; ./old model.bin --max 24 < ids.txt > /dev/null; ./old model.bin --max 24 --int8-acts < ids.txt > /dev/null")

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                 "source": c.splitlines(keepends=True)} for c in cells]}
out = root / "notebooks" / "breakproof_engine.ipynb"
out.write_text(json.dumps(nb))
print(out, out.stat().st_size)
