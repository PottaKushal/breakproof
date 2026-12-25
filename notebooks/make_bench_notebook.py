"""Build a self-contained Colab notebook (CPU runtime): tests on Linux, the engine against
Hugging Face and llama.cpp, and the steps the Dockerfile takes.

    python3 notebooks/make_bench_notebook.py
"""
import base64
import io
import json
import pathlib
import tarfile

root = pathlib.Path(__file__).resolve().parent.parent
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for folder in ("breakproof", "engine", "tests", "web"):
        for f in sorted((root / folder).iterdir()):
            if f.suffix in (".py", ".cpp", ".h", ".sh", ".html", ".js", ".css"):
                tar.add(f, arcname=f"{folder}/{f.name}")
blob = base64.b64encode(buf.getvalue()).decode()

cells = [
    f'''import base64, io, tarfile
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{blob}")), mode="r:gz").extractall("bp", filter="data")
%cd bp
!nproc; g++ --version | head -1
!python3 -m unittest -q 2>&1 | tail -4
!python3 engine/verify_hf.py 2>&1 | grep -a -E '^TINY|Error' ''',
    '''# the build and start-up steps of the Dockerfile (Colab cannot run Docker itself)
!g++ -std=c++17 -O3 -fno-math-errno -fno-trapping-math -ffp-contract=fast -pthread -static engine/engine.cpp -o static-engine && echo STATIC BUILD OK
!python3 -m breakproof.server --host 0.0.0.0 > server.log 2>&1 & sleep 3; curl -s http://127.0.0.1:8000/health; echo; curl -s -o /dev/null -w 'foreign host %{http_code}\\\\n' -H 'Host: evil.example' http://127.0.0.1:8000/health''',
    "!python3 engine/verify_hf.py Qwen/Qwen3-1.7B 2>&1 | grep -a -E 'hugging|^REAL|Error|Killed'",
    '''!python3 -c "import sys; sys.path.insert(0,'engine'); import json, vocab; from transformers import AutoTokenizer as T; vocab.write('tokens.bin', vocab.from_tokenizer(json.loads(T.from_pretrained('Qwen/Qwen3-1.7B').backend_tokenizer.to_str())))"
!git clone -q --depth 1 https://github.com/ggml-org/llama.cpp ../llama.cpp && git -C ../llama.cpp log -1 --format='llama.cpp %h %cs'
!cmake -S ../llama.cpp -B ../llama.cpp/build -DCMAKE_BUILD_TYPE=Release > /dev/null && cmake --build ../llama.cpp/build --target llama-bench -j 2 > build.log 2>&1; ls ../llama.cpp/build/bin/llama-bench
!pip install -q gguf 2>&1 | tail -1
!python3 ../llama.cpp/convert_hf_to_gguf.py $(python3 -c "from huggingface_hub import snapshot_download as d; print(d('Qwen/Qwen3-1.7B'))") --outtype f32 --outfile model-f32.gguf > convert.log 2>&1; tail -2 convert.log''',
    "!python3 engine/compare.py model.bin tokens.bin model-f32.gguf ../llama.cpp/build/bin/llama-bench Qwen/Qwen3-1.7B",
]
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                 "source": c.splitlines(keepends=True)} for c in cells]}
out = root / "notebooks" / "breakproof_bench.ipynb"
out.write_text(json.dumps(nb))
print(out, out.stat().st_size)
