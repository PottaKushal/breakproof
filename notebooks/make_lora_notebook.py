"""Build a self-contained Colab notebook from the package in this repo."""
import base64, io, json, pathlib, tarfile

root = pathlib.Path(__file__).resolve().parent.parent
buf = io.BytesIO()
with tarfile.open(fileobj=buf, mode="w:gz") as tar:
    for f in sorted((root / "breakproof").glob("*.py")):
        tar.add(f, arcname=f"breakproof/{f.name}")
blob = base64.b64encode(buf.getvalue()).decode()

unpack = f'''# BreakProof code, packed from the repository
import base64, io, tarfile
tarfile.open(fileobj=io.BytesIO(base64.b64decode("{blob}")), mode="r:gz").extractall(".", filter="data")
'''

run = """from breakproof import train_lora
# prompt baseline already measured: results/better_prompt_v2_test30.json
results = train_lora.main(run_prompt_baseline=False)
"""

def cell(src):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": src.splitlines(keepends=True)}

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"accelerator": "GPU", "colab": {"gpuType": "T4"},
                   "kernelspec": {"name": "python3", "display_name": "Python 3"}},
      "cells": [cell(unpack), cell(run)]}
out = root / "notebooks" / "breakproof_lora.ipynb"
out.write_text(json.dumps(nb))
print(out, out.stat().st_size)
