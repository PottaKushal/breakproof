"""Copy the published adapter from Kaggle to Hugging Face. Needs a write token in HF_TOKEN.

    pip install kagglehub huggingface_hub
    python3 notebooks/publish_hf.py
"""
import os

import kagglehub
from huggingface_hub import HfApi

source = kagglehub.dataset_download("kushalpotta/breakproof-qwen3-1-7b-dpo-adapter")
folder = os.path.join(source, "breakproof-qwen3-1.7b-dpo")
api = HfApi()
repo = api.whoami()["name"] + "/breakproof-qwen3-1.7b-dpo"
api.create_repo(repo, exist_ok=True)
api.upload_folder(repo_id=repo, folder_path=folder)
print("PUBLISHED https://huggingface.co/" + repo)
