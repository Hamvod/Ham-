"""Push the built dataset to the Hugging Face Hub."""

from __future__ import annotations

import os
from typing import Optional

DEFAULT_REPO_SUFFIX = "ham-tool-aware-sft-v1"


def get_token(token: Optional[str] = None) -> str:
    tok = token or os.environ.get("HF_TOKEN") or os.environ.get("HF_HUB_TOKEN")
    if not tok:
        raise SystemExit(
            "No Hugging Face token found. Set the HF_TOKEN environment variable "
            "(GitHub Actions provides it via secrets.HF_TOKEN) or pass --token."
        )
    return tok


def resolve_repo_id(repo_arg: str, token: str) -> str:
    """'auto' -> <whoami>/ham-tool-aware-sft-v1; else use the given repo id as-is."""
    if repo_arg and repo_arg != "auto":
        return repo_arg
    from huggingface_hub import HfApi
    user = HfApi(token=token).whoami().get("name")
    if not user:
        raise SystemExit("Could not resolve the HF username from the token (whoami returned no name).")
    return f"{user}/{DEFAULT_REPO_SUFFIX}"


def push(out_dir: str, repo_id: str, token: str, private: bool = False) -> str:
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(repo_id, repo_type="dataset", exist_ok=True, private=private)
    api.upload_folder(
        folder_path=out_dir,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message="Add Ham tool-aware SFT mixture v1 (unified format, train/eval split)",
    )
    return f"https://huggingface.co/datasets/{repo_id}"
