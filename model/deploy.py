"""Step 3: put the trained model online, on a free Hugging Face Space.

    HF_TOKEN=... PIVLEY_API_KEY=... python deploy.py runs/chat/model

This uploads the model to a private model repository, uploads the server
code to a Docker Space, and gives the Space the settings it needs. Run it
again after training a better model to replace the old one.
"""

import argparse
import os
import re
from pathlib import Path

from huggingface_hub import HfApi

HERE = Path(__file__).parent
SERVER_FILES = ["Dockerfile", "README.md", "server.py", "requirements-server.txt", "pivley/*.py"]


def space_url(space_id: str) -> str:
    return "https://" + re.sub(r"[^a-z0-9-]", "-", space_id.lower().replace("/", "-")) + ".hf.space"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model", help="a trained model folder, such as runs/chat/model")
    p.add_argument("--model-repo", default="pivley-model", help="name of the model repository")
    p.add_argument("--space", default="pivley-model-server", help="name of the Space")
    args = p.parse_args()

    token, api_key = os.environ.get("HF_TOKEN"), os.environ.get("PIVLEY_API_KEY")
    if not token:
        raise SystemExit("Set HF_TOKEN to a Hugging Face access token with write permission.")
    if not api_key or len(api_key) < 20:
        raise SystemExit("Set PIVLEY_API_KEY to a long random password (20 characters or more).")
    if not (Path(args.model) / "model.pt").exists():
        raise SystemExit(f"{args.model} doesn't hold a trained model.")

    api = HfApi(token=token)
    user = api.whoami()["name"]
    model_repo, space = f"{user}/{args.model_repo}", f"{user}/{args.space}"

    print(f"Uploading the model to {model_repo} (private)...")
    api.create_repo(model_repo, private=True, exist_ok=True)
    api.upload_folder(repo_id=model_repo, folder_path=args.model, commit_message="Upload Pivley model")

    print(f"Setting up the Space {space}...")
    api.create_repo(space, repo_type="space", space_sdk="docker", exist_ok=True)
    api.add_space_variable(space, "PIVLEY_MODEL_REPO", model_repo)
    api.add_space_secret(space, "HF_TOKEN", token, description="Lets the server download the private model")
    api.add_space_secret(space, "PIVLEY_API_KEY", api_key, description="Callers must send this")
    api.upload_folder(repo_id=space, repo_type="space", folder_path=HERE, allow_patterns=SERVER_FILES,
                      commit_message="Update Pivley model server")

    url = space_url(space)
    print(f"""
Done. The Space takes a few minutes to build. Check it at {url}/health

Then add these in Vercel, under Settings > Environment Variables, and redeploy:
    PIVLEY_MODEL_URL = {url}/v1
    PIVLEY_API_KEY   = the same password you used here
""")


if __name__ == "__main__":
    main()
