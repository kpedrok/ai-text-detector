"""Pre-fetch model weights into the local HF cache (used in Docker builds / first run).

Usage: uv run python scripts/download_models.py [--profile small|medium|large]
"""

import argparse

from huggingface_hub import snapshot_download

from app.config import BINOCULARS_PAIRS, BinocularsProfile, Settings


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--profile",
        choices=[p.value for p in BinocularsProfile],
        default=None,
        help="Binoculars profile to download (default: from settings/env)",
    )
    args = parser.parse_args()

    settings = Settings()
    profile = BinocularsProfile(args.profile) if args.profile else settings.binoculars_profile

    observer_id, performer_id = BINOCULARS_PAIRS[profile]
    targets: list[tuple[str, str | None]] = [
        (observer_id, None),
        (performer_id, None),
        (settings.classifier_model, settings.classifier_revision),
    ]
    # safetensors + tokenizer/config only — model repos often carry multi-GB
    # ONNX/GGUF variants we never load.
    allow = ["*.safetensors", "*.json", "*.txt", "*.model", "tokenizer*", "*.tiktoken"]
    for repo_id, revision in targets:
        print(f"Downloading {repo_id}" + (f"@{revision}" if revision else ""))
        path = snapshot_download(repo_id, revision=revision, allow_patterns=allow)
        print(f"  -> {path}")


if __name__ == "__main__":
    main()
