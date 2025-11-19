from __future__ import annotations

"""Helpers for resolving model artifacts from the Hugging Face Hub."""

from dataclasses import dataclass
from pathlib import Path

from huggingface_hub import hf_hub_download


@dataclass(frozen=True)
class ModelArtifacts:
    model_path: Path
    mmproj_path: Path | None


def ensure_artifacts(
    *,
    repo_id: str,
    model_file: str,
    mmproj_file: str | None,
    download_dir: Path,
    exist_ok: bool = True,
) -> ModelArtifacts:
    download_dir = download_dir.expanduser().resolve()
    download_dir.mkdir(parents=True, exist_ok=True)

    model_path = _ensure_file(
        repo_id=repo_id,
        filename=model_file,
        download_dir=download_dir,
        exist_ok=exist_ok,
    )

    mmproj_path = None
    if mmproj_file:
        mmproj_path = _ensure_file(
            repo_id=repo_id,
            filename=mmproj_file,
            download_dir=download_dir,
            exist_ok=exist_ok,
        )

    return ModelArtifacts(model_path=model_path, mmproj_path=mmproj_path)


def _ensure_file(*, repo_id: str, filename: str, download_dir: Path, exist_ok: bool) -> Path:
    target_path = download_dir / filename
    if target_path.exists():
        if exist_ok:
            return target_path
        target_path.unlink()

    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        local_dir=str(download_dir),
        local_dir_use_symlinks=False,
        resume_download=True,
    )  # type: ignore[call-arg]
    return Path(downloaded)
