"""Mirror a release folder to Hugging Face using the supported folder uploader."""

from pathlib import Path

import yaml

from dataset.release import validate_release_folder

DEFAULT_CONFIG = Path("configs/infra/huggingface.yaml")


class HuggingFaceUploader:
    """Copy folders while leaving transfer retries and commit batching to Hugging Face."""

    def __init__(self, config, token=None, api=None):
        if not config.get("repo_id"):
            raise ValueError("Set repo_id in the Hugging Face upload settings")
        self.repo_id = config["repo_id"]
        self.revision = config.get("revision", "main")
        if api is None:
            from huggingface_hub import HfApi
            api = HfApi(token=token)
        self.api = api

    def upload_folder(self, directory):
        """Preserve relative paths and let the SDK skip files already uploaded."""
        return self.api.upload_folder(repo_id=self.repo_id, repo_type="dataset", revision=self.revision,
                                      folder_path=str(directory), commit_message="Sync release files")


def upload_dataset(dataset_path, config=DEFAULT_CONFIG, api=None):
    """Mirror a local release folder without reading matches or running processing."""
    settings = yaml.safe_load(Path(config).read_text())
    directory = Path(dataset_path)
    if not directory.is_dir() or not (directory / "release.json").is_file():
        raise ValueError("Provide a prepared release directory containing release.json")
    validate_release_folder(directory)
    uploader = HuggingFaceUploader(settings, api=api)
    commit = uploader.upload_folder(directory)
    return dict(repo_id=uploader.repo_id, revision=uploader.revision, result=str(commit))
