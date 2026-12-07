"""Use the authenticated Bucket API for published snapshots and read-back."""

from pathlib import Path
import re
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError

if __package__:
    from ..workspace_snapshots import SNAPSHOT_PREFIX, verify_object
else:
    from workspace_snapshots import SNAPSHOT_PREFIX, verify_object


class BucketSnapshotStore:
    """Read and write snapshot objects underneath a dedicated Bucket prefix."""

    def __init__(self, bucket, token):
        if not re.fullmatch(r"[\w-]+/[\w.-]+", bucket, re.ASCII) or not token:
            raise ValueError("Configure REME_HF_BUCKET and REME_HF_BUCKET_TOKEN for private workspace snapshots")
        self.bucket = bucket
        self.api = HfApi(endpoint="https://huggingface.co", token=token)

    @staticmethod
    def _key(key):
        return f"{SNAPSHOT_PREFIX}/{key}"

    def check(self):
        """Require a reachable private Bucket before creating a local workspace."""
        try:
            if not self.api.bucket_info(self.bucket).private:
                raise ValueError("Workspace snapshots require a private Hugging Face Bucket")
        except HfHubHTTPError as error:
            raise OSError(
                f"Cannot access the Hugging Face workspace Bucket (HTTP {error.response.status_code})",
            ) from None

    def list(self, prefix):
        """List files published in a snapshot directory."""
        try:
            return [
                Path(entry.path).name
                for entry in self.api.list_bucket_tree(self.bucket, prefix=self._key(prefix), recursive=False)
                if getattr(entry, "size", None) is not None
            ]
        except EntryNotFoundError:
            return []
        except HfHubHTTPError as error:
            raise OSError(f"Cannot list Hugging Face workspace snapshots (HTTP {error.response.status_code})") from None

    def download(self, files):
        """Retrieve persisted bytes independently of the container mount."""
        try:
            self.api.download_bucket_files(
                self.bucket,
                [(self._key(key), target) for key, target in files],
                raise_on_missing_files=True,
            )
        except EntryNotFoundError:
            raise FileNotFoundError("Hugging Face snapshot object is not visible") from None
        except (HfHubHTTPError, RuntimeError) as error:
            raise OSError(f"Cannot download Hugging Face workspace snapshots ({type(error).__name__})") from None

    def upload(self, files):
        """Publish a batch of immutable objects, or a single commit."""
        if not files:
            return
        try:
            self.api.batch_bucket_files(self.bucket, add=[(source, self._key(key)) for key, source in files])
        except (HfHubHTTPError, RuntimeError) as error:
            raise OSError(f"Cannot upload Hugging Face workspace snapshots ({type(error).__name__})") from None

    def verify(self, entries):
        """Validate Bucket objects in bounded batches on local disk."""
        for start in range(0, len(entries), 64):
            batch = entries[start : start + 64]
            with TemporaryDirectory(prefix="reme-bucket-verify-") as temporary:
                targets = [Path(temporary) / str(i) for i in range(len(batch))]
                self.download([(f"objects/{entry['object']}", target) for entry, target in zip(batch, targets)])
                for entry, target in zip(batch, targets):
                    verify_object(target, entry)

    def delete(self, keys):
        """Remove only objects the snapshot engine has found unreachable."""
        if keys:
            try:
                self.api.batch_bucket_files(self.bucket, delete=[self._key(key) for key in keys])
            except (HfHubHTTPError, RuntimeError) as error:
                raise OSError(f"Cannot prune Hugging Face workspace snapshots ({type(error).__name__})") from None
