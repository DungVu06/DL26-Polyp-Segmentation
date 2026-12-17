from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import is_zipfile

from filelock import FileLock


def ensure_drive_checkpoint(checkpoint: Path, drive_id: str) -> Path:
    """Reuse a local checkpoint or download it from Drive before publishing it."""
    if checkpoint.is_file():
        return checkpoint

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(f"{checkpoint}.lock"):
        if checkpoint.is_file():
            return checkpoint
        try:
            import gdown
        except ImportError as error:
            raise RuntimeError("Thiếu gdown. Cài các thư viện trong requirements.txt rồi chạy lại.") from error

        with TemporaryDirectory(prefix=".download-", dir=checkpoint.parent) as staging:
            partial = Path(staging) / checkpoint.name
            try:
                downloaded = gdown.download(id=drive_id, output=str(partial),
                                            use_cookies=False, timeout=45, retries=2)
            except Exception as error:
                raise RuntimeError(f"Không tải được {checkpoint} từ Google Drive. Kiểm tra kết nối và quyền tải file.") from error
            if not downloaded or not is_zipfile(partial):
                raise RuntimeError(f"Google Drive chưa trả về checkpoint hợp lệ cho {checkpoint}.")
            partial.replace(checkpoint)
    return checkpoint
