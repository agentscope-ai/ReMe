"""Classified file errors without transport or storage dependencies."""


class FileSystemError(Exception):
    def __init__(self, code: str, message: str, **details):
        super().__init__(message)
        self.code, self.message, self.details = code, message, details

    def as_dict(self) -> dict:
        from .file_path import RemePath

        def encode(value):
            if isinstance(value, RemePath):
                return str(value)
            if isinstance(value, dict):
                return {key: encode(item) for key, item in value.items()}
            if isinstance(value, (list, tuple)):
                return [encode(item) for item in value]
            return value

        return {"code": self.code, "message": self.message, "details": encode(self.details)}


class UnsupportedFileType(FileSystemError):
    """A no-follow check identified a symlink or special file. Publicly still invalid_path."""
