"""Field-level encryption for transcripts.

What a person with dementia says in a private conversation is health
information. Transcripts are encrypted before they reach MongoDB, so a database
dump or backup alone does not reveal them. Derived features (word counts, pause
ratios) stay in plaintext so they can still be aggregated.
"""

from __future__ import annotations

from pathlib import Path

from bson.binary import Binary
from cryptography.fernet import Fernet, InvalidToken


class FieldCipher:
    def __init__(self, key: bytes | str):
        self._fernet = Fernet(key)

    @classmethod
    def from_settings(cls, field_key: str, key_file: str) -> "FieldCipher":
        if field_key:
            return cls(field_key)
        path = Path(key_file)
        if not path.exists():
            path.write_bytes(Fernet.generate_key())
        return cls(path.read_bytes().strip())

    def encrypt(self, text: str) -> Binary:
        return Binary(self._fernet.encrypt(text.encode("utf-8")))

    def decrypt(self, blob: bytes | None) -> str:
        if blob is None:
            return ""
        try:
            return self._fernet.decrypt(bytes(blob)).decode("utf-8")
        except InvalidToken:
            return "[unreadable: encrypted with a different key]"
