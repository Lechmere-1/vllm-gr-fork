# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project

"""Request identity for the opt-in offline user-history KV cache."""

from __future__ import annotations

import sys
from array import array
from collections.abc import Iterable
from dataclasses import asdict, dataclass, fields
from hashlib import sha256
from typing import Literal

__all__ = ["UserKVRef", "history_token_digest"]

USER_KV_EXTRA_ARG = "user_kv"


@dataclass(frozen=True, slots=True)
class UserKVPrefillPlan:
    """Logical decision for one managed Beam session. Page ownership stays in the cache."""

    operation: Literal["populate", "reuse"]
    cached_tokens: int
    # The immutable source identity survives page recycling and resets.
    # (history serial, original prompt length, directory epoch)
    repeat_source: tuple[int, int, int] | None = None

    def __post_init__(self) -> None:
        if self.operation not in ("populate", "reuse"):
            raise ValueError("Invalid user KV operation")
        if type(self.cached_tokens) is not int or self.cached_tokens < 0:
            raise ValueError("Expected a nonnegative integer for user KV cached tokens")
        source = self.repeat_source
        if self.repeat != (source is not None):
            raise ValueError("Inconsistent user KV repeat source")
        if source is not None and (
            type(source) is not tuple
            or len(source) != 3
            or any(type(value) is not int for value in source)
            or source[0] <= 0
            or source[1] < self.cached_tokens
            or source[2] < 0
        ):
            raise ValueError("Invalid user KV repeat source")

    @property
    def repeat(self) -> bool:
        return self.operation == "populate" and self.cached_tokens > 0

    @property
    def needs_staging(self) -> bool:
        return self.operation == "populate" and self.cached_tokens == 0


def history_token_digest(token_ids: Iterable[int]) -> str:
    """Hash the actual history as a sequence of little-endian int64 tokens."""
    encoded = array("q", token_ids)
    if sys.byteorder != "little":
        encoded.byteswap()
    return sha256(encoded).hexdigest()


@dataclass(frozen=True, slots=True)
class UserKVRef:
    """Identify one immutable, token-aligned history in a trusted namespace."""

    uid: str
    history_version: str
    history_length: int
    history_digest: str
    operation: Literal["populate", "reuse"]

    def __post_init__(self) -> None:
        for name in ("uid", "history_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"user_kv.{name} must be a nonempty string")
        if type(self.history_length) is not int or self.history_length < 1:
            raise ValueError("user_kv.history_length must be a positive integer")
        if (
            not isinstance(self.history_digest, str)
            or len(self.history_digest) != 64
            or any(char not in "0123456789abcdef" for char in self.history_digest)
        ):
            raise ValueError("user_kv.history_digest must be a lowercase SHA-256 hex digest")
        if self.operation not in ("populate", "reuse"):
            raise ValueError("user_kv.operation must be populate or reuse")

    def to_wire(self) -> dict[str, str | int]:
        return asdict(self)

    @classmethod
    def from_wire(cls, value: object) -> UserKVRef:
        if not isinstance(value, dict) or value.keys() != {item.name for item in fields(cls)}:
            raise ValueError("user_kv must contain exactly the UserKVRef fields")
        return cls(**value)
