# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-GR project
"""Reloadable constraint tables with lazy retirement and optional leases."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from threading import RLock
from typing import Any

INITIAL_CONSTRAINT_VERSION = "__initial__"


class VersionedConstraintTable:
    """Default accesses use the latest table; leases pin a version for execution.

    A replacement is prepared before publication. Retention starts when reload
    replaces a version; expired tables are released once their leases drain.
    """

    def __init__(
        self,
        table: Any,
        *,
        loader: Callable[[str], Any],
        retention_seconds: float = 60,
        before_release: Callable[[], None] | None = None,
        before_publish: Callable[[Any], None] | None = None,
        validate_activation: Callable[[tuple[Any, ...]], None] | None = None,
    ) -> None:
        if not math.isfinite(retention_seconds) or retention_seconds < 0:
            raise ValueError("Trie retention_seconds must be finite and non-negative")
        self.version = INITIAL_CONSTRAINT_VERSION
        # Each backend owns its CPU table and, when applicable, device buffers.
        self.tables = {self.version: table}
        self.retention_seconds = retention_seconds
        self._loader = loader
        self._before_release = before_release
        self._before_publish = before_publish
        self._validate_activation = validate_activation
        self._retired_at: dict[str, float] = {}
        self._leases: dict[str, int] = {}
        self._lock = RLock()

    @property
    def current(self) -> Any:
        """The live backend for the selected version."""
        return self.get()

    def get(self, version: str | None = None) -> Any:
        with self._lock:
            self._collect_expired()
            key = self.version if version is None else version
            return self.tables[key]

    def acquire(self) -> tuple[str, Any]:
        """Lease the current backend until its execution owner has drained."""
        with self._lock:
            backend = self.get()
            version = self.version
            self._leases[version] = self._leases.get(version, 0) + 1
            return version, backend

    def release(self, version: str) -> None:
        """Release a lease after its last device consumer has finished."""
        with self._lock:
            count = self._leases.get(version, 0)
            if count == 0:
                raise RuntimeError(f"Trie version {version!r} has no active lease")
            if count == 1:
                del self._leases[version]
            else:
                self._leases[version] = count - 1
            self._collect_expired()

    def reload(self, path: str, version: str) -> Any:
        with self._lock:
            return self._reload(path, version)

    def _reload(self, path: str, version: str) -> Any:
        self._collect_expired()
        if not version.strip() or version == INITIAL_CONSTRAINT_VERSION:
            raise ValueError("Invalid or reserved Trie version")
        candidate = self._loader(path)
        try:
            current = self.get()
            if candidate.info.table_metadata.trie_count != current.info.table_metadata.trie_count:
                raise ValueError("Online Trie reload cannot change the loaded Trie count")
            if getattr(candidate, "vocab_slice", None) != getattr(current, "vocab_slice", None):
                raise ValueError("Online Trie reload cannot change the model vocabulary projection")
            if version in self.tables:
                retained = self.tables[version]
                if (
                    retained.info.table_metadata.artifact_digest
                    != candidate.info.table_metadata.artifact_digest
                ):
                    raise ValueError("A Trie version cannot be reused for different contents")
            elif self._before_publish is not None:
                self._before_publish(candidate)
        except Exception:
            candidate.close()
            raise
        retained_version = version in self.tables
        if retained_version:
            candidate.close()
            candidate = self.tables[version]
        if version != self.version:
            # Unlike one-time preparation, capacity depends on what is resident
            # at each switch. Drop the duplicate before checking a rollback.
            if self._validate_activation is not None:
                leased = tuple(self.tables[v] for v in self._leases if v != version)
                try:
                    self._validate_activation((candidate, *leased))
                except Exception:
                    if not retained_version:
                        candidate.close()
                    raise
            self._retired_at[self.version] = time.monotonic()
            self.tables[version] = candidate
            self.version = version
            self._retired_at.pop(version, None)
        self._collect_expired()
        return candidate

    def _collect_expired(self) -> None:
        now = time.monotonic()
        expired = [
            version
            for version, retired in self._retired_at.items()
            if version != self.version
            and now - retired >= self.retention_seconds
            and version not in self._leases
        ]
        if expired and self._before_release is not None:
            self._before_release()
        for version in expired:
            self.tables.pop(version).close()
            del self._retired_at[version]

    def close(self) -> None:
        with self._lock:
            values = list(self.tables.values())
            if values and self._before_release is not None:
                self._before_release()
            for table in values:
                table.close()
            self.tables.clear()
            self._retired_at.clear()
            self._leases.clear()


def current_backend(owner: Any) -> Any:
    """Return the live backend behind a versioned handle, or ``owner`` itself."""
    return owner.current if isinstance(owner, VersionedConstraintTable) else owner
