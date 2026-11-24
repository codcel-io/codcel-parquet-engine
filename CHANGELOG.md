<!--
SPDX-FileCopyrightText: Copyright (c) 2026 Codcel
SPDX-License-Identifier: MIT OR Apache-2.0
-->

# Changelog

## 0.1.11 (unreleased)

Requires `codcel-calculation-engine` 0.1.11.

### Changed

- Table cells that call back into the model (`*P*` and `*F*`) share the
  request's caches through `Input::clone_sharing_caches`. Before, each
  callback started with empty caches and recalculated everything it used.
- Tables of up to 64 MB uncompressed are loaded into memory on first use and
  queried there, in their original row order.
  `CODCEL_PARQUET_MEMORY_MAX_BYTES` sets the limit in bytes; `0` turns it off.

### Added

- The `profile` module: SQL query, cache-hit and execution-time counters,
  enabled by `CODCEL_PROFILE`.

## 0.1.10 

Requires `codcel-calculation-engine` 0.1.10 and `codcel-table-engine` 0.1.10.

### Changed

- **The crate denies `clippy::unwrap_used`, `clippy::expect_used` and
  `clippy::panic`**, and production code contains none of them.
- SQL identifier validation no longer goes through a lazily compiled regex.
  Accepted identifiers are unchanged: `^[a-zA-Z_][a-zA-Z0-9_]*$`.
