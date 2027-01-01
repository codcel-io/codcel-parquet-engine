<!--
SPDX-FileCopyrightText: Copyright (c) 2026 Codcel
SPDX-License-Identifier: MIT OR Apache-2.0
-->

# Changelog

## 0.2.2 (unreleased)

### Fixed

- `SORT` and `UNIQUE` of a table's rows follow Excel: text is sorted whatever its case, and rows that are equal stay in
  the table's order. The database sorted them, with capitals first. A sort column that the rows do not have is `#VALUE!`.
- `INDEX` of a whole column (row 0) gives a column, and of a whole row (column 0) a row. Both were lists, which
  `TAKE`, `ROWS` and `HSTACK` read as one row and calculations with a range as a column.
- `MATCH`, `VLOOKUP`, `XLOOKUP` and `XMATCH` find the first of several rows that match, as in Excel. In a
  large table they could find any of them, and another one the next time. A search from last to first
  now always finds the last one.
- A column whose cells are all text is compared as text when the Parquet file marks it (field metadata
  `codcel.text`): the text `"7"` is not equal to the number 7, and totals leave it out, as in Excel.
- A cell whose formula fails is its error, such as `#DIV/0!`. `INDEX` and the lookups returned the
  name of the formula's function as text.
- The numbers and booleans in a column of text are returned as what they are and are part of its totals, when the
  Parquet file marks the column (field metadata `codcel.mixed`). They were text, and totals left them out.
- `HLOOKUP` in a table that does not start in column A returned a cell from another
  column.
- A number or a boolean in a column of text is returned as what it is, not as text,
  when it is marked (`typed_cell` in `codcel-table-engine`).
- `MATCH`, `VLOOKUP` and `LOOKUP` without an exact match give Excel's result in a range
  that is not sorted. They found the nearest value.
- `MATCH` along a row that goes on after the table's last column has blank cells there.
  It was an error.
- `HLOOKUP` without its last argument finds the nearest value, not the exact one.
- `MATCH` with match type 0 takes the wildcards `*` and `?` in text.
- `SUM`, `AVERAGE`, `MIN` and `MAX` of a table's text columns: 0, or `#DIV/0!` for
  `AVERAGE`. They were an error.
- `COUNTA` of a table's text columns leaves out blank cells.
- A blank (NULL) cell keeps its place in a row, is `Value::None` in every column
  type and sorts last in both directions. In a column of numbers it was dropped,
  which moved the cells after it.
- `UNIQUE` gives the first of each row in the table's order and ignores the case
  of text. The order was not fixed.
- Boolean columns are read.
- A lookup along a row with blank cells or booleans no longer panics.
- `XLOOKUP` and `XMATCH` find a blank cell for a blank lookup value
  (`BLANK_LOOKUP_VALUE`).
- `XLOOKUP` and `XMATCH` searching last to first give the last match, and "next
  larger" gives the nearest value. Along a row, the position is the cell's own.
- `XLOOKUP` along a row works for columns that do not start at `c1`.
- `XLOOKUP` and `XMATCH` along a row: "next smaller" and "next larger" were the
  wrong way round, and wildcards gave not found.
- `XLOOKUP` and `XMATCH` down a column find wildcards (match mode 2). They always
  gave not found.
- `XLOOKUP` and `XMATCH` with text for a column of numbers give not found, and
  boolean columns can be searched. Both were an error.
- `SUM`, `AVERAGE`, `MIN`, `MAX` and `COUNT` of a `FILTER` over several columns
  ignore boolean columns, and `COUNTA` counts cells, not rows.

### Added

- `totals_by_value`, with which `SUMIF`, `COUNTIF`, `AVERAGEIF`, `SUMIFS`, `COUNTIFS`, `AVERAGEIFS`,
  `MAXIFS` and `MINIFS` no longer read every cell of their columns.

## 0.2.1 - 2026-12-21

Requires `codcel-calculation-engine` 0.2.1 and `codcel-table-engine` 0.2.1.

### Changed

- Dependencies updated.

## 0.2.0 - 2026-12-13

Requires `codcel-calculation-engine` 0.2.0 and `codcel-table-engine` 0.2.0.

### Changed

- Table cells that call back into the model (`*P*` and `*F*`) share the
  request's caches through `Input::clone_sharing_caches`. Before, each
  callback started with empty caches and recalculated everything it used.
- Tables of up to 64 MB uncompressed are loaded into memory on first use and
  queried there, in their original row order.
  `CODCEL_PARQUET_MEMORY_MAX_BYTES` sets the limit in bytes; `0` turns it off.
- The INDEX, MATCH and VLOOKUP queries on a table held in memory are answered
  directly from its Arrow arrays, without DataFusion. A query whose answer could
  differ from the SQL's still runs as SQL.
- Table lookup errors have their Excel kind: a lookup that finds nothing is
  `#N/A`, and a position outside the table is `#REF!`.
- FILTER with no matching rows and no if_empty raises `#CALC!`, as the
  calculation engine does, instead of returning the error's text.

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
