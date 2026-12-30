// SPDX-FileCopyrightText: Copyright (c) 2026 Codcel
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// This file is part of Codcel (https://codcel.io).
// See LICENSE-MIT and LICENSE-APACHE in the project root.

//! Answers the simple lookup queries this crate sends against a table held in memory, without
//! DataFusion.
//!
//! A lookup sends a new SQL statement for every value it looks up, and DataFusion parses, plans,
//! optimises and runs each one: far more work than finding one row among a few thousand. For a
//! table read into memory (see `sql_cache::register_table`) the queries of INDEX, MATCH and
//! VLOOKUP are answered here instead, from the same Arrow arrays, as the same record batches the
//! SQL would return, so everything after the query is unchanged.
//!
//! A query is answered here only when its answer is certain to be the SQL's. Otherwise
//! [`MemoryTable::answer`] returns `None` and the SQL runs as before: a column of a type not
//! handled here, more than one row that the SQL could return (equal keys that the `ORDER BY`
//! does not separate), a NULL where the SQL's ordering would matter, integers too large to
//! compare exactly as `f64`, and so on.
//!
//! - `CODCEL_PARQUET_FAST_LOOKUP=0` turns this off.
//! - `CODCEL_PARQUET_VERIFY_FAST_LOOKUP=1` also runs the SQL for every query answered here and
//!   panics if the answers differ (for regression runs).

use codcel_calculation_engine::lookup_and_reference::lookup_match::{
    approximate_order, approximate_position,
};
use codcel_calculation_engine::value::Value;
use codcel_table_engine::row_match::typed_value;
use datafusion::arrow::array::{
    Array, ArrayRef, Float64Array, Int16Array, Int32Array, Int64Array, Int8Array, LargeStringArray,
    StringArray, StringViewArray, UInt16Array, UInt32Array, UInt64Array, UInt8Array,
};
use datafusion::arrow::compute::concat_batches;
use datafusion::arrow::datatypes::SchemaRef;
use datafusion::arrow::record_batch::RecordBatch;
use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Integers up to this size convert to `f64` exactly, so comparing them as `f64` gives the same
/// answer as comparing them as integers, which is what the SQL does with an integer literal.
const MAX_EXACT_INTEGER: f64 = 9_007_199_254_740_992.0; // 2^53

/// Whether queries are answered here (`CODCEL_PARQUET_FAST_LOOKUP`, on unless `0`).
pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("CODCEL_PARQUET_FAST_LOOKUP").map_or(true, |v| v.trim() != "0")
    })
}

/// Whether every answer given here is checked against the SQL
/// (`CODCEL_PARQUET_VERIFY_FAST_LOOKUP=1`).
pub(crate) fn verify() -> bool {
    static VERIFY: OnceLock<bool> = OnceLock::new();
    *VERIFY.get_or_init(|| {
        std::env::var("CODCEL_PARQUET_VERIFY_FAST_LOOKUP").is_ok_and(|v| v.trim() == "1")
    })
}

/// The value a query compares a column with, as the SQL literal would hold it.
#[derive(Debug, Clone)]
pub(crate) enum Literal {
    /// A numeric literal.
    Number { value: f64 },
    /// A string literal (already upper-cased when the column is compared with `UPPER(..)`).
    Text(String),
}

impl Literal {
    /// The literal the SQL builds from `text` for a numeric column, if it is one this module
    /// compares exactly as the SQL does: digits, a sign, a decimal point and an exponent only
    /// (so not `inf` or `NaN`, which the SQL would read as column names), and finite.
    pub(crate) fn number(text: &str) -> Option<Literal> {
        if text.is_empty()
            || !text
                .bytes()
                .all(|b| b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'+' | b'e' | b'E'))
        {
            return None;
        }
        let value: f64 = text.parse().ok()?;
        // Beyond 2^53 the text and the f64 may differ; a negative zero is read by the SQL as
        // the integer 0 or as -0.0 depending on how it is written.
        if !value.is_finite()
            || value.abs() >= MAX_EXACT_INTEGER
            || (value == 0.0 && value.is_sign_negative())
        {
            return None;
        }
        Some(Literal::Number { value })
    }
}

/// The comparison a nearest-match query filters rows with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Bound {
    /// `key <= literal`
    AtMost,
    /// `key >= literal`
    AtLeast,
}

/// A query this module can answer, as the SQL text it stands for.
#[derive(Debug, Clone)]
pub(crate) enum FastQuery<'a> {
    /// `SELECT {columns} FROM t`
    All { columns: &'a str },
    /// `SELECT {columns} FROM t LIMIT 1`
    First { columns: &'a str },
    /// `SELECT {columns} FROM t WHERE c0 = {id} LIMIT 1`
    ById { columns: &'a str, id: i64 },
    /// `SELECT {columns} FROM t WHERE [UPPER(]{key}[)] = {literal} ORDER BY c0 ASC LIMIT 1`
    Equal {
        columns: &'a str,
        key: &'a str,
        upper: bool,
        literal: Literal,
    },
    /// `SELECT {columns} FROM t WHERE [UPPER(]{key}[)] <=|>= {literal}
    ///  ORDER BY {order} DESC|ASC [, c0 DESC|ASC] LIMIT 1`
    Nearest {
        columns: &'a str,
        key: &'a str,
        upper: bool,
        literal: Literal,
        bound: Bound,
        order: &'a str,
        descending: bool,
        /// Whether the SQL breaks ties on `order` by `c0`, in the same direction.
        by_id: bool,
    },
}

/// A column's values in the form a query compares them in. `None` is SQL NULL.
enum Keys {
    Numbers(Vec<Option<f64>>),
    Texts(Vec<Option<String>>),
}

/// Where the row with a given `c0` is.
enum RowOfId {
    /// `c0` counts up by one from `first` (the usual case: `c0` is the row number).
    Contiguous {
        first: i64,
        rows: usize,
    },
    Map(HashMap<i64, usize>),
}

impl RowOfId {
    fn get(&self, id: i64) -> Option<usize> {
        match self {
            RowOfId::Contiguous { first, rows } => {
                let row = usize::try_from(id.checked_sub(*first)?).ok()?;
                (row < *rows).then_some(row)
            }
            RowOfId::Map(rows) => rows.get(&id).copied(),
        }
    }
}

/// Keys by (column position, upper-cased).
type KeyCache = HashMap<(usize, bool), Option<Arc<Keys>>>;

/// A table read into memory: all its rows, in their order in the files, in one record batch.
pub(crate) struct MemoryTable {
    batch: RecordBatch,
    /// The position of each column, by name.
    column_of_name: HashMap<String, usize>,
    /// The projections asked for so far, by the comma-separated column list.
    projections: Mutex<HashMap<String, Option<RecordBatch>>>,
    /// The position of the row with each `c0`, when every `c0` is a distinct non-NULL integer.
    row_of_id: Option<RowOfId>,
    /// Comparable keys per (column position, upper-cased), built when first needed. `None`
    /// when the column's type is not one compared here.
    keys: Mutex<KeyCache>,
}

impl MemoryTable {
    /// Keeps `batches` (the rows of the table, in order) for answering queries.
    pub(crate) fn new(schema: &SchemaRef, batches: &[RecordBatch]) -> Option<MemoryTable> {
        let batch = concat_batches(schema, batches).ok()?;
        let row_of_id = batch
            .schema()
            .index_of("c0")
            .ok()
            .and_then(|index| ids(batch.column(index).as_ref()));
        let column_of_name = batch
            .schema()
            .fields()
            .iter()
            .enumerate()
            .map(|(index, field)| (field.name().clone(), index))
            .collect();
        Some(MemoryTable {
            batch,
            column_of_name,
            projections: Mutex::new(HashMap::new()),
            row_of_id,
            keys: Mutex::new(HashMap::new()),
        })
    }

    /// The record batches the SQL `query` stands for returns, or `None` if this module cannot
    /// be certain of them.
    pub(crate) fn answer(&self, query: &FastQuery<'_>) -> Option<Vec<RecordBatch>> {
        match query {
            FastQuery::All { columns } => {
                let projected = self.project(columns)?;
                Some(vec![projected])
            }
            FastQuery::First { columns } => {
                if self.batch.num_rows() == 0 {
                    return None;
                }
                self.rows(columns, Some(0))
            }
            FastQuery::ById { columns, id } => {
                let row = self.row_of_id.as_ref()?.get(*id);
                self.rows(columns, row)
            }
            FastQuery::Equal {
                columns,
                key,
                upper,
                literal,
            } => {
                let keys = self.keys(key, *upper)?;
                // Whether the rows are in the order of `c0`, so the first that matches is the one.
                let in_order = matches!(self.row_of_id, Some(RowOfId::Contiguous { .. }));
                let mut found: Option<usize> = None;
                for row in 0..self.batch.num_rows() {
                    if compare(&keys, row, literal)? == Some(Ordering::Equal) {
                        if found.is_some() {
                            // Several rows match, and which has the lowest `c0` is not known here.
                            return None;
                        }
                        found = Some(row);
                        if in_order {
                            break;
                        }
                    }
                }
                self.rows(columns, found)
            }
            FastQuery::Nearest {
                columns,
                key,
                upper,
                literal,
                bound,
                order,
                descending,
                by_id,
            } => {
                let keys = self.keys(key, *upper)?;
                let order_keys = self.keys(order, false)?;
                let ids = if *by_id {
                    Some(self.keys("c0", false)?)
                } else {
                    None
                };
                let mut best: Option<usize> = None;
                let mut tied = false;
                for row in 0..self.batch.num_rows() {
                    // A NULL key (`None`) is never admitted by the SQL comparison.
                    let admitted = match (compare(&keys, row, literal)?, bound) {
                        (None, _) => false,
                        (Some(ordering), Bound::AtMost) => ordering != Ordering::Greater,
                        (Some(ordering), Bound::AtLeast) => ordering != Ordering::Less,
                    };
                    if !admitted {
                        continue;
                    }
                    if is_null(&order_keys, row) {
                        // NULLs sort first in DESC and last in ASC: leave it to the SQL.
                        return None;
                    }
                    let Some(current) = best else {
                        best = Some(row);
                        continue;
                    };
                    let mut ordering = order_cmp(&order_keys, row, current)?;
                    if ordering == Ordering::Equal {
                        if let Some(ids) = &ids {
                            ordering = order_cmp(ids, row, current)?;
                        }
                    }
                    if *descending {
                        ordering = ordering.reverse();
                    }
                    match ordering {
                        Ordering::Less => {
                            best = Some(row);
                            tied = false;
                        }
                        Ordering::Equal => tied = true,
                        Ordering::Greater => {}
                    }
                }
                if tied {
                    // Rows the ORDER BY does not separate: the SQL may return any of them.
                    return None;
                }
                self.rows(columns, best)
            }
        }
    }

    /// The index of the row that an approximate lookup of `lookup_value` finds in `column`: see
    /// [`approximate_row`].
    pub(crate) fn approximate(
        &self,
        column: &str,
        lookup_value: &Value,
        descending: bool,
    ) -> Option<Option<usize>> {
        let keys = self.keys(column, false)?;
        Some(approximate_row(&keys, lookup_value, descending))
    }

    /// The columns named in `columns` (comma-separated), or `None` if one does not exist.
    fn project(&self, columns: &str) -> Option<RecordBatch> {
        let mut projections = self
            .projections
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(projected) = projections.get(columns) {
            return projected.clone();
        }
        let projected = columns
            .split(',')
            .map(|column| self.column_of_name.get(column.trim()).copied())
            .collect::<Option<Vec<usize>>>()
            .and_then(|indices| self.batch.project(&indices).ok());
        projections.insert(columns.to_string(), projected.clone());
        projected
    }

    /// The columns `columns` of row `row`, or no rows when `row` is `None`.
    fn rows(&self, columns: &str, row: Option<usize>) -> Option<Vec<RecordBatch>> {
        let projected = self.project(columns)?;
        Some(match row {
            Some(row) => vec![projected.slice(row, 1)],
            None => vec![],
        })
    }

    /// The keys of column `column`, upper-cased if `upper`, or `None` if it is not a column
    /// compared here.
    fn keys(&self, column: &str, upper: bool) -> Option<Arc<Keys>> {
        let index = *self.column_of_name.get(column)?;
        let mut cache = self
            .keys
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        cache
            .entry((index, upper))
            .or_insert_with(|| build_keys(self.batch.column(index), upper).map(Arc::new))
            .clone()
    }
}

/// The index of the row that an approximate MATCH, VLOOKUP or LOOKUP finds among `keys`, which need
/// not be sorted: match type 1, or -1 when `descending`. Text that reads as a number is one, as a
/// column with numbers and text stores its numbers as text.
fn approximate_row(keys: &Keys, lookup_value: &Value, descending: bool) -> Option<usize> {
    let cell = |row: usize| match keys {
        Keys::Numbers(values) => values[row].map(Value::F64),
        Keys::Texts(values) => values[row]
            .as_ref()
            .filter(|text| !text.is_empty())
            .map(|text| typed_value(text, ".")),
    };
    let rows = match keys {
        Keys::Numbers(values) => values.len(),
        Keys::Texts(values) => values.len(),
    };
    approximate_position(rows, rows, descending, |row| {
        approximate_order(&cell(row)?, lookup_value)
    })
}

/// [`approximate_row`] in the only column of `batches`. `None` for a type not compared here.
pub(crate) fn approximate_row_in(
    batches: &[RecordBatch],
    lookup_value: &Value,
    descending: bool,
) -> Option<Option<usize>> {
    let columns = joined_columns(batches)?;
    let keys = build_keys(columns.first()?, false)?;
    Some(approximate_row(&keys, lookup_value, descending))
}

/// The positions of the rows by `c0`, when every `c0` is a distinct non-NULL integer.
fn ids(column: &dyn Array) -> Option<RowOfId> {
    if column.null_count() > 0 {
        return None;
    }
    let values: Vec<i64> = if let Some(a) = column.as_any().downcast_ref::<Int64Array>() {
        a.values().to_vec()
    } else if let Some(a) = column.as_any().downcast_ref::<Int32Array>() {
        a.values().iter().map(|v| i64::from(*v)).collect()
    } else {
        let a = column.as_any().downcast_ref::<UInt32Array>()?;
        a.values().iter().map(|v| i64::from(*v)).collect()
    };
    if let Some(&first) = values.first() {
        if values.iter().enumerate().all(|(row, id)| {
            i64::try_from(row).ok().and_then(|r| first.checked_add(r)) == Some(*id)
        }) {
            return Some(RowOfId::Contiguous {
                first,
                rows: values.len(),
            });
        }
    }
    let mut rows = HashMap::with_capacity(values.len());
    for (row, id) in values.into_iter().enumerate() {
        if rows.insert(id, row).is_some() {
            return None;
        }
    }
    Some(RowOfId::Map(rows))
}

fn numbers<T, F>(array: &ArrayRef, convert: F) -> Option<Keys>
where
    T: Array + 'static,
    F: Fn(&T, usize) -> Option<f64>,
{
    let typed = array.as_any().downcast_ref::<T>()?;
    let mut keys = Vec::with_capacity(typed.len());
    for row in 0..typed.len() {
        if typed.is_null(row) {
            keys.push(None);
        } else {
            keys.push(Some(convert(typed, row)?));
        }
    }
    Some(Keys::Numbers(keys))
}

/// An integer as `f64`, if it converts exactly.
fn exact(value: f64) -> Option<f64> {
    (value.abs() < MAX_EXACT_INTEGER).then_some(value)
}

fn texts<'a>(
    len: usize,
    is_null: impl Fn(usize) -> bool,
    value: impl Fn(usize) -> &'a str,
    upper: bool,
) -> Keys {
    Keys::Texts(
        (0..len)
            .map(|row| {
                if is_null(row) {
                    None
                } else if upper {
                    Some(value(row).to_uppercase())
                } else {
                    Some(value(row).to_string())
                }
            })
            .collect(),
    )
}

/// The keys of `array`, or `None` for a type not compared here. Numbers are compared as `f64`
/// with `total_cmp`, -0.0 read as 0.0 (DataFusion filters treat them as equal); integers only
/// when they convert exactly.
/// Upper-casing applies to text only (the SQL applies `UPPER` to text columns only).
fn build_keys(array: &ArrayRef, upper: bool) -> Option<Keys> {
    if let Some(a) = array.as_any().downcast_ref::<StringViewArray>() {
        return Some(texts(a.len(), |r| a.is_null(r), |r| a.value(r), upper));
    }
    if let Some(a) = array.as_any().downcast_ref::<StringArray>() {
        return Some(texts(a.len(), |r| a.is_null(r), |r| a.value(r), upper));
    }
    if let Some(a) = array.as_any().downcast_ref::<LargeStringArray>() {
        return Some(texts(a.len(), |r| a.is_null(r), |r| a.value(r), upper));
    }
    if upper {
        return None;
    }
    // `+ 0.0` reads -0.0 as 0.0: DataFusion compares the two as equal.
    numbers::<Float64Array, _>(array, |a, r| Some(a.value(r) + 0.0))
        .or_else(|| numbers::<Int64Array, _>(array, |a, r| exact(a.value(r) as f64)))
        .or_else(|| numbers::<Int32Array, _>(array, |a, r| Some(f64::from(a.value(r)))))
        .or_else(|| numbers::<Int16Array, _>(array, |a, r| Some(f64::from(a.value(r)))))
        .or_else(|| numbers::<Int8Array, _>(array, |a, r| Some(f64::from(a.value(r)))))
        .or_else(|| numbers::<UInt64Array, _>(array, |a, r| exact(a.value(r) as f64)))
        .or_else(|| numbers::<UInt32Array, _>(array, |a, r| Some(f64::from(a.value(r)))))
        .or_else(|| numbers::<UInt16Array, _>(array, |a, r| Some(f64::from(a.value(r)))))
        .or_else(|| numbers::<UInt8Array, _>(array, |a, r| Some(f64::from(a.value(r)))))
}

fn is_null(keys: &Keys, row: usize) -> bool {
    match keys {
        Keys::Numbers(values) => values[row].is_none(),
        Keys::Texts(values) => values[row].is_none(),
    }
}

/// How the key of `row` compares with `literal`: `Some(None)` when the key is NULL (which no
/// SQL comparison admits), or `None` when the key and the literal are of different kinds.
fn compare(keys: &Keys, row: usize, literal: &Literal) -> Option<Option<Ordering>> {
    match (keys, literal) {
        (Keys::Numbers(values), Literal::Number { value }) => {
            Some(values[row].map(|key| key.total_cmp(value)))
        }
        (Keys::Texts(values), Literal::Text(text)) => Some(
            values[row]
                .as_ref()
                .map(|key| key.as_str().cmp(text.as_str())),
        ),
        _ => None,
    }
}

/// How the (non-NULL) keys of rows `a` and `b` order.
fn order_cmp(keys: &Keys, a: usize, b: usize) -> Option<Ordering> {
    match keys {
        Keys::Numbers(values) => Some(values[a]?.total_cmp(&values[b]?)),
        Keys::Texts(values) => Some(values[a].as_ref()?.cmp(values[b].as_ref()?)),
    }
}

/// The columns of `batches`, each as one array, or `None` if they cannot be joined.
fn joined_columns(batches: &[RecordBatch]) -> Option<Vec<ArrayRef>> {
    let first = batches.first()?;
    (0..first.num_columns())
        .map(|index| {
            let arrays: Vec<&dyn Array> =
                batches.iter().map(|b| b.column(index).as_ref()).collect();
            datafusion::arrow::compute::concat(&arrays).ok()
        })
        .collect()
}

/// Whether two query answers hold the same rows: the same values, in the same order. How the
/// rows are split into batches does not matter to the readers of an answer.
fn same_rows(a: &[RecordBatch], b: &[RecordBatch]) -> bool {
    let rows = |batches: &[RecordBatch]| batches.iter().map(RecordBatch::num_rows).sum::<usize>();
    if rows(a) != rows(b) {
        return false;
    }
    if rows(a) == 0 {
        return true;
    }
    let (Some(a), Some(b)) = (
        joined_columns(
            &a.iter()
                .filter(|x| x.num_rows() > 0)
                .cloned()
                .collect::<Vec<_>>(),
        ),
        joined_columns(
            &b.iter()
                .filter(|x| x.num_rows() > 0)
                .cloned()
                .collect::<Vec<_>>(),
        ),
    ) else {
        return false;
    };
    a.len() == b.len() && a.iter().zip(&b).all(|(x, y)| x.as_ref() == y.as_ref())
}

/// With `CODCEL_PARQUET_VERIFY_FAST_LOOKUP=1`: panics unless `answer`, given without SQL for
/// `sql_query`, holds the same rows as the SQL's `expected`.
pub(crate) fn check(
    sql_query: &str,
    query: &FastQuery<'_>,
    answer: &[RecordBatch],
    expected: &Result<Option<Arc<Vec<RecordBatch>>>, Box<dyn std::error::Error + Send + Sync>>,
) {
    let same = match expected {
        Ok(Some(batches)) => same_rows(answer, batches),
        _ => false,
    };
    assert!(
        same,
        "codcel-parquet-engine fast lookup differs from SQL\n  sql: {sql_query}\n  query: {query:?}\n  fast: {answer:?}\n  sql result: {expected:?}"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use datafusion::arrow::array::StringViewArray;
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::datasource::MemTable;
    use datafusion::prelude::SessionContext;

    /// Every answer given without SQL must hold the rows the SQL returns. Builds the table both
    /// ways and compares them over many queries, including the awkward cases: duplicates,
    /// NULLs, ties, mixed case, non-ASCII text, negative, fractional and large numbers.
    #[tokio::test(flavor = "multi_thread", worker_threads = 4)]
    async fn fast_answers_match_sql() {
        let texts: Vec<Option<&str>> = vec![
            Some("apple"),
            Some("Apple"),
            Some("banana"),
            None,
            Some("cherry"),
            Some("éclair"),
            Some("Zebra"),
            Some("banana"),
            Some("a"),
            Some(""),
            Some("straße"),
            Some("10"),
        ];
        let n = texts.len();
        let floats: Vec<Option<f64>> = vec![
            Some(1.5),
            Some(-2.0),
            Some(0.0),
            Some(-0.0),
            Some(3.25),
            None,
            Some(1.5),
            Some(100.0),
            Some(7.0),
            Some(-50.5),
            Some(2.0),
            Some(9.0),
        ];
        let ints: Vec<Option<i64>> = vec![
            Some(5),
            Some(3),
            Some(5),
            Some(-1),
            Some(0),
            Some(8),
            Some(9_007_199_254_740_993),
            Some(2),
            None,
            Some(4),
            Some(6),
            Some(7),
        ];
        let sorted: Vec<Option<f64>> = (0..n).map(|i| Some(i as f64 * 10.0)).collect();
        let small_ints: Vec<Option<i64>> = (0..n).map(|i| Some((i as i64 % 4) * 3)).collect();
        let utf8: Vec<Option<&str>> = texts.iter().map(|t| t.map(|_| "x")).collect();
        let schema = Arc::new(Schema::new(vec![
            Field::new("c0", DataType::Int64, false),
            Field::new("c1", DataType::Utf8View, true),
            Field::new("c2", DataType::Float64, true),
            Field::new("c3", DataType::Int64, true),
            Field::new("c4", DataType::Float64, true),
            Field::new("c5", DataType::Int64, true),
            Field::new("c6", DataType::Utf8, true),
        ]));
        let columns: Vec<ArrayRef> = vec![
            Arc::new(Int64Array::from((1..=n as i64).collect::<Vec<_>>())),
            Arc::new(StringViewArray::from(texts.clone())),
            Arc::new(Float64Array::from(floats)),
            Arc::new(Int64Array::from(ints)),
            Arc::new(Float64Array::from(sorted)),
            Arc::new(Int64Array::from(small_ints)),
            Arc::new(StringArray::from(utf8)),
        ];
        let batch = RecordBatch::try_new(schema.clone(), columns).unwrap();
        // Two batches, as a table read from files may be.
        let batches = vec![batch.slice(0, 5), batch.slice(5, n - 5)];
        let memory = MemoryTable::new(&schema, &batches).unwrap();
        let ctx = SessionContext::new();
        let table = MemTable::try_new(schema.clone(), vec![batches]).unwrap();
        ctx.register_table("t", Arc::new(table)).unwrap();

        let text_values = [
            "apple", "APPLE", "banana", "b", "cherry", "ÉCLAIR", "zzz", "", "0", "10", "STRASSE",
            "straße", "a",
        ];
        let number_values = [
            "1.5",
            "-2",
            "0",
            "-0",
            "3",
            "100",
            "1000",
            "-1000",
            "5",
            "7",
            "2.0",
            "1e1",
            "-50.5",
            "9007199254740993",
            "nan",
            "inf",
            "-0.0",
            "0.0",
            "1.50",
            "+3",
        ];

        let mut queries: Vec<(String, FastQuery<'static>)> = Vec::new();
        for columns in ["c0", "c1", "c2", "c4", "c2,c3", "c9"] {
            queries.push((
                format!("SELECT {columns} FROM t"),
                FastQuery::All { columns },
            ));
            queries.push((
                format!("SELECT {columns} FROM t LIMIT 1"),
                FastQuery::First { columns },
            ));
            for id in [-1_i64, 0, 1, 5, 12, 13] {
                queries.push((
                    format!("SELECT {columns} FROM t WHERE c0 = {id} LIMIT 1"),
                    FastQuery::ById { columns, id },
                ));
            }
        }
        let keys: [(&'static str, bool); 6] = [
            ("c1", true),
            ("c6", true),
            ("c2", false),
            ("c3", false),
            ("c4", false),
            ("c5", false),
        ];
        for (key, text) in keys {
            let values: &[&str] = if text { &text_values } else { &number_values };
            for value in values {
                let (literal, key_sql, value_sql) = if text {
                    let upper = value.to_uppercase();
                    (
                        Some(Literal::Text(upper.clone())),
                        format!("UPPER({key})"),
                        format!("'{}'", upper.replace('\'', "''")),
                    )
                } else {
                    (Literal::number(value), key.to_string(), value.to_string())
                };
                // MATCH sorts numbers with -0.0 read as 0.0, as `ParquetTable::order_key` does.
                let order_key = if text {
                    key.to_string()
                } else {
                    format!("CASE WHEN {key} = 0 THEN 0 ELSE {key} END")
                };
                let Some(literal) = literal else {
                    continue;
                };
                for columns in ["c0", "c1", "c4"] {
                    queries.push((
                        format!("SELECT {columns} FROM t WHERE {key_sql} = {value_sql} ORDER BY c0 ASC LIMIT 1"),
                        FastQuery::Equal {
                            columns,
                            key,
                            upper: text,
                            literal: literal.clone(),
                        },
                    ));
                    for order in [key, "c4", "c2"] {
                        // VLOOKUP: no tie-break.
                        queries.push((
                            format!("SELECT {columns} FROM t WHERE {key_sql} <= {value_sql} ORDER BY {order} DESC LIMIT 1"),
                            FastQuery::Nearest {
                                columns,
                                key,
                                upper: text,
                                literal: literal.clone(),
                                bound: Bound::AtMost,
                                order,
                                descending: true,
                                by_id: false,
                            },
                        ));
                    }
                    // MATCH 1 and -1.
                    queries.push((
                        format!("SELECT {columns} FROM t WHERE {key_sql} <= {value_sql} ORDER BY {order_key} DESC, c0 DESC LIMIT 1"),
                        FastQuery::Nearest {
                            columns,
                            key,
                            upper: text,
                            literal: literal.clone(),
                            bound: Bound::AtMost,
                            order: key,
                            descending: true,
                            by_id: true,
                        },
                    ));
                    queries.push((
                        format!("SELECT {columns} FROM t WHERE {key_sql} >= {value_sql} ORDER BY {order_key} ASC, c0 ASC LIMIT 1"),
                        FastQuery::Nearest {
                            columns,
                            key,
                            upper: text,
                            literal: literal.clone(),
                            bound: Bound::AtLeast,
                            order: key,
                            descending: false,
                            by_id: true,
                        },
                    ));
                }
            }
        }

        let mut answered = 0;
        let mut fell_back = 0;
        for (sql, query) in &queries {
            let Some(answer) = memory.answer(query) else {
                fell_back += 1;
                continue;
            };
            answered += 1;
            let expected = ctx.sql(sql).await.unwrap().collect().await.unwrap();
            assert!(
                same_rows(&answer, &expected),
                "differs from SQL\n  sql: {sql}\n  query: {query:?}\n  fast: {answer:?}\n  sql: {expected:?}"
            );
        }
        println!("answered {answered}, fell back {fell_back}");
        // Most queries are answered without SQL; the rest are the ambiguous ones.
        assert!(
            answered > queries.len() / 2,
            "{answered} of {}",
            queries.len()
        );
        assert!(fell_back > 0);
    }

    #[test]
    fn rows_are_found_by_id() {
        let contiguous = ids(&Int64Array::from(vec![1, 2, 3])).unwrap();
        assert!(matches!(contiguous, RowOfId::Contiguous { .. }));
        let found: Vec<Option<usize>> = [i64::MIN, -1, 0, 1, 3, 4, i64::MAX]
            .iter()
            .map(|id| contiguous.get(*id))
            .collect();
        assert_eq!(found, vec![None, None, None, Some(0), Some(2), None, None]);

        let shuffled = ids(&Int32Array::from(vec![5, 3, 9])).unwrap();
        assert!(matches!(shuffled, RowOfId::Map(_)));
        assert_eq!(shuffled.get(3), Some(1));
        assert_eq!(shuffled.get(4), None);

        assert!(ids(&Int64Array::from(vec![1, 2, 2])).is_none());
        assert!(ids(&Int64Array::from(vec![Some(1), None])).is_none());
        assert!(ids(&Float64Array::from(vec![1.0])).is_none());
    }

    #[test]
    fn numeric_literals_are_only_plain_numbers() {
        assert!(Literal::number("12.5").is_some());
        assert!(Literal::number("-1e3").is_some());
        for text in [
            "",
            "inf",
            "NaN",
            "1_000",
            "0x10",
            " 1",
            "9007199254740993",
            "-0",
            "-0.0",
        ] {
            assert!(Literal::number(text).is_none(), "{text}");
        }
    }
}
