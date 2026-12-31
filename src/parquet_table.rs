// SPDX-FileCopyrightText: Copyright (c) 2026 Codcel
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// This file is part of Codcel (https://codcel.io).
// See LICENSE-MIT and LICENSE-APACHE in the project root.

use crate::fast_lookup::{Bound, FastQuery, Literal};
use crate::sql_cache::SqlCache;
use async_trait::async_trait;
use codcel_calculation_engine::array_base::unique;
use codcel_calculation_engine::excel_error::ExcelError;
use codcel_calculation_engine::input::Input;
use codcel_calculation_engine::lookup_reference_base::filter_no_match_error;
use codcel_calculation_engine::value::Value;
use codcel_calculation_engine::value_format::ValueFormat;
use codcel_table_engine::codcel_table::CodcelTable;
use codcel_table_engine::column_type::ColumnType;
use codcel_table_engine::condition::{number_in_text, Condition};
use codcel_table_engine::row_match::{approximate_match_in_row, match_in_row, typed_value};
use codcel_table_engine::sql_modifiers::{SqlAggregate, SqlModifiers};
use codcel_table_engine::table_constants::{
    like_pattern, BLANK_LOOKUP_VALUE, X_MATCH_MODE_EXACT, X_MATCH_MODE_EXACT_NEXT_LARGEST,
    X_MATCH_MODE_EXACT_NEXT_SMALLEST, X_MATCH_MODE_WILDCARD, X_SEARCH_MODE_BINARY_FIRST,
    X_SEARCH_MODE_BINARY_LAST, X_SEARCH_MODE_FIRST, X_SEARCH_MODE_REVERSE,
};
use codcel_table_engine::table_functions::{mixed_cell, typed_cell, TableFunctions};
use codcel_table_engine::value_totals::{can_total_by, totals_by_value_query, ConditionColumn};
use datafusion::arrow::array::{
    Array, BooleanArray, Float64Array, Int32Array, Int64Array, StringArray, StringViewArray,
    UInt32Array, UInt64Array,
};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::parquet::arrow::parquet_to_arrow_schema;
use datafusion::parquet::basic::{LogicalType, Type as PhysicalType};
use datafusion::parquet::file::reader::{FileReader, SerializedFileReader};
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;
use std::sync::OnceLock;
use tokio::sync::RwLock;

/// The value of a cell whose formula fails: its error, which only what uses the cell gives back.
fn error_value(error: Box<dyn Error + Send + Sync>) -> Value {
    Value::Error(ExcelError::from_err(error.as_ref()))
}

/// Matches `^[a-zA-Z_][a-zA-Z0-9_]*$` without a regex, so there is no fallible
/// initialisation to unwrap in a `static`.
fn is_sql_identifier(identifier: &str) -> bool {
    let mut chars = identifier.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() || first == '_' => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Validates that a string is a safe SQL identifier (column name, table name, etc.)
/// Returns Ok(()) if valid, Err with message if invalid.
/// Valid identifiers contain only alphanumeric characters and underscores,
/// and must start with a letter or underscore.
fn validate_sql_identifier(identifier: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
    if identifier.is_empty() {
        return Err("SQL identifier cannot be empty".into());
    }
    if !is_sql_identifier(identifier) {
        return Err(format!("Invalid SQL identifier: '{}'. Identifiers must contain only alphanumeric characters and underscores, and start with a letter or underscore.", identifier).into());
    }
    Ok(())
}

/// Validates a comma-separated list of column identifiers
fn validate_column_list(columns: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
    for col in columns.split(',') {
        let col = col.trim();
        if col.is_empty() {
            continue;
        }
        // Handle expressions like UPPER(column_name)
        if col.starts_with("UPPER(") && col.ends_with(')') {
            let inner = &col[6..col.len() - 1];
            validate_sql_identifier(inner)?;
        } else {
            validate_sql_identifier(col)?;
        }
    }
    Ok(())
}

/// Escapes a string value for use in SQL queries (prevents SQL injection in string literals)
fn escape_sql_string(value: &str) -> String {
    value.replace('\'', "''")
}

/// Build SQL clause fragments from SqlModifiers for Parquet/DataFusion queries.
/// Returns (order_clause, limit_clause).
///
/// UNIQUE is not in the query: `DISTINCT` gives rows in any order and compares text by case (see
/// [`unique_rows`]). It comes before the limit, so the query then has no limit either.
fn build_parquet_modifier_clauses(
    modifiers: &SqlModifiers,
    col_list: &[String],
) -> (String, String) {
    let order_clause = if let Some(ref order) = modifiers.order_by {
        let parts: Vec<String> = order
            .iter()
            .map(|&(idx, desc): &(usize, bool)| {
                let col = if idx > 0 && idx <= col_list.len() {
                    &col_list[idx - 1]
                } else {
                    &col_list[0]
                };
                // Excel sorts blank cells last either way.
                format!("{} {} NULLS LAST", col, if desc { "DESC" } else { "ASC" })
            })
            .collect();
        format!(" ORDER BY {}", parts.join(", "))
    } else {
        String::new()
    };

    let limit_clause = if modifiers.distinct {
        String::new()
    } else if let Some((limit, offset)) = modifiers.limit_offset {
        format!(" LIMIT {} OFFSET {}", limit, offset)
    } else {
        String::new()
    };

    (order_clause, limit_clause)
}

/// Applies the UNIQUE of `modifiers`, and the limit that follows it, to a query's result.
fn unique_rows(
    result: Value,
    modifiers: &SqlModifiers,
    value_format: &ValueFormat,
) -> Result<Value, Box<dyn Error + Send + Sync>> {
    if !modifiers.distinct {
        return Ok(result);
    }
    let unique = unique(result, Value::None, Value::None, value_format)?;
    Ok(match (unique, modifiers.limit_offset) {
        (Value::AreaValue(rows), Some((limit, offset))) => {
            Value::AreaValue(rows.into_iter().skip(offset).take(limit).collect())
        }
        (unique, _) => unique,
    })
}

/// The SELECT expression for an aggregate over the columns `col_list`, of the rows a FILTER returns
/// (`filtered`) or of the table itself.
fn aggregate_select(
    aggregate: &SqlAggregate,
    col_list: &[String],
    column_types: &HashMap<String, ColumnType>,
    mixed_columns: &HashSet<String>,
    filtered: bool,
) -> String {
    match aggregate {
        SqlAggregate::Count => "COUNT(*)".to_string(),
        // FILTER returns a blank cell as a value, which COUNTA counts.
        SqlAggregate::CountA if filtered => format!("COUNT(*) * {}", col_list.len().max(1)),
        SqlAggregate::CountA => col_list
            .iter()
            .map(|col| match column_types.get(col) {
                // A blank text cell of a sheet is stored as an empty text.
                Some(column_type) if column_type.is_text() => {
                    format!("COUNT(NULLIF({col}, ''))")
                }
                _ => format!("COUNT({col})"),
            })
            .collect::<Vec<_>>()
            .join(" + "),
        SqlAggregate::CountNumbers => {
            let counts: Vec<String> = col_list
                .iter()
                .filter_map(|col| match column_types.get(col) {
                    _ if mixed_columns.contains(col) => {
                        Some(format!("COUNT({})", number_in_text(col)))
                    }
                    // A column of numbers and text is stored as text.
                    Some(ColumnType::Text) => Some(format!("COUNT(TRY_CAST({col} AS DOUBLE))")),
                    Some(ColumnType::Boolean | ColumnType::OnlyText) => None,
                    _ => Some(format!("COUNT({col})")),
                })
                .collect();
            if counts.is_empty() {
                "0".to_string()
            } else {
                counts.join(" + ")
            }
        }
        _ => {
            // Filter to numeric columns only, matching Excel behavior of ignoring text
            let numeric_cols: Vec<String> = col_list
                .iter()
                .filter_map(|col| {
                    if mixed_columns.contains(col) {
                        return Some(number_in_text(col));
                    }
                    let is_numeric = column_types.get(col).is_some_and(|ct| ct.is_numeric());
                    is_numeric.then(|| col.clone())
                })
                .collect();
            if numeric_cols.is_empty() {
                // No column of numbers: there is nothing to aggregate, and text cannot be.
                format!("{}(CAST(NULL AS DOUBLE))", aggregate.sql_function())
            } else {
                aggregate.build_aggregate_select(&numeric_cols)
            }
        }
    }
}

/// A 2D grid of values representing query results.
///
/// The outer `Vec` represents rows, and each inner `Vec` represents the columns
/// within that row. This is the return type for area-based queries like `filter()`
/// and `select_all()`.
///
/// For example, a result with 3 rows and 2 columns would be structured as:
/// ```text
/// [
///     [row0_col0, row0_col1],  // Row 0
///     [row1_col0, row1_col1],  // Row 1
///     [row2_col0, row2_col1],  // Row 2
/// ]
/// ```
pub type RowColumnValues = Vec<Vec<Value>>;

/// The value of each row of an Arrow array column, in order. A NULL is a blank cell, so that it
/// keeps its place. `None` for a type that no table column or query result has.
fn column_values(column: &dyn Array) -> Option<Vec<Value>> {
    fn values<A, T>(array: A, value: impl Fn(T) -> Value) -> Option<Vec<Value>>
    where
        A: IntoIterator<Item = Option<T>>,
    {
        Some(
            array
                .into_iter()
                .map(|cell| cell.map_or(Value::None, &value))
                .collect(),
        )
    }

    let text = |value: &str| Value::String(value.to_string());
    let column = column.as_any();
    if let Some(array) = column.downcast_ref::<StringViewArray>() {
        values(array, text)
    } else if let Some(array) = column.downcast_ref::<StringArray>() {
        values(array, text)
    } else if let Some(array) = column.downcast_ref::<Int32Array>() {
        values(array, Value::I32)
    } else if let Some(array) = column.downcast_ref::<Float64Array>() {
        values(array, Value::F64)
    } else if let Some(array) = column.downcast_ref::<UInt32Array>() {
        values(array, |value| Value::I32(value as i32))
    } else if let Some(array) = column.downcast_ref::<Int64Array>() {
        values(array, |value| Value::F64(value as f64))
    } else if let Some(array) = column.downcast_ref::<UInt64Array>() {
        values(array, |value| Value::F64(value as f64))
    } else if let Some(array) = column.downcast_ref::<BooleanArray>() {
        values(array, Value::Bool)
    } else {
        None
    }
}

/// The metadata of a field that is a column of text with numbers or booleans in it, as the tables of
/// Codcel's `T_` sheets have (`MIXED_COLUMN` in codcel-common).
const MIXED_COLUMN: &str = "codcel.mixed";

/// The metadata of a field that is a column whose cells are all text (`TEXT_COLUMN` in codcel-common).
const TEXT_COLUMN: &str = "codcel.text";

/// The value of each row of the columns of `batch`. The cells of `mixed_columns` get their types back.
fn batch_values(batch: &RecordBatch, mixed_columns: &HashSet<String>) -> Vec<Vec<Value>> {
    let schema = batch.schema();
    batch
        .columns()
        .iter()
        .zip(schema.fields())
        .map(|(column, field)| {
            let values = column_values(column.as_ref()).unwrap_or_default();
            if !mixed_columns.contains(field.name()) {
                return values;
            }
            let typed = |value| match value {
                Value::String(text) => mixed_cell(&text),
                value => value,
            };
            values.into_iter().map(typed).collect()
        })
        .collect()
}

/// Push values from an Arrow array column into a transposed row structure
///
/// `row_offset` is the index of the row this column's first value belongs to. A query
/// result may arrive as several `RecordBatch`es (one per file of a sharded table, or one
/// per output partition of an aggregate), and each batch fills the block of rows that
/// was reserved for it. Writing from index 0 for every batch would append later batches'
/// values onto the first batch's rows instead.
fn push_values_transposed(
    values: Vec<Value>,
    values_transposed: &mut RowColumnValues,
    row_offset: usize,
) {
    for (row, value) in values_transposed.iter_mut().skip(row_offset).zip(values) {
        row.push(value);
    }
}

/// Convert from datafusion's LogicalType to our abstract ColumnType
fn logical_type_to_column_type(lt: &Option<LogicalType>) -> ColumnType {
    match lt {
        Some(LogicalType::String) => ColumnType::Text,
        Some(LogicalType::Integer(int_type)) => {
            if int_type.bit_width <= 32 {
                ColumnType::Integer
            } else {
                ColumnType::BigInt
            }
        }
        Some(LogicalType::Decimal { .. }) => ColumnType::Double,
        Some(LogicalType::Float16) => ColumnType::Float,
        Some(LogicalType::Date) => ColumnType::Date,
        Some(LogicalType::Timestamp { .. }) => ColumnType::Timestamp,
        Some(LogicalType::Time { .. }) => ColumnType::Timestamp,
        Some(LogicalType::Bson) | Some(LogicalType::Json) => ColumnType::Binary,
        Some(LogicalType::Uuid) => ColumnType::Text,
        Some(LogicalType::Enum) => ColumnType::Text,
        _ => ColumnType::Double, // Default to double for unknown/unspecified types
    }
}

/// A read-only table backed by Parquet files with Excel-like lookup operations.
///
/// `ParquetTable` implements the `CodcelTable` trait, providing familiar spreadsheet
/// operations (VLOOKUP, XLOOKUP, INDEX, MATCH, FILTER, etc.) on Parquet data files.
/// It uses DataFusion for SQL query execution with automatic result caching.
///
/// # Features
///
/// - **Excel-compatible lookups**: VLOOKUP, HLOOKUP, XLOOKUP, LOOKUP
/// - **Position matching**: MATCH, XMATCH with multiple match modes
/// - **Data retrieval**: INDEX for direct cell access, FILTER for conditional selection
/// - **Sharded file support**: Automatically handles tables split across multiple files
///   (e.g., `table_xyz0.parquet`, `table_xyz1.parquet`, ...)
/// - **Query caching**: Results are cached to improve performance on repeated queries
///
/// # Read-Only
///
/// This implementation is read-only. Write operations (`add_row`, `update_row`,
/// `delete_row`, `read_row`) return errors indicating the operation is not supported.
///
/// # Column Naming
///
/// Columns are referenced by name (e.g., `c0`, `c1`, `c2`). The first column `c0`
/// typically contains row identifiers.
pub struct ParquetTable {
    name: String,
    filename: String,
    column_types: HashMap<String, Option<LogicalType>>,
    boolean_columns: HashSet<String>,
    mixed_columns: HashSet<String>,
    text_columns: HashSet<String>,
    abstract_column_types: OnceLock<HashMap<String, ColumnType>>,
    sql_cache: Arc<RwLock<SqlCache>>,
    column_count: i64,
    row_count: i64,
}

impl ParquetTable {
    /// Initializes a new `ParquetTable` from a Parquet file.
    ///
    /// This constructor reads the Parquet file metadata to determine column types
    /// and row count, sets up the SQL query cache, and starts the cache cleanup task.
    ///
    /// # Arguments
    ///
    /// * `filename` - Path to the Parquet file. For sharded tables, provide the path
    ///   to any shard; the `_xyz*.parquet` pattern will be used to find all shards.
    /// * `file_shortname` - Short name for the table, typically the filename without path.
    ///   The `.parquet` extension is automatically stripped to form the table name.
    ///
    /// # Returns
    ///
    /// A fully initialized `ParquetTable` ready for query operations.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The Parquet file cannot be opened or read
    /// - The file is not a valid Parquet format
    /// - File metadata cannot be extracted
    pub async fn init(
        filename: String,
        file_shortname: &str,
    ) -> Result<ParquetTable, Box<dyn Error + Send + Sync>> {
        let name = file_shortname.replace(".parquet", "");

        let column_types: HashMap<String, Option<LogicalType>> = HashMap::new();

        // Cleanup cache every 5 mins, start the cleanup task
        let sql_cache = SqlCache::new(300);
        sql_cache.start_cleanup_task();

        let mut parquet_table = ParquetTable {
            name,
            filename: filename.replace(".parquet", "_xyz*.parquet"),
            column_types,
            boolean_columns: HashSet::new(),
            mixed_columns: HashSet::new(),
            text_columns: HashSet::new(),
            abstract_column_types: OnceLock::new(),
            sql_cache: Arc::new(RwLock::new(sql_cache)),
            column_count: 0,
            row_count: 0,
        };

        parquet_table.set_column_types()?;
        parquet_table.row_count = parquet_table.compute_row_count()?;

        Ok(parquet_table)
    }

    /// Get column types as the abstract ColumnType for use with Condition
    fn get_abstract_column_types(&self) -> &HashMap<String, ColumnType> {
        self.abstract_column_types.get_or_init(|| {
            self.column_types
                .iter()
                .map(|(k, v)| {
                    let column_type = if self.boolean_columns.contains(k) {
                        ColumnType::Boolean
                    } else {
                        match logical_type_to_column_type(v) {
                            ColumnType::Text if self.text_columns.contains(k) => {
                                ColumnType::OnlyText
                            }
                            column_type => column_type,
                        }
                    };
                    (k.clone(), column_type)
                })
                .collect()
        })
    }

    fn search_value_column(
        &self,
        search_value: &str,
        to_upper: bool,
        decimal_separator: &str,
        search_column: &str,
    ) -> Result<(String, String), Box<dyn Error + Send + Sync>> {
        // Validate the search column identifier
        validate_sql_identifier(search_column)?;

        if let Some(column_type) = self.column_types.get(search_column) {
            return match column_type {
                Some(LogicalType::String) | Some(LogicalType::Enum) | Some(LogicalType::Uuid) => {
                    if to_upper {
                        // Escape the string value to prevent SQL injection
                        let escaped_value = escape_sql_string(&search_value.to_uppercase());
                        Ok((
                            format!("'{}'", escaped_value),
                            format!("UPPER({search_column})"),
                        ))
                    } else {
                        let escaped_value = escape_sql_string(search_value);
                        Ok((format!("'{}'", escaped_value), search_column.to_string()))
                    }
                }
                _ => {
                    // We assume it is a number - validate it's actually numeric
                    let search_value_f64 = search_value.replace(decimal_separator, ".");
                    // Verify it's a valid number to prevent injection
                    if search_value_f64.parse::<f64>().is_err() {
                        return Err(format!("Invalid numeric value: '{}'", search_value).into());
                    }
                    Ok((search_value_f64, search_column.to_string()))
                }
            };
        };

        // If column type is unknown, escape as string to be safe
        let escaped_value = escape_sql_string(search_value);
        Ok((format!("'{}'", escaped_value), search_column.to_string()))
    }

    /// The ORDER BY expression for a MATCH tie-break on `column`.
    ///
    /// Excel has one zero, but a Parquet float column can hold both `0.0` and `-0.0`.
    /// DataFusion sorts floats by total order (`-0.0` before `0.0`), which would make
    /// the `c0` tie-break pick a different row for equal keys. Numeric columns are
    /// sorted with `-0.0` read as `0.0`; the CASE keeps integer columns exact.
    fn order_key(&self, column: &str) -> String {
        match self.column_types.get(column) {
            Some(Some(LogicalType::String))
            | Some(Some(LogicalType::Enum))
            | Some(Some(LogicalType::Uuid))
            | None => column.to_string(),
            Some(_) => format!("CASE WHEN {column} = 0 THEN 0 ELSE {column} END"),
        }
    }

    fn open_file(&self) -> Result<File, Box<dyn Error + Send + Sync>> {
        let filename = &self.filename.replace("_xyz*.parquet", "_xyz0.parquet");
        match File::open(Path::new(filename)) {
            Ok(file) => Ok(file),
            Err(_) => Err(format!("Couldn't open table {}", self.name).into()),
        }
    }

    fn count_rows(&self) -> i64 {
        self.row_count
    }

    fn compute_row_count(&self) -> Result<i64, Box<dyn Error + Send + Sync>> {
        let mut total_rows = 0;
        let mut index = 0;

        loop {
            // Construct the file path with incremental index
            let filename = &self
                .filename
                .replace("_xyz*.parquet", &format!("_xyz{index:}.parquet"));
            let path = Path::new(&filename);

            // Check if the file exists
            if !path.exists() {
                break;
            }

            // Open the Parquet file
            let file = File::open(path)?;
            let reader = SerializedFileReader::new(file)?;

            // Get metadata and count rows
            let parquet_metadata = reader.metadata();
            let rows = parquet_metadata.file_metadata().num_rows();

            // Add rows to the total count
            total_rows += rows;

            // Increment the file index
            index += 1;
        }

        Ok(total_rows)
    }

    fn set_column_types(&mut self) -> Result<(), Box<dyn Error + Send + Sync>> {
        let file = self.open_file()?;
        let reader = SerializedFileReader::new(file)?;
        let parquet_metadata = reader.metadata();
        let fields = parquet_metadata.file_metadata().schema().get_fields();

        self.column_count = fields.len() as i64;

        self.column_types = fields
            .iter()
            .map(|field| {
                let basic_info = field.get_basic_info();
                (
                    basic_info.name().to_string(),
                    basic_info.logical_type_ref().cloned(),
                )
            })
            .collect::<HashMap<_, _>>();
        let metadata = parquet_metadata.file_metadata();
        let schema =
            parquet_to_arrow_schema(metadata.schema_descr(), metadata.key_value_metadata())?;
        let marked = |mark: &str| {
            schema
                .fields()
                .iter()
                .filter(|field| field.metadata().contains_key(mark))
                .map(|field| field.name().clone())
                .collect::<HashSet<String>>()
        };
        self.mixed_columns = marked(MIXED_COLUMN);
        self.text_columns = marked(TEXT_COLUMN);
        // Booleans have no logical type.
        self.boolean_columns = fields
            .iter()
            .filter(|field| {
                field.is_primitive() && field.get_physical_type() == PhysicalType::BOOLEAN
            })
            .map(|field| field.name().to_string())
            .collect();

        Ok(())
    }

    /// Runs `sql_query`, or, when `fast` stands for it and the table is in memory, answers it
    /// without SQL (see [`crate::fast_lookup`]).
    async fn sql_query(
        &self,
        name: &str,
        filename: &str,
        sql_query: &str,
        fast: Option<&FastQuery<'_>>,
    ) -> Result<Option<Arc<Vec<RecordBatch>>>, Box<dyn Error + Send + Sync>> {
        // Use read lock - SqlCache uses interior mutability for concurrent access
        let cache = self.sql_cache.read().await;
        if let Some(fast) = fast.filter(|_| crate::fast_lookup::enabled()) {
            if !crate::fast_lookup::verify() {
                if let Some(result) = cache.cached_result(sql_query).await {
                    crate::profile::add(&crate::profile::SQL_QUERIES, 1);
                    crate::profile::add(&crate::profile::SQL_CACHE_HITS, 1);
                    return Ok(Some(result));
                }
            }
            if let Some(memory) = cache.memory_table(name, filename).await {
                if let Some(batches) = memory.answer(fast) {
                    crate::profile::add(&crate::profile::FAST_LOOKUPS, 1);
                    if crate::fast_lookup::verify() {
                        let expected = cache.sql_query(name, filename, sql_query).await;
                        crate::fast_lookup::check(sql_query, fast, &batches, &expected);
                    }
                    // Cached as the SQL's result would be: a repeat of the query costs no more
                    // than before.
                    let result = Arc::new(batches);
                    cache.cache_result(sql_query, Arc::clone(&result)).await;
                    return Ok(Some(result));
                }
            }
        }
        cache.sql_query(name, filename, sql_query).await
    }

    async fn sql_query_name_response(
        &self,
        name: &str,
        filename: &str,
        sql_query: &str,
        fast: Option<&FastQuery<'_>>,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        let batches_option = self.sql_query(name, filename, sql_query, fast).await?;

        // Extract the value (assuming there is at least one row and one column in the result)
        if let Some(batches) = batches_option {
            if let Some(batch) = batches.first() {
                // One row at most, as these queries have LIMIT 1.
                let row = batch.slice(0, batch.num_rows().min(1));
                let first = batch_values(&row, &self.mixed_columns).into_iter().next();
                if let Some(value) = first.and_then(|values| values.into_iter().next()) {
                    return Ok(value);
                }
            }
        }

        // TODO: PERHAPS DO NOT RAISE AN ERROR????
        // TODO, PERHAPS RAISE AN ERROR HERE
        //    Ok("".to_string())
        Err("No SQL response found.".into())
    }

    async fn sql_query_name_responses(
        &self,
        name: &str,
        filename: &str,
        sql_query: &str,
        fast: Option<&FastQuery<'_>>,
    ) -> Result<Vec<Value>, Box<dyn Error + Send + Sync>> {
        let batches_option = self.sql_query(name, filename, sql_query, fast).await?;

        let estimated_capacity = batches_option
            .as_ref()
            .map(|b| b.iter().map(|batch| batch.num_rows()).sum())
            .unwrap_or(0);
        let mut values: Vec<Value> = Vec::with_capacity(estimated_capacity);

        // Extract the values from all batches
        if let Some(batches) = batches_option {
            for batch in batches.iter() {
                values.extend(
                    batch_values(batch, &self.mixed_columns)
                        .into_iter()
                        .flatten(),
                );
            }
        }

        if values.is_empty() {
            Err("No SQL response found.".into())
        } else {
            Ok(values)
        }
    }

    async fn sql_query_name_area_responses(
        &self,
        name: &str,
        filename: &str,
        sql_query: &str,
        fast: Option<&FastQuery<'_>>,
    ) -> Result<RowColumnValues, Box<dyn Error + Send + Sync>> {
        let batches_option = self.sql_query(name, filename, sql_query, fast).await?;

        let mut values_transposed: RowColumnValues = vec![];

        if let Some(batches) = batches_option {
            for batch in batches.iter() {
                let column_count = batch.num_columns();
                let row_count = batch.num_rows();

                // Each batch fills its own block of rows, appended after the rows already
                // written by earlier batches.
                let row_offset = values_transposed.len();
                values_transposed
                    .resize_with(row_offset + row_count, || Vec::with_capacity(column_count));

                for values in batch_values(batch, &self.mixed_columns) {
                    push_values_transposed(values, &mut values_transposed, row_offset);
                }
            }
        }

        if values_transposed.is_empty() {
            Err("No SQL response found.".into())
        } else {
            Ok(values_transposed)
        }
    }

    async fn sql_query_response(
        &self,
        sql_query: &str,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        self.sql_query_name_response(&self.name, &self.filename, sql_query, None)
            .await
    }

    async fn sql_query_responses(
        &self,
        sql_query: &str,
    ) -> Result<Vec<Value>, Box<dyn Error + Send + Sync>> {
        self.sql_query_name_responses(&self.name, &self.filename, sql_query, None)
            .await
    }

    async fn sql_query_area_responses(
        &self,
        sql_query: &str,
    ) -> Result<RowColumnValues, Box<dyn Error + Send + Sync>> {
        self.sql_query_name_area_responses(&self.name, &self.filename, sql_query, None)
            .await
    }

    async fn fast_query_response(
        &self,
        sql_query: &str,
        fast: Option<FastQuery<'_>>,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        self.sql_query_name_response(&self.name, &self.filename, sql_query, fast.as_ref())
            .await
    }

    async fn fast_query_responses(
        &self,
        sql_query: &str,
        fast: Option<FastQuery<'_>>,
    ) -> Result<Vec<Value>, Box<dyn Error + Send + Sync>> {
        self.sql_query_name_responses(&self.name, &self.filename, sql_query, fast.as_ref())
            .await
    }

    async fn fast_query_area_responses(
        &self,
        sql_query: &str,
        fast: Option<FastQuery<'_>>,
    ) -> Result<RowColumnValues, Box<dyn Error + Send + Sync>> {
        self.sql_query_name_area_responses(&self.name, &self.filename, sql_query, fast.as_ref())
            .await
    }

    /// The literal `search_value_column` writes into the SQL for `search_value` against
    /// `search_column`, for answering the query without SQL; `None` where that is not certain.
    fn fast_literal(
        &self,
        search_value: &str,
        to_upper: bool,
        decimal_separator: &str,
        search_column: &str,
    ) -> Option<(Literal, bool)> {
        match self.column_types.get(search_column)? {
            Some(LogicalType::String) | Some(LogicalType::Enum) | Some(LogicalType::Uuid) => {
                if to_upper {
                    Some((Literal::Text(search_value.to_uppercase()), true))
                } else {
                    Some((Literal::Text(search_value.to_string()), false))
                }
            }
            _ => Some((
                Literal::number(&search_value.replace(decimal_separator, "."))?,
                false,
            )),
        }
    }

    async fn run_functions(
        value: Value,
        table_functions: &TableFunctions,
        input: &Input,
        value_format: &ValueFormat,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        if let Ok(val) = value.string(value_format) {
            if let Some(typed) = typed_cell(&val) {
                return Ok(typed);
            }
            if let Some(stripped) = val.strip_prefix("*P*") {
                // Parameterized table function: *P*template_name:const1:const2:...
                if let Some(ref param_map) = table_functions.param_functions {
                    let mut parts = stripped.splitn(2, ':');
                    let template_name = parts.next().unwrap_or("");
                    let constants_str = parts.next().unwrap_or("");
                    let params: Vec<Value> = constants_str
                        .split(':')
                        .filter(|s| !s.is_empty())
                        .map(|s| {
                            // Try i32 first to preserve integer types (e.g., "1" → I32(1))
                            if let Ok(i) = s.parse::<i32>() {
                                Value::I32(i)
                            } else if let Ok(f) = s.parse::<f64>() {
                                Value::F64(f)
                            } else {
                                Value::String(s.to_string())
                            }
                        })
                        .collect();
                    if let Some(fun) = param_map.get(template_name) {
                        // The same request: share what it has computed, or the function
                        // would compute every cell it reads again.
                        let result = fun(Arc::new(input.clone_sharing_caches()), params).await;
                        return Ok(result.unwrap_or_else(error_value));
                    }
                }
            } else if let Some(stripped) = val.strip_prefix("*F*") {
                if let Some(ref table_functions_map) = table_functions.functions {
                    if let Some(fun) = table_functions_map.get(stripped) {
                        let result = fun(Arc::new(input.clone_sharing_caches())).await;
                        return Ok(result.unwrap_or_else(error_value));
                    }
                }
            }
        }
        Ok(value)
    }

    fn generate_column_string(&self) -> String {
        let mut result = String::with_capacity((self.column_count as usize) * 4);
        for i in 1..self.column_count {
            if i > 1 {
                result.push(',');
            }
            result.push('c');
            result.push_str(&i.to_string());
        }
        result
    }

    /// The 1-based row that an approximate MATCH, VLOOKUP or LOOKUP finds in `column`, whose cells
    /// need not be sorted: match type 1, or -1 when `descending`. The outer `None` is for a type of
    /// column that is not searched this way.
    async fn approximate_row(
        &self,
        lookup_value: &str,
        column: &str,
        descending: bool,
        value_format: &ValueFormat,
    ) -> Result<Option<Option<i32>>, Box<dyn Error + Send + Sync>> {
        validate_sql_identifier(column)?;
        if self.boolean_columns.contains(column) {
            return Ok(None);
        }
        let lookup_value = typed_value(lookup_value, &value_format.decimal_separator);
        let cache = self.sql_cache.read().await;
        let memory = if crate::fast_lookup::enabled() {
            cache.memory_table(&self.name, &self.filename).await
        } else {
            None
        };
        let row = if let Some(memory) = memory {
            memory.approximate(column, &lookup_value, descending)
        } else {
            let order = if self.has_positions() {
                " ORDER BY c0"
            } else {
                ""
            };
            let sql_query = format!("SELECT {column} FROM {}{order}", self.name);
            let batches = cache
                .sql_query(&self.name, &self.filename, &sql_query)
                .await?;
            batches.map_or(Some(None), |batches| {
                crate::fast_lookup::approximate_row_in(&batches, &lookup_value, descending)
            })
        };
        row.map(|row| row.map(|row| i32::try_from(row + 1)).transpose())
            .transpose()
            .map_err(Into::into)
    }

    /// Whether the table has the position column `c0`.
    fn has_positions(&self) -> bool {
        self.column_types.contains_key("c0")
    }

    /// The cells of `columns` in a row (1-based), run through the table's functions.
    async fn cells_of_row(
        &self,
        columns: &str,
        row: i32,
        table_functions: &TableFunctions,
        input: &Input,
        value_format: &ValueFormat,
    ) -> Option<Value> {
        let (sql_query, fast) = if self.has_positions() {
            let id = i64::from(row);
            (
                format!(
                    "SELECT {columns} FROM {} WHERE c0 = {id} LIMIT 1",
                    self.name
                ),
                Some(FastQuery::ById { columns, id }),
            )
        } else {
            (
                self.last_row_query(columns, &format!("row_position = {row}")),
                None,
            )
        };
        if columns.contains(',') {
            let cells = self.fast_query_responses(&sql_query, fast).await;
            process_results(cells, table_functions, input, value_format).await
        } else {
            let cell = self.fast_query_response(&sql_query, fast).await;
            process_result(cell, table_functions, input, value_format).await
        }
    }

    /// The first row of the table, in its own order, where `condition` holds. A table is read in
    /// parallel, so without the order any of the rows could come first.
    fn first_row_query(&self, columns: &str, condition: &str) -> String {
        self.row_query(columns, condition, "ASC")
    }

    /// The last row of the table, in its own order, where `condition` holds.
    fn last_row_query(&self, columns: &str, condition: &str) -> String {
        self.row_query(columns, condition, "DESC")
    }

    /// Not every table has the position column `c0`. The rows of the others are numbered as they
    /// are read.
    fn row_query(&self, columns: &str, condition: &str, order: &str) -> String {
        if self.has_positions() {
            format!(
                "SELECT {columns} FROM {} WHERE {condition} ORDER BY c0 {order} LIMIT 1",
                self.name
            )
        } else {
            format!(
                "SELECT {columns} FROM (SELECT *, ROW_NUMBER() OVER () AS row_position FROM {}) WHERE {condition} ORDER BY row_position {order} LIMIT 1",
                self.name
            )
        }
    }

    fn x_search_query(
        &self,
        lookup_value: &str,
        search_column: &str,
        columns: &str,
        match_mode: Option<i32>,
        search_mode: Option<i32>,
        value_format: &ValueFormat,
    ) -> Result<String, Box<dyn Error + Send + Sync>> {
        // Validate all column identifiers
        validate_column_list(columns)?;
        validate_column_list(search_column)?;

        let match_mode = if let Some(mode) = match_mode {
            mode
        } else {
            X_MATCH_MODE_EXACT
        };

        let search_mode = if let Some(mode) = search_mode {
            mode
        } else {
            X_SEARCH_MODE_FIRST
        };

        if lookup_value == BLANK_LOOKUP_VALUE {
            validate_sql_identifier(search_column)?;
            let is_blank = format!("{search_column} IS NULL");
            return Ok(if search_mode == X_SEARCH_MODE_REVERSE {
                self.last_row_query(columns, &is_blank)
            } else {
                self.first_row_query(columns, &is_blank)
            });
        }
        let is_text = matches!(
            self.column_types.get(search_column),
            Some(Some(
                LogicalType::String | LogicalType::Enum | LogicalType::Uuid
            ))
        );
        // Only text has wildcards: a number is looked up as it is.
        let match_mode = if match_mode == X_MATCH_MODE_WILDCARD && !is_text {
            X_MATCH_MODE_EXACT
        } else {
            match_mode
        };
        let pattern = like_pattern(lookup_value);
        let lookup_value = if match_mode == X_MATCH_MODE_WILDCARD {
            pattern.as_str()
        } else {
            lookup_value
        };

        let (lookup_value, search_column) = if self.boolean_columns.contains(search_column) {
            validate_sql_identifier(search_column)?;
            match lookup_value.to_lowercase().parse::<bool>() {
                Ok(value) => (value.to_string(), search_column.to_string()),
                Err(_) => return Ok(String::new()),
            }
        } else if self.column_types.contains_key(search_column)
            && !is_text
            && lookup_value
                .replace(&value_format.decimal_separator, ".")
                .parse::<f64>()
                .map_or(true, |number| !number.is_finite())
        {
            // A column of numbers holds no text: the lookup finds nothing.
            return Ok(String::new());
        } else {
            self.search_value_column(
                lookup_value,
                true,
                &value_format.decimal_separator,
                search_column,
            )?
        };

        let sql_query = match match_mode {
            X_MATCH_MODE_EXACT => {
                match search_mode {
                    X_SEARCH_MODE_FIRST
                    | X_SEARCH_MODE_BINARY_FIRST
                    | X_SEARCH_MODE_BINARY_LAST => {
                        self.first_row_query(columns, &format!("{search_column} = {lookup_value}"))
                    }
                    X_SEARCH_MODE_REVERSE => {
                        self.last_row_query(columns, &format!("{search_column} = {lookup_value}"))
                    }
                    _ => "".to_string(),
                }
            }
            X_MATCH_MODE_EXACT_NEXT_LARGEST => {
                match search_mode {
                    X_SEARCH_MODE_FIRST => {
                        self.first_row_query(columns, &format!("{search_column} = (SELECT MIN({search_column}) FROM {} WHERE {search_column} >= {lookup_value})", self.name))
                    }
                    X_SEARCH_MODE_REVERSE => {
                        self.last_row_query(columns, &format!("{search_column} = (SELECT MIN({search_column}) FROM {} WHERE {search_column} >= {lookup_value})", self.name))
                    }
                    X_SEARCH_MODE_BINARY_FIRST => {
                        format!("SELECT {columns} FROM {} WHERE {search_column} >= {lookup_value} ORDER BY {search_column} ASC LIMIT 1", self.name)
                    }
                    X_SEARCH_MODE_BINARY_LAST => {
                        format!("SELECT {columns} FROM {} WHERE {search_column} >= {lookup_value} ORDER BY {search_column} DESC LIMIT 1", self.name)
                    }
                    _ => "".to_string(),
                }
            }
            X_MATCH_MODE_EXACT_NEXT_SMALLEST => match search_mode {
                X_SEARCH_MODE_FIRST => {
                    self.first_row_query(columns, &format!("{search_column} = (SELECT MAX({search_column}) FROM {} WHERE {search_column} <= {lookup_value})", self.name))
                }
                X_SEARCH_MODE_REVERSE => {
                    self.last_row_query(columns, &format!("{search_column} = (SELECT MAX({search_column}) FROM {} WHERE {search_column} <= {lookup_value})", self.name))
                }
                X_SEARCH_MODE_BINARY_FIRST => {
                    format!("SELECT {columns} FROM {} WHERE {search_column} = (SELECT MAX({search_column}) FROM {} WHERE {search_column} <= {lookup_value}) ORDER BY {search_column} ASC LIMIT 1", self.name, self.name)
                }
                X_SEARCH_MODE_BINARY_LAST => {
                    format!("SELECT {columns} FROM {} WHERE {search_column} <= {lookup_value} ORDER BY {search_column} DESC LIMIT 1", self.name)
                }
                _ => "".to_string(),
            },
            X_MATCH_MODE_WILDCARD => {
                let matches = format!("{search_column} LIKE {lookup_value}");
                if search_mode == X_SEARCH_MODE_REVERSE {
                    self.last_row_query(columns, &matches)
                } else {
                    self.first_row_query(columns, &matches)
                }
            }
            _ => "".to_string(),
        };

        Ok(sql_query)
    }
}

async fn process_area_results(
    value_result: Result<RowColumnValues, Box<dyn Error + Send + Sync>>,
    table_functions: &TableFunctions,
    input: &Input,
    value_format: &ValueFormat,
) -> Option<Value> {
    let mut result: RowColumnValues = vec![];
    if let Ok(vals) = value_result {
        for inside in vals {
            let mut values: Vec<Value> = vec![];
            for val in inside {
                if let Ok(result) =
                    ParquetTable::run_functions(val, table_functions, input, value_format).await
                {
                    values.push(result);
                }
            }
            result.push(values);
        }
    }

    if !result.is_empty() {
        return Some(Value::AreaValue(result));
    }

    None
}

async fn process_results(
    value_result: Result<Vec<Value>, Box<dyn Error + Send + Sync>>,
    table_functions: &TableFunctions,
    input: &Input,
    value_format: &ValueFormat,
) -> Option<Value> {
    let mut values: Vec<Value> = vec![];

    if let Ok(vals) = value_result {
        for val in vals {
            if let Ok(result) =
                ParquetTable::run_functions(val, table_functions, input, value_format).await
            {
                values.push(result);
            }
        }
    }

    if !values.is_empty() {
        return Some(Value::VecValue(values));
    }

    None
}

async fn process_result(
    value_result: Result<Value, Box<dyn Error + Send + Sync>>,
    table_functions: &TableFunctions,
    input: &Input,
    value_format: &ValueFormat,
) -> Option<Value> {
    if let Ok(value) = value_result {
        if let Ok(result) =
            ParquetTable::run_functions(value, table_functions, input, value_format).await
        {
            return Some(result);
        }
    }
    None
}

#[async_trait]
impl CodcelTable for ParquetTable {
    fn is_only_text(&self, column: &str) -> bool {
        self.text_columns.contains(column)
    }

    /// Performs a vertical lookup (VLOOKUP) on the table.
    ///
    /// Searches for a value in the first column and returns a value from the same row
    /// in a specified column. This is equivalent to Excel's VLOOKUP function.
    ///
    /// # Arguments
    ///
    /// * `lookup_value` - The value to search for in the search column
    /// * `result_column_index` - The column(s) to return values from (e.g., `"c2"` or `"c2,c3"`)
    /// * `search_column_index` - The column to search in (typically `"c1"`)
    /// * `range` - If `Some(true)` (default), finds closest match <= lookup_value;
    ///   if `Some(false)`, requires exact match
    /// * `table_functions` - Optional functions to apply to the result value
    /// * `input` - Input context for function evaluation
    /// * `value_format` - Formatting options including decimal separator
    ///
    /// # Returns
    ///
    /// The value from the result column in the matching row.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The lookup value is not found in the search column
    /// - Column identifiers are invalid (SQL injection protection)
    /// - The query execution fails
    #[allow(clippy::too_many_arguments)]
    async fn v_lookup(
        &self,
        lookup_value: &str,
        result_column_index: &str,
        search_column_index: &str,
        range: Option<bool>,
        table_functions: &TableFunctions,
        input: &Input,
        value_format: &ValueFormat,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        // Validate column identifiers - result_column_index may be a comma-separated list
        validate_column_list(result_column_index)?;
        validate_column_list(search_column_index)?;

        let range_lookup = range.unwrap_or(true);
        if range_lookup {
            let found = self
                .approximate_row(lookup_value, search_column_index, false, value_format)
                .await?;
            if let Some(row) = found {
                let not_found = || {
                    format!(
                        "#N/A VLOOKUP: Search value {lookup_value} does not exist at column {result_column_index} for table {}",
                        self.name
                    )
                };
                return self
                    .cells_of_row(
                        result_column_index,
                        row.ok_or_else(not_found)?,
                        table_functions,
                        input,
                        value_format,
                    )
                    .await
                    .ok_or_else(|| not_found().into());
            }
        }

        let fast_literal =
            self.fast_literal(lookup_value, true, &value_format.decimal_separator, "c1");
        let (lookup_value, lookup_value_column) =
            self.search_value_column(lookup_value, true, &value_format.decimal_separator, "c1")?;
        let sql_query = if range_lookup {
            format!("SELECT {result_column_index} FROM {} WHERE {lookup_value_column} <= {lookup_value} ORDER BY {search_column_index} DESC LIMIT 1", self.name)
        } else {
            self.first_row_query(
                result_column_index,
                &format!("{lookup_value_column} = {lookup_value}"),
            )
        };
        let fast = fast_literal.map(|(literal, upper)| {
            if range_lookup {
                FastQuery::Nearest {
                    columns: result_column_index,
                    key: "c1",
                    upper,
                    literal,
                    bound: Bound::AtMost,
                    order: search_column_index,
                    descending: true,
                    by_id: false,
                }
            } else {
                FastQuery::Equal {
                    columns: result_column_index,
                    key: "c1",
                    upper,
                    literal,
                }
            }
        });

        let value_result = self.fast_query_response(&sql_query, fast).await;

        if let Some(result) =
            process_result(value_result, table_functions, input, value_format).await
        {
            return Ok(result);
        }

        // TODO: PERHAPS DO NOT RAISE AN ERROR????
        // TODO, PERHAPS RAISE AN ERROR HERE
        //    Ok("".to_string())
        Err(format!(
            "#N/A VLOOKUP: Search value {lookup_value} does not exist at column {:} for table {}",
            result_column_index, self.name
        )
        .into())
    }

    /// Finds the position of a value in a column or row (MATCH function).
    ///
    /// Searches for a specified value and returns its relative position. This is
    /// equivalent to Excel's MATCH function.
    ///
    /// # Arguments
    ///
    /// * `match_value` - The value to search for
    /// * `match_type` - Determines the match behavior:
    ///   - `Some(1)` or `None` (default): Finds largest value <= match_value (data must be ascending)
    ///   - `Some(0)`: Finds exact match only
    ///   - `Some(-1)`: Finds smallest value >= match_value (data must be descending)
    /// * `column` - The column(s) to search in (e.g., `"c1"` or `"c1,c2,c3"` for horizontal)
    /// * `row` - If `0`, performs vertical search in column; otherwise, performs horizontal
    ///   search in the specified row
    /// * `value_format` - Formatting options including decimal separator
    ///
    /// # Returns
    ///
    /// The 1-based position of the matching value.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The value is not found
    /// - Invalid match_type is provided
    /// - Column identifier is invalid
    async fn match_table(
        &self,
        match_value: &str,
        match_type: Option<i32>,
        column: &str,
        row: u32,
        value_format: &ValueFormat,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        // Validate column identifier - may be a comma-separated list
        validate_column_list(column)?;

        let match_type = match_type.unwrap_or(1);

        if match_type == 0 && match_value.contains(['*', '?', '~']) {
            // An exact MATCH takes wildcards, as an XMATCH with match mode 2 does.
            let mode = Some(X_MATCH_MODE_WILDCARD);
            return self
                .x_match(match_value, mode, None, column, row, value_format)
                .await;
        }

        if row == 0 {
            if matches!(match_type, 1 | -1) {
                let found = self
                    .approximate_row(match_value, column, match_type == -1, value_format)
                    .await?;
                if let Some(row) = found {
                    return row.map(Value::I32).ok_or_else(|| {
                        format!(
                            "#N/A MATCH: Search value {match_value} does not exist for table {} and match type {match_type}",
                            self.name
                        )
                        .into()
                    });
                }
            }
            let fast_literal =
                self.fast_literal(match_value, true, &value_format.decimal_separator, column);
            let (match_value, match_column_value) = self.search_value_column(
                match_value,
                true,
                &value_format.decimal_separator,
                column,
            )?;
            // VERTICAL COLUMN SEARCH
            let order_key = self.order_key(column);
            let sql_query = match match_type {
                -1 => {
                    format!("SELECT c0 FROM {} WHERE {match_column_value} >= {match_value} ORDER BY {order_key} ASC, c0 ASC LIMIT 1", self.name)
                }
                0 => self.first_row_query("c0", &format!("{match_column_value} = {match_value}")),
                1 => {
                    format!("SELECT c0 FROM {} WHERE {match_column_value} <= {match_value} ORDER BY {order_key} DESC, c0 DESC LIMIT 1", self.name)
                }
                _ => {
                    return Err(format!(
                        "MATCH: The match_type must be -1, 0 or 1.  {match_type:} is not permitted"
                    )
                    .into());
                }
            };

            let fast = fast_literal.map(|(literal, upper)| match match_type {
                0 => FastQuery::Equal {
                    columns: "c0",
                    key: column,
                    upper,
                    literal,
                },
                _ => FastQuery::Nearest {
                    columns: "c0",
                    key: column,
                    upper,
                    literal,
                    bound: if match_type == -1 {
                        Bound::AtLeast
                    } else {
                        Bound::AtMost
                    },
                    order: column,
                    descending: match_type != -1,
                    by_id: true,
                },
            });

            if let Ok(result) = self.fast_query_response(&sql_query, fast).await {
                return Ok(result);
            }
        } else {
            // HORIZONTAL ROW SEARCH
            // row is a u32, so it's safe to use directly in the query
            // The range can go on after the table's last column, where the cells are blank.
            let columns: Vec<&str> = column.split(',').map(str::trim).collect();
            let in_table = columns
                .iter()
                .take_while(|name| self.column_types.contains_key(**name))
                .count();
            let column = columns[..in_table.max(1)].join(",");
            let sql_query = format!(
                "SELECT {column} FROM {} WHERE c0 = {:} LIMIT 1",
                self.name, row
            );
            let fast = FastQuery::ById {
                columns: &column,
                id: i64::from(row),
            };
            let mut value_result = self.fast_query_responses(&sql_query, Some(fast)).await?;
            value_result.resize(columns.len(), Value::None);
            let position = if match_type == 0 {
                match_in_row(match_value, value_result, None, None, value_format)
            } else {
                approximate_match_in_row(match_value, value_result, match_type < 0, value_format)
            };
            if let Some(position) = position {
                return Ok(Value::I32(position));
            }
        }

        // TODO: PERHAPS DO NOT RAISE AN ERROR????
        // TODO, PERHAPS RAISE AN ERROR HERE
        //    Ok("".to_string())
        Err(format!(
            "#N/A MATCH: Search value {match_value} does not exist for table {} and match type {:}",
            self.name, match_type
        )
        .into())
    }

    /// Retrieves a value at a specific row and column position (INDEX function).
    ///
    /// Returns the value at the intersection of a row and column, or an entire row
    /// or column when one index is 0. This is equivalent to Excel's INDEX function.
    ///
    /// # Arguments
    ///
    /// * `row` - The row number (1-based), or 0 to return an entire column
    /// * `column` - The column number (1-based), or `Some(0)`/`None` to return an entire row.
    ///   When `None` and table has multiple rows, returns the specified row.
    /// * `table_functions` - Optional functions to apply to the result value(s)
    /// * `input` - Input context for function evaluation
    /// * `value_format` - Formatting options
    ///
    /// # Returns
    ///
    /// - Single `Value` when both row and column are specified
    /// - `Value::VecValue` when returning an entire row without a column, `Value::AreaValue` for column 0 and for an entire column
    /// - `Value::AreaValue` when both row and column are 0 (entire table)
    ///
    /// # Errors
    ///
    /// Returns an error if the specified row/column position does not exist.
    async fn index(
        &self,
        row: i32,
        column: Option<i32>,
        table_functions: &TableFunctions,
        input: &Input,
        value_format: &ValueFormat,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        let column = if let Some(column) = &column {
            *column
        } else {
            -1
        };

        let all_columns = self.generate_column_string();

        if row == 0 && column == 0 {
            let sql_query = format!("SELECT {} FROM {}", all_columns, self.name);
            let fast = FastQuery::All {
                columns: &all_columns,
            };

            let value_result = self.fast_query_area_responses(&sql_query, Some(fast)).await;

            if let Some(result) =
                process_area_results(value_result, table_functions, input, value_format).await
            {
                return Ok(result);
            }
        } else if row == 0 {
            let columns = if column != -1 {
                format!("c{:}", column)
            } else {
                all_columns.clone()
            };
            let sql_query = format!("SELECT {} FROM {}", columns, self.name);
            let fast = FastQuery::All { columns: &columns };

            let value_result = self.fast_query_responses(&sql_query, Some(fast)).await;

            if let Some(result) =
                process_results(value_result, table_functions, input, value_format).await
            {
                return Ok(match result {
                    // Functions such as TAKE read a list as one row.
                    Value::VecValue(cells) if column != -1 => {
                        Value::AreaValue(cells.into_iter().map(|cell| vec![cell]).collect())
                    }
                    result => result,
                });
            }
        } else if column != -1 {
            if column == 0 {
                let sql_query = format!(
                    "SELECT {} FROM {} WHERE c0 = {:} LIMIT 1",
                    all_columns, self.name, row
                );
                let fast = FastQuery::ById {
                    columns: &all_columns,
                    id: i64::from(row),
                };

                let value_result = self.fast_query_responses(&sql_query, Some(fast)).await;

                if let Some(result) =
                    process_results(value_result, table_functions, input, value_format).await
                {
                    return Ok(match result {
                        Value::VecValue(cells) => Value::AreaValue(vec![cells]),
                        result => result,
                    });
                }
            } else {
                let columns = format!("c{:}", column);
                let sql_query = format!(
                    "SELECT {} FROM {} WHERE c0 = {:} LIMIT 1",
                    columns, self.name, row
                );
                let fast = FastQuery::ById {
                    columns: &columns,
                    id: i64::from(row),
                };

                let value_result = self.fast_query_response(&sql_query, Some(fast)).await;

                if let Some(result) =
                    process_result(value_result, table_functions, input, value_format).await
                {
                    return Ok(result);
                }
            }
        } else {
            let number_rows = self.count_rows();
            if number_rows > 1 {
                let sql_query = format!(
                    "SELECT {} FROM {} WHERE c0 = {:} LIMIT 1",
                    all_columns, self.name, row
                );
                let fast = FastQuery::ById {
                    columns: &all_columns,
                    id: i64::from(row),
                };

                let value_result = self.fast_query_responses(&sql_query, Some(fast)).await;

                if let Some(result) =
                    process_results(value_result, table_functions, input, value_format).await
                {
                    return Ok(result);
                }
            } else {
                let columns = format!("c{:}", row);
                let sql_query = format!("SELECT {} FROM {} LIMIT 1", columns, self.name);
                let fast = FastQuery::First { columns: &columns };

                let value_result = self.fast_query_response(&sql_query, Some(fast)).await;

                if let Some(result) =
                    process_result(value_result, table_functions, input, value_format).await
                {
                    return Ok(result);
                }
            }
        }

        // TODO: PERHAPS DO NOT RAISE AN ERROR????
        // TODO, PERHAPS RAISE AN ERROR HERE
        //    Ok("".to_string())
        let col = if column != -1 {
            column.to_string()
        } else {
            "none".to_string()
        };
        Err(format!(
            "#REF! Index: Row {:} and column {:} position does not exist for table {}",
            row, col, self.name
        )
        .into())
    }

    /// Performs a horizontal lookup (HLOOKUP) on the table.
    ///
    /// Searches for a value in the first row and returns a value from the same column
    /// in a specified row. This is equivalent to Excel's HLOOKUP function.
    ///
    /// # Arguments
    ///
    /// * `lookup_value` - The value to search for in the header row
    /// * `row_index` - The row number to return the value from (1-based)
    /// * `range` - If `Some(true)`, finds closest match; if `Some(false)` or `None`,
    ///   requires exact match
    /// * `table_functions` - Optional functions to apply to the result value
    /// * `input` - Input context for function evaluation
    /// * `column` - The columns to search in the header row
    /// * `value_format` - Formatting options including decimal separator
    ///
    /// # Returns
    ///
    /// The value from the specified row in the matching column.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The lookup value is not found in the header row
    /// - The row index is out of bounds
    /// - The query execution fails
    #[allow(clippy::too_many_arguments)]
    async fn h_lookup(
        &self,
        lookup_value: &str,
        row_index: i32,
        range: Option<bool>,
        table_functions: &TableFunctions,
        input: &Input,
        column: &str,
        value_format: &ValueFormat,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        let range = range.unwrap_or(true);

        let match_type = if range { Some(1) } else { Some(0) };

        if let Ok(value) = self
            .match_table(lookup_value, match_type, column, 1, value_format)
            .await
        {
            // The position is one in `column`, whose first need not be the table's `c1`.
            let position = usize::try_from(value.i32(value_format)?)?;
            let found_column = column.split(',').nth(position.saturating_sub(1));
            if let Some(found_column) = found_column {
                let cell = self.cells_of_row(
                    found_column.trim(),
                    row_index,
                    table_functions,
                    input,
                    value_format,
                );
                if let Some(result) = cell.await {
                    return Ok(result);
                }
            }
        }

        // TODO: PERHAPS DO NOT RAISE AN ERROR????
        // TODO, PERHAPS RAISE AN ERROR HERE
        //    Ok("".to_string())
        Err(format!(
            "#N/A HLOOKUP: Search value {lookup_value} does not exist at row {:} for table {}",
            row_index, self.name
        )
        .into())
    }

    /// Performs an advanced lookup (XLOOKUP) with flexible match and search modes.
    ///
    /// A more powerful alternative to VLOOKUP/HLOOKUP that supports multiple match modes,
    /// search directions, and a default value when not found. This is equivalent to
    /// Excel's XLOOKUP function.
    ///
    /// # Arguments
    ///
    /// * `lookup_value` - The value to search for
    /// * `search_column` - The column to search in (e.g., `"c1"`)
    /// * `columns` - The column(s) to return values from (e.g., `"c2"` or `"c2,c3"`)
    /// * `row` - If `0`, performs vertical search; otherwise performs horizontal search
    ///   in the specified row
    /// * `if_not_found` - Optional default value to return if no match is found
    /// * `match_mode` - Determines match behavior:
    ///   - `Some(0)` (default): Exact match
    ///   - `Some(-1)`: Exact match or next smallest
    ///   - `Some(1)`: Exact match or next largest
    ///   - `Some(2)`: Wildcard match
    /// * `search_mode` - Determines search direction:
    ///   - `Some(1)` (default): Search first to last
    ///   - `Some(-1)`: Search last to first
    ///   - `Some(2)`: Binary search ascending
    ///   - `Some(-2)`: Binary search descending
    /// * `table_functions` - Optional functions to apply to the result
    /// * `input` - Input context for function evaluation
    /// * `value_format` - Formatting options including decimal separator
    ///
    /// # Returns
    ///
    /// The value(s) from the result column(s), or the `if_not_found` value if no match.
    ///
    /// # Errors
    ///
    /// Returns an error if no match is found and `if_not_found` is not provided.
    #[allow(clippy::too_many_arguments)]
    async fn x_lookup(
        &self,
        lookup_value: &str,
        search_column: &str,
        columns: &str,
        row: u32,
        if_not_found: Option<String>,
        match_mode: Option<i32>,
        search_mode: Option<i32>,
        table_functions: &TableFunctions,
        input: &Input,
        value_format: &ValueFormat,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        // Validate column identifiers - search_column may be a comma-separated list
        validate_column_list(columns)?;
        validate_column_list(search_column)?;

        if row == 0 {
            // VERTICAL SEARCH
            let sql_query = self.x_search_query(
                lookup_value,
                search_column,
                columns,
                match_mode,
                search_mode,
                value_format,
            )?;

            if !sql_query.is_empty() {
                let single_response = !columns.contains(',');
                if single_response {
                    let value_result = self.sql_query_response(&sql_query).await;
                    if let Some(result) =
                        process_result(value_result, table_functions, input, value_format).await
                    {
                        return Ok(result);
                    }
                } else {
                    let value_result = self.sql_query_responses(&sql_query).await;
                    if let Some(result) =
                        process_results(value_result, table_functions, input, value_format).await
                    {
                        return Ok(result);
                    }
                }
            }
        } else {
            // HORIZONTAL SEARCH
            // row is a u32, so it's safe to use directly in the query
            let sql_query = format!(
                "SELECT {search_column} FROM {} WHERE c0 = {:} LIMIT 1",
                self.name, row
            );
            let value_result = self.sql_query_responses(&sql_query).await?;
            if let Some(position) = match_in_row(
                lookup_value,
                value_result,
                match_mode,
                search_mode,
                value_format,
            ) {
                // The position is within the columns searched, which need not start at c1.
                let position = usize::try_from(position)?;
                let col_name = search_column
                    .split(',')
                    .nth(position.saturating_sub(1))
                    .ok_or("#N/A XLOOKUP: Position not found")?
                    .trim();
                validate_sql_identifier(col_name)?;
                let sql_query = format!(
                    "SELECT {} FROM {} WHERE c0 <> {:}",
                    col_name, self.name, row
                );
                let value_result = self.sql_query_responses(&sql_query).await;
                if let Some(result) =
                    process_results(value_result, table_functions, input, value_format).await
                {
                    return Ok(result);
                }
            }
        }

        // TODO: PERHAPS DO NOT RAISE AN ERROR????
        // TODO, PERHAPS RAISE AN ERROR HERE
        //    Ok("".to_string())
        if let Some(not_found) = if_not_found {
            Ok(Value::String(not_found))
        } else {
            Err(format!(
                "#N/A XSEARCH: Search value {lookup_value} does not exist for table {}",
                self.name
            )
            .into())
        }
    }

    /// Performs a standard lookup operation (LOOKUP function).
    ///
    /// Searches for the largest value less than or equal to the lookup value, as an approximate
    /// `VLOOKUP` does, and returns the value of another column in its row.
    ///
    /// # Arguments
    ///
    /// * `lookup_value` - The value to search for
    /// * `search_column` - The column to search in
    /// * `columns` - The column(s) to return values from
    /// * `row` - If `0`, performs vertical search; otherwise performs horizontal search
    /// * `table_functions` - Optional functions to apply to the result
    /// * `input` - Input context for function evaluation
    /// * `value_format` - Formatting options
    ///
    /// # Returns
    ///
    /// The value from the result column in the matching row.
    ///
    /// # Errors
    ///
    /// Returns an error if no match is found.
    #[allow(clippy::too_many_arguments)]
    async fn lookup(
        &self,
        lookup_value: &str,
        search_column: &str,
        columns: &str,
        row: u32,
        table_functions: &TableFunctions,
        input: &Input,
        value_format: &ValueFormat,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        validate_column_list(columns)?;
        if row == 0 {
            let found = self
                .approximate_row(lookup_value, search_column, false, value_format)
                .await?;
            if let Some(row) = found {
                let not_found = || {
                    format!(
                        "#N/A LOOKUP: Search value {lookup_value} does not exist for table {}",
                        self.name
                    )
                };
                return self
                    .cells_of_row(
                        columns,
                        row.ok_or_else(not_found)?,
                        table_functions,
                        input,
                        value_format,
                    )
                    .await
                    .ok_or_else(|| not_found().into());
            }
        }
        self.x_lookup(
            lookup_value,
            search_column,
            columns,
            row,
            None,
            Some(X_MATCH_MODE_EXACT_NEXT_SMALLEST),
            Some(X_SEARCH_MODE_REVERSE),
            table_functions,
            input,
            value_format,
        )
        .await
    }

    /// Finds the position of a value with advanced match and search modes (XMATCH function).
    ///
    /// An enhanced version of MATCH that supports additional match modes and search
    /// directions. This is equivalent to Excel's XMATCH function.
    ///
    /// # Arguments
    ///
    /// * `match_value` - The value to search for
    /// * `match_mode` - Determines match behavior:
    ///   - `Some(0)` (default): Exact match
    ///   - `Some(-1)`: Exact match or next smallest
    ///   - `Some(1)`: Exact match or next largest
    ///   - `Some(2)`: Wildcard match
    /// * `search_mode` - Determines search direction:
    ///   - `Some(1)` (default): Search first to last
    ///   - `Some(-1)`: Search last to first
    ///   - `Some(2)`: Binary search ascending
    ///   - `Some(-2)`: Binary search descending
    /// * `column` - The column(s) to search in
    /// * `row` - If `0`, performs vertical search; otherwise performs horizontal search
    ///   in the specified row
    /// * `value_format` - Formatting options including decimal separator
    ///
    /// # Returns
    ///
    /// The 1-based position of the matching value.
    ///
    /// # Errors
    ///
    /// Returns an error if no match is found.
    #[allow(clippy::too_many_arguments)]
    async fn x_match(
        &self,
        match_value: &str,
        match_mode: Option<i32>,
        search_mode: Option<i32>,
        column: &str,
        row: u32,
        value_format: &ValueFormat,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        // Validate column identifier - may be a comma-separated list
        validate_column_list(column)?;

        if row == 0 {
            // VERTICAL COLUMN SEARCH
            let sql_query = self.x_search_query(
                match_value,
                column,
                "c0",
                match_mode,
                search_mode,
                value_format,
            )?;

            if !sql_query.is_empty() {
                if let Ok(result) = self.sql_query_response(&sql_query).await {
                    return Ok(result);
                }
            }
        } else {
            // row is a u32, so it's safe to use directly in the query
            let sql_query = format!(
                "SELECT {column} FROM {} WHERE c0 = {:} LIMIT 1",
                self.name, row
            );
            let value_result = self.sql_query_responses(&sql_query).await?;
            if let Some(position) = match_in_row(
                match_value,
                value_result,
                match_mode,
                search_mode,
                value_format,
            ) {
                return Ok(Value::I32(position));
            }
        }

        // TODO: PERHAPS DO NOT RAISE AN ERROR????
        // TODO, PERHAPS RAISE AN ERROR HERE
        //    Ok("".to_string())
        Err(format!(
            "#N/A XMATCH: Search value {match_value} does not exist for table {}",
            self.name
        )
        .into())
    }

    /// Filters rows based on a condition (FILTER function).
    ///
    /// Returns all rows that match the specified condition. This is equivalent to
    /// Excel's FILTER function.
    ///
    /// # Arguments
    ///
    /// * `condition` - The filter condition to apply (e.g., column comparisons)
    /// * `if_empty` - Value to return if no rows match. If empty, the `#CALC!` error, as Excel does
    /// * `columns` - The column(s) to return (e.g., `"c1,c2,c3"`)
    /// * `table_functions` - Optional functions to apply to result values
    /// * `input` - Input context for function evaluation
    /// * `value_format` - Formatting options
    ///
    /// # Returns
    ///
    /// A `Value::AreaValue` containing all matching rows, or the `if_empty` value
    /// if no rows match.
    ///
    /// # Errors
    ///
    /// Returns an error if column identifiers are invalid.
    #[allow(clippy::too_many_arguments)]
    async fn filter(
        &self,
        condition: Condition,
        if_empty: &str,
        columns: &str,
        table_functions: &TableFunctions,
        input: &Input,
        value_format: &ValueFormat,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        // Validate column identifiers
        validate_column_list(columns)?;

        let abstract_column_types = self.get_abstract_column_types();
        // Note: condition.condition() should also perform validation/escaping internally
        let where_condition = condition.condition(abstract_column_types, value_format)?;

        let sql_query = format!(
            "SELECT {columns} FROM {} WHERE {where_condition}",
            self.name
        );

        let value_result = self.sql_query_area_responses(&sql_query).await;
        if let Some(result) =
            process_area_results(value_result, table_functions, input, value_format).await
        {
            Ok(result)
        } else if if_empty.is_empty() {
            // Excel: nothing matches and no if_empty is #CALC!
            Err(filter_no_match_error())
        } else {
            Ok(Value::String(if_empty.to_string()))
        }
    }

    /// Retrieves all rows from the table for specified columns.
    ///
    /// Returns the complete contents of the specified columns as a 2D array.
    ///
    /// # Arguments
    ///
    /// * `columns` - The column(s) to return (e.g., `"c1,c2,c3"`)
    /// * `table_functions` - Optional functions to apply to result values
    /// * `input` - Input context for function evaluation
    /// * `value_format` - Formatting options
    ///
    /// # Returns
    ///
    /// A `Value::AreaValue` containing all rows for the specified columns.
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - Column identifiers are invalid
    /// - The table is empty
    async fn select_all(
        &self,
        columns: &str,
        table_functions: &TableFunctions,
        input: &Input,
        value_format: &ValueFormat,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        // Validate column identifiers
        validate_column_list(columns)?;

        let sql_query = format!("SELECT {columns} FROM {}", self.name);

        let value_result = self.sql_query_area_responses(&sql_query).await;
        if let Some(result) =
            process_area_results(value_result, table_functions, input, value_format).await
        {
            Ok(result)
        } else {
            Err("ALL: No values found".into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn filter_with_modifiers(
        &self,
        condition: Condition,
        if_empty: &str,
        columns: &str,
        table_functions: &TableFunctions,
        input: &Input,
        value_format: &ValueFormat,
        modifiers: &SqlModifiers,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        if modifiers.is_empty() {
            return self
                .filter(
                    condition,
                    if_empty,
                    columns,
                    table_functions,
                    input,
                    value_format,
                )
                .await;
        }

        validate_column_list(columns)?;

        let abstract_column_types = self.get_abstract_column_types();
        let where_condition = condition.condition(abstract_column_types, value_format)?;

        let col_list: Vec<String> = columns
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let (order_clause, limit_clause) = build_parquet_modifier_clauses(modifiers, &col_list);

        // Aggregate query: returns a single scalar value
        if let Some(ref agg) = modifiers.aggregate {
            let select_expr = aggregate_select(
                agg,
                &col_list,
                self.get_abstract_column_types(),
                &self.mixed_columns,
                true,
            );
            let sql_query = format!(
                "SELECT {} FROM {} WHERE {}",
                select_expr, self.name, where_condition
            );
            let batches = self
                .sql_query_name_area_responses(&self.name, &self.filename, &sql_query, None)
                .await?;
            // Aggregate returns a single row with single column
            if let Some(first_row) = batches.first() {
                // NULL: there was nothing to aggregate.
                if let Some(val) = first_row.first().filter(|val| **val != Value::None) {
                    return Ok(val.clone());
                }
            }
            return Ok(Value::F64(0.0));
        }

        // Non-aggregate query with modifiers
        let sql_query = format!(
            "SELECT {columns} FROM {} WHERE {where_condition}{order_clause}{limit_clause}",
            self.name
        );

        let value_result = self.sql_query_area_responses(&sql_query).await;
        if let Some(result) =
            process_area_results(value_result, table_functions, input, value_format).await
        {
            unique_rows(result, modifiers, value_format)
        } else if if_empty.is_empty() {
            // Excel: nothing matches and no if_empty is #CALC!
            Err(filter_no_match_error())
        } else {
            Ok(Value::String(if_empty.to_string()))
        }
    }

    async fn totals_by_value(
        &self,
        columns: &[(&str, Vec<Value>)],
        total: Option<&str>,
        table_functions: &TableFunctions,
        input: &Input,
        value_format: &ValueFormat,
    ) -> Result<Option<Vec<Vec<Value>>>, Box<dyn Error + Send + Sync>> {
        let column_types = self.get_abstract_column_types();
        // A cell of another type may be one to skip, or an error.
        let is_numeric =
            |column: &str| column_types.get(column).is_some_and(ColumnType::is_numeric);
        if total.is_some_and(|total| !is_numeric(total)) {
            return Ok(None);
        }
        let mut condition_columns = Vec::with_capacity(columns.len());
        for (name, conditions) in columns {
            validate_sql_identifier(name)?;
            let column_type = column_types.get(*name).filter(|kind| can_total_by(kind));
            let Some(column_type) = column_type else {
                return Ok(None);
            };
            condition_columns.push(ConditionColumn {
                name: name.to_string(),
                column_type,
                conditions,
            });
        }
        let sql_query = totals_by_value_query(&condition_columns, total, &self.name, value_format);
        // A table without rows, or a type of column that is not a number for the query.
        let Ok(mut totals) = self.sql_query_area_responses(&sql_query).await else {
            return Ok(None);
        };
        for value in totals
            .iter_mut()
            .flat_map(|row| row.iter_mut().take(columns.len()))
        {
            let cell = std::mem::replace(value, Value::None);
            *value =
                ParquetTable::run_functions(cell, table_functions, input, value_format).await?;
        }
        Ok(Some(totals))
    }

    async fn select_all_with_modifiers(
        &self,
        columns: &str,
        table_functions: &TableFunctions,
        input: &Input,
        value_format: &ValueFormat,
        modifiers: &SqlModifiers,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        if modifiers.is_empty() {
            return self
                .select_all(columns, table_functions, input, value_format)
                .await;
        }

        validate_column_list(columns)?;

        let col_list: Vec<String> = columns
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let (order_clause, limit_clause) = build_parquet_modifier_clauses(modifiers, &col_list);

        // Aggregate query
        if let Some(ref agg) = modifiers.aggregate {
            let select_expr = aggregate_select(
                agg,
                &col_list,
                self.get_abstract_column_types(),
                &self.mixed_columns,
                false,
            );
            let sql_query = format!("SELECT {} FROM {}", select_expr, self.name);
            let batches = self
                .sql_query_name_area_responses(&self.name, &self.filename, &sql_query, None)
                .await?;
            if let Some(first_row) = batches.first() {
                // NULL: there was nothing to aggregate.
                if let Some(val) = first_row.first().filter(|val| **val != Value::None) {
                    return Ok(val.clone());
                }
            }
            return agg.of_no_numbers().unwrap_or(Ok(Value::F64(0.0)));
        }

        let sql_query = format!(
            "SELECT {columns} FROM {}{order_clause}{limit_clause}",
            self.name
        );

        let value_result = self.sql_query_area_responses(&sql_query).await;
        if let Some(result) =
            process_area_results(value_result, table_functions, input, value_format).await
        {
            unique_rows(result, modifiers, value_format)
        } else {
            Err("ALL: No values found".into())
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn x_lookup_with_modifiers(
        &self,
        lookup_value: &str,
        search_column: &str,
        columns: &str,
        row: u32,
        if_not_found: Option<String>,
        match_mode: Option<i32>,
        search_mode: Option<i32>,
        table_functions: &TableFunctions,
        input: &Input,
        value_format: &ValueFormat,
        modifiers: &SqlModifiers,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        if modifiers.is_empty() {
            return self
                .x_lookup(
                    lookup_value,
                    search_column,
                    columns,
                    row,
                    if_not_found,
                    match_mode,
                    search_mode,
                    table_functions,
                    input,
                    value_format,
                )
                .await;
        }

        // For x_lookup with modifiers, delegate to base for now
        self.x_lookup(
            lookup_value,
            search_column,
            columns,
            row,
            if_not_found,
            match_mode,
            search_mode,
            table_functions,
            input,
            value_format,
        )
        .await
    }

    /// Adds a new row to the table.
    ///
    /// **Not implemented.** `ParquetTable` is read-only and does not support write operations.
    ///
    /// # Errors
    ///
    /// Always returns an error indicating the operation is not supported.
    async fn add_row(
        &self,
        _values: Vec<Value>,
        _table_functions: &TableFunctions,
        _input: &Input,
        _value_format: &ValueFormat,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        Err("ADDROW: Not implemented for read only tables".into())
    }

    /// Updates an existing row in the table.
    ///
    /// **Not implemented.** `ParquetTable` is read-only and does not support write operations.
    ///
    /// # Errors
    ///
    /// Always returns an error indicating the operation is not supported.
    async fn update_row(
        &self,
        _id: &str,
        _values: Vec<Value>,
        _table_functions: &TableFunctions,
        _input: &Input,
        _value_format: &ValueFormat,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        Err("UPDATEROW: Not implemented for read only tables".into())
    }

    /// Deletes a row from the table.
    ///
    /// **Not implemented.** `ParquetTable` is read-only and does not support write operations.
    ///
    /// # Errors
    ///
    /// Always returns an error indicating the operation is not supported.
    async fn delete_row(
        &self,
        _id: &str,
        _table_functions: &TableFunctions,
        _input: &Input,
        _value_format: &ValueFormat,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        Err("DELETEROW: Not implemented for read only tables".into())
    }

    /// Reads a specific row by ID.
    ///
    /// **Not implemented.** Use `index()` or `filter()` instead for row retrieval.
    ///
    /// # Errors
    ///
    /// Always returns an error indicating the operation is not supported.
    async fn read_row(
        &self,
        _id: &str,
        _table_functions: &TableFunctions,
        _input: &Input,
        _value_format: &ValueFormat,
    ) -> Result<Value, Box<dyn Error + Send + Sync>> {
        Err("READROW: Not implemented for read only tables".into())
    }
}
