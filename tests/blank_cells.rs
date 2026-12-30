// SPDX-FileCopyrightText: Copyright (c) 2026 Codcel
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// This file is part of Codcel (https://codcel.io).
// See LICENSE-MIT and LICENSE-APACHE in the project root.

#![allow(
    clippy::unwrap_used,
    clippy::panic,
    reason = "clippy's allow-*-in-tests keys do not reach helper functions of a test target"
)]

//! A table with blank cells (NULLs), where Excel keeps each blank in its place, sorts it last and
//! compares it as 0 or "".

use codcel_calculation_engine::condition_base::{
    average_ifs, count_ifs, max_ifs, min_ifs, sum_ifs,
};
use codcel_calculation_engine::excel_error::{err_to_box, ExcelError};
use codcel_calculation_engine::input::Input;
use codcel_calculation_engine::value::Value;
use codcel_calculation_engine::value_format::ValueFormat;
use codcel_parquet_engine::ParquetTable;
use codcel_table_engine::codcel_table::CodcelTable;
use codcel_table_engine::condition::{Condition, ConditionValue};
use codcel_table_engine::sql_modifiers::{SqlAggregate, SqlModifiers};
use codcel_table_engine::table_constants::BLANK_LOOKUP_VALUE;
use codcel_table_engine::table_functions::TableFunctions;
use datafusion::arrow::array::{
    ArrayRef, BooleanArray, Float64Array, Int32Array, StringArray, UInt32Array,
};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::parquet::arrow::ArrowWriter;
use std::collections::HashMap;
use std::error::Error;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// | c1 | c2     | c3     | c4 |
/// |----|--------|--------|----|
/// | A1 | x      | 1      | b  |
/// | A2 | y      | 2      | B  |
/// | A3 | *blank*| 3      | a  |
/// | A4 | x      | *blank*| A  |
/// | A5 | None   | 5      | c  |
/// | A6 | *blank*| 6      | b  |
async fn table(name: &str) -> ParquetTable {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("parquet-blank-cells");
    std::fs::create_dir_all(&dir).unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("c1", DataType::Utf8, false),
        Field::new("c2", DataType::Utf8, true),
        Field::new("c3", DataType::Int32, true),
        Field::new("c4", DataType::Utf8, false),
        Field::new("c5", DataType::Utf8, false),
    ]));
    let names = vec![Some("x"), Some("y"), None, Some("x"), Some("None"), None];
    let numbers = vec![Some(1), Some(2), Some(3), None, Some(5), Some(6)];
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(vec!["A1", "A2", "A3", "A4", "A5", "A6"])),
        Arc::new(StringArray::from(names)),
        Arc::new(Int32Array::from(numbers)),
        Arc::new(StringArray::from(vec!["b", "B", "a", "A", "c", "b"])),
        // A blank text cell of a sheet, as it is stored.
        Arc::new(StringArray::from(vec!["p", "", "q", "r", "s", "t"])),
    ];
    open(&dir, name, schema, columns).await
}

/// The table, in a file of its own: tests run at the same time.
async fn open(dir: &Path, name: &str, schema: Arc<Schema>, columns: Vec<ArrayRef>) -> ParquetTable {
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
    let file = File::create(dir.join(format!("{name}_xyz0.parquet"))).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    ParquetTable::init(
        dir.join(format!("{name}.parquet"))
            .to_string_lossy()
            .into_owned(),
        &format!("{name}.parquet"),
    )
    .await
    .unwrap_or_else(|e| panic!("init {name}: {e}"))
}

/// The cells of a column that a query gave, as text; a blank is `-`.
fn column(value: Value) -> Vec<String> {
    let Value::AreaValue(rows) = value else {
        panic!("not a grid: {value:?}")
    };
    rows.into_iter()
        .map(|row| match row.as_slice() {
            [Value::None] => "-".to_string(),
            [cell] => cell.raw_string(),
            _ => panic!("not one column: {row:?}"),
        })
        .collect()
}

async fn select(table: &ParquetTable, columns: &str, modifiers: &SqlModifiers) -> Value {
    let format = ValueFormat::from_language("en-US");
    let input = Input::new("test", format.clone());
    let functions = TableFunctions::none();
    table
        .select_all_with_modifiers(columns, &functions, &input, &format, modifiers)
        .await
        .unwrap()
}

async fn filter(table: &ParquetTable, condition: Condition) -> Vec<String> {
    let format = ValueFormat::from_language("en-US");
    let input = Input::new("test", format.clone());
    let functions = TableFunctions::none();
    column(
        table
            .filter(condition, "", "c1", &functions, &input, &format)
            .await
            .unwrap(),
    )
}

fn compare(name: &str, operator: &str, value: Value) -> Condition {
    Condition::new(
        ConditionValue::Columns(name.to_string(), false),
        operator,
        ConditionValue::Value(value, false),
    )
}

#[tokio::test]
async fn unique_keeps_the_first_of_each_and_ignores_case() {
    let table = table("unique").await;
    let unique = SqlModifiers {
        distinct: true,
        ..Default::default()
    };
    assert_eq!(
        column(select(&table, "c2", &unique).await),
        ["x", "y", "-", "None"]
    );
    assert_eq!(column(select(&table, "c4", &unique).await), ["b", "a", "c"]);
    let second_and_third = SqlModifiers {
        limit_offset: Some((2, 1)),
        ..unique
    };
    assert_eq!(
        column(select(&table, "c4", &second_and_third).await),
        ["a", "c"]
    );
}

#[tokio::test]
async fn blanks_sort_last_both_ways() {
    let table = table("sort").await;
    for (descending, expected) in [
        (false, ["1", "2", "3", "5", "6", "-"]),
        (true, ["6", "5", "3", "2", "1", "-"]),
    ] {
        let sort = SqlModifiers {
            order_by: Some(vec![(1, descending)]),
            ..Default::default()
        };
        assert_eq!(column(select(&table, "c3", &sort).await), expected);
    }
}

#[tokio::test]
async fn a_blank_keeps_its_place_in_a_row() {
    let table = table("rows").await;
    let Value::AreaValue(rows) = select(&table, "c2,c3", &SqlModifiers::default()).await else {
        panic!("not a grid")
    };
    assert!(rows.iter().all(|row| row.len() == 2), "{rows:?}");
    assert_eq!(rows[2], [Value::None, Value::I32(3)]);
    assert_eq!(rows[3], [Value::String("x".to_string()), Value::None]);
}

#[tokio::test]
async fn conditions_read_a_blank_as_zero_or_empty_text() {
    let table = table("conditions").await;
    let empty = || Value::String(String::new());
    assert_eq!(
        filter(&table, compare("c2", "=", empty())).await,
        ["A3", "A6"]
    );
    assert_eq!(
        filter(&table, compare("c2", "<>", empty())).await,
        ["A1", "A2", "A4", "A5"]
    );
    let none = Value::String("None".to_string());
    assert_eq!(filter(&table, compare("c2", "=", none)).await, ["A5"]);
    assert_eq!(
        filter(&table, compare("c3", "=", Value::I32(0))).await,
        ["A4"]
    );
    assert_eq!(
        filter(&table, compare("c3", "<", Value::I32(3))).await,
        ["A1", "A2", "A4"]
    );
}

#[tokio::test]
async fn count_skips_blanks() {
    let table = table("count").await;
    let count = SqlModifiers {
        aggregate: Some(SqlAggregate::CountNumbers),
        ..Default::default()
    };
    let format = ValueFormat::from_language("en-US");
    let counted = select(&table, "c3", &count).await;
    assert_eq!(counted.f64(&format).unwrap(), 5.0);
}

/// XLOOKUP on `search`, returning c1.
async fn x_lookup(table: &ParquetTable, value: &str, search: &str, modes: (i32, i32)) -> String {
    let found = table
        .x_lookup(
            value,
            search,
            "c1",
            0,
            Some("none".to_string()),
            Some(modes.0),
            Some(modes.1),
            &TableFunctions::none(),
            &Input::new("test", ValueFormat::from_language("en-US")),
            &ValueFormat::from_language("en-US"),
        )
        .await
        .unwrap();
    found.string(&ValueFormat::from_language("en-US")).unwrap()
}

#[tokio::test]
async fn x_lookup_of_a_blank_finds_the_blank_cell() {
    let table = table("x_lookup_blank").await;
    assert_eq!(
        x_lookup(&table, BLANK_LOOKUP_VALUE, "c2", (0, 1)).await,
        "A3"
    );
    assert_eq!(
        x_lookup(&table, BLANK_LOOKUP_VALUE, "c2", (0, -1)).await,
        "A6"
    );
    assert_eq!(
        x_lookup(&table, BLANK_LOOKUP_VALUE, "c3", (0, 1)).await,
        "A4"
    );
    assert_eq!(
        x_lookup(&table, BLANK_LOOKUP_VALUE, "c1", (0, 1)).await,
        "none"
    );
    assert_eq!(x_lookup(&table, "", "c2", (0, 1)).await, "none");
}

#[tokio::test]
async fn x_lookup_finds_the_last_and_the_nearest() {
    let table = table("x_lookup_last").await;
    assert_eq!(x_lookup(&table, "x", "c2", (0, 1)).await, "A1");
    assert_eq!(x_lookup(&table, "x", "c2", (0, -1)).await, "A4");
    // c4 is b, B, a, A, c, b: the nearest above "0" is "a".
    assert_eq!(x_lookup(&table, "aa", "c4", (1, 1)).await, "A1");
    assert_eq!(x_lookup(&table, "aa", "c4", (-1, 1)).await, "A3");
}

/// The table `T_Grid` of codcel-tests/crud-rows, with Excel's results from its `saved.tsv`.
#[tokio::test]
async fn x_match_along_a_row_finds_the_nearest() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("parquet-blank-cells");
    std::fs::create_dir_all(&dir).unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("c0", DataType::Int32, false),
        Field::new("c1", DataType::Utf8, false),
        Field::new("c2", DataType::Int32, false),
        Field::new("c3", DataType::Int32, false),
        Field::new("c4", DataType::Int32, false),
        Field::new("c5", DataType::Int32, false),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(vec![1, 2, 3])),
        Arc::new(StringArray::from(vec!["Bob", "Ann", "Cy"])),
        Arc::new(Int32Array::from(vec![10, 40, 20])),
        Arc::new(Int32Array::from(vec![20, 10, 30])),
        Arc::new(Int32Array::from(vec![30, 60, 20])),
        Arc::new(Int32Array::from(vec![40, 20, 30])),
    ];
    let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
    let file = File::create(dir.join("grid_xyz0.parquet")).unwrap();
    let mut writer = ArrowWriter::try_new(file, schema, None).unwrap();
    writer.write(&batch).unwrap();
    writer.close().unwrap();
    let path = dir.join("grid.parquet").to_string_lossy().into_owned();
    let table = ParquetTable::init(path, "grid.parquet").await.unwrap();
    // An exact MATCH takes wildcards, down a column and along a row.
    for (value, columns, row, position) in [
        ("?y", "c1", 0, Some(3)),
        ("*z", "c1", 0, None),
        ("C~y", "c1", 0, Some(3)),
        ("1*", "c2", 0, None),
        ("an*", "c1,c2,c3", 2, Some(1)),
    ] {
        let format = ValueFormat::from_language("en-US");
        let found = table
            .match_table(value, Some(0), columns, row, &format)
            .await;
        assert_eq!(found.ok(), position.map(Value::I32), "{value} in {columns}");
    }

    let format = ValueFormat::from_language("en-US");
    let (numbers, all) = ("c2,c3,c4,c5", "c1,c2,c3,c4,c5");
    // value, columns, row, match mode, search mode, position
    let cases = [
        ("25", numbers, 1, 0, 1, None),
        ("25", numbers, 1, -1, 1, Some(2)),
        ("25", numbers, 1, 1, 1, Some(3)),
        ("25", numbers, 2, -1, 1, Some(4)),
        ("25", numbers, 2, 1, 1, Some(1)),
        ("25", numbers, 3, -1, -1, Some(3)),
        ("25", numbers, 3, 1, -1, Some(4)),
        ("1", numbers, 2, -1, 1, None),
        ("99", numbers, 2, 1, 1, None),
        ("an*", all, 2, 2, 1, Some(1)),
        ("99", all, 2, 1, 1, Some(1)),
    ];
    for (value, columns, row, match_mode, search_mode, position) in cases {
        let (modes, search) = (Some(match_mode), Some(search_mode));
        let found = table
            .x_match(value, modes, search, columns, row, &format)
            .await;
        let case = format!("{value:?} in {columns} of row {row}, {match_mode}, {search_mode}");
        assert_eq!(found.ok(), position.map(Value::I32), "{case}");
    }
}

#[tokio::test]
async fn totals_of_a_text_column_are_excel_s() {
    let table = table("text_totals").await;
    let (functions, format) = (TableFunctions::none(), ValueFormat::from_language("en-US"));
    let input = Input::new("", format.clone());
    for (aggregate, expected) in [
        (SqlAggregate::Sum, Some(0.0)),
        (SqlAggregate::Max, Some(0.0)),
        (SqlAggregate::Average, None),
    ] {
        let modifiers = SqlModifiers {
            aggregate: Some(aggregate),
            ..Default::default()
        };
        let found = table
            .select_all_with_modifiers("c1", &functions, &input, &format, &modifiers)
            .await;
        match expected {
            Some(total) => assert_eq!(found.unwrap(), Value::F64(total)),
            None => assert!(found.unwrap_err().to_string().contains("#DIV/0!")),
        }
    }
}

#[tokio::test]
async fn counta_leaves_out_blank_text_cells() {
    let table = table("counted_text").await;
    let (functions, format) = (TableFunctions::none(), ValueFormat::from_language("en-US"));
    let input = Input::new("", format.clone());
    let modifiers = SqlModifiers {
        aggregate: Some(SqlAggregate::CountA),
        ..Default::default()
    };
    // c2 has two blank cells, c3 one, and c5 an empty text.
    for (columns, expected) in [("c2", 4.0), ("c3", 5.0), ("c2,c3", 9.0), ("c5", 5.0)] {
        let found = table
            .select_all_with_modifiers(columns, &functions, &input, &format, &modifiers)
            .await
            .unwrap();
        assert_eq!(found.f64(&format).unwrap(), expected, "{columns}");
    }
}

/// Excel's results (codcel-tests/approximate-lookups, `WideMatch...`): the cells are not sorted.
#[tokio::test]
async fn approximate_lookups_need_no_order() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("parquet-blank-cells");
    std::fs::create_dir_all(&dir).unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("c0", DataType::Int32, false),
        Field::new("c1", DataType::Int32, true),
        Field::new("c2", DataType::Int32, true),
    ]));
    let any = [
        Some(40),
        Some(10),
        Some(60),
        Some(5),
        None,
        Some(30),
        Some(80),
        Some(20),
    ];
    let down = [90, 70, 70, 50, 40, 40, 20, 5];
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from((1..=8).collect::<Vec<i32>>())),
        Arc::new(Int32Array::from(any.to_vec())),
        Arc::new(Int32Array::from(down.to_vec())),
    ];
    let table = open(&dir, "no_order", schema, columns).await;
    let format = ValueFormat::from_language("en-US");
    for (value, column, match_type, expected) in [
        ("35", "c1", None, Some(6)),
        ("1E+99", "c1", Some(1), Some(8)),
        ("1", "c1", Some(1), None),
        ("30", "c2", Some(-1), Some(6)),
        ("99", "c2", Some(-1), None),
    ] {
        let found = table
            .match_table(value, match_type, column, 0, &format)
            .await;
        match expected {
            Some(row) => assert_eq!(found.unwrap().i32(&format).unwrap(), row, "{value}"),
            None => assert!(
                found.unwrap_err().to_string().starts_with("#N/A"),
                "{value}"
            ),
        }
    }
    // The table ends at c2: the cells after it are blank.
    let past_end = table
        .match_table("50", None, "c1,c2,c3,c4,c5", 1, &format)
        .await;
    assert_eq!(past_end.unwrap().i32(&format).unwrap(), 1);
    let input = Input::new("test", ValueFormat::from_language("en-US"));
    let functions = TableFunctions::none();
    let found = table
        .v_lookup("35", "c2", "c1", None, &functions, &input, &format)
        .await;
    assert_eq!(found.unwrap().i32(&format).unwrap(), 40);
}

/// A column of text returns its marked numbers and booleans as such, and HLOOKUP counts the columns
/// it is given, whose first is not the table's `c1` here.
#[tokio::test(flavor = "multi_thread")]
async fn marked_cells_have_their_own_type() {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("parquet-marked-cells");
    std::fs::create_dir_all(&dir).unwrap();
    let schema = Arc::new(Schema::new(vec![
        Field::new("c0", DataType::UInt32, false),
        Field::new("c2", DataType::Utf8, false),
        Field::new("c3", DataType::Utf8, false),
        Field::new("c4", DataType::Utf8, false),
    ]));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(UInt32Array::from(vec![1, 2, 3])),
        Arc::new(StringArray::from(vec!["one", "*N*5", "7"])),
        Arc::new(StringArray::from(vec!["two", "*B*true", "x"])),
        Arc::new(StringArray::from(vec!["three", "*N*2.5", "y"])),
    ];
    let table = open(&dir, "marked", schema, columns).await;
    let functions = TableFunctions::none();
    let format = ValueFormat::from_language("en-US");
    let input = Input::new("test", format.clone());
    let look = async |key: &str, row: i32| {
        let columns = "c2,c3,c4";
        table
            .h_lookup(key, row, Some(false), &functions, &input, columns, &format)
            .await
    };
    assert!(matches!(look("one", 2).await, Ok(Value::F64(n)) if n == 5.0));
    assert!(matches!(look("two", 2).await, Ok(Value::Bool(true))));
    assert!(matches!(look("three", 2).await, Ok(Value::F64(n)) if n == 2.5));
    assert!(matches!(look("one", 3).await, Ok(Value::String(text)) if text == "7"));
    assert!(look("four", 2).await.is_err());
}

/// A column of text with numbers and booleans in it, which the file marks as one (c2), and the same
/// cells in one that is not marked (c3).
async fn mixed(name: &str) -> ParquetTable {
    let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("parquet-mixed-columns");
    std::fs::create_dir_all(&dir).unwrap();
    let metadata = HashMap::from([("codcel.mixed".to_string(), "true".to_string())]);
    let schema = Arc::new(Schema::new(vec![
        Field::new("c1", DataType::Int32, false),
        Field::new("c2", DataType::Utf8, true).with_metadata(metadata),
        Field::new("c3", DataType::Utf8, true),
    ]));
    let cells = vec!["7", "x", "true", "", "12.5", "007"];
    let columns: Vec<ArrayRef> = vec![
        Arc::new(Int32Array::from(vec![1, 2, 3, 4, 5, 6])),
        Arc::new(StringArray::from(cells.clone())),
        Arc::new(StringArray::from(cells)),
    ];
    open(&dir, name, schema, columns).await
}

#[tokio::test]
async fn the_cells_of_a_mixed_column_have_their_types() {
    let table = mixed("types").await;
    let Value::AreaValue(rows) = select(&table, "c2,c3", &SqlModifiers::default()).await else {
        panic!("not a grid")
    };
    let cells: Vec<Value> = rows.iter().map(|row| row[0].clone()).collect();
    assert!(
        matches!(
            cells.as_slice(),
            [Value::F64(seven), Value::String(_), Value::Bool(true), Value::None, Value::F64(_), Value::String(code)]
                if *seven == 7.0 && code == "007"
        ),
        "{cells:?}"
    );
    // A column of text alone keeps "7".
    assert!(rows.iter().all(|row| matches!(row[1], Value::String(_))));
}

#[tokio::test]
async fn totals_of_a_mixed_column_are_of_its_numbers() {
    let table = mixed("totals").await;
    let format = ValueFormat::from_language("en-US");
    for (aggregate, column, expected) in [
        (SqlAggregate::Sum, "c2", 26.5),
        (SqlAggregate::Max, "c2", 12.5),
        (SqlAggregate::CountNumbers, "c2", 3.0),
        (SqlAggregate::Sum, "c3", 0.0),
    ] {
        let modifiers = SqlModifiers {
            aggregate: Some(aggregate.clone()),
            ..Default::default()
        };
        let total = select(&table, column, &modifiers).await;
        let total = total.f64(&format).unwrap();
        assert_eq!(total, expected, "{aggregate:?} of {column}");
    }
}

/// Excel's results (codcel-tests/mixed-columns, `By...`), with 007 read as a number.
#[tokio::test]
async fn a_condition_on_a_mixed_column_compares_by_type() {
    let table = mixed("conditions").await;
    for (operator, value, rows) in [
        ("=", Value::I32(7), "1 6"),
        ("<>", Value::I32(7), "2 3 4 5"),
        (">", Value::I32(7), "2 3 5"),
        ("<", Value::F64(12.5), "1 4 6"),
        ("=", Value::I32(0), "4"),
        ("=", Value::Bool(true), "3"),
        ("=", Value::String("X".to_string()), "2"),
        (">", Value::String("w".to_string()), "2 3"),
    ] {
        let case = format!("{operator} {value:?}");
        let found = filter(&table, compare("c2", operator, value)).await;
        assert_eq!(found.join(" "), rows, "{case}");
    }
}

/// SUMIF and COUNTIF of the rows put together by value are those of the cells themselves.
#[tokio::test]
async fn totals_by_value_are_those_of_the_cells() {
    let texts = [
        Some("Bath"),
        Some("BATH"),
        Some("bath "),
        Some("Bathwick"),
        Some("a*b"),
        Some("it's"),
        Some("Zürich"),
        Some("ZÜRICH"),
        Some("7"),
        Some("7.0"),
        Some("007"),
        Some("true"),
        Some("*F*unknown"),
        Some("*N*7"),
        Some("50%"),
        Some("#N/A"),
        Some(""),
        None,
    ];
    let numbers = [
        Some(7.0),
        Some(-3.5),
        Some(0.0),
        None,
        Some(1e12),
        Some(f64::NAN),
        Some(7.0),
        Some(12.25),
        None,
        Some(0.1),
        Some(5.0),
        Some(6.0),
        Some(-0.0),
        Some(8.0),
        Some(9.0),
        Some(10.0),
        Some(11.0),
        Some(13.0),
    ];
    let mixed = [
        Some("7"),
        Some("x"),
        Some("true"),
        Some(""),
        Some("12.5"),
        Some("007"),
        None,
        Some("X"),
        Some("-1"),
        Some("7"),
        Some("false"),
        Some("xy"),
        Some("0"),
        Some("y"),
        Some("2"),
        Some("3"),
        Some("4"),
        Some("5"),
    ];
    let marked = |name: &str, mark: &str| {
        let metadata = HashMap::from([(mark.to_string(), "1".to_string())]);
        Field::new(name, DataType::Utf8, true).with_metadata(metadata)
    };
    let schema = Schema::new(vec![
        Field::new("c1", DataType::Utf8, true),
        Field::new("c2", DataType::Float64, true),
        Field::new("c3", DataType::Int32, true),
        Field::new("c4", DataType::Boolean, true),
        marked("c5", "codcel.mixed"),
        marked("c6", "codcel.text"),
        Field::new("c7", DataType::Float64, true),
    ]);
    let whole = numbers.map(|number| number.filter(|n| n.abs() < 1e6).map(|n| n as i32));
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from(texts.to_vec())),
        Arc::new(Float64Array::from(numbers.to_vec())),
        Arc::new(Int32Array::from(whole.to_vec())),
        Arc::new(BooleanArray::from_iter(
            (0..18).map(|n| (n % 3 != 0).then_some(n % 2 == 0)),
        )),
        Arc::new(StringArray::from(mixed.to_vec())),
        Arc::new(StringArray::from(texts.to_vec())),
        Arc::new(Float64Array::from_iter(
            (0..18).map(|n| (n != 4).then(|| 2f64.powi(n))),
        )),
    ];
    let table = {
        let dir = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("parquet-blank-cells");
        std::fs::create_dir_all(&dir).unwrap();
        open(&dir, "by_value", Arc::new(schema), columns).await
    };
    // As a generated project reads a cell.
    let blank = |cell: Value| match cell {
        Value::String(text) if text.is_empty() => Value::None,
        cell if cell.is_none() => Value::None,
        cell => cell,
    };
    let format = ValueFormat::default();
    let (input, functions) = (Input::new("", format.clone()), TableFunctions::none());
    let cells = |column: &'static str| {
        let (table, input, functions, format) = (&table, &input, &functions, &format);
        async move {
            let cells = table
                .select_all(column, functions, input, format)
                .await
                .unwrap();
            let cells = cells.into_area_of_value().unwrap().into_iter();
            Value::AreaValue(
                cells
                    .map(|row| row.into_iter().map(blank).collect())
                    .collect(),
            )
        }
    };
    let mut conditions = vec![
        Value::None,
        Value::I32(7),
        Value::Bool(true),
        Value::F64(-3.5),
    ];
    conditions.push(Value::VecValue(vec![
        Value::I32(7),
        Value::String("Bath".to_string()),
    ]));
    for value in [
        "",
        "7",
        "0",
        "-3.5",
        "Bath",
        "bath*",
        "*ATH*",
        "?ath",
        "a~*b",
        "it's",
        "zürich",
        "ZÜ*",
        "true",
        "#N/A",
        "50%",
        "x",
        "12.5",
        "6.5",
        "*",
        "*F*unknown",
    ] {
        for operator in ["", "=", "<>", "<", "<=", ">", ">="] {
            conditions.push(Value::String(format!("{operator}{value}")));
        }
    }
    // The numbers of a result, one for each condition when there are several.
    let numbers = |result: Result<Value, Box<dyn Error + Send + Sync>>| -> Vec<String> {
        let number = |value: &Value| match value {
            Value::Error(error) => err_to_box(*error).to_string(),
            // 0 and -0 are the same number.
            value => (value.f64(&format).unwrap() + 0.0).to_string(),
        };
        match result {
            Ok(Value::VecValue(results)) => results.iter().map(number).collect(),
            Ok(result) => vec![number(&result)],
            Err(error) => vec![error.to_string()],
        }
    };
    let amounts = [("c7", cells("c7").await), ("c2", cells("c2").await)];
    let mut ranges = Vec::new();
    for column in ["c1", "c2", "c3", "c4", "c5", "c6"] {
        ranges.push((column, cells(column).await));
    }
    // One condition, and two on the same column or on others.
    let mut cases = Vec::new();
    for (index, range) in ranges.iter().enumerate() {
        for (place, condition) in conditions.iter().enumerate() {
            cases.push(vec![(range, condition)]);
            for (step, other) in [(7, index), (11, index + 1), (30, index + 3)] {
                let other = &ranges[other % ranges.len()];
                let second = &conditions[(place + step) % conditions.len()];
                cases.push(vec![(range, condition), (other, second)]);
            }
        }
    }
    for case in cases {
        let mut columns: Vec<(&str, Vec<Value>)> = Vec::new();
        for ((column, _), condition) in &case {
            match columns.iter_mut().find(|(name, _)| name == column) {
                Some((_, conditions)) => conditions.push((*condition).clone()),
                None => columns.push((*column, vec![(*condition).clone()])),
            }
        }
        let any: Vec<(&str, Vec<Value>)> =
            columns.iter().map(|(name, _)| (*name, vec![])).collect();
        let pairs = |range: &dyn Fn(&str) -> Value| {
            let pairs = case
                .iter()
                .flat_map(|((column, _), condition)| [range(column), (*condition).clone()]);
            Value::VecValue(pairs.collect())
        };
        let raw = |name: &str| {
            ranges
                .iter()
                .find(|(column, _)| *column == name)
                .unwrap()
                .1
                .clone()
        };
        for (total, amounts) in &amounts {
            for columns in [&columns, &any] {
                let groups = table
                    .totals_by_value(columns, Some(total), &functions, &input, &format)
                    .await
                    .unwrap()
                    .unwrap();
                let part = |index: usize| {
                    let cells = groups.iter().map(|group| vec![blank(group[index].clone())]);
                    Value::AreaValue(cells.collect())
                };
                let last = columns.len();
                let grouped = pairs(&|name| {
                    part(
                        columns
                            .iter()
                            .position(|(column, _)| *column == name)
                            .unwrap(),
                    )
                });
                let of = |index| numbers(sum_ifs(part(index), grouped.clone(), false, &format));
                let conditions: Vec<_> = case.iter().map(|((column, _), c)| (column, c)).collect();
                let name = format!("{total} for {conditions:?}: {groups:?}");
                assert_eq!(
                    of(last),
                    numbers(count_ifs(pairs(&raw), &format)),
                    "COUNTIFS {name}"
                );
                let sums = of(last + 2);
                let expected = numbers(sum_ifs(amounts.clone(), pairs(&raw), false, &format));
                assert_eq!(sums, expected, "SUMIFS {name}");
                let averages: Vec<String> = sums
                    .into_iter()
                    .zip(of(last + 1))
                    .map(
                        |(sum, count)| match (sum.parse::<f64>(), count.parse::<f64>()) {
                            (Ok(_), Ok(0.0)) => err_to_box(ExcelError::Div0).to_string(),
                            (Ok(sum), Ok(count)) => (sum / count).to_string(),
                            _ => sum,
                        },
                    )
                    .collect();
                let expected = numbers(average_ifs(amounts.clone(), pairs(&raw), false, &format));
                assert_eq!(averages, expected, "AVERAGEIFS {name}");
                // The least of a group with an error is the error, which its total has.
                let extreme = |index: usize| {
                    let cells = groups.iter().map(|group| {
                        let is_error =
                            matches!(group[last + 2], Value::F64(total) if total.is_nan());
                        vec![group[if is_error { last + 2 } else { index }].clone()]
                    });
                    Value::AreaValue(cells.collect())
                };
                let least = numbers(min_ifs(extreme(last + 3), grouped.clone(), false, &format));
                let expected = numbers(min_ifs(amounts.clone(), pairs(&raw), false, &format));
                assert_eq!(least, expected, "MINIFS {name}");
                let greatest = numbers(max_ifs(extreme(last + 4), grouped.clone(), false, &format));
                let expected = numbers(max_ifs(amounts.clone(), pairs(&raw), false, &format));
                assert_eq!(greatest, expected, "MAXIFS {name}");
            }
        }
    }
    // Cells that a total skips, or that are its error, are for the caller to read.
    for total in ["c1", "c4", "c5"] {
        let any = [("c2", vec![])];
        let groups = table.totals_by_value(&any, Some(total), &functions, &input, &format);
        assert!(groups.await.unwrap().is_none(), "{total}");
    }
}
