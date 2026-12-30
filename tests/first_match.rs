// SPDX-FileCopyrightText: Copyright (c) 2026 Codcel
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// This file is part of Codcel (https://codcel.io).
// See LICENSE-MIT and LICENSE-APACHE in the project root.

#![allow(
    clippy::unwrap_used,
    reason = "clippy's allow-*-in-tests keys do not reach helper functions of a test target"
)]

//! Which row a lookup finds when several match, in a table too large for memory. Its files are
//! read in parallel, and the first file is large and has its match in its last row, so a query without
//! an order finds the match of another file sooner.

use codcel_calculation_engine::input::Input;
use codcel_calculation_engine::value::Value;
use codcel_calculation_engine::value_format::ValueFormat;
use codcel_parquet_engine::ParquetTable;
use codcel_table_engine::codcel_table::CodcelTable;
use codcel_table_engine::table_constants::BLANK_LOOKUP_VALUE;
use codcel_table_engine::table_functions::TableFunctions;
use datafusion::arrow::array::{ArrayRef, Float64Array, StringArray, UInt32Array};
use datafusion::arrow::datatypes::{DataType, Field, Schema};
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::parquet::arrow::ArrowWriter;
use std::fs::File;
use std::path::Path;
use std::sync::Arc;

/// The rows of the first file, and of each file after it: those are read in no time.
const ROWS: u32 = 500_000;
const FEW_ROWS: u32 = 10;
const FILES: u32 = 4;
/// The rows that match: the last of the first file and the first of each other file.
const FIRST: i32 = 500_000;
const LAST: i32 = 500_021;

/// Column c1 has text, c2 a number that is the row's own, c3 a number and c4 text, or a blank where
/// the row matches.
fn write_files(directory: &Path) {
    let schema = Arc::new(Schema::new(vec![
        Field::new("c0", DataType::UInt32, false),
        Field::new("c1", DataType::Utf8, false),
        Field::new("c2", DataType::Float64, false),
        Field::new("c3", DataType::Float64, false),
        Field::new("c4", DataType::Utf8, true),
    ]));
    for file in 0..FILES {
        let rows = match file {
            0 => 1..=ROWS,
            _ => ROWS + (file - 1) * FEW_ROWS + 1..=ROWS + file * FEW_ROWS,
        };
        let matches = |row: u32| row == ROWS || (row > ROWS && row % FEW_ROWS == 1);
        let columns: Vec<ArrayRef> = vec![
            Arc::new(UInt32Array::from_iter_values(rows.clone())),
            Arc::new(StringArray::from_iter_values(rows.clone().map(|row| {
                if matches(row) {
                    "Zed".to_string()
                } else {
                    format!("Town {}", row % 400)
                }
            }))),
            Arc::new(Float64Array::from_iter_values(rows.clone().map(f64::from))),
            Arc::new(Float64Array::from_iter_values(rows.clone().map(|row| {
                if matches(row) {
                    7.5
                } else {
                    100.0
                }
            }))),
            Arc::new(
                rows.map(|row| (!matches(row)).then_some("x"))
                    .collect::<StringArray>(),
            ),
        ];
        let batch = RecordBatch::try_new(Arc::clone(&schema), columns).unwrap();
        let path = directory.join(format!("first_match_xyz{file}.parquet"));
        let mut writer =
            ArrowWriter::try_new(File::create(path).unwrap(), Arc::clone(&schema), None).unwrap();
        writer.write(&batch).unwrap();
        writer.close().unwrap();
    }
}

async fn table(directory: &Path) -> ParquetTable {
    let path = directory
        .join("first_match.parquet")
        .to_string_lossy()
        .into_owned();
    ParquetTable::init(path, "first_match.parquet")
        .await
        .unwrap()
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_first_of_several_matches_is_found() {
    // Read from the files, as a table of more than 64 MB is. The only test of this program.
    std::env::set_var("CODCEL_PARQUET_MEMORY_MAX_BYTES", "0");
    let format = ValueFormat::from_language("en-US");
    let input = Input::new("test", format.clone());
    let functions = TableFunctions::none();
    let directory = Path::new(env!("CARGO_TARGET_TMPDIR"));
    write_files(directory);
    // Results are cached for each table, so each round has its own.
    for _ in 0..3 {
        let table = table(directory).await;
        for (value, column) in [("zed", "c1"), ("7.5", "c3")] {
            let found = table.match_table(value, Some(0), column, 0, &format).await;
            assert_eq!(found.unwrap(), Value::I32(FIRST), "MATCH {value}");
        }
        let found = table
            .v_lookup("Zed", "c2", "c1", Some(false), &functions, &input, &format)
            .await;
        assert_eq!(found.unwrap(), Value::F64(f64::from(FIRST)), "VLOOKUP");

        // value, column searched, match mode, search mode, row
        let cases = [
            ("Zed", "c1", 0, 1, FIRST),
            ("Zed", "c1", 0, -1, LAST),
            ("Zed", "c1", 0, 2, FIRST),
            ("Z*", "c1", 2, 1, FIRST),
            ("Z*", "c1", 2, -1, LAST),
            ("7.5", "c3", 0, 1, FIRST),
            ("7.5", "c3", 0, -1, LAST),
            ("8", "c3", -1, 1, FIRST),
            ("8", "c3", -1, -1, LAST),
            ("7", "c3", 1, 1, FIRST),
            ("7", "c3", 1, -1, LAST),
            (BLANK_LOOKUP_VALUE, "c4", 0, 1, FIRST),
            (BLANK_LOOKUP_VALUE, "c4", 0, -1, LAST),
        ];
        for (value, column, mode, search, row) in cases {
            let case = format!("{value} in {column}, {mode}, {search}");
            let (mode, search) = (Some(mode), Some(search));
            let found = table.x_match(value, mode, search, column, 0, &format).await;
            assert_eq!(found.unwrap(), Value::I32(row), "XMATCH {case}");
            let found = table
                .x_lookup(
                    value, column, "c2", 0, None, mode, search, &functions, &input, &format,
                )
                .await;
            assert_eq!(found.unwrap(), Value::F64(f64::from(row)), "XLOOKUP {case}");
        }
    }
}
