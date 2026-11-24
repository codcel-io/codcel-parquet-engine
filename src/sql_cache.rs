// SPDX-FileCopyrightText: Copyright (c) 2026 Codcel
// SPDX-License-Identifier: MIT OR Apache-2.0
//
// This file is part of Codcel (https://codcel.io).
// See LICENSE-MIT and LICENSE-APACHE in the project root.

use crate::fast_lookup::MemoryTable;
use datafusion::arrow::record_batch::RecordBatch;
use datafusion::datasource::MemTable;
use datafusion::parquet::file::reader::{FileReader, SerializedFileReader};
use datafusion::prelude::*;
use log::error;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::{broadcast, Mutex, RwLock};
use tokio::time;

/// Result type for query execution that can be shared across waiters
type QueryResult = Result<Arc<Vec<RecordBatch>>, QueryError>;

/// Error type for SQL query execution failures.
///
/// This enum represents the various ways a cached SQL query can fail. It implements
/// `Clone` to allow broadcasting errors to multiple waiting requests during request
/// coalescing.
#[derive(Clone, Debug)]
pub enum QueryError {
    /// Query execution failed during DataFusion processing.
    ///
    /// Contains the error message from DataFusion describing what went wrong
    /// during query execution (e.g., type mismatches, missing columns).
    ExecutionError(String),

    /// SQL statement could not be parsed.
    ///
    /// Contains the parse error message. This typically indicates a malformed
    /// SQL query string.
    ParseError(String),

    /// Failed to register the Parquet file with DataFusion.
    ///
    /// Contains the registration error message. This can occur if the file
    /// doesn't exist, is not a valid Parquet file, or cannot be read.
    RegistrationError(String),

    /// The in-flight query was abandoned before completing.
    ///
    /// This occurs when the leader task executing the query is cancelled or
    /// dropped before it can broadcast results to waiting followers.
    Abandoned,

    /// Timed out waiting for an in-flight query to complete.
    ///
    /// This occurs when a follower request waits longer than the configured
    /// `in_flight_timeout` for the leader to finish executing the query.
    Timeout,
}

impl std::fmt::Display for QueryError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            QueryError::ExecutionError(e) => write!(f, "Query execution failed: {}", e),
            QueryError::ParseError(e) => write!(f, "SQL parsing failed: {}", e),
            QueryError::RegistrationError(e) => write!(f, "Table registration failed: {}", e),
            QueryError::Abandoned => write!(f, "In-flight query was abandoned"),
            QueryError::Timeout => write!(f, "Timeout waiting for query result"),
        }
    }
}

impl std::error::Error for QueryError {}

/// Tables up to this many bytes, uncompressed, are read into memory once. Set
/// `CODCEL_PARQUET_MEMORY_MAX_BYTES` to change it, or to `0` to query every table from its files.
const DEFAULT_MEMORY_MAX_BYTES: u64 = 64 * 1024 * 1024;

fn memory_max_bytes() -> u64 {
    static MAX: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MAX.get_or_init(|| {
        std::env::var("CODCEL_PARQUET_MEMORY_MAX_BYTES")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or(DEFAULT_MEMORY_MAX_BYTES)
    })
}

/// The uncompressed size of the table in the files matching `filename` (`..._xyz*.parquet`,
/// one file per shard, numbered from 0), or `None` if a file cannot be read.
fn uncompressed_bytes(filename: &str) -> Option<u64> {
    let mut total: u64 = 0;
    for index in 0.. {
        let shard = filename.replace("_xyz*.parquet", &format!("_xyz{index}.parquet"));
        if shard == filename && index > 0 {
            break;
        }
        let Ok(file) = std::fs::File::open(&shard) else {
            if index == 0 {
                return None;
            }
            break;
        };
        let reader = SerializedFileReader::new(file).ok()?;
        for row_group in reader.metadata().row_groups() {
            total += u64::try_from(row_group.total_byte_size()).unwrap_or(u64::MAX);
        }
        if shard == filename {
            break;
        }
    }
    Some(total)
}

/// Registers the table `name`. A table small enough is read into memory once: every query would
/// otherwise list, open and decode its files again. Its rows keep their order in the files, so
/// a query returns the same rows from it as from the files. Larger tables are queried from their
/// files.
///
/// Returns the rows of a table read into memory, kept for answering lookups directly (see
/// [`crate::fast_lookup`]).
async fn register_table(
    ctx: &SessionContext,
    name: &str,
    filename: &str,
) -> datafusion::error::Result<Option<MemoryTable>> {
    let max = memory_max_bytes();
    if max > 0 && uncompressed_bytes(filename).is_some_and(|bytes| bytes <= max) {
        let frame = ctx
            .read_parquet(filename, ParquetReadOptions::default())
            .await?;
        let schema = frame.schema().inner().clone();
        // Partition by partition, in order, rather than interleaved.
        let batches: Vec<RecordBatch> = frame
            .collect_partitioned()
            .await?
            .into_iter()
            .flatten()
            .collect();
        let memory = if crate::fast_lookup::enabled() {
            MemoryTable::new(&schema, &batches)
        } else {
            None
        };
        let table = MemTable::try_new(schema, vec![batches])?;
        ctx.register_table(name, Arc::new(table))?;
        crate::profile::add(&crate::profile::MEMORY_TABLES, 1);
        return Ok(memory);
    }
    ctx.register_parquet(name, filename, ParquetReadOptions::default())
        .await?;
    Ok(None)
}

struct CacheEntry {
    result: Arc<Vec<RecordBatch>>,
    cached_at: Instant,
}

/// Tracks an in-flight query execution for request coalescing
struct InFlightQuery {
    /// Sender to broadcast results to all waiters
    sender: broadcast::Sender<QueryResult>,
    /// Timestamp when the query started (for timeout detection)
    started_at: Instant,
}

/// Query execution role for the current request
enum QueryRole {
    /// This request will execute the query (leader)
    Leader,
    /// This request will wait for another request's result (follower)
    Follower(broadcast::Receiver<QueryResult>),
    /// Result was found in cache
    CacheHit(Arc<Vec<RecordBatch>>),
}

/// SQL query cache with request coalescing for Parquet file queries.
///
/// `SqlCache` provides intelligent caching of DataFusion SQL query results with
/// automatic expiration and request coalescing. When multiple identical queries
/// arrive concurrently, only one executes while others wait for the shared result.
///
/// # Features
///
/// - **Result caching**: Query results are cached with a configurable TTL
/// - **Request coalescing**: Concurrent identical queries share a single execution
/// - **Leader/follower pattern**: First request executes (leader), others wait (followers)
/// - **Automatic cleanup**: Background task removes expired entries
/// - **Lazy table registration**: Parquet files are registered on first query
///
/// # Thread Safety
///
/// This struct uses interior mutability via `RwLock` and `Mutex` to allow
/// concurrent query execution with a shared `&self` reference.
pub struct SqlCache {
    cached_results: Arc<RwLock<HashMap<String, CacheEntry>>>,
    /// Track queries currently being executed for request coalescing
    in_flight: Arc<RwLock<HashMap<String, InFlightQuery>>>,
    ttl: Duration,
    /// Timeout for waiting on in-flight queries
    in_flight_timeout: Duration,
    /// Mutex for SessionContext since it requires exclusive access for queries
    ctx: Mutex<SessionContext>,
    /// RwLock for registered_tables to allow concurrent reads
    registered_tables: RwLock<HashSet<String>>,
    /// The tables read into memory, by name, for answering lookups without SQL.
    memory_tables: std::sync::RwLock<HashMap<String, Arc<MemoryTable>>>,
}

impl SqlCache {
    /// Creates a new SQL cache with the specified TTL.
    ///
    /// Uses a default in-flight timeout of 60 seconds for request coalescing.
    ///
    /// # Arguments
    ///
    /// * `ttl_seconds` - How long query results remain cached before expiration
    ///
    /// # Returns
    ///
    /// A new `SqlCache` instance ready for use.
    pub fn new(ttl_seconds: u64) -> Self {
        Self::with_timeout(ttl_seconds, 60) // Default 60 second in-flight timeout
    }

    /// Creates a new SQL cache with custom TTL and in-flight timeout.
    ///
    /// # Arguments
    ///
    /// * `ttl_seconds` - How long query results remain cached before expiration
    /// * `in_flight_timeout_seconds` - Maximum time a follower request will wait
    ///   for a leader to complete query execution before timing out
    ///
    /// # Returns
    ///
    /// A new `SqlCache` instance with the specified timeout configuration.
    pub fn with_timeout(ttl_seconds: u64, in_flight_timeout_seconds: u64) -> Self {
        Self {
            cached_results: Arc::new(RwLock::new(HashMap::new())),
            in_flight: Arc::new(RwLock::new(HashMap::new())),
            ttl: Duration::new(ttl_seconds, 0),
            in_flight_timeout: Duration::new(in_flight_timeout_seconds, 0),
            ctx: Mutex::new(SessionContext::new()),
            registered_tables: RwLock::new(HashSet::new()),
            memory_tables: std::sync::RwLock::new(HashMap::new()),
        }
    }

    /// The table `name` as read into memory, registering it first if needed, or `None` if it
    /// is queried from its files (or cannot be registered: the SQL then reports why).
    pub(crate) async fn memory_table(
        &self,
        name: &str,
        filename: &str,
    ) -> Option<Arc<MemoryTable>> {
        if let Some(table) = self.cached_memory_table(name) {
            return Some(table);
        }
        self.registered_context(name, filename).await.ok()?;
        self.cached_memory_table(name)
    }

    /// The cached result of `sql_query`, if there is one.
    pub(crate) async fn cached_result(&self, sql_query: &str) -> Option<Arc<Vec<RecordBatch>>> {
        let cache = self.cached_results.read().await;
        cache.get(sql_query).map(|entry| Arc::clone(&entry.result))
    }

    /// Caches `result` as the result of `sql_query`, as running it would.
    pub(crate) async fn cache_result(&self, sql_query: &str, result: Arc<Vec<RecordBatch>>) {
        let mut cache = self.cached_results.write().await;
        cache.insert(
            sql_query.to_string(),
            CacheEntry {
                result,
                cached_at: Instant::now(),
            },
        );
    }

    fn cached_memory_table(&self, name: &str) -> Option<Arc<MemoryTable>> {
        self.memory_tables
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(name)
            .cloned()
    }

    /// A clone of the session context, with the table `name` registered.
    async fn registered_context(
        &self,
        name: &str,
        filename: &str,
    ) -> Result<SessionContext, QueryError> {
        // Register the Parquet file only if not already registered
        let needs_registration = {
            let tables = self.registered_tables.read().await;
            !tables.contains(name)
        };

        // Clone the context for query execution - this allows concurrent queries
        // DataFusion's SessionContext is designed to be cloned; clones share the same
        // catalog/schema state but can execute queries independently
        let ctx_guard = self.ctx.lock().await;

        if needs_registration {
            // Double-check with write lock to avoid race condition
            let mut tables = self.registered_tables.write().await;
            if !tables.contains(name) {
                match register_table(&ctx_guard, name, filename).await {
                    Ok(memory) => {
                        if let Some(memory) = memory {
                            self.memory_tables
                                .write()
                                .unwrap_or_else(|poisoned| poisoned.into_inner())
                                .insert(name.to_string(), Arc::new(memory));
                        }
                    }
                    Err(e) => return Err(QueryError::RegistrationError(e.to_string())),
                }
                tables.insert(name.to_string());
            }
        }

        // Clone the context and immediately release the lock
        Ok(ctx_guard.clone())
    }

    /// Executes a SQL query with caching and request coalescing.
    ///
    /// This method checks the cache first, and if not found, executes the query
    /// against the Parquet file using DataFusion. Concurrent identical queries
    /// are coalesced so only one actually executes while others wait for the result.
    ///
    /// The Parquet file is lazily registered with DataFusion on the first query
    /// that references it.
    ///
    /// # Arguments
    ///
    /// * `name` - The table name to register the Parquet file under (used in SQL FROM clause)
    /// * `filename` - Path pattern to the Parquet file(s), supports glob patterns like `*`
    /// * `sql_query` - The SQL query string to execute
    ///
    /// # Returns
    ///
    /// * `Ok(Some(batches))` - Query executed successfully, returns Arrow record batches
    /// * `Ok(None)` - Query could not be parsed (SQL syntax error)
    /// * `Err(e)` - Query failed due to execution error, registration error, timeout, or abandonment
    ///
    /// # Errors
    ///
    /// Returns an error if:
    /// - The Parquet file cannot be registered (file not found, invalid format)
    /// - Query execution fails (invalid column names, type errors)
    /// - Timeout occurs while waiting for an in-flight query
    /// - An in-flight query is abandoned by its leader
    pub async fn sql_query(
        &self,
        name: &str,
        filename: &str,
        sql_query: &str,
    ) -> Result<Option<Arc<Vec<RecordBatch>>>, Box<dyn std::error::Error + Send + Sync>> {
        crate::profile::add(&crate::profile::SQL_QUERIES, 1);

        // Phase 1: Determine role (cache hit, leader, or follower)
        let role = self.determine_query_role(sql_query).await;

        match role {
            QueryRole::CacheHit(result) => {
                crate::profile::add(&crate::profile::SQL_CACHE_HITS, 1);
                return Ok(Some(result));
            }
            QueryRole::Follower(receiver) => {
                return self.wait_for_leader(receiver, sql_query).await;
            }
            QueryRole::Leader => {
                // Continue to execute the query
            }
        }

        // Phase 2: Execute query as leader
        let started = Instant::now();
        let result = self
            .execute_query_as_leader(name, filename, sql_query)
            .await;
        crate::profile::add(
            &crate::profile::SQL_EXEC_NANOS,
            started.elapsed().as_nanos() as u64,
        );

        // Phase 3: Broadcast result and cleanup
        self.complete_in_flight(sql_query, &result).await;

        // Convert internal result to external result type
        match result {
            Ok(batches) => Ok(Some(batches)),
            Err(QueryError::ParseError(_)) => Ok(None), // Match original behavior
            Err(e) => Err(e.into()),
        }
    }

    /// Determine if this request should be a leader, follower, or cache hit.
    /// Uses atomic locking to prevent race conditions between cache check and in-flight registration.
    async fn determine_query_role(&self, sql_query: &str) -> QueryRole {
        // Most queries are answered from the cache: check it first under a shared lock only, so
        // they do not queue for the in_flight write lock.
        {
            let cache = self.cached_results.read().await;
            if let Some(entry) = cache.get(sql_query) {
                return QueryRole::CacheHit(Arc::clone(&entry.result));
            }
        }

        // Acquire in_flight write lock first - this ensures atomic check-then-register semantics
        // and prevents the race condition where a request could miss both the cache and in-flight
        // check, leading to duplicate query executions.
        let mut in_flight = self.in_flight.write().await;

        // Step 1: Check cache while holding in_flight lock
        // This prevents: Request A finishes -> removes from in_flight -> Request B checks cache (miss)
        // -> checks in_flight (empty) -> becomes duplicate leader
        {
            let cache = self.cached_results.read().await;
            if let Some(entry) = cache.get(sql_query) {
                return QueryRole::CacheHit(Arc::clone(&entry.result));
            }
        }

        // Step 2: Check if another request is already executing this query
        if let Some(flight) = in_flight.get(sql_query) {
            // Subscribe to the existing broadcast
            let receiver = flight.sender.subscribe();
            return QueryRole::Follower(receiver);
        }

        // Step 3: No one is executing - become the leader
        // Create broadcast channel with capacity 16 to handle late subscribers
        let (sender, _) = broadcast::channel(16);

        in_flight.insert(
            sql_query.to_string(),
            InFlightQuery {
                sender,
                started_at: Instant::now(),
            },
        );

        QueryRole::Leader
    }

    /// Wait for the leader to complete the query
    async fn wait_for_leader(
        &self,
        mut receiver: broadcast::Receiver<QueryResult>,
        sql_query: &str,
    ) -> Result<Option<Arc<Vec<RecordBatch>>>, Box<dyn std::error::Error + Send + Sync>> {
        // Wait with timeout
        let result = tokio::time::timeout(self.in_flight_timeout, receiver.recv()).await;

        match result {
            Ok(Ok(query_result)) => {
                // Successfully received result from leader
                match query_result {
                    Ok(batches) => Ok(Some(batches)),
                    Err(QueryError::ParseError(_)) => Ok(None),
                    Err(e) => Err(e.into()),
                }
            }
            Ok(Err(broadcast::error::RecvError::Closed)) => {
                // Leader dropped sender without sending - query abandoned
                self.cleanup_stale_in_flight(sql_query).await;
                Err(QueryError::Abandoned.into())
            }
            Ok(Err(broadcast::error::RecvError::Lagged(_))) => {
                // Missed the broadcast, check cache as fallback
                let cache = self.cached_results.read().await;
                if let Some(entry) = cache.get(sql_query) {
                    Ok(Some(Arc::clone(&entry.result)))
                } else {
                    Err(QueryError::Abandoned.into())
                }
            }
            Err(_timeout) => {
                // Timeout waiting for leader
                error!("Timeout waiting for in-flight query: {}", sql_query);
                Err(QueryError::Timeout.into())
            }
        }
    }

    /// Execute the query (called only by leader)
    async fn execute_query_as_leader(
        &self,
        name: &str,
        filename: &str,
        sql_query: &str,
    ) -> QueryResult {
        let ctx = self.registered_context(name, filename).await?;

        // Run the query on the cloned context - all locks released
        match ctx.sql(sql_query).await {
            Ok(dataframe) => {
                match dataframe.collect().await {
                    Ok(result) => {
                        let result = Arc::new(result);

                        // Cache the result
                        {
                            let mut cache = self.cached_results.write().await;
                            cache.insert(
                                sql_query.to_string(),
                                CacheEntry {
                                    result: Arc::clone(&result),
                                    cached_at: Instant::now(),
                                },
                            );
                        }

                        Ok(result)
                    }
                    Err(e) => {
                        error!("Query execution failed: {}", e);
                        Err(QueryError::ExecutionError(e.to_string()))
                    }
                }
            }
            Err(e) => {
                error!("SQL parsing failed: {:?}", e);
                Err(QueryError::ParseError(e.to_string()))
            }
        }
    }

    /// Broadcast result to waiters and clean up in-flight entry
    async fn complete_in_flight(&self, sql_query: &str, result: &QueryResult) {
        let mut in_flight = self.in_flight.write().await;

        if let Some(flight) = in_flight.remove(sql_query) {
            // Broadcast result to all waiters
            // Ignore send errors - receivers may have already timed out or been dropped
            let _ = flight.sender.send(result.clone());
        }
    }

    /// Clean up potentially stale in-flight entry (called by followers on error)
    async fn cleanup_stale_in_flight(&self, sql_query: &str) {
        let mut in_flight = self.in_flight.write().await;

        // Only remove if it's been there longer than expected (stale)
        if let Some(flight) = in_flight.get(sql_query) {
            if flight.started_at.elapsed() > self.in_flight_timeout {
                in_flight.remove(sql_query);
            }
        }
    }

    /// Starts a background task that periodically cleans up expired cache entries.
    ///
    /// This spawns a Tokio task that runs indefinitely, removing:
    /// - Cached query results older than the configured TTL
    /// - Stale in-flight query entries (queries that took too long)
    ///
    /// The cleanup runs at half the TTL interval for balanced efficiency.
    /// This method should be called once after creating the cache.
    ///
    /// # Panics
    ///
    /// This method must be called from within a Tokio runtime context.
    pub fn start_cleanup_task(&self) {
        let cache = Arc::clone(&self.cached_results);
        let in_flight = Arc::clone(&self.in_flight);
        let ttl = self.ttl;
        let in_flight_timeout = self.in_flight_timeout;

        tokio::spawn(async move {
            // Run cleanup twice per TTL period for balanced efficiency
            let cleanup_interval = ttl / 2;
            let mut interval = time::interval(cleanup_interval);
            loop {
                interval.tick().await;
                let now = Instant::now();

                // Clean up expired cache entries
                {
                    let mut cache_guard = cache.write().await;
                    cache_guard.retain(|_, entry| now.duration_since(entry.cached_at) < ttl);
                }

                // Clean up stale in-flight entries (queries that took too long)
                {
                    let mut in_flight_guard = in_flight.write().await;
                    in_flight_guard
                        .retain(|_, flight| flight.started_at.elapsed() < in_flight_timeout * 3);
                }
            }
        });
    }
}
