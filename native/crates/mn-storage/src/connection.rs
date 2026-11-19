use std::path::Path;

use anyhow::{Context, Result};
use rusqlite::{Connection, OpenFlags};

/// Open a SQLite writer connection configured for low-latency concurrent operations.
pub fn open_connection(path: impl AsRef<Path>) -> Result<Connection> {
    let conn = Connection::open(path.as_ref())
        .with_context(|| format!("Failed to open SQLite database at {}", path.as_ref().display()))?;
    configure_connection(&conn)?;
    Ok(conn)
}

/// Open a dedicated SQLite read-only connection so WAL readers never contend with the writer mutex.
pub fn open_read_connection(path: impl AsRef<Path>) -> Result<Connection> {
    let flags = OpenFlags::SQLITE_OPEN_READ_ONLY
        | OpenFlags::SQLITE_OPEN_URI
        | OpenFlags::SQLITE_OPEN_NO_MUTEX;
    let conn = Connection::open_with_flags(path.as_ref(), flags).with_context(|| {
        format!(
            "Failed to open read-only SQLite database at {}",
            path.as_ref().display()
        )
    })?;
    configure_read_connection(&conn)?;
    Ok(conn)
}

/// Open an in-memory SQLite connection for testing.
pub fn open_in_memory() -> Result<Connection> {
    let conn = Connection::open_in_memory()
        .context("Failed to open in-memory SQLite database")?;
    configure_connection(&conn)?;
    Ok(conn)
}

/// Apply production PRAGMAs: WAL mode, NORMAL synchronous, foreign keys, RAM page cache, mmap I/O, and 5s busy timeout.
pub fn configure_connection(conn: &Connection) -> Result<()> {
    conn.busy_timeout(std::time::Duration::from_millis(5000))
        .context("Failed to set busy timeout")?;

    let _ = conn.pragma_update(None, "journal_mode", "WAL");
    let _ = conn.pragma_update(None, "synchronous", "NORMAL");
    let _ = conn.pragma_update(None, "foreign_keys", "ON");
    let _ = conn.pragma_update(None, "cache_size", -16_000i64);
    let _ = conn.pragma_update(None, "temp_store", "MEMORY");
    let _ = conn.pragma_update(None, "mmap_size", 67_108_864i64);
    let _ = conn.pragma_update(None, "wal_autocheckpoint", 1000i64);

    Ok(())
}

/// Apply read-side PRAGMAs for concurrent WAL readers.
pub fn configure_read_connection(conn: &Connection) -> Result<()> {
    conn.busy_timeout(std::time::Duration::from_millis(5000))
        .context("Failed to set read busy timeout")?;

    let _ = conn.pragma_update(None, "query_only", "ON");
    let _ = conn.pragma_update(None, "cache_size", -16_000i64);
    let _ = conn.pragma_update(None, "temp_store", "MEMORY");
    let _ = conn.pragma_update(None, "mmap_size", 67_108_864i64);

    Ok(())
}
