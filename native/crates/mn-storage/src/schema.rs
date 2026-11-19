use anyhow::{Context, Result};
use rusqlite::Connection;

pub const SCHEMA_DDL: &str = r#"
-- Sessions table
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    started_at INTEGER NOT NULL,
    ended_at INTEGER,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    source_lang TEXT NOT NULL DEFAULT 'en',
    target_lang TEXT NOT NULL DEFAULT 'id',
    audio_file_path TEXT,
    created_at INTEGER NOT NULL
);

-- Transcript segments table
CREATE TABLE IF NOT EXISTS transcript_segments (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    segment_id INTEGER NOT NULL,
    speaker_id TEXT,
    speaker_label TEXT,
    speaker_color TEXT,
    channel TEXT NOT NULL DEFAULT 'mixed',
    start_ms INTEGER NOT NULL,
    end_ms INTEGER NOT NULL,
    duration_ms INTEGER NOT NULL DEFAULT 0,
    text TEXT NOT NULL,
    translation TEXT,
    revision INTEGER NOT NULL DEFAULT 0,
    created_at INTEGER NOT NULL,
    UNIQUE (session_id, segment_id)
);

CREATE INDEX IF NOT EXISTS idx_segments_session_start
    ON transcript_segments (session_id, start_ms ASC);

CREATE INDEX IF NOT EXISTS idx_segments_session_start_seg
    ON transcript_segments (session_id, start_ms ASC, segment_id ASC);

CREATE INDEX IF NOT EXISTS idx_segments_speaker
    ON transcript_segments (session_id, speaker_id);

-- Persistent word/phrase glossary cache across app restarts
CREATE TABLE IF NOT EXISTS glossary_cache (
    source_lang TEXT NOT NULL,
    target_lang TEXT NOT NULL,
    token_key TEXT NOT NULL,
    translation TEXT NOT NULL,
    updated_at INTEGER NOT NULL,
    PRIMARY KEY (source_lang, target_lang, token_key)
);

CREATE INDEX IF NOT EXISTS idx_glossary_cache_updated
    ON glossary_cache (updated_at DESC);

-- FTS5 Full-Text Search virtual table
CREATE VIRTUAL TABLE IF NOT EXISTS transcript_fts USING fts5(
    text,
    translation,
    speaker_label,
    content='transcript_segments',
    content_rowid='id'
);

-- Automatic FTS5 Synchronization Triggers
CREATE TRIGGER IF NOT EXISTS trg_segments_ai AFTER INSERT ON transcript_segments BEGIN
    INSERT INTO transcript_fts(rowid, text, translation, speaker_label)
    VALUES (new.id, new.text, new.translation, new.speaker_label);
END;

CREATE TRIGGER IF NOT EXISTS trg_segments_ad AFTER DELETE ON transcript_segments BEGIN
    INSERT INTO transcript_fts(transcript_fts, rowid, text, translation, speaker_label)
    VALUES ('delete', old.id, old.text, old.translation, old.speaker_label);
END;

-- Recreate update trigger with WHEN guard so non-text/metadata-only upserts never churn FTS5
DROP TRIGGER IF EXISTS trg_segments_au;
CREATE TRIGGER trg_segments_au AFTER UPDATE ON transcript_segments
WHEN old.text IS NOT new.text
  OR old.translation IS NOT new.translation
  OR old.speaker_label IS NOT new.speaker_label
BEGIN
    INSERT INTO transcript_fts(transcript_fts, rowid, text, translation, speaker_label)
    VALUES ('delete', old.id, old.text, old.translation, old.speaker_label);
    INSERT INTO transcript_fts(rowid, text, translation, speaker_label)
    VALUES (new.id, new.text, new.translation, new.speaker_label);
END;
"#;

pub fn initialize_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(SCHEMA_DDL)
        .context("Failed to apply SQLite schema migrations")?;
    Ok(())
}
