use std::path::Path;
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use mn_core::domain::{
    ChannelRole, SearchHit, SessionRecord, SessionSummary, TranscriptSegmentRecord,
    VttExportOptions,
};
use mn_core::ports::HistoryRepositoryPort;
use parking_lot::Mutex;
use rusqlite::{params, Connection};

use crate::connection::{open_connection, open_read_connection};
use crate::schema::initialize_schema;
use crate::vtt::generate_vtt;

/// Thread-safe SQLite repository implementing `HistoryRepositoryPort`.
/// Uses separate writer and reader connections for on-disk WAL databases so
/// concurrent history/search queries never contend with background batch writes.
pub struct SqliteHistoryRepository {
    write_conn: Arc<Mutex<Connection>>,
    read_conn: Arc<Mutex<Connection>>,
}

impl SqliteHistoryRepository {
    /// Wrap a single connection (ideal for in-memory test databases).
    pub fn new(conn: Connection) -> Self {
        let shared = Arc::new(Mutex::new(conn));
        Self {
            write_conn: Arc::clone(&shared),
            read_conn: shared,
        }
    }

    /// Open an on-disk SQLite database with schema initialization and split WAL writer/reader connections.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_ref = path.as_ref();
        let writer = open_connection(path_ref)?;
        initialize_schema(&writer)?;
        let reader = open_read_connection(path_ref)?;
        Ok(Self {
            write_conn: Arc::new(Mutex::new(writer)),
            read_conn: Arc::new(Mutex::new(reader)),
        })
    }

    pub fn shared_connection(&self) -> Arc<Mutex<Connection>> {
        Arc::clone(&self.write_conn)
    }

    pub fn list_session_speakers(&self, session_id: &str) -> Result<Vec<(String, String)>> {
        let conn = self.read_conn.lock();
        let mut stmt = conn.prepare_cached(
            "SELECT speaker_id, COALESCE(MAX(NULLIF(speaker_label, '')), speaker_id)
             FROM transcript_segments
             WHERE session_id = ?1 AND speaker_id IS NOT NULL
             GROUP BY speaker_id
             ORDER BY MIN(start_ms), speaker_id",
        )?;
        let rows = stmt.query_map([session_id], |row| Ok((row.get(0)?, row.get(1)?)))?;
        rows.collect::<rusqlite::Result<Vec<_>>>()
            .context("Failed to list speakers in session")
    }
}

impl HistoryRepositoryPort for SqliteHistoryRepository {
    fn create_session(&self, session: &SessionRecord) -> Result<()> {
        let conn = self.write_conn.lock();
        let mut stmt = conn.prepare_cached(
            "INSERT INTO sessions (
                id, title, started_at, ended_at, duration_ms,
                source_lang, target_lang, audio_file_path, created_at
            ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
            ON CONFLICT(id) DO UPDATE SET
                title = excluded.title,
                ended_at = excluded.ended_at,
                duration_ms = excluded.duration_ms,
                source_lang = excluded.source_lang,
                target_lang = excluded.target_lang,
                audio_file_path = excluded.audio_file_path",
        )?;
        stmt.execute(params![
            session.id,
            session.title,
            session.started_at,
            session.ended_at,
            session.duration_ms,
            session.source_lang,
            session.target_lang,
            session.audio_file_path,
            session.created_at,
        ])
        .context("Failed to insert session into database")?;
        Ok(())
    }

    fn update_session(&self, session: &SessionRecord) -> Result<()> {
        let conn = self.write_conn.lock();
        let mut stmt = conn.prepare_cached(
            "UPDATE sessions SET
                title = ?1,
                ended_at = ?2,
                duration_ms = ?3,
                source_lang = ?4,
                target_lang = ?5,
                audio_file_path = ?6
            WHERE id = ?7",
        )?;
        stmt.execute(params![
            session.title,
            session.ended_at,
            session.duration_ms,
            session.source_lang,
            session.target_lang,
            session.audio_file_path,
            session.id,
        ])
        .context("Failed to update session")?;
        Ok(())
    }

    fn rename_session(&self, session_id: &str, new_title: &str) -> Result<()> {
        let conn = self.write_conn.lock();
        let mut stmt = conn.prepare_cached("UPDATE sessions SET title = ?1 WHERE id = ?2")?;
        stmt.execute(params![new_title, session_id])
            .context("Failed to rename session")?;
        Ok(())
    }

    fn end_session(&self, session_id: &str, ended_at: i64) -> Result<()> {
        let conn = self.write_conn.lock();
        let mut stmt = conn.prepare_cached(
            "UPDATE sessions SET
                ended_at = ?1,
                duration_ms = MAX(0, ?1 - started_at)
            WHERE id = ?2",
        )?;
        stmt.execute(params![ended_at, session_id])
            .context("Failed to end session")?;
        Ok(())
    }

    fn get_session(&self, session_id: &str) -> Result<Option<SessionRecord>> {
        let conn = self.read_conn.lock();
        let mut stmt = conn.prepare_cached(
            "SELECT id, title, started_at, ended_at, duration_ms,
                   source_lang, target_lang, audio_file_path, created_at
            FROM sessions
            WHERE id = ?1",
        )?;

        let mut rows = stmt.query(params![session_id])?;
        if let Some(row) = rows.next()? {
            Ok(Some(SessionRecord {
                id: row.get(0)?,
                title: row.get(1)?,
                started_at: row.get(2)?,
                ended_at: row.get(3)?,
                duration_ms: row.get(4)?,
                source_lang: row.get(5)?,
                target_lang: row.get(6)?,
                audio_file_path: row.get(7)?,
                created_at: row.get(8)?,
            }))
        } else {
            Ok(None)
        }
    }

    fn list_sessions(&self, limit: usize, offset: usize) -> Result<Vec<SessionRecord>> {
        let conn = self.read_conn.lock();
        let mut stmt = conn.prepare_cached(
            "SELECT id, title, started_at, ended_at, duration_ms,
                   source_lang, target_lang, audio_file_path, created_at
            FROM sessions
            ORDER BY started_at DESC, created_at DESC, id DESC
            LIMIT ?1 OFFSET ?2",
        )?;

        let rows = stmt.query_map(params![limit as i64, offset as i64], |row| {
            Ok(SessionRecord {
                id: row.get(0)?,
                title: row.get(1)?,
                started_at: row.get(2)?,
                ended_at: row.get(3)?,
                duration_ms: row.get(4)?,
                source_lang: row.get(5)?,
                target_lang: row.get(6)?,
                audio_file_path: row.get(7)?,
                created_at: row.get(8)?,
            })
        })?;

        let mut list = Vec::new();
        for res in rows {
            list.push(res?);
        }
        Ok(list)
    }

    fn count_sessions(&self) -> Result<usize> {
        let conn = self.read_conn.lock();
        let mut stmt = conn.prepare_cached("SELECT COUNT(*) FROM sessions")?;
        let count: i64 = stmt.query_row([], |row| row.get(0))?;
        Ok(count.max(0) as usize)
    }

    fn list_sessions_summary(&self, limit: usize, offset: usize) -> Result<Vec<SessionSummary>> {
        let conn = self.read_conn.lock();
        let mut stmt = conn.prepare_cached(
            "SELECT s.id, s.title, s.started_at, s.ended_at, s.duration_ms,
                   s.source_lang, s.target_lang, s.audio_file_path, s.created_at,
                   (SELECT COUNT(*) FROM transcript_segments t WHERE t.session_id = s.id) AS segment_count
            FROM sessions s
            ORDER BY s.started_at DESC, s.created_at DESC, s.id DESC
            LIMIT ?1 OFFSET ?2",
        )?;

        let rows = stmt.query_map(params![limit as i64, offset as i64], |row| {
            Ok(SessionSummary {
                id: row.get(0)?,
                title: row.get(1)?,
                started_at: row.get(2)?,
                ended_at: row.get(3)?,
                duration_ms: row.get(4)?,
                source_lang: row.get(5)?,
                target_lang: row.get(6)?,
                audio_file_path: row.get(7)?,
                created_at: row.get(8)?,
                segment_count: row.get::<_, i64>(9)?.max(0) as usize,
            })
        })?;

        let mut list = Vec::new();
        for res in rows {
            list.push(res?);
        }
        Ok(list)
    }

    fn delete_session(&self, session_id: &str) -> Result<()> {
        let conn = self.write_conn.lock();
        let mut stmt = conn.prepare_cached("DELETE FROM sessions WHERE id = ?1")?;
        stmt.execute(params![session_id])
            .context("Failed to delete session")?;
        Ok(())
    }

    fn upsert_segments_batch(&self, segments: &[TranscriptSegmentRecord]) -> Result<()> {
        if segments.is_empty() {
            return Ok(());
        }
        let mut conn = self.write_conn.lock();
        let tx = conn.transaction()?;
        {
            let mut stmt = tx.prepare_cached(
                "INSERT INTO transcript_segments (
                    session_id, segment_id, speaker_id, speaker_label, speaker_color,
                    channel, start_ms, end_ms, duration_ms, text, translation, revision, created_at
                ) VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9, ?10, ?11, ?12, ?13)
                ON CONFLICT(session_id, segment_id) DO UPDATE SET
                    speaker_id = excluded.speaker_id,
                    speaker_label = excluded.speaker_label,
                    speaker_color = excluded.speaker_color,
                    channel = excluded.channel,
                    start_ms = excluded.start_ms,
                    end_ms = excluded.end_ms,
                    duration_ms = excluded.duration_ms,
                    text = excluded.text,
                    translation = excluded.translation,
                    revision = excluded.revision
                WHERE transcript_segments.speaker_id IS NOT excluded.speaker_id
                   OR transcript_segments.speaker_label IS NOT excluded.speaker_label
                   OR transcript_segments.speaker_color IS NOT excluded.speaker_color
                   OR transcript_segments.channel IS NOT excluded.channel
                   OR transcript_segments.start_ms IS NOT excluded.start_ms
                   OR transcript_segments.end_ms IS NOT excluded.end_ms
                   OR transcript_segments.duration_ms IS NOT excluded.duration_ms
                   OR transcript_segments.text IS NOT excluded.text
                   OR transcript_segments.translation IS NOT excluded.translation",
            )?;

            for seg in segments {
                stmt.execute(params![
                    seg.session_id,
                    seg.segment_id as i64,
                    seg.speaker_id,
                    seg.speaker_label,
                    seg.speaker_color,
                    seg.channel.as_str(),
                    seg.start_ms,
                    seg.end_ms,
                    seg.duration_ms,
                    seg.text,
                    seg.translation,
                    seg.revision as i64,
                    seg.created_at,
                ])?;
            }
        }
        tx.commit().context("Failed to commit segments batch transaction")?;
        Ok(())
    }

    fn update_segment_text(
        &self,
        session_id: &str,
        segment_id: u64,
        text: &str,
        translation: Option<&str>,
    ) -> Result<()> {
        let conn = self.write_conn.lock();
        let mut stmt = conn.prepare_cached(
            "UPDATE transcript_segments
            SET text = ?1,
                translation = ?2,
                revision = revision + 1
            WHERE session_id = ?3 AND segment_id = ?4",
        )?;
        stmt.execute(params![text, translation, session_id, segment_id as i64])
            .context("Failed to update segment text")?;
        Ok(())
    }

    fn rename_speaker(&self, session_id: &str, speaker_id: &str, new_label: &str) -> Result<()> {
        let conn = self.write_conn.lock();
        let mut stmt = conn.prepare_cached(
            "UPDATE transcript_segments
            SET speaker_label = ?1
            WHERE session_id = ?2 AND speaker_id = ?3",
        )?;
        stmt.execute(params![new_label, session_id, speaker_id])
            .context("Failed to rename speaker in database")?;
        Ok(())
    }

    fn merge_speakers(
        &self,
        session_id: &str,
        from_speaker_id: &str,
        to_speaker_id: &str,
        target_label: &str,
    ) -> Result<()> {
        let conn = self.write_conn.lock();
        let mut stmt = conn.prepare_cached(
            "UPDATE transcript_segments
            SET speaker_id = ?1,
                speaker_label = ?2,
                speaker_color = COALESCE(
                    (SELECT target.speaker_color FROM transcript_segments target
                     WHERE target.session_id = ?3 AND target.speaker_id = ?1
                       AND target.speaker_color IS NOT NULL
                     LIMIT 1),
                    speaker_color
                )
            WHERE session_id = ?3 AND speaker_id = ?4",
        )?;
        stmt.execute(params![to_speaker_id, target_label, session_id, from_speaker_id])
            .context("Failed to merge speakers in database")?;
        Ok(())
    }

    fn get_segments(&self, session_id: &str) -> Result<Vec<TranscriptSegmentRecord>> {
        let conn = self.read_conn.lock();
        let mut stmt = conn.prepare_cached(
            "SELECT id, session_id, segment_id, speaker_id, speaker_label, speaker_color,
                   channel, start_ms, end_ms, duration_ms, text, translation, revision, created_at
            FROM transcript_segments
            WHERE session_id = ?1
            ORDER BY start_ms ASC, segment_id ASC",
        )?;

        let rows = stmt.query_map(params![session_id], |row| {
            let channel_str: String = row.get(6)?;
            let channel = match channel_str.as_str() {
                "mic" => ChannelRole::Mic,
                "loopback" => ChannelRole::Loopback,
                _ => ChannelRole::Mixed,
            };

            Ok(TranscriptSegmentRecord {
                id: Some(row.get(0)?),
                session_id: row.get(1)?,
                segment_id: row.get::<_, i64>(2)? as u64,
                speaker_id: row.get(3)?,
                speaker_label: row.get(4)?,
                speaker_color: row.get(5)?,
                channel,
                start_ms: row.get(7)?,
                end_ms: row.get(8)?,
                duration_ms: row.get(9)?,
                text: row.get(10)?,
                translation: row.get(11)?,
                revision: row.get::<_, i64>(12)? as u64,
                created_at: row.get(13)?,
            })
        })?;

        let mut list = Vec::new();
        for res in rows {
            list.push(res?);
        }
        Ok(list)
    }

    fn count_segments(&self, session_id: &str) -> Result<usize> {
        let conn = self.read_conn.lock();
        let mut stmt = conn.prepare_cached(
            "SELECT COUNT(*) FROM transcript_segments WHERE session_id = ?1",
        )?;
        let count: i64 = stmt.query_row(params![session_id], |row| row.get(0))?;
        Ok(count.max(0) as usize)
    }

    fn get_segments_paged(
        &self,
        session_id: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<TranscriptSegmentRecord>> {
        let conn = self.read_conn.lock();
        let mut stmt = conn.prepare_cached(
            "SELECT id, session_id, segment_id, speaker_id, speaker_label, speaker_color,
                   channel, start_ms, end_ms, duration_ms, text, translation, revision, created_at
            FROM transcript_segments
            WHERE session_id = ?1
            ORDER BY start_ms ASC, segment_id ASC
            LIMIT ?2 OFFSET ?3",
        )?;

        let rows = stmt.query_map(params![session_id, limit as i64, offset as i64], |row| {
            let channel_str: String = row.get(6)?;
            let channel = match channel_str.as_str() {
                "mic" => ChannelRole::Mic,
                "loopback" => ChannelRole::Loopback,
                _ => ChannelRole::Mixed,
            };

            Ok(TranscriptSegmentRecord {
                id: Some(row.get(0)?),
                session_id: row.get(1)?,
                segment_id: row.get::<_, i64>(2)? as u64,
                speaker_id: row.get(3)?,
                speaker_label: row.get(4)?,
                speaker_color: row.get(5)?,
                channel,
                start_ms: row.get(7)?,
                end_ms: row.get(8)?,
                duration_ms: row.get(9)?,
                text: row.get(10)?,
                translation: row.get(11)?,
                revision: row.get::<_, i64>(12)? as u64,
                created_at: row.get(13)?,
            })
        })?;

        let mut list = Vec::new();
        for res in rows {
            list.push(res?);
        }
        Ok(list)
    }

    fn search_transcripts(&self, query: &str, limit: usize) -> Result<Vec<SearchHit>> {
        let trimmed = query.trim();
        if trimmed.is_empty() {
            return Ok(Vec::new());
        }

        // Match the query as one FTS5 string literal; embedded quotes are escaped by doubling.
        let fts_query = format!("\"{}\"", trimmed.replace('"', "\"\""));

        let conn = self.read_conn.lock();
        let mut stmt = conn.prepare_cached(
            "SELECT s.id, s.title, t.segment_id, t.speaker_label, t.start_ms, t.end_ms,
                   t.text, t.translation,
                   snippet(transcript_fts, 0, '<b>', '</b>', '...', 12) AS snippet,
                   bm25(transcript_fts) AS rank
            FROM transcript_fts f
            JOIN transcript_segments t ON f.rowid = t.id
            JOIN sessions s ON t.session_id = s.id
            WHERE transcript_fts MATCH ?1
            ORDER BY rank ASC
            LIMIT ?2",
        )?;

        let rows = stmt.query_map(params![fts_query, limit as i64], |row| {
            Ok(SearchHit {
                session_id: row.get(0)?,
                session_title: row.get(1)?,
                segment_id: row.get::<_, i64>(2)? as u64,
                speaker_label: row.get(3)?,
                start_ms: row.get(4)?,
                end_ms: row.get(5)?,
                text: row.get(6)?,
                translation: row.get(7)?,
                snippet: row.get(8)?,
                rank: row.get(9)?,
            })
        })?;

        let mut list = Vec::new();
        for res in rows {
            list.push(res?);
        }
        Ok(list)
    }

    fn export_vtt(&self, session_id: &str, options: &VttExportOptions) -> Result<String> {
        let session = self
            .get_session(session_id)?
            .with_context(|| format!("Session not found: {session_id}"))?;
        let segments = self.get_segments(session_id)?;
        Ok(generate_vtt(&session.title, &segments, options))
    }

    fn upsert_glossary_batch(&self, entries: &[(String, String, String, String)]) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let now_ms = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0);
        let mut conn = self.write_conn.lock();
        let tx = conn.transaction()?;
        {
            let mut stmt = tx.prepare_cached(
                "INSERT INTO glossary_cache (source_lang, target_lang, token_key, translation, updated_at)
                VALUES (?1, ?2, ?3, ?4, ?5)
                ON CONFLICT(source_lang, target_lang, token_key) DO UPDATE SET
                    translation = excluded.translation,
                    updated_at = excluded.updated_at
                WHERE glossary_cache.translation IS NOT excluded.translation",
            )?;
            for (src, tgt, key, val) in entries {
                if !key.is_empty() && !val.trim().is_empty() {
                    stmt.execute(params![src, tgt, key, val.trim(), now_ms])?;
                }
            }
        }
        tx.commit().context("Failed to commit glossary cache batch")?;
        Ok(())
    }

    fn load_glossary_cache(&self, limit: usize) -> Result<Vec<(String, String, String, String)>> {
        if limit == 0 {
            return Ok(Vec::new());
        }
        let conn = self.read_conn.lock();
        let mut stmt = conn.prepare_cached(
            "SELECT source_lang, target_lang, token_key, translation
            FROM glossary_cache
            ORDER BY updated_at DESC
            LIMIT ?1",
        )?;
        let rows = stmt.query_map(params![limit as i64], |row| {
            Ok((
                row.get::<_, String>(0)?,
                row.get::<_, String>(1)?,
                row.get::<_, String>(2)?,
                row.get::<_, String>(3)?,
            ))
        })?;
        let mut out = Vec::new();
        for res in rows {
            out.push(res?);
        }
        Ok(out)
    }
}
