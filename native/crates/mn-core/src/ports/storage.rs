use anyhow::Result;

use crate::domain::{
    SearchHit, SessionRecord, SessionSummary, TranscriptSegmentRecord, VttExportOptions,
};

/// Port for persistent meeting session and transcript history storage.
pub trait HistoryRepositoryPort: Send + Sync {
    /// Create a new meeting session record.
    fn create_session(&self, session: &SessionRecord) -> Result<()>;

    /// Update an existing session record (e.g., title, duration, ended_at).
    fn update_session(&self, session: &SessionRecord) -> Result<()>;

    /// Rename an existing session's title.
    fn rename_session(&self, session_id: &str, new_title: &str) -> Result<()>;

    /// Mark a session as ended at a specific timestamp.
    fn end_session(&self, session_id: &str, ended_at: i64) -> Result<()>;

    /// Get session metadata by its ID.
    fn get_session(&self, session_id: &str) -> Result<Option<SessionRecord>>;

    /// List recent sessions with pagination.
    fn list_sessions(&self, limit: usize, offset: usize) -> Result<Vec<SessionRecord>>;

    /// Count total number of recorded sessions.
    fn count_sessions(&self) -> Result<usize>;

    /// List recent sessions with their segment counts, sorted by started_at DESC.
    fn list_sessions_summary(&self, limit: usize, offset: usize) -> Result<Vec<SessionSummary>>;

    /// Delete a session and its associated segments.
    fn delete_session(&self, session_id: &str) -> Result<()>;

    /// Upsert a batch of transcript segments atomically.
    fn upsert_segments_batch(&self, segments: &[TranscriptSegmentRecord]) -> Result<()>;

    /// Update text and/or translation for a specific segment.
    fn update_segment_text(
        &self,
        session_id: &str,
        segment_id: u64,
        text: &str,
        translation: Option<&str>,
    ) -> Result<()>;

    /// Rename a speaker across all segments in a session.
    fn rename_speaker(&self, session_id: &str, speaker_id: &str, new_label: &str) -> Result<()>;

    /// Merge one speaker identity into another within a session.
    fn merge_speakers(
        &self,
        session_id: &str,
        from_speaker_id: &str,
        to_speaker_id: &str,
        target_label: &str,
    ) -> Result<()>;

    /// Get all transcript segments for a given session, ordered by start_ms ASC.
    fn get_segments(&self, session_id: &str) -> Result<Vec<TranscriptSegmentRecord>>;

    /// Count total transcript segments in a session.
    fn count_segments(&self, session_id: &str) -> Result<usize>;

    /// Get paginated transcript segments for a given session, ordered by start_ms ASC.
    fn get_segments_paged(
        &self,
        session_id: &str,
        limit: usize,
        offset: usize,
    ) -> Result<Vec<TranscriptSegmentRecord>>;

    /// Search across transcripts using SQLite FTS5.
    fn search_transcripts(&self, query: &str, limit: usize) -> Result<Vec<SearchHit>>;

    /// Export session transcript to WebVTT format.
    fn export_vtt(&self, session_id: &str, options: &VttExportOptions) -> Result<String>;

    /// Persist a batch of `(source_lang, target_lang, token_key, translation)` glossary entries.
    fn upsert_glossary_batch(&self, _entries: &[(String, String, String, String)]) -> Result<()> {
        Ok(())
    }

    /// Load up to `limit` most recently updated persisted glossary entries.
    fn load_glossary_cache(&self, _limit: usize) -> Result<Vec<(String, String, String, String)>> {
        Ok(Vec::new())
    }
}
