pub mod connection;
pub mod repository;
pub mod schema;
pub mod vtt;
pub mod worker;

pub use connection::{
    configure_connection, configure_read_connection, open_connection, open_in_memory,
    open_read_connection,
};
pub use repository::SqliteHistoryRepository;
pub use schema::initialize_schema;
pub use vtt::{format_vtt_timestamp, generate_vtt};
pub use worker::{StorageCommand, StorageHandle, StorageWorker, DEFAULT_BATCH_MAX_SIZE, DEFAULT_FLUSH_INTERVAL};

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use mn_core::domain::{
        ChannelRole, SessionRecord, TranscriptSegmentRecord, VttExportOptions, VttSubtitleMode,
    };
    use mn_core::ports::HistoryRepositoryPort;

    use super::*;

    fn setup_test_db() -> Arc<SqliteHistoryRepository> {
        let conn = open_in_memory().expect("open test db");
        initialize_schema(&conn).expect("init schema");
        Arc::new(SqliteHistoryRepository::new(conn))
    }

    #[test]
    fn test_schema_and_fts5_search() {
        let repo = setup_test_db();

        let session = SessionRecord::new("sess_1", "Sprint Planning", "en", "id");
        repo.create_session(&session).unwrap();

        let segs = vec![
            TranscriptSegmentRecord {
                id: None,
                session_id: "sess_1".to_string(),
                segment_id: 1,
                speaker_id: Some("spk_1".to_string()),
                speaker_label: Some("Andi".to_string()),
                speaker_color: None,
                channel: ChannelRole::Mic,
                start_ms: 1000,
                end_ms: 3000,
                duration_ms: 2000,
                text: "We need to allocate budget for Q3 server infrastructure".to_string(),
                translation: Some("Kita perlu mengalokasikan anggaran untuk infrastruktur server Q3".to_string()),
                revision: 1,
                created_at: 1000,
            },
            TranscriptSegmentRecord {
                id: None,
                session_id: "sess_1".to_string(),
                segment_id: 2,
                speaker_id: Some("spk_2".to_string()),
                speaker_label: Some("Budi".to_string()),
                speaker_color: None,
                channel: ChannelRole::Loopback,
                start_ms: 3500,
                end_ms: 5500,
                duration_ms: 2000,
                text: "Agreed, let us confirm the cloud expenses".to_string(),
                translation: Some("Setuju, mari kita konfirmasi biaya cloud".to_string()),
                revision: 1,
                created_at: 3500,
            },
        ];

        repo.upsert_segments_batch(&segs).unwrap();

        // Test FTS5 search query on original English word
        let hits = repo.search_transcripts("budget", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].segment_id, 1);
        assert_eq!(hits[0].session_title, "Sprint Planning");
        assert!(hits[0].snippet.contains("budget"));

        // Test FTS5 search query on Indonesian translation word
        let hits_id = repo.search_transcripts("anggaran", 10).unwrap();
        assert_eq!(hits_id.len(), 1);
        assert_eq!(hits_id[0].segment_id, 1);

        // Test search on speaker label
        let hits_spk = repo.search_transcripts("Budi", 10).unwrap();
        assert_eq!(hits_spk.len(), 1);
        assert_eq!(hits_spk[0].segment_id, 2);
    }

    #[test]
    fn test_worker_micro_batching_and_mutation_safety() {
        let repo = setup_test_db();
        let session = SessionRecord::new("sess_test", "Realtime Test", "en", "id");
        repo.create_session(&session).unwrap();

        // Spawn worker with batch size 5, flush interval 200ms
        let mut worker = StorageWorker::spawn_with_config(
            Arc::clone(&repo),
            5,
            Duration::from_millis(200),
        );
        let handle = worker.handle();

        // Send 3 segments (less than batch_size 5, so still buffered in memory)
        for i in 1..=3 {
            handle.upsert_segment(TranscriptSegmentRecord {
                id: None,
                session_id: "sess_test".to_string(),
                segment_id: i,
                speaker_id: Some("speaker_1".to_string()),
                speaker_label: Some("Speaker 1".to_string()),
                speaker_color: None,
                channel: ChannelRole::Mic,
                start_ms: (i as i64) * 1000,
                end_ms: (i as i64) * 1000 + 800,
                duration_ms: 800,
                text: format!("Segment {i} original text"),
                translation: None,
                revision: 0,
                created_at: (i as i64) * 1000,
            });
        }

        // Immediately mutate caption text while still in buffer
        handle.update_caption_text(
            "sess_test",
            2,
            "Segment 2 EDITED IN BUFFER",
            Some("Segmen 2 Diedit di Memori".to_string()),
        );

        // Immediately rename speaker while still in buffer
        handle.rename_speaker("sess_test", "speaker_1", "Alice");

        // Wait for time-based flush (200ms) or call sync flush
        handle.flush_sync();

        let segments = repo.get_segments("sess_test").unwrap();
        assert_eq!(segments.len(), 3);
        // Verify buffer mutation was preserved
        assert_eq!(segments[1].text, "Segment 2 EDITED IN BUFFER");
        assert_eq!(segments[1].translation.as_deref(), Some("Segmen 2 Diedit di Memori"));
        // Verify speaker rename was preserved
        assert_eq!(segments[0].speaker_label.as_deref(), Some("Alice"));
        assert_eq!(segments[1].speaker_label.as_deref(), Some("Alice"));
        assert_eq!(segments[2].speaker_label.as_deref(), Some("Alice"));

        // Now test mutation AFTER data is already on disk
        handle.rename_speaker("sess_test", "speaker_1", "Alice Cooper");
        handle.flush_sync();

        let segments_after = repo.get_segments("sess_test").unwrap();
        assert_eq!(segments_after[0].speaker_label.as_deref(), Some("Alice Cooper"));

        // Test WebVTT export from database
        let vtt = repo.export_vtt("sess_test", &VttExportOptions {
            mode: VttSubtitleMode::DualBilingual,
            include_speaker: true,
            title: Some("Realtime Meeting".to_string()),
        }).unwrap();

        assert!(vtt.contains("WEBVTT\nNOTE Title: Realtime Meeting"));
        assert!(vtt.contains("<v Alice Cooper>\nSegment 2 EDITED IN BUFFER\nSegmen 2 Diedit di Memori"));

        worker.stop();
    }

    #[test]
    fn test_session_and_segment_pagination() {
        let repo = setup_test_db();

        // Create 5 sessions with ascending started_at timestamps
        for i in 1..=5 {
            let mut session = SessionRecord::new(format!("sess_{i}"), format!("Meeting #{i}"), "en", "id");
            session.started_at = i * 1000;
            session.created_at = i * 1000;
            session.duration_ms = i * 60_000;
            repo.create_session(&session).unwrap();

            // Add `i` segments to session `i`
            let segs: Vec<TranscriptSegmentRecord> = (1..=i)
                .map(|j| TranscriptSegmentRecord {
                    id: None,
                    session_id: format!("sess_{i}"),
                    segment_id: j as u64,
                    speaker_id: Some("spk_1".to_string()),
                    speaker_label: Some("Alice".to_string()),
                    speaker_color: Some("#2563eb".to_string()),
                    channel: ChannelRole::Mic,
                    start_ms: j * 1000,
                    end_ms: j * 1000 + 800,
                    duration_ms: 800,
                    text: format!("S{i} caption {j}"),
                    translation: Some(format!("S{i} terjemahan {j}")),
                    revision: 1,
                    created_at: j * 1000,
                })
                .collect();
            repo.upsert_segments_batch(&segs).unwrap();
        }

        assert_eq!(repo.count_sessions().unwrap(), 5);

        // Page 1 (limit 2, offset 0) -> sess_5, sess_4 (DESC order)
        let page1 = repo.list_sessions_summary(2, 0).unwrap();
        assert_eq!(page1.len(), 2);
        assert_eq!(page1[0].id, "sess_5");
        assert_eq!(page1[0].segment_count, 5);
        assert_eq!(page1[1].id, "sess_4");
        assert_eq!(page1[1].segment_count, 4);

        // Page 2 (limit 2, offset 2) -> sess_3, sess_2
        let page2 = repo.list_sessions_summary(2, 2).unwrap();
        assert_eq!(page2.len(), 2);
        assert_eq!(page2[0].id, "sess_3");
        assert_eq!(page2[1].id, "sess_2");

        // Page 3 (limit 2, offset 4) -> sess_1
        let page3 = repo.list_sessions_summary(2, 4).unwrap();
        assert_eq!(page3.len(), 1);
        assert_eq!(page3[0].id, "sess_1");

        // Segment pagination on sess_5 (5 segments, page size 2)
        assert_eq!(repo.count_segments("sess_5").unwrap(), 5);
        let seg_p1 = repo.get_segments_paged("sess_5", 2, 0).unwrap();
        assert_eq!(seg_p1.len(), 2);
        assert_eq!(seg_p1[0].segment_id, 1);
        assert_eq!(seg_p1[1].segment_id, 2);

        let seg_p3 = repo.get_segments_paged("sess_5", 2, 4).unwrap();
        assert_eq!(seg_p3.len(), 1);
        assert_eq!(seg_p3[0].segment_id, 5);

        // Rename sess_5 and verify persistence
        repo.rename_session("sess_5", "Weekly Design Review").unwrap();
        let renamed = repo.get_session("sess_5").unwrap().unwrap();
        assert_eq!(renamed.title, "Weekly Design Review");

        // Delete sess_5 and verify count & cascade delete
        repo.delete_session("sess_5").unwrap();
        assert_eq!(repo.count_sessions().unwrap(), 4);
        assert_eq!(repo.count_segments("sess_5").unwrap(), 0);
    }

    #[test]
    fn test_split_wal_open_and_glossary_cache_roundtrip() {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let tmp_dir = std::env::temp_dir().join(format!("mn-storage-wal-test-{nanos}"));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let db_path = tmp_dir.join("meeting_notes.db");

        let repo = Arc::new(SqliteHistoryRepository::open(&db_path).unwrap());
        let mut worker = StorageWorker::spawn(Arc::clone(&repo));
        let handle = worker.handle();

        handle.start_session(SessionRecord::new("sess_wal", "WAL Meeting", "en", "id"));
        handle.upsert_segment(TranscriptSegmentRecord {
            id: None,
            session_id: "sess_wal".to_string(),
            segment_id: 1,
            speaker_id: Some("spk_1".to_string()),
            speaker_label: Some("Bob".to_string()),
            speaker_color: Some("#2563eb".to_string()),
            channel: ChannelRole::Mic,
            start_ms: 0,
            end_ms: 900,
            duration_ms: 900,
            text: "Latency is low now".to_string(),
            translation: Some("Latensi rendah sekarang".to_string()),
            revision: 1,
            created_at: 1000,
        });
        handle.cache_glossary_entries(vec![
            ("en".into(), "id".into(), "latency".into(), "latensi".into()),
            ("en".into(), "id".into(), "throughput".into(), "kapasitas".into()),
        ]);
        handle.flush_sync();

        let summaries = repo.list_sessions_summary(10, 0).unwrap();
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].segment_count, 1);

        let cached = repo.load_glossary_cache(100).unwrap();
        assert_eq!(cached.len(), 2);
        assert!(cached.iter().any(|(s, t, k, v)| s == "en" && t == "id" && k == "latency" && v == "latensi"));
        assert!(cached.iter().any(|(s, t, k, v)| s == "en" && t == "id" && k == "throughput" && v == "kapasitas"));

        worker.stop();
        drop(repo);
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn test_noop_upsert_preserves_fts5_integrity() {
        let repo = setup_test_db();
        repo.create_session(&SessionRecord::new("sess_fts", "FTS Guard", "en", "id"))
            .unwrap();

        let seg = TranscriptSegmentRecord {
            id: None,
            session_id: "sess_fts".to_string(),
            segment_id: 1,
            speaker_id: Some("spk_1".to_string()),
            speaker_label: Some("Carol".to_string()),
            speaker_color: Some("#16a34a".to_string()),
            channel: ChannelRole::Mic,
            start_ms: 0,
            end_ms: 1000,
            duration_ms: 1000,
            text: "Database throughput improved".to_string(),
            translation: Some("Kapasitas basis data meningkat".to_string()),
            revision: 1,
            created_at: 1000,
        };
        repo.upsert_segments_batch(std::slice::from_ref(&seg)).unwrap();
        // Repeat identical upsert (should be skipped by WHERE guard & FTS5 trigger)
        repo.upsert_segments_batch(std::slice::from_ref(&seg)).unwrap();

        let hits = repo.search_transcripts("throughput", 10).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].segment_id, 1);

        // Update only translation -> FTS5 must reflect new translation
        let mut updated = seg;
        updated.translation = Some("Performa kueri sangat cepat".to_string());
        repo.upsert_segments_batch(&[updated]).unwrap();

        let hits_new = repo.search_transcripts("kueri", 10).unwrap();
        assert_eq!(hits_new.len(), 1);
        let hits_old = repo.search_transcripts("basis", 10).unwrap();
        assert!(hits_old.is_empty());
    }

    fn segment(session_id: &str, segment_id: u64, speaker: &str, color: &str) -> TranscriptSegmentRecord {
        TranscriptSegmentRecord {
            id: None,
            session_id: session_id.to_string(),
            segment_id,
            speaker_id: Some(speaker.to_string()),
            speaker_label: Some(speaker.to_string()),
            speaker_color: Some(color.to_string()),
            channel: ChannelRole::Loopback,
            start_ms: segment_id as i64 * 1000,
            end_ms: segment_id as i64 * 1000 + 900,
            duration_ms: 900,
            text: format!("segment number {segment_id}"),
            translation: None,
            revision: 1,
            created_at: 0,
        }
    }

    #[test]
    fn stopping_the_worker_writes_everything_already_queued() {
        let repo = setup_test_db();
        let mut worker =
            StorageWorker::spawn_with_config(Arc::clone(&repo), 5, Duration::from_secs(60));
        let handle = worker.handle();
        handle.start_session(SessionRecord::new("s", "Long", "en", "id"));
        for i in 1..=2000 {
            handle.upsert_segment(segment("s", i, "spk_1", "#111111"));
        }
        handle.end_session("s", 42);
        worker.stop();
        assert_eq!(repo.count_segments("s").unwrap(), 2000);
        assert_eq!(repo.get_session("s").unwrap().unwrap().ended_at, Some(42));
    }

    #[test]
    fn one_invalid_segment_does_not_discard_the_rest_of_the_batch() {
        let repo = setup_test_db();
        repo.create_session(&SessionRecord::new("s", "Ok", "en", "id")).unwrap();
        let mut worker =
            StorageWorker::spawn_with_config(Arc::clone(&repo), 50, Duration::from_secs(60));
        let handle = worker.handle();
        handle.upsert_segment(segment("s", 1, "spk_1", "#111111"));
        handle.upsert_segment(segment("missing_session", 2, "spk_1", "#111111"));
        handle.upsert_segment(segment("s", 3, "spk_1", "#111111"));
        worker.stop();
        assert_eq!(repo.count_segments("s").unwrap(), 2);
    }

    #[test]
    fn search_accepts_quotes_and_fts_operators() {
        let repo = setup_test_db();
        repo.create_session(&SessionRecord::new("s", "Ok", "en", "id")).unwrap();
        repo.upsert_segments_batch(&[segment("s", 1, "spk_1", "#111111")]).unwrap();
        for query in ["\"", "say \"hi", "\"number\" AND", "a* OR (", "NEAR("] {
            repo.search_transcripts(query, 10)
                .unwrap_or_else(|err| panic!("query {query:?} failed: {err}"));
        }
        assert_eq!(repo.search_transcripts("number", 10).unwrap().len(), 1);
    }

    #[test]
    fn merged_speaker_takes_the_target_color() {
        let repo = setup_test_db();
        repo.create_session(&SessionRecord::new("s", "Ok", "en", "id")).unwrap();
        repo.upsert_segments_batch(&[
            segment("s", 1, "spk_1", "#111111"),
            segment("s", 2, "spk_2", "#222222"),
        ])
        .unwrap();
        repo.merge_speakers("s", "spk_1", "spk_2", "spk_2").unwrap();
        for seg in repo.get_segments("s").unwrap() {
            assert_eq!(seg.speaker_label.as_deref(), Some("spk_2"));
            assert_eq!(seg.speaker_color.as_deref(), Some("#222222"));
        }
    }
}
