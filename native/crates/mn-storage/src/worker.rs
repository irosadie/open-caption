use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use crossbeam_channel::{bounded, unbounded, Receiver, RecvTimeoutError, Sender};
use mn_core::domain::{SessionRecord, TranscriptSegmentRecord};
use mn_core::ports::HistoryRepositoryPort;
use tracing::{error, warn};

pub const DEFAULT_BATCH_MAX_SIZE: usize = 15;
pub const DEFAULT_FLUSH_INTERVAL: Duration = Duration::from_millis(500);
const DRAIN_LIMIT_PER_TICK: usize = 64;

#[derive(Debug, Clone)]
pub enum StorageCommand {
    StartSession(SessionRecord),
    UpsertSegment(TranscriptSegmentRecord),
    CacheGlossaryEntries(Vec<(String, String, String, String)>),
    UpdateCaptionText {
        session_id: String,
        segment_id: u64,
        new_text: String,
        new_translation: Option<String>,
    },
    RenameSpeaker {
        session_id: String,
        speaker_id: String,
        new_label: String,
    },
    MergeSpeakers {
        session_id: String,
        from_id: String,
        to_id: String,
        target_label: String,
    },
    EndSession {
        session_id: String,
        ended_at: i64,
    },
    Flush(Option<Sender<()>>),
    Shutdown,
}

/// Handle given to producers to dispatch storage commands without blocking.
#[derive(Clone)]
pub struct StorageHandle {
    tx: Sender<StorageCommand>,
    running: Arc<AtomicBool>,
}

impl StorageHandle {
    pub fn is_running(&self) -> bool {
        self.running.load(Ordering::SeqCst)
    }

    pub fn start_session(&self, session: SessionRecord) {
        let _ = self.tx.send(StorageCommand::StartSession(session));
    }

    pub fn upsert_segment(&self, segment: TranscriptSegmentRecord) {
        let _ = self.tx.send(StorageCommand::UpsertSegment(segment));
    }

    pub fn cache_glossary_entries(&self, entries: Vec<(String, String, String, String)>) {
        if !entries.is_empty() {
            let _ = self.tx.send(StorageCommand::CacheGlossaryEntries(entries));
        }
    }

    pub fn update_caption_text(
        &self,
        session_id: impl Into<String>,
        segment_id: u64,
        new_text: impl Into<String>,
        new_translation: Option<String>,
    ) {
        let _ = self.tx.send(StorageCommand::UpdateCaptionText {
            session_id: session_id.into(),
            segment_id,
            new_text: new_text.into(),
            new_translation,
        });
    }

    pub fn rename_speaker(
        &self,
        session_id: impl Into<String>,
        speaker_id: impl Into<String>,
        new_label: impl Into<String>,
    ) {
        let _ = self.tx.send(StorageCommand::RenameSpeaker {
            session_id: session_id.into(),
            speaker_id: speaker_id.into(),
            new_label: new_label.into(),
        });
    }

    pub fn merge_speakers(
        &self,
        session_id: impl Into<String>,
        from_id: impl Into<String>,
        to_id: impl Into<String>,
        target_label: impl Into<String>,
    ) {
        let _ = self.tx.send(StorageCommand::MergeSpeakers {
            session_id: session_id.into(),
            from_id: from_id.into(),
            to_id: to_id.into(),
            target_label: target_label.into(),
        });
    }

    pub fn end_session(&self, session_id: impl Into<String>, ended_at: i64) {
        let _ = self.tx.send(StorageCommand::EndSession {
            session_id: session_id.into(),
            ended_at,
        });
    }

    /// Flush all buffered segments and glossary entries to disk synchronously.
    pub fn flush_sync(&self) {
        let (ack_tx, ack_rx) = bounded::<()>(1);
        if self.tx.send(StorageCommand::Flush(Some(ack_tx))).is_ok() {
            let _ = ack_rx.recv_timeout(Duration::from_secs(3));
        }
    }

    /// Stop the background worker.
    pub fn shutdown(&self) {
        self.running.store(false, Ordering::SeqCst);
        let _ = self.tx.send(StorageCommand::Shutdown);
    }
}

pub struct StorageWorker {
    handle: Option<JoinHandle<()>>,
    sender: StorageHandle,
}

impl StorageWorker {
    pub fn spawn<R: HistoryRepositoryPort + 'static>(repo: Arc<R>) -> Self {
        Self::spawn_with_config(repo, DEFAULT_BATCH_MAX_SIZE, DEFAULT_FLUSH_INTERVAL)
    }

    pub fn spawn_with_config<R: HistoryRepositoryPort + 'static>(
        repo: Arc<R>,
        batch_max_size: usize,
        flush_interval: Duration,
    ) -> Self {
        let (tx, rx) = unbounded::<StorageCommand>();
        let running = Arc::new(AtomicBool::new(true));

        let join_handle = thread::Builder::new()
            .name("mn-storage-worker".to_string())
            .spawn(move || {
                worker_loop(repo, rx, batch_max_size, flush_interval);
            })
            .expect("Failed to spawn mn-storage-worker thread");

        Self {
            handle: Some(join_handle),
            sender: StorageHandle { tx, running },
        }
    }

    pub fn handle(&self) -> StorageHandle {
        self.sender.clone()
    }

    pub fn stop(&mut self) {
        self.sender.shutdown();
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

impl Drop for StorageWorker {
    fn drop(&mut self) {
        self.stop();
    }
}

fn worker_loop<R: HistoryRepositoryPort>(
    repo: Arc<R>,
    rx: Receiver<StorageCommand>,
    batch_max_size: usize,
    flush_interval: Duration,
) {
    let mut buffer: HashMap<(String, u64), TranscriptSegmentRecord> =
        HashMap::with_capacity(batch_max_size * 2);
    let mut glossary_buffer: HashMap<(String, String, String), String> = HashMap::new();
    let mut last_flush = Instant::now();

    let flush_all = |buf: &mut HashMap<(String, u64), TranscriptSegmentRecord>,
                     gbuf: &mut HashMap<(String, String, String), String>| {
        if !buf.is_empty() {
            let mut batch: Vec<TranscriptSegmentRecord> = buf.drain().map(|(_, v)| v).collect();
            batch.sort_by_key(|s| (s.start_ms, s.segment_id));
            if let Err(err) = repo.upsert_segments_batch(&batch) {
                error!("Failed to write transcript segments batch to SQLite: {err}");
                // One bad row rolls back the whole transaction, so save the others one by one.
                for segment in &batch {
                    if let Err(err) = repo.upsert_segments_batch(std::slice::from_ref(segment)) {
                        error!(
                            "Lost transcript segment {} #{}: {err}",
                            segment.session_id, segment.segment_id
                        );
                    }
                }
            }
        }
        if !gbuf.is_empty() {
            let entries: Vec<(String, String, String, String)> = gbuf
                .drain()
                .map(|((src, tgt, key), val)| (src, tgt, key, val))
                .collect();
            if let Err(err) = repo.upsert_glossary_batch(&entries) {
                warn!("Failed to persist glossary cache batch to SQLite: {err}");
            }
        }
    };

    let mut shutdown_requested = false;

    // Shutdown is an ordinary queued command, so everything sent before it is still written.
    while !shutdown_requested {
        let has_pending = !buffer.is_empty() || !glossary_buffer.is_empty();
        let first_cmd = if has_pending {
            let timeout = flush_interval.saturating_sub(last_flush.elapsed());
            match rx.recv_timeout(timeout) {
                Ok(c) => Some(c),
                Err(RecvTimeoutError::Timeout) => None,
                Err(RecvTimeoutError::Disconnected) => break,
            }
        } else {
            match rx.recv() {
                Ok(c) => Some(c),
                Err(_) => break,
            }
        };

        // Drain any immediately queued commands to coalesce bursts into a single transaction.
        let mut drained = Vec::with_capacity(16);
        if let Some(cmd) = first_cmd {
            drained.push(cmd);
            while drained.len() < DRAIN_LIMIT_PER_TICK {
                match rx.try_recv() {
                    Ok(c) => drained.push(c),
                    Err(_) => break,
                }
            }
        }

        for cmd in drained {
            match cmd {
                StorageCommand::StartSession(session) => {
                    flush_all(&mut buffer, &mut glossary_buffer);
                    last_flush = Instant::now();
                    if let Err(err) = repo.create_session(&session) {
                        error!("Failed to persist new session: {err}");
                    }
                }
                StorageCommand::UpsertSegment(seg) => {
                    if buffer.is_empty() && glossary_buffer.is_empty() {
                        last_flush = Instant::now();
                    }
                    let key = (seg.session_id.clone(), seg.segment_id);
                    buffer.insert(key, seg);
                }
                StorageCommand::CacheGlossaryEntries(entries) => {
                    if buffer.is_empty() && glossary_buffer.is_empty() {
                        last_flush = Instant::now();
                    }
                    for (src, tgt, key, val) in entries {
                        glossary_buffer.insert((src, tgt, key), val);
                    }
                }
                StorageCommand::UpdateCaptionText {
                    session_id,
                    segment_id,
                    new_text,
                    new_translation,
                } => {
                    // 1. Mutate in-memory buffer in O(1) if present
                    if let Some(item) = buffer.get_mut(&(session_id.clone(), segment_id)) {
                        item.text = new_text.clone();
                        item.translation = new_translation.clone();
                        item.revision += 1;
                    }
                    // 2. Also update database record if already persisted
                    if let Err(err) = repo.update_segment_text(
                        &session_id,
                        segment_id,
                        &new_text,
                        new_translation.as_deref(),
                    ) {
                        warn!("Update segment text for {session_id} #{segment_id}: {err}");
                    }
                }
                StorageCommand::RenameSpeaker {
                    session_id,
                    speaker_id,
                    new_label,
                } => {
                    for item in buffer.values_mut() {
                        if item.session_id == session_id
                            && item.speaker_id.as_deref() == Some(&speaker_id)
                        {
                            item.speaker_label = Some(new_label.clone());
                        }
                    }
                    if let Err(err) = repo.rename_speaker(&session_id, &speaker_id, &new_label) {
                        warn!("Rename speaker {speaker_id} to {new_label}: {err}");
                    }
                }
                StorageCommand::MergeSpeakers {
                    session_id,
                    from_id,
                    to_id,
                    target_label,
                } => {
                    for item in buffer.values_mut() {
                        if item.session_id == session_id
                            && item.speaker_id.as_deref() == Some(&from_id)
                        {
                            item.speaker_id = Some(to_id.clone());
                            item.speaker_label = Some(target_label.clone());
                        }
                    }
                    if let Err(err) =
                        repo.merge_speakers(&session_id, &from_id, &to_id, &target_label)
                    {
                        warn!("Merge speaker {from_id} into {to_id}: {err}");
                    }
                }
                StorageCommand::EndSession {
                    session_id,
                    ended_at,
                } => {
                    flush_all(&mut buffer, &mut glossary_buffer);
                    last_flush = Instant::now();
                    if let Err(err) = repo.end_session(&session_id, ended_at) {
                        error!("Failed to mark session ended: {err}");
                    }
                }
                StorageCommand::Flush(ack) => {
                    flush_all(&mut buffer, &mut glossary_buffer);
                    last_flush = Instant::now();
                    if let Some(ack_tx) = ack {
                        let _ = ack_tx.send(());
                    }
                }
                StorageCommand::Shutdown => {
                    shutdown_requested = true;
                    break;
                }
            }
        }

        // Flush when batch limit reached or periodic flush interval elapsed
        if buffer.len() >= batch_max_size
            || glossary_buffer.len() >= batch_max_size * 4
            || ((!buffer.is_empty() || !glossary_buffer.is_empty())
                && last_flush.elapsed() >= flush_interval)
        {
            flush_all(&mut buffer, &mut glossary_buffer);
            last_flush = Instant::now();
        }
    }

    // Drain remaining items on exit
    flush_all(&mut buffer, &mut glossary_buffer);
}
