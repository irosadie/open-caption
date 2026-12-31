use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use chrono::Local;
use crossbeam_channel::{bounded, Receiver, Sender, TrySendError};
use parking_lot::{Mutex, RwLock};

use crate::audio::{DualAudioSegmenter, SegmenterConfig};
use crate::domain::{
    normalize_language_code, AudioSlice, CaptionItem, ChannelRole, LanguagePair, PipelineEvent,
    SpeakerConfidence, SpeakerSource, SpeakerSummary, SpokenWord, TranslationStatus,
    LOCAL_SELF_COLOR, LOCAL_SELF_ID, SAMPLE_RATE,
};
use crate::glossary::{TokenMiss, WordGlossary};
use crate::ports::{SpeakerEmbedderPort, SpeechEnginePort, TranslatorPort};
use crate::speaker::{OnlineSpeakerTracker, ReclusterRecord, TrackerConfig};

const TOKEN_WORKER_COUNT: usize = 6;
const TOKEN_BATCH_MAX: usize = 16;
const TRANSLATE_WORKER_COUNT: usize = 2;
const RECENT_GLOSS_HISTORY_KEEP: usize = 20;
/// Every queued decode job owns up to ~6 s of PCM (~400 KB), so both the channel and the worker's
/// coalescing backlog are capped. When recognition cannot keep up, memory stops at about 25 MB.
const DECODE_QUEUE_CAPACITY: usize = 32;
const DECODE_BACKLOG_MAX: usize = 32;
/// How long queued lookups may keep running after a stop, so an offline translator with a full
/// queue of timeouts cannot hold up the end of the session. Sentence translations continue past
/// their limit for as long as they succeed.
const TOKEN_DRAIN_GRACE: Duration = Duration::from_secs(2);
const TRANSLATE_DRAIN_GRACE: Duration = Duration::from_secs(10);

fn trim_old_history_glosses(history: &mut BTreeMap<u64, CaptionItem>) {
    if history.len() <= RECENT_GLOSS_HISTORY_KEEP {
        return;
    }
    for (_, item) in history
        .iter_mut()
        .rev()
        .skip(RECENT_GLOSS_HISTORY_KEEP)
        .take(4)
    {
        item.words = None;
    }
}

type InFlightTokenKey = (u64, u64, String, String, String);

fn word_key(word: &SpokenWord) -> String {
    let cleaned: String = word
        .text
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(|c| c.to_lowercase())
        .collect();
    if cleaned.is_empty() {
        word.text.trim().to_string()
    } else {
        cleaned
    }
}

fn new_words(words: &[SpokenWord], previous: &[SpokenWord]) -> Vec<SpokenWord> {
    let Some(last) = previous.last() else {
        return words.to_vec();
    };
    if words.is_empty() {
        return Vec::new();
    }
    let cutoff = last.end;

    // First align by word sequence near the boundary: Whisper's token timestamps often drift
    // forward across partial re-decodes, which caused timestamp-only filtering to re-append
    // already committed words (e.g. "The The", "wrapping up up", "on the on the", "news. news!").
    let max_span = previous.len().min(words.len()).min(12);
    let mut best: Option<(usize, usize)> = None; // (matched_len, end_idx_in_words)
    for (s, w) in words.iter().enumerate() {
        if w.start > cutoff + 0.75 {
            break;
        }
        let max_k = max_span.min(words.len() - s);
        for k in (1..=max_k).rev() {
            // For a single-word match not starting at word 0, require it to sit tightly at the
            // cutoff so a repeated common word later in the sentence is never skipped past.
            if k == 1 && s > 0 && (w.start > cutoff + 0.25 || w.end > cutoff + 0.65) {
                continue;
            }
            let prev_slice = &previous[previous.len() - k..];
            let next_slice = &words[s..s + k];
            let matches = prev_slice
                .iter()
                .zip(next_slice.iter())
                .all(|(p, c)| word_key(p) == word_key(c));
            if !matches {
                continue;
            }
            let end_idx = s + k;
            // Prefer the longest match, and on ties keep the earliest one to avoid skipping words.
            if best.is_none_or(|(best_k, best_end)| k > best_k || (k == best_k && end_idx < best_end)) {
                best = Some((k, end_idx));
            }
            break;
        }
    }
    if let Some((_k, end_idx)) = best {
        // Only reject when a single matched word is clearly far away from the previous end
        // (e.g. a brand-new continuation slice that happens to start with the previous last word).
        let keep_match = !(_k == 1
            && words
                .get(end_idx.saturating_sub(1))
                .is_some_and(|w| w.start > cutoff + 0.75));
        if keep_match {
            return words[end_idx..].to_vec();
        }
    }

    // Fallback when re-decoded wording changed at the boundary: filter by timestamps.
    let tail_start = previous.len().saturating_sub(4);
    let tail = &previous[tail_start..];
    words
        .iter()
        .filter(|w| {
            let mid = (w.start + w.end) / 2.0;
            if mid <= cutoff {
                return false;
            }
            let wk = word_key(w);
            !tail.iter().any(|earlier| {
                word_key(earlier) == wk && w.start < earlier.end && (w.end - earlier.end) < 0.25
            })
        })
        .cloned()
        .collect()
}

struct SegmentState {
    item: CaptionItem,
    stable: Vec<SpokenWord>,
    tentative: Vec<SpokenWord>,
    locked_source_prefix: String,
    locked_translated_prefix: String,
    last_translated_source: String,
    last_translated_target: String,
}

impl SegmentState {
    fn clear_translation_state(&mut self) {
        self.locked_source_prefix.clear();
        self.locked_translated_prefix.clear();
        self.last_translated_source.clear();
        self.last_translated_target.clear();
    }
}

const CLAUSE_LOCK_MIN_WORDS: usize = 6;
const CLAUSE_ACTIVE_TARGET_WORDS: usize = 5;

fn is_clause_break_token(token: &str) -> bool {
    let trimmed = token.trim();
    if trimmed.ends_with([',', '.', ';', ':', '?', '!', '—']) {
        return true;
    }
    let lower = trimmed
        .trim_matches(|c: char| !c.is_alphanumeric())
        .to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "and"
            | "but"
            | "because"
            | "so"
            | "then"
            | "while"
            | "when"
            | "where"
            | "which"
            | "that"
            | "although"
            | "though"
            | "however"
            | "therefore"
            | "if"
            | "unless"
            | "since"
    )
}

/// Checks if `last_translated_source` has grown past a natural clause boundary (or >= 8 words)
/// and is still a prefix of the current `full_text`. If so, returns `(prefix_to_lock, active_tail)`.
fn maybe_split_clause_window<'a>(
    full_text: &'a str,
    locked_source_prefix: &str,
    last_translated_source: &str,
) -> Option<(String, &'a str)> {
    if last_translated_source.is_empty() || last_translated_source == locked_source_prefix {
        return None;
    }
    let rest_after_prev = full_text.strip_prefix(last_translated_source)?.trim_start();
    if rest_after_prev.is_empty() {
        return None;
    }

    let unlocked_prev = if locked_source_prefix.is_empty() {
        last_translated_source
    } else {
        last_translated_source
            .strip_prefix(locked_source_prefix)
            .map(str::trim_start)
            .unwrap_or(last_translated_source)
    };

    let unlocked_word_count = unlocked_prev.split_whitespace().count();
    let new_tail_words = rest_after_prev.split_whitespace().count();
    let ends_on_clause_boundary = unlocked_prev
        .split_whitespace()
        .last()
        .is_some_and(is_clause_break_token)
        || rest_after_prev
            .split_whitespace()
            .next()
            .is_some_and(is_clause_break_token);

    if (unlocked_word_count >= CLAUSE_LOCK_MIN_WORDS && ends_on_clause_boundary)
        || (unlocked_word_count >= 8 && new_tail_words >= 2)
        || unlocked_word_count >= CLAUSE_LOCK_MIN_WORDS + CLAUSE_ACTIVE_TARGET_WORDS
    {
        Some((last_translated_source.to_string(), rest_after_prev))
    } else {
        None
    }
}

/// Builds an immediate 0ms translation draft by combining the latest sentence/clause translation
/// with glossary meanings for any newly spoken trailing words (or synthesizing a full draft when
/// no sentence translation has arrived yet and >= 50% of words have glossary meanings).
fn compose_progressive_translation(
    full_text: &str,
    entries: &[ crate::domain::GlossEntry ],
    last_translated_source: &str,
    last_translated_target: &str,
) -> Option<String> {
    if entries.is_empty() {
        return None;
    }

    if !last_translated_target.is_empty() && !last_translated_source.is_empty() {
        if full_text == last_translated_source {
            return Some(last_translated_target.to_string());
        }
        if let Some(untranslated_tail) = full_text.strip_prefix(last_translated_source) {
            let tail_word_count = untranslated_tail.split_whitespace().count();
            if tail_word_count == 0 {
                return Some(last_translated_target.to_string());
            }
            // Collect glossary meanings from the trailing entries corresponding to the new words.
            let mut remaining = tail_word_count;
            let mut tail_parts: Vec<&str> = Vec::new();
            for entry in entries.iter().rev() {
                if remaining == 0 {
                    break;
                }
                let entry_words = entry.en.split_whitespace().count().max(1);
                if !entry.id.trim().is_empty() {
                    tail_parts.push(entry.id.trim());
                }
                remaining = remaining.saturating_sub(entry_words);
            }
            if tail_parts.is_empty() {
                return Some(last_translated_target.to_string());
            }
            tail_parts.reverse();
            return Some(format!(
                "{} {}",
                last_translated_target.trim_end(),
                tail_parts.join(" ")
            ));
        }
    }

    // No sentence translation has arrived yet: synthesize an instant glossary draft if
    // enough content tokens are already seeded in the lexicon/cache (without partial blanks).
    let mut non_article_total = 0usize;
    let mut resolved_parts: Vec<&str> = Vec::with_capacity(entries.len());
    for entry in entries {
        let lower = entry
            .en
            .trim_matches(|c: char| !c.is_alphanumeric())
            .to_ascii_lowercase();
        let is_article = matches!(lower.as_str(), "a" | "an" | "the");
        if !is_article {
            non_article_total += 1;
        }
        if !entry.id.trim().is_empty() {
            resolved_parts.push(entry.id.trim());
        }
    }
    if non_article_total > 0
        && resolved_parts.len() == non_article_total
    {
        Some(resolved_parts.join(" "))
    } else {
        None
    }
}

struct DecodeJob {
    slice: AudioSlice,
    languages: LanguagePair,
    epoch: u64,
}

struct SpeakerJob {
    item: CaptionItem,
    speech_pcm: Vec<f32>,
    speech_start_sec: f64,
    duration_sec: f64,
    words: Vec<SpokenWord>,
}

struct TranslateJob {
    item: CaptionItem,
}

struct PartialTranslateJob {
    seg_key: (ChannelRole, usize),
    item_id: u64,
    full_source_text: String,
    locked_translated_prefix: String,
    active_clause_text: String,
    source_lang: String,
    target_lang: String,
    epoch: u64,
    lang_revision: u64,
}

struct TokenLookupJob {
    misses: Vec<TokenMiss>,
    source_lang: String,
    target_lang: String,
    epoch: u64,
    lang_revision: u64,
}

/// Installed while a replacement translator is loading.
struct TranslatorLoading;

impl TranslatorPort for TranslatorLoading {
    fn provider_name(&self) -> &str {
        "loading"
    }
    fn translate(&self, _: &str, _: &str, _: &str) -> anyhow::Result<String> {
        anyhow::bail!("translator is loading")
    }
    fn gloss(&self, _: &str, _: &str, _: &str) -> Vec<crate::domain::GlossEntry> {
        Vec::new()
    }
}

/// Installed while a replacement speech engine is loading.
struct SpeechEngineLoading;

impl SpeechEnginePort for SpeechEngineLoading {
    fn model_name(&self) -> &str {
        "loading"
    }
    fn transcribe_words(&self, _: &[f32], _: &str, _: f64) -> anyhow::Result<Vec<SpokenWord>> {
        anyhow::bail!("speech engine is loading")
    }
}

/// Workers hold a gate for reading while they use a model. Replacing a model takes the gate for
/// writing, which waits for in-flight inference and pauses (rather than fails) queued work, so
/// the old model is really freed before the new one is loaded.
#[derive(Default)]
struct EngineGates {
    speech: RwLock<()>,
    translator: RwLock<()>,
}

fn with_translator<T>(
    state: &Mutex<PipelineState>,
    gates: &EngineGates,
    run: impl FnOnce(&dyn TranslatorPort) -> T,
) -> T {
    let _in_use = gates.translator.read();
    let translator = state.lock().translator.clone();
    run(&*translator)
}

struct PipelineState {
    languages: LanguagePair,
    speech_engine: Arc<dyn SpeechEnginePort>,
    translator: Arc<dyn TranslatorPort>,
    speaker_embedder: Option<Arc<dyn SpeakerEmbedderPort>>,
    history: BTreeMap<u64, CaptionItem>,
    segment_embeddings: HashMap<u64, Vec<f32>>,
    locked_items: HashSet<u64>,
    active_segments: HashMap<(ChannelRole, usize), SegmentState>,
    item_counter: u64,
    started_at: Option<Instant>,
    sample_origin: usize,
    session_active: bool,
    dropped_segments: usize,
}

pub struct TranscribePipeline {
    state: Arc<Mutex<PipelineState>>,
    epoch: Arc<AtomicU64>,
    running: Arc<AtomicBool>,
    segmenter: Arc<DualAudioSegmenter>,
    tracker: Arc<OnlineSpeakerTracker>,
    glossary: Arc<WordGlossary>,
    in_flight_tokens: Arc<Mutex<HashSet<InFlightTokenKey>>>,
    gates: Arc<EngineGates>,
    /// Set when a stop begins; bounds how long queued translations may keep draining.
    stop_requested_at: Arc<Mutex<Option<Instant>>>,
    /// Serializes start/stop, which may be called from different threads.
    lifecycle: Mutex<()>,
    event_tx: Sender<PipelineEvent>,
    decode_tx: Mutex<Option<Sender<DecodeJob>>>,
    speaker_tx: Mutex<Option<Sender<SpeakerJob>>>,
    translate_tx: Mutex<Option<Sender<TranslateJob>>>,
    partial_translate_tx: Mutex<Option<Sender<PartialTranslateJob>>>,
    token_tx: Mutex<Option<Sender<TokenLookupJob>>>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl TranscribePipeline {
    pub fn new(
        speech_engine: Arc<dyn SpeechEnginePort>,
        translator: Arc<dyn TranslatorPort>,
        speaker_embedder: Option<Arc<dyn SpeakerEmbedderPort>>,
        event_tx: Sender<PipelineEvent>,
    ) -> Self {
        Self {
            state: Arc::new(Mutex::new(PipelineState {
                languages: LanguagePair::default(),
                speech_engine,
                translator,
                speaker_embedder,
                history: BTreeMap::new(),
                segment_embeddings: HashMap::new(),
                locked_items: HashSet::new(),
                active_segments: HashMap::new(),
                item_counter: 0,
                started_at: None,
                sample_origin: 0,
                session_active: false,
                dropped_segments: 0,
            })),
            epoch: Arc::new(AtomicU64::new(0)),
            running: Arc::new(AtomicBool::new(false)),
            segmenter: Arc::new(DualAudioSegmenter::new(
                SegmenterConfig::default(),
                ChannelRole::Mixed,
            )),
            tracker: Arc::new(OnlineSpeakerTracker::new(TrackerConfig::default())),
            glossary: Arc::new(WordGlossary::default()),
            in_flight_tokens: Arc::new(Mutex::new(HashSet::new())),
            gates: Arc::new(EngineGates::default()),
            stop_requested_at: Arc::new(Mutex::new(None)),
            lifecycle: Mutex::new(()),
            event_tx,
            decode_tx: Mutex::new(None),
            speaker_tx: Mutex::new(None),
            translate_tx: Mutex::new(None),
            partial_translate_tx: Mutex::new(None),
            token_tx: Mutex::new(None),
            workers: Mutex::new(Vec::new()),
        }
    }

    pub fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::SeqCst)
    }

    pub fn session_active(&self) -> bool {
        self.state.lock().session_active
    }

    pub fn languages(&self) -> LanguagePair {
        self.state.lock().languages.clone()
    }

    pub fn history(&self) -> Vec<CaptionItem> {
        self.state.lock().history.values().cloned().collect()
    }

    pub fn history_len(&self) -> usize {
        self.state.lock().history.len()
    }

    pub fn recent_history(&self, limit: usize) -> Vec<CaptionItem> {
        if limit == 0 {
            return Vec::new();
        }
        let guard = self.state.lock();
        let mut items: Vec<CaptionItem> = guard
            .history
            .values()
            .rev()
            .take(limit)
            .cloned()
            .collect();
        items.reverse();
        items
    }

    pub fn list_speakers(&self) -> Vec<SpeakerSummary> {
        self.tracker.list_speakers()
    }

    pub fn echo_suppressed_blocks(&self) -> usize {
        self.segmenter.echo_suppressed_blocks()
    }

    pub fn set_noise_canceling_enabled(&self, enabled: bool) {
        self.segmenter.set_noise_canceling_enabled(enabled);
    }

    pub fn noise_canceling_enabled(&self) -> bool {
        self.segmenter.noise_canceling_enabled()
    }

    /// Hydrate the shared interlinear glossary cache from persisted storage rows.
    pub fn seed_glossary_cache(&self, entries: &[(String, String, String, String)]) {
        self.glossary.seed_cache_entries(entries);
    }

    pub fn set_languages(&self, source: &str, target: &str) -> LanguagePair {
        let src = normalize_language_code(source);
        let tgt = normalize_language_code(target);
        let epoch = self.epoch();

        let (
            changed,
            pair,
            batch_tokens,
            active_updates,
            latest_history_update,
        ) = {
            let mut st = self.state.lock();
            let changed = st.languages.source != src || st.languages.target != tgt;
            if changed {
                st.languages = LanguagePair {
                    source: src.clone(),
                    target: tgt.clone(),
                    revision: st.languages.revision + 1,
                };
            }
            let pair = st.languages.clone();
            let batch_tokens = st.translator.supports_batch_tokens();

            let mut active_updates = Vec::new();
            let mut latest_history_update = None;

            if changed {
                let same_lang = pair.source == pair.target;
                for (&seg_key, seg) in st.active_segments.iter_mut() {
                    seg.item.source_lang = pair.source.clone();
                    seg.item.target_lang = pair.target.clone();
                    seg.clear_translation_state();
                    seg.item.indonesian.clear();
                    seg.item.translation_status = if same_lang {
                        TranslationStatus::Ready
                    } else {
                        TranslationStatus::Pending
                    };
                    if !seg.item.english.trim().is_empty() {
                        let seeded = if same_lang {
                            crate::glossary::SeededGloss {
                                entries: Vec::new(),
                                misses: Vec::new(),
                            }
                        } else {
                            self.glossary.tokenize_and_seed(
                                &seg.item.english,
                                &pair.source,
                                &pair.target,
                            )
                        };
                        if !same_lang
                            && let Some(draft) = compose_progressive_translation(
                                &seg.item.english,
                                &seeded.entries,
                                "",
                                "",
                            )
                        {
                            seg.item.indonesian = draft;
                        }
                        seg.item.words = if seeded.entries.is_empty() {
                            None
                        } else {
                            Some(seeded.entries)
                        };
                        seg.item.revision += 1;
                        active_updates.push((seg_key, seg.item.clone(), seeded.misses));
                    }
                }

                // When actively recording and between utterances, immediately re-translate the
                // latest live caption so switching language in the quick bar gives instant feedback.
                if st.session_active
                    && active_updates.is_empty()
                    && let Some(last) = st.history.values_mut().next_back()
                    && last.epoch == epoch
                    && !last.english.trim().is_empty()
                {
                    last.source_lang = pair.source.clone();
                    last.target_lang = pair.target.clone();
                    last.indonesian.clear();
                    last.translation_status = if same_lang {
                        TranslationStatus::Ready
                    } else {
                        TranslationStatus::Pending
                    };
                    let seeded = if same_lang {
                        crate::glossary::SeededGloss {
                            entries: Vec::new(),
                            misses: Vec::new(),
                        }
                    } else {
                        self.glossary.tokenize_and_seed(
                            &last.english,
                            &pair.source,
                            &pair.target,
                        )
                    };
                    if !same_lang
                        && let Some(draft) =
                            compose_progressive_translation(&last.english, &seeded.entries, "", "")
                    {
                        last.indonesian = draft;
                    }
                    last.words = if seeded.entries.is_empty() {
                        None
                    } else {
                        Some(seeded.entries)
                    };
                    last.revision += 1;
                    latest_history_update = Some((last.clone(), seeded.misses));
                }
            }

            (changed, pair, batch_tokens, active_updates, latest_history_update)
        };

        if changed {
            self.in_flight_tokens.lock().clear();
        }
        let _ = self.event_tx.try_send(PipelineEvent::LanguagesChanged(pair.clone()));

        if changed {
            let same_lang = pair.source == pair.target;
            let partial_tx = self.partial_translate_tx.lock().clone();
            let translate_tx = self.translate_tx.lock().clone();
            let token_tx = self.token_tx.lock().clone();

            for (seg_key, item, misses) in active_updates {
                let _ = self.event_tx.try_send(PipelineEvent::CaptionPartial(item.clone()));
                if !same_lang {
                    if let Some(ref ptx) = partial_tx {
                        let _ = ptx.try_send(PartialTranslateJob {
                            seg_key,
                            item_id: item.id,
                            full_source_text: item.english.clone(),
                            locked_translated_prefix: String::new(),
                            active_clause_text: item.english.clone(),
                            source_lang: item.source_lang.clone(),
                            target_lang: item.target_lang.clone(),
                            epoch: item.epoch,
                            lang_revision: pair.revision,
                        });
                    }
                    if let Some(ref ttx) = token_tx {
                        enqueue_token_misses(
                            ttx,
                            &self.in_flight_tokens,
                            misses,
                            &item.source_lang,
                            &item.target_lang,
                            item.epoch,
                            pair.revision,
                            batch_tokens,
                        );
                    }
                }
            }

            if let Some((item, misses)) = latest_history_update {
                let _ = self.event_tx.send(PipelineEvent::CaptionUpdated(item.clone()));
                if !same_lang {
                    if let Some(ref ttx) = token_tx {
                        enqueue_token_misses(
                            ttx,
                            &self.in_flight_tokens,
                            misses,
                            &item.source_lang,
                            &item.target_lang,
                            item.epoch,
                            pair.revision,
                            batch_tokens,
                        );
                    }
                    if let Some(ref tx) = translate_tx {
                        let _ = tx.try_send(TranslateJob { item });
                    }
                }
            }
        }

        pair
    }

    /// Live-switch audio input topology (single Mixed vs dual Loopback+Mic) while a
    /// recording session is active without interrupting history or worker threads.
    pub fn reconfigure_audio_input(&self, dual_input: bool) {
        let primary_role = if dual_input {
            ChannelRole::Loopback
        } else {
            ChannelRole::Mixed
        };
        let flushed = self.segmenter.reconfigure(primary_role);
        if self.running.load(Ordering::SeqCst) {
            for slice in flushed {
                self.submit_slice(slice);
            }
        }
    }

    /// Free the current speech engine, then install the one produced by `load`. Audio captured
    /// meanwhile stays queued. Blocks until loading finishes, so call it off the UI thread.
    pub fn replace_speech_engine(&self, load: impl FnOnce() -> Arc<dyn SpeechEnginePort>) {
        let _exclusive = self.gates.speech.write();
        let old = std::mem::replace(
            &mut self.state.lock().speech_engine,
            Arc::new(SpeechEngineLoading),
        );
        drop(old);
        let new = load();
        self.state.lock().speech_engine = new;
    }

    /// Same as [`Self::replace_speech_engine`], for the translator.
    pub fn replace_translator(&self, load: impl FnOnce() -> Arc<dyn TranslatorPort>) {
        let _exclusive = self.gates.translator.write();
        let old = std::mem::replace(
            &mut self.state.lock().translator,
            Arc::new(TranslatorLoading),
        );
        drop(old);
        let new = load();
        self.state.lock().translator = new;
    }

    /// Free the current speaker embedder, then install the one produced by `load`.
    pub fn replace_speaker_embedder(
        &self,
        load: impl FnOnce() -> Option<Arc<dyn SpeakerEmbedderPort>>,
    ) {
        let old = self.state.lock().speaker_embedder.take();
        drop(old);
        let new = load();
        self.state.lock().speaker_embedder = new;
    }

    pub fn start_session(&self, dual_input: bool) {
        let _lifecycle = self.lifecycle.lock();
        self.finish_session();
        let primary_role = if dual_input {
            ChannelRole::Loopback
        } else {
            ChannelRole::Mixed
        };
        self.segmenter.reset(primary_role);

        {
            let mut st = self.state.lock();
            st.started_at = Some(Instant::now());
            st.sample_origin = 0;
            st.active_segments.clear();
            st.session_active = true;
            st.dropped_segments = 0;
        }
        self.in_flight_tokens.lock().clear();
        *self.stop_requested_at.lock() = None;

        self.running.store(true, Ordering::SeqCst);
        let (decode_tx, decode_rx) = bounded::<DecodeJob>(DECODE_QUEUE_CAPACITY);
        let (speaker_tx, speaker_rx) = bounded::<SpeakerJob>(24);
        let (translate_tx, translate_rx) = bounded::<TranslateJob>(32);
        let (partial_translate_tx, partial_translate_rx) = bounded::<PartialTranslateJob>(32);
        let (token_tx, token_rx) = bounded::<TokenLookupJob>(256);

        *self.decode_tx.lock() = Some(decode_tx);
        *self.speaker_tx.lock() = Some(speaker_tx.clone());
        *self.translate_tx.lock() = Some(translate_tx.clone());
        *self.partial_translate_tx.lock() = Some(partial_translate_tx.clone());
        *self.token_tx.lock() = Some(token_tx.clone());

        let mut handles = Vec::new();
        handles.extend(self.spawn_token_workers(token_rx));
        handles.extend(self.spawn_partial_translate_workers(partial_translate_rx));
        handles.extend(self.spawn_translate_workers(translate_rx));
        handles.push(self.spawn_speaker_worker(speaker_rx, translate_tx.clone(), token_tx.clone()));
        handles.push(self.spawn_decode_worker(
            decode_rx,
            speaker_tx,
            translate_tx,
            partial_translate_tx,
            token_tx,
        ));
        *self.workers.lock() = handles;
    }

    pub fn push_audio_block(&self, role: ChannelRole, samples: &[f32]) {
        if !self.running.load(Ordering::SeqCst) {
            return;
        }
        let evt = self.segmenter.push_block(role, samples);
        let _ = self.event_tx.try_send(PipelineEvent::AudioLevel {
            role,
            rms: evt.rms,
        });
        if let Some((start_sample, seg_role)) = evt.started_at_sample {
            self.begin_segment(start_sample, seg_role);
        }
        for slice in evt.slices {
            self.submit_slice(slice);
        }
    }

    fn begin_segment(&self, sample: usize, role: ChannelRole) {
        let mut st = self.state.lock();
        st.item_counter += 1;
        let id = st.item_counter;
        let epoch = self.epoch();
        let (ts, rel) = format_times(st.sample_origin, sample);
        let languages = st.languages.clone();

        let (speaker_id, speaker_label, speaker_color, speaker_source, speaker_confidence) =
            if role == ChannelRole::Mic {
                let prof = self.tracker.get_profile(LOCAL_SELF_ID);
                (
                    Some(LOCAL_SELF_ID.to_string()),
                    Some(prof.as_ref().map_or_else(|| "Saya".to_string(), |p| p.label.clone())),
                    Some(
                        prof.as_ref()
                            .map_or_else(|| LOCAL_SELF_COLOR.to_string(), |p| p.color.clone()),
                    ),
                    SpeakerSource::Mic,
                    SpeakerConfidence::High,
                )
            } else {
                (
                    None,
                    None,
                    None,
                    SpeakerSource::Unknown,
                    SpeakerConfidence::None,
                )
            };

        let start_ms = ((sample.saturating_sub(st.sample_origin) as u64 * 1000) / SAMPLE_RATE as u64) as i64;
        let item = CaptionItem {
            id,
            timestamp: ts,
            relative_time: rel,
            duration: 0.0,
            english: String::new(),
            indonesian: String::new(),
            words: None,
            source_lang: languages.source.clone(),
            target_lang: languages.target.clone(),
            revision: 0,
            translation_status: TranslationStatus::Pending,
            epoch,
            speaker_id,
            speaker_label,
            speaker_color,
            speaker_source,
            speaker_confidence,
            start_ms,
            end_ms: start_ms,
        };

        st.active_segments.insert(
            (role, sample),
            SegmentState {
                item,
                stable: Vec::new(),
                tentative: Vec::new(),
                locked_source_prefix: String::new(),
                locked_translated_prefix: String::new(),
                last_translated_source: String::new(),
                last_translated_target: String::new(),
            },
        );
    }

    fn submit_slice(&self, slice: AudioSlice) {
        let tx = self.decode_tx.lock().clone();
        let Some(tx) = tx else { return };
        let is_final = slice.r#final;
        // Partials are only previews: keep the rest of the queue free for finished segments.
        if !is_final && tx.len() >= DECODE_QUEUE_CAPACITY / 2 {
            return;
        }
        let seg_key = (slice.channel_role, slice.speech_start);
        let job = DecodeJob {
            slice,
            languages: self.languages(),
            epoch: self.epoch(),
        };
        if let Err(TrySendError::Full(_)) = tx.try_send(job)
            && is_final
        {
            let mut st = self.state.lock();
            st.active_segments.remove(&seg_key);
            st.dropped_segments += 1;
            tracing::warn!(
                "Speech recognition cannot keep up; {} segment(s) dropped this session",
                st.dropped_segments
            );
        }
    }

    /// Finish the session: decode everything already captured, then re-cluster speakers.
    /// Blocks until the workers are done, so call it off the UI thread.
    pub fn stop_session(&self) -> Vec<CaptionItem> {
        let _lifecycle = self.lifecycle.lock();
        self.finish_session();
        self.history()
    }

    fn finish_session(&self) {
        let was_running = self.running.swap(false, Ordering::SeqCst);
        if was_running {
            *self.stop_requested_at.lock() = Some(Instant::now());
            for slice in self.segmenter.flush() {
                self.submit_slice(slice);
            }
        }
        *self.decode_tx.lock() = None;
        *self.speaker_tx.lock() = None;
        *self.translate_tx.lock() = None;
        *self.partial_translate_tx.lock() = None;
        *self.token_tx.lock() = None;

        let handles: Vec<JoinHandle<()>> = self.workers.lock().drain(..).collect();
        for h in handles {
            let _ = h.join();
        }

        self.in_flight_tokens.lock().clear();
        if was_running {
            self.recluster_speakers();
        }
        let mut st = self.state.lock();
        st.active_segments.clear();
        // Embeddings are only needed for re-clustering, which has just run.
        st.segment_embeddings = HashMap::new();
        st.session_active = false;
    }

    /// Returns a check that is true once a stop was requested more than `grace` ago.
    fn drain_deadline(&self, grace: Duration) -> impl Fn() -> bool + Send + 'static {
        let stop_requested_at = self.stop_requested_at.clone();
        move || {
            stop_requested_at
                .lock()
                .is_some_and(|requested| requested.elapsed() > grace)
        }
    }

    pub fn clear(&self) -> u64 {
        let new_epoch = self.epoch.fetch_add(1, Ordering::SeqCst) + 1;
        let cursor = self.segmenter.sample_cursor();
        self.tracker.reset();
        self.in_flight_tokens.lock().clear();
        {
            let mut st = self.state.lock();
            st.history.clear();
            st.segment_embeddings.clear();
            st.locked_items.clear();
            st.active_segments.clear();
            st.sample_origin = cursor;
        }
        let _ = self.event_tx.send(PipelineEvent::Cleared { epoch: new_epoch });
        new_epoch
    }

    pub fn rename_speaker(&self, speaker_id: &str, new_label: &str) -> Option<SpeakerSummary> {
        let profile = self.tracker.rename(speaker_id, new_label)?;
        let mut updates = Vec::new();
        let epoch = self.epoch();
        {
            let mut guard = self.state.lock();
            let st = &mut *guard;
            for (&id, item) in st.history.iter_mut() {
                if item.speaker_id.as_deref() == Some(speaker_id) {
                    item.speaker_label = Some(profile.label.clone());
                    item.revision += 1;
                    st.locked_items.insert(id);
                    updates.push(item.clone());
                }
            }
        }
        for upd in updates {
            let _ = self.event_tx.send(PipelineEvent::CaptionUpdated(upd));
        }
        let speakers = self.tracker.list_speakers();
        let _ = self.event_tx.send(PipelineEvent::SpeakersUpdated {
            epoch,
            speakers: speakers.clone(),
        });
        speakers.into_iter().find(|s| s.id == speaker_id)
    }

    pub fn merge_speakers(&self, source_id: &str, target_id: &str) -> Option<SpeakerSummary> {
        let target = self.tracker.merge(source_id, target_id)?;
        let mut updates = Vec::new();
        let epoch = self.epoch();
        {
            let mut guard = self.state.lock();
            let st = &mut *guard;
            for (&id, item) in st.history.iter_mut() {
                if matches!(
                    item.speaker_id.as_deref(),
                    Some(sid) if sid == source_id || sid == target_id
                ) {
                    st.locked_items.insert(id);
                    if item.speaker_id.as_deref() != Some(target.speaker_id.as_str())
                        || item.speaker_label.as_deref() != Some(target.label.as_str())
                    {
                        item.speaker_id = Some(target.speaker_id.clone());
                        item.speaker_label = Some(target.label.clone());
                        item.speaker_color = Some(target.color.clone());
                        item.revision += 1;
                        updates.push(item.clone());
                    }
                }
            }
        }
        for upd in updates {
            let _ = self.event_tx.send(PipelineEvent::CaptionUpdated(upd));
        }
        let speakers = self.tracker.list_speakers();
        let _ = self.event_tx.send(PipelineEvent::SpeakersUpdated {
            epoch,
            speakers: speakers.clone(),
        });
        speakers.into_iter().find(|s| s.id == target_id)
    }

    pub fn recluster_speakers(&self) -> Vec<CaptionItem> {
        let records: Vec<ReclusterRecord> = {
            let st = self.state.lock();
            st.history
                .values()
                .map(|item| ReclusterRecord {
                    item_id: item.id,
                    embedding: st.segment_embeddings.get(&item.id).cloned(),
                    speaker_id: item.speaker_id.clone(),
                    confidence: item.speaker_confidence,
                    locked: st.locked_items.contains(&item.id)
                        || item.speaker_source == SpeakerSource::Mic,
                })
                .collect()
        };

        let reassignments = self.tracker.recluster_session(&records);
        if reassignments.is_empty() {
            return Vec::new();
        }

        let mut changed = Vec::new();
        let epoch = self.epoch();
        {
            let mut st = self.state.lock();
            for (item_id, (new_id, new_label, new_conf)) in reassignments {
                if st.locked_items.contains(&item_id) {
                    continue;
                }
                if let Some(item) = st.history.get_mut(&item_id) {
                    let color = self
                        .tracker
                        .get_profile(&new_id)
                        .map(|p| p.color)
                        .or_else(|| item.speaker_color.clone());
                    item.speaker_id = Some(new_id);
                    item.speaker_label = Some(new_label);
                    item.speaker_color = color;
                    item.speaker_confidence = new_conf;
                    item.revision += 1;
                    changed.push(item.clone());
                }
            }
        }
        for upd in &changed {
            let _ = self.event_tx.send(PipelineEvent::CaptionUpdated(upd.clone()));
        }
        if !changed.is_empty() {
            let _ = self.event_tx.send(PipelineEvent::SpeakersUpdated {
                epoch,
                speakers: self.tracker.list_speakers(),
            });
        }
        changed
    }

    #[cfg(test)]
    pub(crate) fn insert_test_item(&self, mut item: CaptionItem, embedding: Option<Vec<f32>>) -> u64 {
        let mut st = self.state.lock();
        st.item_counter += 1;
        let id = st.item_counter;
        item.id = id;
        item.epoch = self.epoch();
        st.history.insert(id, item);
        if let Some(emb) = embedding {
            st.segment_embeddings.insert(id, emb);
        }
        id
    }

    fn spawn_decode_worker(
        &self,
        rx: Receiver<DecodeJob>,
        speaker_tx: Sender<SpeakerJob>,
        translate_tx: Sender<TranslateJob>,
        partial_translate_tx: Sender<PartialTranslateJob>,
        token_tx: Sender<TokenLookupJob>,
    ) -> JoinHandle<()> {
        let state = self.state.clone();
        let epoch_ref = self.epoch.clone();
        let tracker = self.tracker.clone();
        let glossary = self.glossary.clone();
        let in_flight = self.in_flight_tokens.clone();
        let event_tx = self.event_tx.clone();
        let gates = self.gates.clone();

        thread::Builder::new()
            .name("mn-decode".to_string())
            .spawn(move || {
                let mut prev_final: HashMap<ChannelRole, Vec<SpokenWord>> = HashMap::new();
                let mut prev_epoch = epoch_ref.load(Ordering::SeqCst);
                let mut backlog: VecDeque<DecodeJob> = VecDeque::new();

                loop {
                    let mut job = if let Some(queued) = backlog.pop_front() {
                        queued
                    } else {
                        match rx.recv() {
                            Ok(j) => j,
                            Err(_) => break,
                        }
                    };

                    // Drain queued decode jobs and drop superseded non-final partials for the same segment.
                    // Stop at the backlog cap: past that, the bounded channel applies back-pressure.
                    while backlog.len() < DECODE_BACKLOG_MAX
                        && let Ok(newer) = rx.try_recv()
                    {
                        let cur_epoch = epoch_ref.load(Ordering::SeqCst);
                        if newer.epoch != cur_epoch {
                            continue;
                        }
                        if !job.slice.r#final
                            && newer.epoch == job.epoch
                            && newer.slice.channel_role == job.slice.channel_role
                            && newer.slice.speech_start == job.slice.speech_start
                        {
                            job = newer;
                            continue;
                        }
                        if let Some(existing) = backlog.iter_mut().find(|queued| {
                            !queued.slice.r#final
                                && queued.epoch == newer.epoch
                                && queued.slice.channel_role == newer.slice.channel_role
                                && queued.slice.speech_start == newer.slice.speech_start
                        }) {
                            *existing = newer;
                        } else {
                            backlog.push_back(newer);
                        }
                    }

                    if job.epoch != epoch_ref.load(Ordering::SeqCst) {
                        continue;
                    }
                    // Running behind: finished speech is waiting, so skip this preview.
                    if !job.slice.r#final && backlog.iter().any(|queued| queued.slice.r#final) {
                        continue;
                    }
                    if job.epoch != prev_epoch {
                        prev_final.clear();
                        prev_epoch = job.epoch;
                    }

                    let slice = job.slice;
                    let role = slice.channel_role;
                    let seg_key = (role, slice.speech_start);

                    let (stable_len, last_stable_end, mut offset_samples) = {
                        let st = state.lock();
                        let Some(seg) = st.active_segments.get(&seg_key) else {
                            continue;
                        };
                        let last_end = seg.stable.last().map(|w| w.end).unwrap_or(0.0);
                        let off = if !seg.stable.is_empty() {
                            slice.audio_start.max(((last_end - 0.55).max(0.0) * SAMPLE_RATE as f64) as usize)
                        } else {
                            slice.audio_start
                        };
                        (seg.stable.len(), last_end, off)
                    };
                    let _ = (stable_len, last_stable_end);

                    let start_idx = offset_samples.saturating_sub(slice.audio_start);
                    if start_idx >= slice.samples.len() {
                        offset_samples = slice.audio_start;
                    }
                    let pcm_view = &slice.samples[offset_samples.saturating_sub(slice.audio_start)..];
                    let transcribed = {
                        let _in_use = gates.speech.read();
                        let speech_engine = state.lock().speech_engine.clone();
                        speech_engine.transcribe_words(
                            pcm_view,
                            &job.languages.source,
                            offset_samples as f64 / SAMPLE_RATE as f64,
                        )
                    };
                    let raw_words = match transcribed {
                        Ok(w) => w,
                        Err(err) => {
                            tracing::warn!("Speech transcription failed: {err:#}");
                            if !slice.r#final {
                                continue;
                            }
                            // Close the segment with the words already recognized from partials.
                            Vec::new()
                        }
                    };

                    if job.epoch != epoch_ref.load(Ordering::SeqCst) {
                        continue;
                    }

                    let (final_words_opt, published_item, batch_tokens) = {
                        let mut st = state.lock();
                        let batch_tokens = st.translator.supports_batch_tokens();
                        let sample_origin = st.sample_origin;
                        let current_langs = st.languages.clone();
                        let Some(seg) = st.active_segments.get_mut(&seg_key) else {
                            continue;
                        };
                        if seg.item.epoch != epoch_ref.load(Ordering::SeqCst) {
                            continue;
                        }

                        let empty_prev: Vec<SpokenWord> = Vec::new();
                        let overlap = if !seg.stable.is_empty() {
                            seg.stable.as_slice()
                        } else if slice.continued {
                            prev_final.get(&role).map_or(empty_prev.as_slice(), |v| v.as_slice())
                        } else {
                            empty_prev.as_slice()
                        };
                        let words = new_words(&raw_words, overlap);

                        if slice.r#final {
                            let mut combined = seg.stable.clone();
                            if words.is_empty() {
                                combined.extend(seg.tentative.clone());
                            } else {
                                combined.extend(words);
                            }
                            prev_final.insert(role, combined.clone());

                            let text: String =
                                combined.iter().map(|w| w.text.as_str()).collect::<String>().trim().to_string();
                            if text.is_empty() {
                                st.active_segments.remove(&seg_key);
                                continue;
                            }
                            let duration =
                                (((slice.speech_end.saturating_sub(slice.speech_start)) as f64 / SAMPLE_RATE as f64)
                                    * 100.0)
                                    .round()
                                    / 100.0;
                            let seeded = glossary.tokenize_and_seed(
                                &text,
                                &seg.item.source_lang,
                                &seg.item.target_lang,
                            );
                            let already_translated = !seg.last_translated_target.is_empty()
                                && seg.last_translated_source == text
                                && seg.locked_source_prefix.is_empty();
                            if seg.item.source_lang != seg.item.target_lang {
                                if let Some(prog) = compose_progressive_translation(
                                    &text,
                                    &seeded.entries,
                                    &seg.last_translated_source,
                                    &seg.last_translated_target,
                                ) {
                                    seg.item.indonesian = prog;
                                }
                            }
                            seg.item.english = text;
                            seg.item.words = if seeded.entries.is_empty() {
                                None
                            } else {
                                Some(seeded.entries)
                            };
                            seg.item.duration = duration;
                            seg.item.end_ms = seg.item.start_ms + (duration * 1000.0).round() as i64;
                            if already_translated {
                                seg.item.translation_status = TranslationStatus::Ready;
                            }
                            seg.item.revision += 1;
                            if role == ChannelRole::Mic {
                                let assign = tracker.assign_mic();
                                seg.item.speaker_id = Some(assign.speaker_id);
                                seg.item.speaker_label = Some(assign.speaker_label);
                                seg.item.speaker_color = Some(assign.color);
                                seg.item.speaker_source = SpeakerSource::Mic;
                                seg.item.speaker_confidence = SpeakerConfidence::High;
                            }
                            let _ = sample_origin;
                            let lang_rev = if seg.item.source_lang == current_langs.source
                                && seg.item.target_lang == current_langs.target
                            {
                                Some(current_langs.revision)
                            } else {
                                None
                            };
                            let item_clone = seg.item.clone();
                            st.active_segments.remove(&seg_key);
                            st.history.insert(item_clone.id, item_clone.clone());
                            trim_old_history_glosses(&mut st.history);
                            (
                                Some((combined, duration)),
                                Some((
                                    true,
                                    item_clone,
                                    seeded.misses,
                                    lang_rev,
                                    !already_translated,
                                    String::new(),
                                    String::new(),
                                )),
                                batch_tokens,
                            )
                        } else {
                            let mut agreed = 0usize;
                            for (b, c) in seg.tentative.iter().zip(words.iter()) {
                                if word_key(b) != word_key(c) || (b.end - c.end).abs() > 0.5 {
                                    break;
                                }
                                agreed += 1;
                            }
                            agreed = agreed.min(words.len().saturating_sub(2));
                            seg.stable.extend_from_slice(&words[..agreed]);
                            seg.tentative = words[agreed..].to_vec();

                            let mut preview = seg.stable.clone();
                            preview.extend_from_slice(&seg.tentative);
                            let text: String =
                                preview.iter().map(|w| w.text.as_str()).collect::<String>().trim().to_string();
                            if text.is_empty() || text == seg.item.english {
                                continue;
                            }
                            let seeded = glossary.tokenize_and_seed(
                                &text,
                                &seg.item.source_lang,
                                &seg.item.target_lang,
                            );
                            if !seg.last_translated_target.is_empty()
                                && let Some((new_locked_src, _)) = maybe_split_clause_window(
                                    &text,
                                    &seg.locked_source_prefix,
                                    &seg.last_translated_source,
                                )
                            {
                                seg.locked_source_prefix = new_locked_src;
                                seg.locked_translated_prefix = seg.last_translated_target.clone();
                            }
                            let (locked_translated_prefix, active_clause_text) =
                                if !seg.locked_source_prefix.is_empty() {
                                    if let Some(tail) =
                                        text.strip_prefix(&seg.locked_source_prefix).map(str::trim_start)
                                        && !tail.is_empty()
                                    {
                                        (seg.locked_translated_prefix.clone(), tail.to_string())
                                    } else {
                                        seg.locked_source_prefix.clear();
                                        seg.locked_translated_prefix.clear();
                                        (String::new(), text.clone())
                                    }
                                } else {
                                    (String::new(), text.clone())
                                };
                            let needs_partial_translate = seg.item.source_lang != seg.item.target_lang
                                && text != seg.last_translated_source;
                            if seg.item.source_lang != seg.item.target_lang {
                                if let Some(prog) = compose_progressive_translation(
                                    &text,
                                    &seeded.entries,
                                    &seg.last_translated_source,
                                    &seg.last_translated_target,
                                ) {
                                    seg.item.indonesian = prog;
                                }
                            }
                            seg.item.english = text;
                            seg.item.words = if seeded.entries.is_empty() {
                                None
                            } else {
                                Some(seeded.entries)
                            };
                            seg.item.duration =
                                (((slice.speech_end.saturating_sub(slice.speech_start)) as f64 / SAMPLE_RATE as f64)
                                    * 100.0)
                                    .round()
                                    / 100.0;
                            seg.item.end_ms = seg.item.start_ms + (seg.item.duration * 1000.0).round() as i64;
                            seg.item.revision += 1;
                            let lang_rev = if seg.item.source_lang == current_langs.source
                                && seg.item.target_lang == current_langs.target
                            {
                                Some(current_langs.revision)
                            } else {
                                None
                            };
                            (
                                None,
                                Some((
                                    false,
                                    seg.item.clone(),
                                    seeded.misses,
                                    lang_rev,
                                    needs_partial_translate,
                                    locked_translated_prefix,
                                    active_clause_text,
                                )),
                                batch_tokens,
                            )
                        }
                    };

                    let Some((
                        is_final,
                        item,
                        misses,
                        lang_rev,
                        needs_sentence_translate,
                        locked_translated_prefix,
                        active_clause_text,
                    )) = published_item
                    else {
                        continue;
                    };

                    if !is_final {
                        let _ = event_tx.try_send(PipelineEvent::CaptionPartial(item.clone()));
                        if let Some(rev) = lang_rev {
                            if needs_sentence_translate {
                                let _ = partial_translate_tx.try_send(PartialTranslateJob {
                                    seg_key,
                                    item_id: item.id,
                                    full_source_text: item.english.clone(),
                                    locked_translated_prefix,
                                    active_clause_text,
                                    source_lang: item.source_lang.clone(),
                                    target_lang: item.target_lang.clone(),
                                    epoch: item.epoch,
                                    lang_revision: rev,
                                });
                            }
                            enqueue_token_misses(
                                &token_tx,
                                &in_flight,
                                misses,
                                &item.source_lang,
                                &item.target_lang,
                                item.epoch,
                                rev,
                                batch_tokens,
                            );
                        }
                        continue;
                    }

                    let _ = event_tx.send(PipelineEvent::CaptionAdded(item.clone()));
                    if let Some(rev) = lang_rev {
                        enqueue_token_misses(
                            &token_tx,
                            &in_flight,
                            misses,
                            &item.source_lang,
                            &item.target_lang,
                            item.epoch,
                            rev,
                            batch_tokens,
                        );
                    }
                    if needs_sentence_translate {
                        let _ = translate_tx.try_send(TranslateJob {
                            item: item.clone(),
                        });
                    }

                    if role != ChannelRole::Mic {
                        let embedder_present = state.lock().speaker_embedder.is_some();
                        if embedder_present
                            && let Some((final_words, duration_sec)) = final_words_opt
                        {
                            let s_idx = slice.speech_start.saturating_sub(slice.audio_start);
                            let e_idx = (slice.speech_end.saturating_sub(slice.audio_start))
                                .max(s_idx + 1)
                                .min(slice.samples.len());
                            if s_idx < e_idx {
                                let _ = speaker_tx.try_send(SpeakerJob {
                                    item,
                                    speech_pcm: slice.samples[s_idx..e_idx].to_vec(),
                                    speech_start_sec: slice.speech_start as f64 / SAMPLE_RATE as f64,
                                    duration_sec,
                                    words: final_words,
                                });
                            }
                        }
                    }
                }
            })
            .expect("spawn decode worker")
    }

    fn spawn_speaker_worker(
        &self,
        rx: Receiver<SpeakerJob>,
        translate_tx: Sender<TranslateJob>,
        token_tx: Sender<TokenLookupJob>,
    ) -> JoinHandle<()> {
        let state = self.state.clone();
        let epoch_ref = self.epoch.clone();
        let tracker = self.tracker.clone();
        let glossary = self.glossary.clone();
        let in_flight = self.in_flight_tokens.clone();
        let event_tx = self.event_tx.clone();

        thread::Builder::new()
            .name("mn-speaker".to_string())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let (embedder, batch_tokens) = {
                        let st = state.lock();
                        if job.item.epoch != epoch_ref.load(Ordering::SeqCst)
                            || !st.history.contains_key(&job.item.id)
                        {
                            continue;
                        }
                        (
                            st.speaker_embedder.clone(),
                            st.translator.supports_batch_tokens(),
                        )
                    };
                    let Some(embedder) = embedder else { continue };

                    // Layer 3: mid-segment turn-change split on long segments (>= 2.4s)
                    if job.duration_sec >= 2.4
                        && job.words.len() >= 4
                        && job.speech_pcm.len() >= (2.4 * SAMPLE_RATE as f64) as usize
                        && let Ok(windows) =
                            embedder.extract_windows(&job.speech_pcm, 1.5, 0.75, SAMPLE_RATE)
                        && let Some(proposal) = tracker.detect_turn_change(&windows)
                    {
                        let split_abs = job.speech_start_sec + proposal.split_rel_sec;
                        let best_idx = (1..job.words.len())
                            .min_by(|&a, &b| {
                                let penalty_a = if job.words[a].start < split_abs - 0.25 {
                                    0.25
                                } else {
                                    0.0
                                };
                                let penalty_b = if job.words[b].start < split_abs - 0.25 {
                                    0.25
                                } else {
                                    0.0
                                };
                                let da = (job.words[a].start - split_abs).abs() + penalty_a;
                                let db = (job.words[b].start - split_abs).abs() + penalty_b;
                                da.total_cmp(&db)
                            })
                            .unwrap_or(1);

                        let first_words = &job.words[..best_idx];
                        let second_words = &job.words[best_idx..];
                        let first_text: String = first_words
                            .iter()
                            .map(|w| w.text.as_str())
                            .collect::<String>()
                            .trim()
                            .to_string();
                        let second_text: String = second_words
                            .iter()
                            .map(|w| w.text.as_str())
                            .collect::<String>()
                            .trim()
                            .to_string();

                        if !first_text.is_empty() && !second_text.is_empty() {
                            let dur1 = (((first_words.last().unwrap().end - first_words[0].start)
                                .max(0.2))
                                * 100.0)
                                .round()
                                / 100.0;
                            let dur2 = (((second_words.last().unwrap().end - second_words[0].start)
                                .max(0.2))
                                * 100.0)
                                .round()
                                / 100.0;

                            let min_dur = tracker.config().min_new_speaker_sec;
                            let assign1 = tracker.assign_embedding(
                                &proposal.first_embedding,
                                if dur1 >= 0.9 { dur1.max(min_dur) } else { dur1 },
                            );
                            let assign2 = tracker.assign_embedding(
                                &proposal.second_embedding,
                                if dur2 >= 0.9 { dur2.max(min_dur) } else { dur2 },
                            );

                            let second_sample = (second_words[0].start * SAMPLE_RATE as f64) as usize;
                            let split_result = {
                                let mut st = state.lock();
                                let sample_origin = st.sample_origin;
                                let current_langs = st.languages.clone();
                                if job.item.epoch != epoch_ref.load(Ordering::SeqCst)
                                    || !st.history.contains_key(&job.item.id)
                                {
                                    None
                                } else {
                                    st.item_counter += 1;
                                    let second_id = st.item_counter;
                                    let (ts2, rel2) = format_times(sample_origin, second_sample);

                                    let mut first_upd = st.history.get(&job.item.id).unwrap().clone();
                                    let seeded1 = glossary.tokenize_and_seed(
                                        &first_text,
                                        &first_upd.source_lang,
                                        &first_upd.target_lang,
                                    );
                                    let seeded2 = glossary.tokenize_and_seed(
                                        &second_text,
                                        &first_upd.source_lang,
                                        &first_upd.target_lang,
                                    );
                                    let draft1 = if first_upd.source_lang != first_upd.target_lang {
                                        compose_progressive_translation(
                                            &first_text,
                                            &seeded1.entries,
                                            "",
                                            "",
                                        )
                                        .unwrap_or_default()
                                    } else {
                                        String::new()
                                    };
                                    let draft2 = if first_upd.source_lang != first_upd.target_lang {
                                        compose_progressive_translation(
                                            &second_text,
                                            &seeded2.entries,
                                            "",
                                            "",
                                        )
                                        .unwrap_or_default()
                                    } else {
                                        String::new()
                                    };
                                    first_upd.english = first_text;
                                    first_upd.indonesian = draft1;
                                    let second_start_ms = ((second_sample.saturating_sub(sample_origin) as u64 * 1000) / SAMPLE_RATE as u64) as i64;
                                    first_upd.words = if seeded1.entries.is_empty() {
                                        None
                                    } else {
                                        Some(seeded1.entries)
                                    };
                                    first_upd.duration = dur1;
                                    first_upd.end_ms = second_start_ms;
                                    first_upd.translation_status = TranslationStatus::Pending;
                                    first_upd.revision += 1;
                                    first_upd.speaker_id = Some(assign1.speaker_id);
                                    first_upd.speaker_label = Some(assign1.speaker_label);
                                    first_upd.speaker_color = Some(assign1.color);
                                    first_upd.speaker_source = assign1.speaker_source;
                                    first_upd.speaker_confidence = assign1.speaker_confidence;

                                    let second_item = CaptionItem {
                                        id: second_id,
                                        timestamp: ts2,
                                        relative_time: rel2,
                                        duration: dur2,
                                        english: second_text,
                                        indonesian: draft2,
                                        words: if seeded2.entries.is_empty() {
                                            None
                                        } else {
                                            Some(seeded2.entries)
                                        },
                                        source_lang: first_upd.source_lang.clone(),
                                        target_lang: first_upd.target_lang.clone(),
                                        revision: 1,
                                        translation_status: TranslationStatus::Pending,
                                        epoch: first_upd.epoch,
                                        speaker_id: Some(assign2.speaker_id),
                                        speaker_label: Some(assign2.speaker_label),
                                        speaker_color: Some(assign2.color),
                                        speaker_source: assign2.speaker_source,
                                        speaker_confidence: assign2.speaker_confidence,
                                        start_ms: second_start_ms,
                                        end_ms: second_start_ms + (dur2 * 1000.0).round() as i64,
                                    };

                                    let lang_rev = if first_upd.source_lang == current_langs.source
                                        && first_upd.target_lang == current_langs.target
                                    {
                                        Some(current_langs.revision)
                                    } else {
                                        None
                                    };

                                    st.history.insert(first_upd.id, first_upd.clone());
                                    st.history.insert(second_item.id, second_item.clone());
                                    trim_old_history_glosses(&mut st.history);
                                    if let Some(e1) = assign1.embedding {
                                        st.segment_embeddings.insert(first_upd.id, e1);
                                    }
                                    if let Some(e2) = assign2.embedding {
                                        st.segment_embeddings.insert(second_item.id, e2);
                                    }
                                    Some((
                                        first_upd,
                                        second_item,
                                        seeded1.misses,
                                        seeded2.misses,
                                        lang_rev,
                                    ))
                                }
                            };

                            if let Some((first_upd, second_item, misses1, misses2, lang_rev)) = split_result {
                                let _ = event_tx.send(PipelineEvent::CaptionUpdated(first_upd.clone()));
                                let _ = event_tx.send(PipelineEvent::CaptionAdded(second_item.clone()));
                                if let Some(rev) = lang_rev {
                                    enqueue_token_misses(
                                        &token_tx,
                                        &in_flight,
                                        misses1,
                                        &first_upd.source_lang,
                                        &first_upd.target_lang,
                                        first_upd.epoch,
                                        rev,
                                        batch_tokens,
                                    );
                                    enqueue_token_misses(
                                        &token_tx,
                                        &in_flight,
                                        misses2,
                                        &second_item.source_lang,
                                        &second_item.target_lang,
                                        second_item.epoch,
                                        rev,
                                        batch_tokens,
                                    );
                                }
                                let _ = translate_tx.try_send(TranslateJob { item: first_upd });
                                let _ = translate_tx.try_send(TranslateJob { item: second_item });
                                continue;
                            }
                        }
                    }

                    // Normal single-speaker assignment
                    let Ok(vec) = embedder.extract(&job.speech_pcm) else {
                        continue;
                    };
                    if job.item.epoch != epoch_ref.load(Ordering::SeqCst) {
                        continue;
                    }
                    let assign = tracker.assign_embedding(&vec, job.duration_sec);
                    let updated = {
                        let mut st = state.lock();
                        if job.item.epoch != epoch_ref.load(Ordering::SeqCst) {
                            None
                        } else if let Some(cur) = st.history.get_mut(&job.item.id) {
                            cur.speaker_id = Some(assign.speaker_id);
                            cur.speaker_label = Some(assign.speaker_label);
                            cur.speaker_color = Some(assign.color);
                            cur.speaker_source = assign.speaker_source;
                            cur.speaker_confidence = assign.speaker_confidence;
                            cur.revision += 1;
                            let cloned = cur.clone();
                            if let Some(emb) = assign.embedding {
                                st.segment_embeddings.insert(cloned.id, emb);
                            }
                            Some(cloned)
                        } else {
                            None
                        }
                    };
                    if let Some(upd) = updated {
                        let _ = event_tx.send(PipelineEvent::CaptionUpdated(upd));
                    }
                }
            })
            .expect("spawn speaker worker")
    }

    fn spawn_partial_translate_workers(
        &self,
        rx: Receiver<PartialTranslateJob>,
    ) -> Vec<JoinHandle<()>> {
        (0..2)
            .map(|idx| {
                let rx = rx.clone();
                let state = self.state.clone();
                let epoch_ref = self.epoch.clone();
                let event_tx = self.event_tx.clone();
                let gates = self.gates.clone();
                let drain_expired = self.drain_deadline(TOKEN_DRAIN_GRACE);

                thread::Builder::new()
                    .name(format!("mn-translate-partial-{idx}"))
                    .spawn(move || {
                        let mut backlog: HashMap<(ChannelRole, usize), PartialTranslateJob> =
                            HashMap::new();

                        loop {
                            // Take a pending coalesced job or block waiting for the next one.
                            let mut job = if let Some(key) = backlog.keys().next().copied() {
                                backlog.remove(&key).unwrap()
                            } else {
                                match rx.recv() {
                                    Ok(j) => j,
                                    Err(_) => break,
                                }
                            };

                            // Drain queued updates so we always translate the newest text per active segment.
                            while let Ok(newer) = rx.try_recv() {
                                if newer.seg_key == job.seg_key {
                                    job = newer;
                                } else {
                                    backlog.insert(newer.seg_key, newer);
                                }
                            }

                            let is_fresh_before = !drain_expired()
                                && job.epoch == epoch_ref.load(Ordering::SeqCst)
                                && state.lock().languages.revision == job.lang_revision;
                            if !is_fresh_before {
                                continue;
                            }

                            let translated = with_translator(&state, &gates, |translator| {
                                translator.translate_partial(
                                    &job.active_clause_text,
                                    &job.source_lang,
                                    &job.target_lang,
                                )
                            })
                            .unwrap_or_default()
                            .trim()
                            .to_string();

                            if translated.is_empty() {
                                continue;
                            }

                            let full_translated = if job.locked_translated_prefix.is_empty() {
                                translated
                            } else {
                                format!(
                                    "{} {}",
                                    job.locked_translated_prefix.trim_end(),
                                    translated
                                )
                            };

                            let (partial_upd, final_upd) = {
                                let mut st = state.lock();
                                if job.epoch != epoch_ref.load(Ordering::SeqCst)
                                    || st.languages.revision != job.lang_revision
                                {
                                    continue;
                                }

                                if let Some(seg) = st.active_segments.get_mut(&job.seg_key)
                                    && seg.item.id == job.item_id
                                    && seg.item.source_lang == job.source_lang
                                    && seg.item.target_lang == job.target_lang
                                {
                                    if seg.last_translated_target.is_empty()
                                        || job.full_source_text.len()
                                            >= seg.last_translated_source.len()
                                    {
                                        seg.last_translated_source = job.full_source_text;
                                        seg.last_translated_target = full_translated.clone();
                                        let entries = seg.item.words.as_deref().unwrap_or(&[]);
                                        seg.item.indonesian = compose_progressive_translation(
                                            &seg.item.english,
                                            entries,
                                            &seg.last_translated_source,
                                            &seg.last_translated_target,
                                        )
                                        .unwrap_or(full_translated);
                                        seg.item.revision += 1;
                                        (Some(seg.item.clone()), None)
                                    } else {
                                        (None, None)
                                    }
                                } else if let Some(cur) = st.history.get_mut(&job.item_id)
                                    && cur.epoch == job.epoch
                                    && cur.source_lang == job.source_lang
                                    && cur.target_lang == job.target_lang
                                    && cur.translation_status != TranslationStatus::Ready
                                {
                                    let entries = cur.words.as_deref().unwrap_or(&[]);
                                    cur.indonesian = compose_progressive_translation(
                                        &cur.english,
                                        entries,
                                        &job.full_source_text,
                                        &full_translated,
                                    )
                                    .unwrap_or(full_translated);
                                    if cur.english == job.full_source_text
                                        && job.locked_translated_prefix.is_empty()
                                    {
                                        cur.translation_status = TranslationStatus::Ready;
                                    }
                                    cur.revision += 1;
                                    (None, Some(cur.clone()))
                                } else {
                                    (None, None)
                                }
                            };

                            if let Some(upd) = partial_upd {
                                let _ = event_tx.try_send(PipelineEvent::CaptionPartial(upd));
                            }
                            if let Some(upd) = final_upd {
                                let _ = event_tx.send(PipelineEvent::CaptionUpdated(upd));
                            }
                        }
                    })
                    .expect("spawn partial translate worker")
            })
            .collect()
    }

    fn spawn_translate_workers(&self, rx: Receiver<TranslateJob>) -> Vec<JoinHandle<()>> {
        let mut handles = Vec::with_capacity(TRANSLATE_WORKER_COUNT);
        for worker_idx in 0..TRANSLATE_WORKER_COUNT {
            let rx = rx.clone();
            let state = self.state.clone();
            let epoch_ref = self.epoch.clone();
            let event_tx = self.event_tx.clone();
            let gates = self.gates.clone();
            let drain_expired = self.drain_deadline(TRANSLATE_DRAIN_GRACE);

            let handle = thread::Builder::new()
                .name(format!("mn-translate-{worker_idx}"))
                .spawn(move || {
                    let mut last_failed = false;
                    while let Ok(job) = rx.recv() {
                        if job.item.epoch != epoch_ref.load(Ordering::SeqCst) {
                            continue;
                        }
                        let translated = if last_failed && drain_expired() {
                            String::new()
                        } else {
                            with_translator(&state, &gates, |translator| {
                                translator.translate(
                                    &job.item.english,
                                    &job.item.source_lang,
                                    &job.item.target_lang,
                                )
                            })
                            .unwrap_or_default()
                            .trim()
                            .to_string()
                        };
                        last_failed = translated.is_empty();

                        let updated = {
                            let mut st = state.lock();
                            if job.item.epoch != epoch_ref.load(Ordering::SeqCst) {
                                None
                            } else if let Some(cur) = st.history.get_mut(&job.item.id)
                                && cur.source_lang == job.item.source_lang
                                && cur.target_lang == job.item.target_lang
                            {
                                if !translated.is_empty() {
                                    cur.indonesian = translated;
                                    cur.translation_status = TranslationStatus::Ready;
                                } else if cur.indonesian.is_empty() {
                                    cur.translation_status = TranslationStatus::Unavailable;
                                }
                                cur.revision += 1;
                                Some(cur.clone())
                            } else {
                                None
                            }
                        };
                        if let Some(upd) = updated {
                            let _ = event_tx.send(PipelineEvent::CaptionUpdated(upd));
                        }
                    }
                })
                .expect("spawn translate worker");
            handles.push(handle);
        }
        handles
    }

    fn spawn_token_workers(&self, rx: Receiver<TokenLookupJob>) -> Vec<JoinHandle<()>> {
        let mut handles = Vec::with_capacity(TOKEN_WORKER_COUNT);
        for worker_idx in 0..TOKEN_WORKER_COUNT {
            let rx = rx.clone();
            let state = self.state.clone();
            let epoch_ref = self.epoch.clone();
            let glossary = self.glossary.clone();
            let in_flight = self.in_flight_tokens.clone();
            let event_tx = self.event_tx.clone();
            let gates = self.gates.clone();
            let drain_expired = self.drain_deadline(TOKEN_DRAIN_GRACE);

            let handle = thread::Builder::new()
                .name(format!("mn-token-{worker_idx}"))
                .spawn(move || {
                    while let Ok(job) = rx.recv() {
                        let flight_keys: Vec<InFlightTokenKey> = job
                            .misses
                            .iter()
                            .map(|m| {
                                (
                                    job.epoch,
                                    job.lang_revision,
                                    job.source_lang.clone(),
                                    job.target_lang.clone(),
                                    m.key.clone(),
                                )
                            })
                            .collect();

                        let is_fresh_before = !drain_expired()
                            && job.epoch == epoch_ref.load(Ordering::SeqCst)
                            && state.lock().languages.revision == job.lang_revision;
                        if !is_fresh_before {
                            let mut guard = in_flight.lock();
                            for fk in &flight_keys {
                                guard.remove(fk);
                            }
                            continue;
                        }

                        let mut resolved: Vec<(String, String)> = Vec::with_capacity(job.misses.len());
                        let mut newly_translated: Vec<(String, String, String, String)> = Vec::new();
                        let mut uncached: Vec<&TokenMiss> = Vec::new();

                        for miss in &job.misses {
                            if let Some(hit) =
                                glossary.get_cached(&job.source_lang, &job.target_lang, &miss.key)
                            {
                                resolved.push((miss.key.clone(), hit));
                            } else {
                                uncached.push(miss);
                            }
                        }

                        if uncached.len() == 1 {
                            let miss = uncached[0];
                            let translated = with_translator(&state, &gates, |translator| {
                                translator.translate_token(
                                    &miss.lookup_text,
                                    &job.source_lang,
                                    &job.target_lang,
                                )
                            })
                            .unwrap_or_default()
                            .trim()
                            .to_string();
                            if !translated.is_empty() {
                                newly_translated.push((
                                    job.source_lang.clone(),
                                    job.target_lang.clone(),
                                    miss.key.clone(),
                                    translated.clone(),
                                ));
                                resolved.push((miss.key.clone(), translated));
                            }
                        } else if uncached.len() > 1 {
                            let lookup_refs: Vec<&str> =
                                uncached.iter().map(|m| m.lookup_text.as_str()).collect();
                            let batch_out = with_translator(&state, &gates, |translator| {
                                translator.translate_tokens_batch(
                                    &lookup_refs,
                                    &job.source_lang,
                                    &job.target_lang,
                                )
                            })
                            .unwrap_or_default();
                            for (miss, raw_tr) in uncached.iter().zip(batch_out.into_iter()) {
                                let translated = raw_tr.trim().to_string();
                                if !translated.is_empty() {
                                    newly_translated.push((
                                        job.source_lang.clone(),
                                        job.target_lang.clone(),
                                        miss.key.clone(),
                                        translated.clone(),
                                    ));
                                    resolved.push((miss.key.clone(), translated));
                                }
                            }
                        }

                        {
                            let mut guard = in_flight.lock();
                            for fk in &flight_keys {
                                guard.remove(fk);
                            }
                        }

                        if resolved.is_empty() {
                            continue;
                        }

                        let (partial_updates, history_updates) = {
                            let mut st = state.lock();
                            if job.epoch != epoch_ref.load(Ordering::SeqCst)
                                || st.languages.revision != job.lang_revision
                            {
                                continue;
                            }

                            glossary.insert_cache_batch(
                                &job.source_lang,
                                &job.target_lang,
                                &resolved,
                            );

                            let mut partials = Vec::new();
                            for seg in st.active_segments.values_mut() {
                                if seg.item.epoch == job.epoch
                                    && seg.item.source_lang == job.source_lang
                                    && seg.item.target_lang == job.target_lang
                                    && let Some(words) = seg.item.words.as_mut()
                                {
                                    let mut any_changed = false;
                                    for (key, tr) in &resolved {
                                        if WordGlossary::patch_token(words, key, tr) {
                                            any_changed = true;
                                        }
                                    }
                                    if any_changed {
                                        if seg.item.source_lang != seg.item.target_lang
                                            && let Some(prog) = compose_progressive_translation(
                                                &seg.item.english,
                                                words,
                                                &seg.last_translated_source,
                                                &seg.last_translated_target,
                                            )
                                        {
                                            seg.item.indonesian = prog;
                                        }
                                        seg.item.revision += 1;
                                        partials.push(seg.item.clone());
                                    }
                                }
                            }

                            let mut finals = Vec::new();
                            for (_, item) in st.history.iter_mut().rev().take(12) {
                                if item.epoch == job.epoch
                                    && item.source_lang == job.source_lang
                                    && item.target_lang == job.target_lang
                                    && let Some(words) = item.words.as_mut()
                                {
                                    let mut any_changed = false;
                                    for (key, tr) in &resolved {
                                        if WordGlossary::patch_token(words, key, tr) {
                                            any_changed = true;
                                        }
                                    }
                                    if any_changed {
                                        if item.source_lang != item.target_lang
                                            && item.translation_status == TranslationStatus::Pending
                                            && item.indonesian.is_empty()
                                            && let Some(prog) = compose_progressive_translation(
                                                &item.english,
                                                words,
                                                "",
                                                "",
                                            )
                                        {
                                            item.indonesian = prog;
                                        }
                                        item.revision += 1;
                                        finals.push(item.clone());
                                    }
                                }
                            }

                            (partials, finals)
                        };

                        if !newly_translated.is_empty() {
                            let _ = event_tx.try_send(PipelineEvent::GlossaryCached(newly_translated));
                        }
                        for upd in partial_updates {
                            let _ = event_tx.try_send(PipelineEvent::CaptionPartial(upd));
                        }
                        for upd in history_updates {
                            let _ = event_tx.send(PipelineEvent::CaptionUpdated(upd));
                        }
                    }
                })
                .expect("spawn token worker");
            handles.push(handle);
        }
        handles
    }
}

#[allow(clippy::too_many_arguments)]
fn enqueue_token_misses(
    token_tx: &Sender<TokenLookupJob>,
    in_flight: &Mutex<HashSet<InFlightTokenKey>>,
    misses: Vec<TokenMiss>,
    source_lang: &str,
    target_lang: &str,
    epoch: u64,
    lang_revision: u64,
    batch_tokens: bool,
) {
    if misses.is_empty() {
        return;
    }

    let mut fresh: Vec<(TokenMiss, InFlightTokenKey)> = Vec::with_capacity(misses.len());
    {
        let mut guard = in_flight.lock();
        for miss in misses {
            let flight_key: InFlightTokenKey = (
                epoch,
                lang_revision,
                source_lang.to_string(),
                target_lang.to_string(),
                miss.key.clone(),
            );
            if guard.insert(flight_key.clone()) {
                fresh.push((miss, flight_key));
            }
        }
    }

    if fresh.is_empty() {
        return;
    }

    if batch_tokens && fresh.len() > 1 {
        let mut iter = fresh.into_iter();
        loop {
            let mut chunk_misses = Vec::with_capacity(TOKEN_BATCH_MAX);
            let mut chunk_keys = Vec::with_capacity(TOKEN_BATCH_MAX);
            for (miss, fk) in iter.by_ref().take(TOKEN_BATCH_MAX) {
                chunk_misses.push(miss);
                chunk_keys.push(fk);
            }
            if chunk_misses.is_empty() {
                break;
            }
            let job = TokenLookupJob {
                misses: chunk_misses,
                source_lang: source_lang.to_string(),
                target_lang: target_lang.to_string(),
                epoch,
                lang_revision,
            };
            if token_tx.try_send(job).is_err() {
                let mut guard = in_flight.lock();
                for fk in chunk_keys {
                    guard.remove(&fk);
                }
            }
        }
    } else {
        for (miss, flight_key) in fresh {
            let job = TokenLookupJob {
                misses: vec![miss],
                source_lang: source_lang.to_string(),
                target_lang: target_lang.to_string(),
                epoch,
                lang_revision,
            };
            if token_tx.try_send(job).is_err() {
                in_flight.lock().remove(&flight_key);
            }
        }
    }
}

fn format_times(sample_origin: usize, sample: usize) -> (String, String) {
    let elapsed_secs = sample.saturating_sub(sample_origin) / SAMPLE_RATE;
    let mins = elapsed_secs / 60;
    let secs = elapsed_secs % 60;
    let relative = if mins >= 60 {
        format!("{:02}:{:02}:{:02}", mins / 60, mins % 60, secs)
    } else {
        format!("{:02}:{:02}", mins, secs)
    };
    let ts = Local::now().format("%H:%M:%S").to_string();
    (ts, relative)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use crate::domain::{
        CaptionItem, GlossEntry, SpeakerConfidence, SpeakerSource, TranslationStatus,
    };

    use super::{trim_old_history_glosses, RECENT_GLOSS_HISTORY_KEEP};

    fn make_item(id: u64) -> CaptionItem {
        CaptionItem {
            id,
            timestamp: "12:00:00".to_string(),
            relative_time: "00:01".to_string(),
            duration: 1.0,
            english: format!("sentence {id}"),
            indonesian: format!("kalimat {id}"),
            words: Some(vec![GlossEntry {
                en: "sentence".to_string(),
                id: "kalimat".to_string(),
            }]),
            source_lang: "en".to_string(),
            target_lang: "id".to_string(),
            revision: 1,
            translation_status: TranslationStatus::Ready,
            epoch: 1,
            speaker_id: None,
            speaker_label: None,
            speaker_color: None,
            speaker_source: SpeakerSource::Unknown,
            speaker_confidence: SpeakerConfidence::High,
            start_ms: (id as i64) * 1000,
            end_ms: (id as i64 + 1) * 1000,
        }
    }

    #[test]
    fn trim_old_history_glosses_keeps_recent_words_and_preserves_older_sentences() {
        let mut history = BTreeMap::new();
        let total = (RECENT_GLOSS_HISTORY_KEEP + 15) as u64;
        for id in 1..=total {
            history.insert(id, make_item(id));
            trim_old_history_glosses(&mut history);
        }

        assert_eq!(history.len(), total as usize);
        let cutoff = total - RECENT_GLOSS_HISTORY_KEEP as u64;
        for id in 1..=total {
            let item = &history[&id];
            assert_eq!(item.english, format!("sentence {id}"));
            assert_eq!(item.indonesian, format!("kalimat {id}"));
            if id <= cutoff {
                assert!(
                    item.words.is_none(),
                    "older item {id} should release gloss words"
                );
            } else {
                assert!(
                    item.words.is_some(),
                    "recent item {id} should retain gloss words"
                );
            }
        }
    }

    struct DummySpeech;
    impl crate::ports::SpeechEnginePort for DummySpeech {
        fn model_name(&self) -> &str {
            "dummy"
        }
        fn transcribe_words(
            &self,
            _audio: &[f32],
            _language: &str,
            offset_sec: f64,
        ) -> anyhow::Result<Vec<crate::domain::SpokenWord>> {
            Ok(vec![crate::domain::SpokenWord {
                text: " hello".to_string(),
                start: offset_sec,
                end: offset_sec + 0.5,
            }])
        }
    }

    struct DummyTranslator;
    impl crate::ports::TranslatorPort for DummyTranslator {
        fn provider_name(&self) -> &str {
            "dummy"
        }
        fn translate(&self, text: &str, _src: &str, _tgt: &str) -> anyhow::Result<String> {
            Ok(text.to_string())
        }
        fn gloss(&self, _text: &str, _src: &str, _tgt: &str) -> Vec<GlossEntry> {
            Vec::new()
        }
    }

    #[test]
    fn start_session_resets_sample_origin_after_clear() {
        let (tx, _rx) = crossbeam_channel::unbounded();
        let pipeline = super::TranscribePipeline::new(
            std::sync::Arc::new(DummySpeech),
            std::sync::Arc::new(DummyTranslator),
            None,
            tx,
        );

        // Session 1 advances the segmenter cursor by 5 seconds of audio.
        pipeline.start_session(true);
        let silence = vec![0.0f32; crate::domain::SAMPLE_RATE * 5];
        pipeline.push_audio_block(crate::domain::ChannelRole::Mic, &silence);
        pipeline.stop_session();

        // Clearing captures the old cursor (5s) into sample_origin.
        pipeline.clear();
        assert_eq!(pipeline.state.lock().sample_origin, crate::domain::SAMPLE_RATE * 5);

        // Starting session 2 resets the segmenter cursor to 0, so sample_origin must also reset to 0.
        pipeline.start_session(true);
        assert_eq!(pipeline.state.lock().sample_origin, 0);

        // A segment starting at 3 seconds in session 2 must report 00:03 (start_ms = 3000), not 00:00.
        pipeline.begin_segment(crate::domain::SAMPLE_RATE * 3, crate::domain::ChannelRole::Mic);
        let st = pipeline.state.lock();
        let seg = st
            .active_segments
            .get(&(crate::domain::ChannelRole::Mic, crate::domain::SAMPLE_RATE * 3))
            .expect("segment created");
        assert_eq!(seg.item.relative_time, "00:03");
        assert_eq!(seg.item.start_ms, 3000);
        drop(st);
        pipeline.stop_session();
    }

    #[test]
    fn clause_chunking_and_progressive_translation_combine_seamlessly() {
        use super::{compose_progressive_translation, maybe_split_clause_window};

        // 1. When no sentence translation exists yet, compose_progressive_translation
        // synthesizes an instant glossary draft ONLY if all non-article words are resolved.
        let partial_entries = vec![
            GlossEntry {
                en: "hello".to_string(),
                id: "halo".to_string(),
            },
            GlossEntry {
                en: "unknownword".to_string(),
                id: String::new(),
            },
        ];
        assert_eq!(
            compose_progressive_translation("hello unknownword", &partial_entries, "", ""),
            None
        );

        let full_entries = vec![
            GlossEntry {
                en: "hello".to_string(),
                id: "halo".to_string(),
            },
            GlossEntry {
                en: "the".to_string(),
                id: String::new(),
            },
            GlossEntry {
                en: "world".to_string(),
                id: "dunia".to_string(),
            },
        ];
        assert_eq!(
            compose_progressive_translation("hello the world", &full_entries, "", ""),
            Some("halo dunia".to_string())
        );

        // 2. When a partial sentence translation already exists for a prefix, newly spoken
        // trailing words with glossary hits are appended at 0ms while sentence translation runs.
        let extended_entries = vec![
            GlossEntry {
                en: "we".to_string(),
                id: "kami".to_string(),
            },
            GlossEntry {
                en: "build".to_string(),
                id: "membangun".to_string(),
            },
            GlossEntry {
                en: "good".to_string(),
                id: "bagus".to_string(),
            },
            GlossEntry {
                en: "system".to_string(),
                id: "sistem".to_string(),
            },
        ];
        assert_eq!(
            compose_progressive_translation(
                "we build good system",
                &extended_entries,
                "we build",
                "kami sedang membangun",
            ),
            Some("kami sedang membangun bagus sistem".to_string())
        );

        // 3. Clause window splitting locks a translated prefix once >= 6 words and a clause
        // boundary (or >= 8 words) have been translated, leaving only the new tail clause.
        let translated_src = "we need to ship this feature today,";
        let current_src = "we need to ship this feature today, because customers are waiting";
        let split = maybe_split_clause_window(current_src, "", translated_src);
        assert_eq!(
            split,
            Some((
                "we need to ship this feature today,".to_string(),
                "because customers are waiting"
            ))
        );
    }

    use crate::domain::{AudioSlice, ChannelRole, SpokenWord, SAMPLE_RATE};
    use crate::ports::{SpeechEnginePort, TranslatorPort};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    /// Speech engine whose behaviour is a closure; counts how many instances are alive.
    struct TestSpeech<F> {
        alive: Arc<AtomicUsize>,
        run: F,
    }
    impl<F: Fn() -> anyhow::Result<Vec<SpokenWord>> + Send + Sync + 'static> TestSpeech<F> {
        fn new(alive: &Arc<AtomicUsize>, run: F) -> Arc<dyn SpeechEnginePort> {
            alive.fetch_add(1, Ordering::SeqCst);
            Arc::new(Self {
                alive: alive.clone(),
                run,
            })
        }
    }
    impl<F> Drop for TestSpeech<F> {
        fn drop(&mut self) {
            self.alive.fetch_sub(1, Ordering::SeqCst);
        }
    }
    impl<F: Fn() -> anyhow::Result<Vec<SpokenWord>> + Send + Sync> SpeechEnginePort for TestSpeech<F> {
        fn model_name(&self) -> &str {
            "test"
        }
        fn transcribe_words(&self, _: &[f32], _: &str, _: f64) -> anyhow::Result<Vec<SpokenWord>> {
            (self.run)()
        }
    }

    fn word(text: &str) -> SpokenWord {
        SpokenWord {
            text: text.to_string(),
            start: 0.0,
            end: 0.5,
        }
    }

    fn final_slice(start: usize) -> AudioSlice {
        AudioSlice {
            speech_start: start,
            audio_start: start,
            speech_end: start + SAMPLE_RATE,
            samples: vec![0.1; SAMPLE_RATE],
            r#final: true,
            continued: false,
            channel_role: ChannelRole::Mixed,
        }
    }

    fn pipeline_with(
        speech: Arc<dyn SpeechEnginePort>,
        translator: Arc<dyn TranslatorPort>,
    ) -> super::TranscribePipeline {
        let (tx, _) = crossbeam_channel::unbounded();
        super::TranscribePipeline::new(speech, translator, None, tx)
    }

    #[test]
    fn stalled_recognition_keeps_queued_audio_bounded() {
        let alive = Arc::new(AtomicUsize::new(0));
        let (release, wait) = crossbeam_channel::bounded::<()>(0);
        let speech = TestSpeech::new(&alive, move || {
            let _ = wait.recv();
            Ok(vec![word(" hi")])
        });
        let pipeline = pipeline_with(speech, Arc::new(DummyTranslator));
        pipeline.start_session(false);

        const SUBMITTED: usize = 500;
        for i in 0..SUBMITTED {
            pipeline.begin_segment(i * SAMPLE_RATE, ChannelRole::Mixed);
            pipeline.submit_slice(final_slice(i * SAMPLE_RATE));
        }
        let limit = super::DECODE_QUEUE_CAPACITY + super::DECODE_BACKLOG_MAX + 1;
        {
            let st = pipeline.state.lock();
            assert!(st.active_segments.len() <= limit);
            assert_eq!(st.active_segments.len() + st.dropped_segments, SUBMITTED);
        }

        drop(release);
        let kept = pipeline.stop_session().len();
        assert!(kept > 0 && kept <= limit);
        assert!(pipeline.state.lock().active_segments.is_empty());
    }

    #[test]
    fn failed_recognition_does_not_leak_active_segments() {
        let alive = Arc::new(AtomicUsize::new(0));
        let speech = TestSpeech::new(&alive, || anyhow::bail!("boom"));
        let pipeline = pipeline_with(speech, Arc::new(DummyTranslator));
        pipeline.start_session(false);
        for i in 0..10 {
            pipeline.begin_segment(i * SAMPLE_RATE, ChannelRole::Mixed);
            pipeline.submit_slice(final_slice(i * SAMPLE_RATE));
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while !pipeline.state.lock().active_segments.is_empty() {
            assert!(Instant::now() < deadline, "failed segments stay active");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert!(pipeline.stop_session().is_empty());
    }

    #[test]
    fn replacing_the_speech_engine_frees_the_old_one_before_loading() {
        let alive = Arc::new(AtomicUsize::new(0));
        let slow = || {
            std::thread::sleep(Duration::from_millis(30));
            Ok(vec![word(" hi")])
        };
        let pipeline = pipeline_with(TestSpeech::new(&alive, slow), Arc::new(DummyTranslator));
        pipeline.start_session(false);
        // Replace it while segments are being decoded and more are queued.
        for i in 0..10 {
            pipeline.begin_segment(i * SAMPLE_RATE, ChannelRole::Mixed);
            pipeline.submit_slice(final_slice(i * SAMPLE_RATE));
        }
        std::thread::sleep(Duration::from_millis(50));
        pipeline.replace_speech_engine(|| {
            assert_eq!(alive.load(Ordering::SeqCst), 0, "old engine still in memory");
            TestSpeech::new(&alive, slow)
        });
        assert_eq!(pipeline.stop_session().len(), 10, "queued speech was lost");
        assert_eq!(alive.load(Ordering::SeqCst), 1);
    }

    /// Token lookups hang like an offline network; sentences translate normally.
    struct HangingTokens;
    impl TranslatorPort for HangingTokens {
        fn provider_name(&self) -> &str {
            "hanging"
        }
        fn translate(&self, text: &str, _: &str, _: &str) -> anyhow::Result<String> {
            Ok(text.to_string())
        }
        fn translate_token(&self, _: &str, _: &str, _: &str) -> anyhow::Result<String> {
            std::thread::sleep(Duration::from_millis(1000));
            anyhow::bail!("timeout")
        }
        fn gloss(&self, _: &str, _: &str, _: &str) -> Vec<GlossEntry> {
            Vec::new()
        }
    }

    #[test]
    fn stopping_is_not_held_up_by_queued_token_lookups() {
        let alive = Arc::new(AtomicUsize::new(0));
        let counter = AtomicUsize::new(0);
        // Unknown words, so each needs its own lookup.
        let speech = TestSpeech::new(&alive, move || {
            let n = counter.fetch_add(1, Ordering::SeqCst);
            Ok((0..4).map(|k| word(&format!(" zq{n}x{k}"))).collect())
        });
        let pipeline = pipeline_with(speech, Arc::new(HangingTokens));
        pipeline.start_session(false);
        for i in 0..30 {
            pipeline.begin_segment(i * SAMPLE_RATE, ChannelRole::Mixed);
            pipeline.submit_slice(final_slice(i * SAMPLE_RATE));
        }
        // 120 lookups of 1 s on 6 workers would take 20 s.
        let started = Instant::now();
        assert_eq!(pipeline.stop_session().len(), 30);
        assert!(started.elapsed() < Duration::from_secs(8), "{:?}", started.elapsed());
    }

    fn timed(text: &str, start: f64, end: f64) -> SpokenWord {
        SpokenWord {
            text: text.to_string(),
            start,
            end,
        }
    }

    fn texts(words: &[SpokenWord]) -> Vec<&str> {
        words.iter().map(|w| w.text.as_str()).collect()
    }

    #[test]
    fn new_words_deduplicates_shifted_timestamps_and_punctuation() {
        // Single leading word drifting >= 0.25 s forward ("The The backend")
        let prev = vec![timed("The", 0.0, 0.30)];
        let next = vec![timed("The", 0.20, 0.56), timed("backend", 0.56, 0.90)];
        assert_eq!(texts(&super::new_words(&next, &prev)), vec!["backend"]);

        // Multi-word boundary drifting forward ("on the on the pricing")
        let prev = vec![
            timed("confirmation", 0.5, 1.0),
            timed("on", 1.0, 1.15),
            timed("the", 1.15, 1.30),
        ];
        let next = vec![
            timed("confirmation", 0.6, 1.1),
            timed("on", 1.35, 1.55),
            timed("the", 1.55, 1.80),
            timed("pricing", 1.80, 2.20),
        ];
        assert_eq!(texts(&super::new_words(&next, &prev)), vec!["pricing"]);

        // Punctuation change across decode ("news. news! What")
        let prev = vec![timed("awesome", 0.0, 0.3), timed("news.", 0.3, 0.6)];
        let next = vec![
            timed("awesome", 0.0, 0.35),
            timed("news!", 0.5, 0.9),
            timed("What", 0.9, 1.2),
        ];
        assert_eq!(texts(&super::new_words(&next, &prev)), vec!["What"]);
    }

    #[test]
    fn new_words_handles_revised_prefix_and_preserves_real_repeats() {
        // Revised earlier word ("Hey Maya" -> "Hi Maya thanks")
        let prev = vec![timed("Hey", 0.0, 0.2), timed("Maya", 0.2, 0.5)];
        let next = vec![
            timed("Hi", 0.0, 0.2),
            timed("Maya", 0.35, 0.75),
            timed("thanks", 0.75, 1.0),
        ];
        assert_eq!(texts(&super::new_words(&next, &prev)), vec!["thanks"]);

        // Genuine repeated word inside the new decode ("she had had dinner")
        let prev = vec![timed("she", 0.0, 0.2), timed("had", 0.2, 0.4)];
        let next = vec![
            timed("she", 0.0, 0.2),
            timed("had", 0.2, 0.4),
            timed("had", 0.4, 0.65),
            timed("dinner", 0.65, 1.0),
        ];
        assert_eq!(texts(&super::new_words(&next, &prev)), vec!["had", "dinner"]);

        // Non-overlapping continuation slice falls back cleanly
        let prev = vec![timed("Hello", 0.0, 0.4), timed("world", 0.4, 0.8)];
        let next = vec![timed("world", 4.5, 4.9), timed("news", 4.9, 5.3)];
        assert_eq!(texts(&super::new_words(&next, &prev)), vec!["world", "news"]);

        // Repeated common word after boundary must keep the earliest match (never skip middle words)
        let prev = vec![timed("the", 0.0, 0.3)];
        let next = vec![
            timed("the", 0.0, 0.32),
            timed("dashboard", 0.32, 0.60),
            timed("alerts", 0.60, 0.85),
            timed("the", 0.85, 1.00),
            timed("link", 1.00, 1.30),
        ];
        assert_eq!(
            texts(&super::new_words(&next, &prev)),
            vec!["dashboard", "alerts", "the", "link"]
        );
    }
}
