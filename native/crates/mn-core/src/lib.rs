pub mod audio;
pub mod domain;
pub mod glossary;
pub mod pipeline;
pub mod ports;
pub mod speaker;

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use anyhow::Result;
    use crossbeam_channel::unbounded;

    use crate::audio::{DualAudioSegmenter, SegmenterConfig};
    use crate::domain::{
        CaptionItem, ChannelRole, GlossEntry, PipelineEvent, SpeakerConfidence, SpeakerSource,
        SpokenWord, TranslationStatus, BLOCK_SIZE, LOCAL_SELF_ID, SAMPLE_RATE,
    };
    use crate::glossary::WordGlossary;
    use crate::pipeline::TranscribePipeline;
    use crate::ports::{SpeakerEmbedderPort, SpeechEnginePort, TranslatorPort};
    use crate::speaker::{compute_fbank80, l2_normalize, OnlineSpeakerTracker, TrackerConfig};

    fn feed_blocks(seg: &DualAudioSegmenter, role: ChannelRole, blocks: usize, level: f32) {
        let block = vec![level; BLOCK_SIZE];
        for _ in 0..blocks {
            seg.push_block(role, &block);
        }
    }

    #[test]
    fn dual_segmenter_echo_leak_suppression() {
        let seg = DualAudioSegmenter::new(SegmenterConfig::default(), ChannelRole::Loopback);
        // Loopback loud (0.20), mic weak echo bleed (0.05 <= 0.28)
        feed_blocks(&seg, ChannelRole::Loopback, 8, 0.20);
        feed_blocks(&seg, ChannelRole::Mic, 8, 0.05);
        feed_blocks(&seg, ChannelRole::Loopback, 10, 0.0);
        feed_blocks(&seg, ChannelRole::Mic, 10, 0.0);
        let flushed = seg.flush();
        let _ = flushed;
        assert!(seg.echo_suppressed_blocks() >= 8);

        // Strong mic voice (0.35 > 0.14) while loopback soft (0.10) emits Mic slice
        let mut mic_slices = Vec::new();
        for _ in 0..8 {
            seg.push_block(ChannelRole::Loopback, &[0.10; BLOCK_SIZE]);
            let ev = seg.push_block(ChannelRole::Mic, &[0.35; BLOCK_SIZE]);
            mic_slices.extend(ev.slices);
        }
        for _ in 0..12 {
            seg.push_block(ChannelRole::Loopback, &[0.0; BLOCK_SIZE]);
            let ev = seg.push_block(ChannelRole::Mic, &[0.0; BLOCK_SIZE]);
            mic_slices.extend(ev.slices);
        }
        assert!(mic_slices
            .iter()
            .any(|s| s.r#final && s.channel_role == ChannelRole::Mic));
    }

    #[test]
    fn fbank80_and_speaker_duration_guard() {
        let len = (1.5 * SAMPLE_RATE as f64) as usize;
        let wave: Vec<f32> = (0..len)
            .map(|i| 0.2 * (2.0 * std::f32::consts::PI * 180.0 * (i as f32 / SAMPLE_RATE as f32)).sin())
            .collect();
        let (frames, feats) = compute_fbank80(&wave);
        assert!(frames > 100);
        assert_eq!(feats.len(), frames * 80);
        assert!(!feats.iter().any(|x| x.is_nan()));

        let tracker = OnlineSpeakerTracker::new(TrackerConfig::default());
        let vec_a = l2_normalize(&[1.0, 0.0, 0.0, 0.0]);
        let vec_a2 = l2_normalize(&[0.96, 0.2, 0.0, 0.0]);
        let vec_b = l2_normalize(&[0.0, 1.0, 0.0, 0.0]);
        let vec_short = l2_normalize(&[0.0, 0.0, 1.0, 0.0]);

        let a1 = tracker.assign_embedding(&vec_a, 2.0);
        assert_eq!(a1.speaker_id, "speaker_1");
        let b1 = tracker.assign_embedding(&vec_b, 1.8);
        assert_eq!(b1.speaker_id, "speaker_2");

        // < 1.2s must not create speaker_3
        let short = tracker.assign_embedding(&vec_short, 0.5);
        assert!(short.speaker_id == "speaker_1" || short.speaker_id == "speaker_2");
        assert_eq!(short.speaker_confidence, SpeakerConfidence::Low);
        assert_eq!(tracker.list_speakers().len(), 2);

        let a2 = tracker.assign_embedding(&vec_a2, 1.6);
        assert_eq!(a2.speaker_id, "speaker_1");
    }

    #[test]
    fn glossary_matches_good_morning_phrase() {
        let glossary = WordGlossary::new("en", "id");
        let entries = glossary.gloss_sentence("hi good morning", |w| {
            if w == "hi" {
                "hai".to_string()
            } else {
                String::new()
            }
        });
        assert_eq!(
            entries,
            vec![
                GlossEntry {
                    en: "hi".to_string(),
                    id: "hai".to_string()
                },
                GlossEntry {
                    en: "good morning".to_string(),
                    id: "selamat pagi".to_string()
                },
            ]
        );
    }

    #[test]
    fn pipeline_async_turn_change_split_recluster_and_notes() {
        struct FakeSpeech;
        impl SpeechEnginePort for FakeSpeech {
            fn model_name(&self) -> &str {
                "fake-whisper"
            }
            fn transcribe_words(
                &self,
                audio: &[f32],
                _language: &str,
                offset_sec: f64,
            ) -> Result<Vec<SpokenWord>> {
                let dur = audio.len() as f64 / SAMPLE_RATE as f64;
                if dur >= 2.3 {
                    Ok(vec![
                        SpokenWord {
                            start: offset_sec + 0.32,
                            end: offset_sec + 0.72,
                            text: " Hello".to_string(),
                        },
                        SpokenWord {
                            start: offset_sec + 0.72,
                            end: offset_sec + 1.22,
                            text: " team".to_string(),
                        },
                        SpokenWord {
                            start: offset_sec + 1.62,
                            end: offset_sec + 2.02,
                            text: " Thanks".to_string(),
                        },
                        SpokenWord {
                            start: offset_sec + 2.02,
                            end: offset_sec + 2.52,
                            text: " everyone".to_string(),
                        },
                    ])
                } else {
                    Ok(vec![SpokenWord {
                        start: offset_sec + 0.0,
                        end: offset_sec + 0.6,
                        text: " Confirmed".to_string(),
                    }])
                }
            }
        }

        struct FakeTranslator;
        impl TranslatorPort for FakeTranslator {
            fn provider_name(&self) -> &str {
                "fake"
            }
            fn translate(&self, text: &str, _src: &str, _tgt: &str) -> Result<String> {
                Ok(format!("id:{text}"))
            }
            fn gloss(&self, text: &str, src: &str, tgt: &str) -> Vec<GlossEntry> {
                WordGlossary::new(src, tgt).gloss_sentence(text, |_| String::new())
            }
        }

        struct FakeEmbedder {
            slow: AtomicBool,
        }
        impl SpeakerEmbedderPort for FakeEmbedder {
            fn model_id(&self) -> &str {
                "fake-onnx"
            }
            fn extract(&self, samples: &[f32]) -> Result<Vec<f32>> {
                if self.slow.load(Ordering::SeqCst) {
                    std::thread::sleep(Duration::from_millis(60));
                }
                let mean_abs = samples.iter().map(|s| s.abs()).sum::<f32>() / samples.len().max(1) as f32;
                if mean_abs < 0.07 {
                    Ok(l2_normalize(&[1.0, 0.0, 0.0, 0.0]))
                } else {
                    Ok(l2_normalize(&[0.0, 1.0, 0.0, 0.0]))
                }
            }
            fn extract_windows(
                &self,
                _samples: &[f32],
                _w: f64,
                _h: f64,
                _sr: usize,
            ) -> Result<Vec<(f64, f64, Vec<f32>)>> {
                Ok(vec![
                    (0.0, 1.5, l2_normalize(&[1.0, 0.0, 0.0, 0.0])),
                    (0.75, 2.25, l2_normalize(&[0.0, 1.0, 0.0, 0.0])),
                    (1.5, 3.0, l2_normalize(&[0.0, 1.0, 0.0, 0.0])),
                ])
            }
        }

        let (tx, _rx) = unbounded::<PipelineEvent>();
        let pipeline = TranscribePipeline::new(
            Arc::new(FakeSpeech),
            Arc::new(FakeTranslator),
            Some(Arc::new(FakeEmbedder {
                slow: AtomicBool::new(false),
            })),
            tx,
        );
        pipeline.start_session(true);

        // 1. Mic speech -> Saya
        for _ in 0..20 {
            pipeline.push_audio_block(ChannelRole::Mic, &[0.30; BLOCK_SIZE]);
        }
        for _ in 0..10 {
            pipeline.push_audio_block(ChannelRole::Mic, &[0.0; BLOCK_SIZE]);
        }

        // 2. Speaker 1 loopback
        for _ in 0..21 {
            pipeline.push_audio_block(ChannelRole::Loopback, &[0.05; BLOCK_SIZE]);
        }
        for _ in 0..10 {
            pipeline.push_audio_block(ChannelRole::Loopback, &[0.0; BLOCK_SIZE]);
        }

        // 3. Speaker 2 loopback
        for _ in 0..21 {
            pipeline.push_audio_block(ChannelRole::Loopback, &[0.10; BLOCK_SIZE]);
        }
        for _ in 0..10 {
            pipeline.push_audio_block(ChannelRole::Loopback, &[0.0; BLOCK_SIZE]);
        }

        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline && pipeline.history().len() < 3 {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert!(pipeline.history().len() >= 3);
        assert_eq!(pipeline.history()[0].speaker_id.as_deref(), Some(LOCAL_SELF_ID));

        // Wait until speaker_2 is assigned
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline
            && !pipeline
                .history()
                .iter()
                .any(|c| c.speaker_id.as_deref() == Some("speaker_2"))
        {
            std::thread::sleep(Duration::from_millis(10));
        }

        // 4. Long combined slice (>= 2.5s, 42 blocks) -> turn-change split into "Hello team" + "Thanks everyone"
        let before = pipeline.history().len();
        for _ in 0..42 {
            pipeline.push_audio_block(ChannelRole::Loopback, &[0.10; BLOCK_SIZE]);
        }
        for _ in 0..10 {
            pipeline.push_audio_block(ChannelRole::Loopback, &[0.0; BLOCK_SIZE]);
        }
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline && pipeline.history().len() < before + 2 {
            std::thread::sleep(Duration::from_millis(10));
        }
        let hist = pipeline.history();
        let tail = &hist[hist.len() - 2..];
        assert_eq!(tail[0].english, "Hello team");
        assert_eq!(tail[0].speaker_id.as_deref(), Some("speaker_1"));
        assert_eq!(tail[1].english, "Thanks everyone");
        assert_eq!(tail[1].speaker_id.as_deref(), Some("speaker_2"));

        // 5. Rename Speaker 1 -> Andi (locks), add unlocked noisy item with vec_b, stop -> recluster moves noisy item
        pipeline.rename_speaker("speaker_1", "Andi").unwrap();
        let noisy_id = pipeline.insert_test_item(
            CaptionItem {
                id: 0,
                timestamp: "10:00:10".to_string(),
                relative_time: "00:10".to_string(),
                duration: 0.6,
                english: "Sure".to_string(),
                indonesian: "Tentu".to_string(),
                words: None,
                source_lang: "en".to_string(),
                target_lang: "id".to_string(),
                revision: 1,
                translation_status: TranslationStatus::Ready,
                epoch: pipeline.epoch(),
                speaker_id: Some("speaker_1".to_string()),
                speaker_label: Some("Andi".to_string()),
                speaker_color: Some("#38bdf8".to_string()),
                speaker_source: SpeakerSource::Voice,
                speaker_confidence: SpeakerConfidence::Low,
                start_ms: 10_000,
                end_ms: 10_600,
            },
            Some(l2_normalize(&[0.0, 1.0, 0.0, 0.0])),
        );

        let final_items = pipeline.stop_session();
        let noisy_after = final_items.iter().find(|c| c.id == noisy_id).unwrap();
        assert_eq!(noisy_after.speaker_id.as_deref(), Some("speaker_2"));

    }

    #[test]
    fn pipeline_emits_realtime_captions_immediately_when_translator_blocks() {
        use std::sync::{Condvar, Mutex};

        struct BlockingSpeech;
        impl SpeechEnginePort for BlockingSpeech {
            fn model_name(&self) -> &str {
                "fake-speech"
            }
            fn transcribe_words(
                &self,
                _audio: &[f32],
                _language: &str,
                offset_sec: f64,
            ) -> Result<Vec<SpokenWord>> {
                Ok(vec![
                    SpokenWord { start: offset_sec + 0.0, end: offset_sec + 0.2, text: " We".into() },
                    SpokenWord { start: offset_sec + 0.2, end: offset_sec + 0.4, text: " benchmark".into() },
                    SpokenWord { start: offset_sec + 0.4, end: offset_sec + 0.6, text: " today".into() },
                ])
            }
        }

        struct BlockedTranslator {
            release: Arc<(Mutex<bool>, Condvar)>,
        }
        impl BlockedTranslator {
            fn wait_gate(&self) {
                let (lock, cvar) = &*self.release;
                let mut open = lock.lock().unwrap();
                while !*open {
                    let (g, _) = cvar.wait_timeout(open, Duration::from_secs(2)).unwrap();
                    open = g;
                    if !*open {
                        break;
                    }
                }
            }
        }
        impl TranslatorPort for BlockedTranslator {
            fn provider_name(&self) -> &str {
                "blocked"
            }
            fn translate(&self, _text: &str, _src: &str, _tgt: &str) -> Result<String> {
                self.wait_gate();
                anyhow::bail!("translator offline")
            }
            fn translate_token(&self, _token: &str, _src: &str, _tgt: &str) -> Result<String> {
                self.wait_gate();
                anyhow::bail!("token lookup failed")
            }
            fn gloss(&self, text: &str, src: &str, tgt: &str) -> Vec<GlossEntry> {
                WordGlossary::new(src, tgt).gloss_sentence(text, |_| String::new())
            }
        }

        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let (tx, rx) = unbounded::<PipelineEvent>();
        let pipeline = TranscribePipeline::new(
            Arc::new(BlockingSpeech),
            Arc::new(BlockedTranslator { release: gate.clone() }),
            None,
            tx,
        );
        pipeline.start_session(false);

        for _ in 0..16 {
            pipeline.push_audio_block(ChannelRole::Mixed, &[0.30; BLOCK_SIZE]);
        }
        for _ in 0..12 {
            pipeline.push_audio_block(ChannelRole::Mixed, &[0.0; BLOCK_SIZE]);
        }

        let start = Instant::now();
        let mut added = None;
        while start.elapsed() < Duration::from_millis(800) {
            if let Ok(evt) = rx.recv_timeout(Duration::from_millis(50)) {
                if let PipelineEvent::CaptionAdded(item) = evt {
                    added = Some(item);
                    break;
                }
            }
        }

        let item = added.expect("CaptionAdded should arrive immediately while translator is blocked");
        assert_eq!(item.english, "We benchmark today");
        let words = item.words.expect("seeded lexicon words should be attached immediately");
        assert_eq!(words[0], GlossEntry { en: "We".into(), id: "kita".into() });
        assert_eq!(words[1], GlossEntry { en: "benchmark".into(), id: "".into() });
        assert_eq!(words[2], GlossEntry { en: "today".into(), id: "hari ini".into() });

        // Release gate so workers exit cleanly on stop_session
        {
            let (lock, cvar) = &*gate;
            *lock.lock().unwrap() = true;
            cvar.notify_all();
        }
        pipeline.stop_session();
    }

    #[test]
    fn pipeline_resolves_tokens_out_of_order_deduplicates_and_guards_stale_epochs() {
        use std::collections::HashMap;
        use std::sync::{Condvar, Mutex};

        struct FiveWordSpeech;
        impl SpeechEnginePort for FiveWordSpeech {
            fn model_name(&self) -> &str {
                "five-word"
            }
            fn transcribe_words(
                &self,
                _audio: &[f32],
                _language: &str,
                offset_sec: f64,
            ) -> Result<Vec<SpokenWord>> {
                Ok(vec![
                    SpokenWord { start: offset_sec + 0.0, end: offset_sec + 0.15, text: " alpha".into() },
                    SpokenWord { start: offset_sec + 0.15, end: offset_sec + 0.30, text: " bravo".into() },
                    SpokenWord { start: offset_sec + 0.30, end: offset_sec + 0.45, text: " charlie".into() },
                    SpokenWord { start: offset_sec + 0.45, end: offset_sec + 0.60, text: " delta".into() },
                    SpokenWord { start: offset_sec + 0.60, end: offset_sec + 0.75, text: " echo".into() },
                ])
            }
        }

        struct OutOfOrderTranslator {
            release_slow: Arc<(Mutex<bool>, Condvar)>,
            calls: Arc<Mutex<HashMap<String, usize>>>,
        }
        impl TranslatorPort for OutOfOrderTranslator {
            fn provider_name(&self) -> &str {
                "ooo"
            }
            fn translate(&self, _text: &str, _src: &str, _tgt: &str) -> Result<String> {
                // Deliberately wait on slow gate to verify word lookup does not wait for sentence translation
                let (lock, cvar) = &*self.release_slow;
                let mut open = lock.lock().unwrap();
                while !*open {
                    let (g, _) = cvar.wait_timeout(open, Duration::from_secs(2)).unwrap();
                    open = g;
                    if !*open {
                        break;
                    }
                }
                Ok("terjemahan penuh".into())
            }
            fn translate_token(&self, token: &str, _src: &str, tgt: &str) -> Result<String> {
                *self.calls.lock().unwrap().entry(token.to_string()).or_insert(0) += 1;
                match token {
                    // Token 5 finishes immediately!
                    "echo" => Ok(format!("{tgt}:gema")),
                    // Token 4 fails silently
                    "delta" => anyhow::bail!("network timeout"),
                    // Tokens 1-3 wait behind gate
                    other => {
                        let (lock, cvar) = &*self.release_slow;
                        let mut open = lock.lock().unwrap();
                        while !*open {
                            let (g, _) = cvar.wait_timeout(open, Duration::from_secs(2)).unwrap();
                            open = g;
                            if !*open {
                                break;
                            }
                        }
                        Ok(format!("{tgt}:{other}"))
                    }
                }
            }
            fn gloss(&self, text: &str, src: &str, tgt: &str) -> Vec<GlossEntry> {
                WordGlossary::new(src, tgt).gloss_sentence(text, |_| String::new())
            }
        }

        let gate = Arc::new((Mutex::new(false), Condvar::new()));
        let calls = Arc::new(Mutex::new(HashMap::new()));
        let (tx, rx) = unbounded::<PipelineEvent>();
        let pipeline = TranscribePipeline::new(
            Arc::new(FiveWordSpeech),
            Arc::new(OutOfOrderTranslator {
                release_slow: gate.clone(),
                calls: calls.clone(),
            }),
            None,
            tx,
        );
        pipeline.start_session(false);

        for _ in 0..16 {
            pipeline.push_audio_block(ChannelRole::Mixed, &[0.30; BLOCK_SIZE]);
        }
        for _ in 0..12 {
            pipeline.push_audio_block(ChannelRole::Mixed, &[0.0; BLOCK_SIZE]);
        }

        // Expect token 5 ("echo") to resolve while tokens 1..3 are still blank AND full sentence is still pending
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut saw_echo_early = false;
        while Instant::now() < deadline {
            if let Ok(evt) = rx.recv_timeout(Duration::from_millis(50)) {
                if let PipelineEvent::CaptionUpdated(item) | PipelineEvent::CaptionPartial(item) = evt
                    && let Some(words) = &item.words
                    && words.len() == 5
                    && words[4].id == "id:gema"
                    && words[0].id.is_empty()
                    && words[1].id.is_empty()
                    && words[2].id.is_empty()
                {
                    saw_echo_early = true;
                    assert!(item.indonesian.is_empty());
                    break;
                }
            }
        }
        assert!(
            saw_echo_early,
            "Token 5 should appear immediately while tokens 1-3 and sentence translation are still pending"
        );

        // Release gate -> tokens 1-3 and sentence translation complete; delta remains blank
        {
            let (lock, cvar) = &*gate;
            *lock.lock().unwrap() = true;
            cvar.notify_all();
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        let mut all_resolved = false;
        while Instant::now() < deadline {
            let hist = pipeline.history();
            if let Some(item) = hist.last()
                && let Some(words) = &item.words
                && words.len() == 5
                && words[0].id == "id:alpha"
                && words[1].id == "id:bravo"
                && words[2].id == "id:charlie"
                && words[3].id.is_empty()
                && words[4].id == "id:gema"
                && item.indonesian == "terjemahan penuh"
            {
                all_resolved = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(all_resolved, "Slow tokens and full translation should complete cleanly");

        // Deduplication check: each token was queried at most once despite partial + final
        {
            let map = calls.lock().unwrap();
            assert_eq!(map.get("alpha").copied().unwrap_or(0), 1);
            assert_eq!(map.get("echo").copied().unwrap_or(0), 1);
        }

        // Now test stale language-change / clear invalidation:
        // Close gate, trigger speech in en->id, immediately switch languages to en->ja before slow tokens finish
        {
            let (lock, _) = &*gate;
            *lock.lock().unwrap() = false;
        }
        pipeline.clear();
        for _ in 0..16 {
            pipeline.push_audio_block(ChannelRole::Mixed, &[0.30; BLOCK_SIZE]);
        }
        for _ in 0..12 {
            pipeline.push_audio_block(ChannelRole::Mixed, &[0.0; BLOCK_SIZE]);
        }
        std::thread::sleep(Duration::from_millis(60));
        pipeline.set_languages("en", "ja");
        pipeline.clear();
        {
            let (lock, cvar) = &*gate;
            *lock.lock().unwrap() = true;
            cvar.notify_all();
        }
        std::thread::sleep(Duration::from_millis(80));
        assert!(
            pipeline.history().is_empty(),
            "Stale lookups from cleared epoch/old language pair must not re-insert or corrupt state"
        );

        pipeline.stop_session();
    }

    #[test]
    fn pipeline_batches_token_lookups_and_emits_glossary_cached() {
        use std::sync::atomic::{AtomicUsize, Ordering};

        struct ThreeWordSpeech;
        impl SpeechEnginePort for ThreeWordSpeech {
            fn model_name(&self) -> &str {
                "three-word"
            }
            fn transcribe_words(
                &self,
                _audio: &[f32],
                _language: &str,
                offset_sec: f64,
            ) -> Result<Vec<SpokenWord>> {
                Ok(vec![
                    SpokenWord { start: offset_sec + 0.0, end: offset_sec + 0.15, text: " quantum".into() },
                    SpokenWord { start: offset_sec + 0.15, end: offset_sec + 0.30, text: " nebula".into() },
                    SpokenWord { start: offset_sec + 0.30, end: offset_sec + 0.45, text: " pulsar".into() },
                ])
            }
        }

        struct BatchingTranslator {
            batch_calls: Arc<AtomicUsize>,
            single_token_calls: Arc<AtomicUsize>,
            partial_calls: Arc<AtomicUsize>,
        }
        impl TranslatorPort for BatchingTranslator {
            fn provider_name(&self) -> &str {
                "batch-mock"
            }
            fn translate(&self, text: &str, _src: &str, _tgt: &str) -> Result<String> {
                Ok(format!("FULL:{text}"))
            }
            fn translate_partial(&self, text: &str, _src: &str, _tgt: &str) -> Result<String> {
                self.partial_calls.fetch_add(1, Ordering::Relaxed);
                Ok(format!("PARTIAL:{text}"))
            }
            fn translate_token(&self, token: &str, _src: &str, tgt: &str) -> Result<String> {
                self.single_token_calls.fetch_add(1, Ordering::Relaxed);
                Ok(format!("{tgt}:{token}"))
            }
            fn supports_batch_tokens(&self) -> bool {
                true
            }
            fn translate_tokens_batch(
                &self,
                tokens: &[&str],
                _src: &str,
                tgt: &str,
            ) -> Result<Vec<String>> {
                self.batch_calls.fetch_add(1, Ordering::Relaxed);
                Ok(tokens.iter().map(|t| format!("{tgt}:{t}")).collect())
            }
            fn gloss(&self, text: &str, src: &str, tgt: &str) -> Vec<GlossEntry> {
                WordGlossary::new(src, tgt).gloss_sentence(text, |_| String::new())
            }
        }

        let batch_calls = Arc::new(AtomicUsize::new(0));
        let single_token_calls = Arc::new(AtomicUsize::new(0));
        let partial_calls = Arc::new(AtomicUsize::new(0));
        let (tx, rx) = unbounded::<PipelineEvent>();
        let pipeline = TranscribePipeline::new(
            Arc::new(ThreeWordSpeech),
            Arc::new(BatchingTranslator {
                batch_calls: batch_calls.clone(),
                single_token_calls: single_token_calls.clone(),
                partial_calls: partial_calls.clone(),
            }),
            None,
            tx,
        );
        pipeline.start_session(false);

        for _ in 0..16 {
            pipeline.push_audio_block(ChannelRole::Mixed, &[0.30; BLOCK_SIZE]);
        }
        for _ in 0..12 {
            pipeline.push_audio_block(ChannelRole::Mixed, &[0.0; BLOCK_SIZE]);
        }

        let deadline = Instant::now() + Duration::from_secs(2);
        let mut saw_glossary_cached = false;
        let mut all_patched = false;
        while Instant::now() < deadline {
            while let Ok(evt) = rx.try_recv() {
                if let PipelineEvent::GlossaryCached(entries) = evt
                    && entries.len() == 3
                {
                    saw_glossary_cached = true;
                }
            }
            let hist = pipeline.history();
            if let Some(item) = hist.last()
                && let Some(words) = &item.words
                && words.len() == 3
                && words[0].id == "id:quantum"
                && words[1].id == "id:nebula"
                && words[2].id == "id:pulsar"
            {
                all_patched = true;
                if saw_glossary_cached {
                    break;
                }
            }
            std::thread::sleep(Duration::from_millis(20));
        }

        assert!(all_patched, "All 3 words should be resolved via batch lookup");
        assert!(saw_glossary_cached, "GlossaryCached event should be emitted for newly resolved tokens");
        assert_eq!(batch_calls.load(Ordering::Relaxed), 1, "All 3 tokens should resolve in 1 batch call");
        assert_eq!(single_token_calls.load(Ordering::Relaxed), 0, "Single-token fallback should not be called");

        pipeline.stop_session();
    }
}
