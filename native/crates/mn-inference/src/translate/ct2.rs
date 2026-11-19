#[cfg(feature = "ct2-translate")]
use std::collections::HashMap;
#[cfg(feature = "ct2-translate")]
use std::path::Path;
#[cfg(feature = "ct2-translate")]
use std::sync::atomic::{AtomicUsize, Ordering};

#[cfg(feature = "ct2-translate")]
use anyhow::{Context, Result};
#[cfg(feature = "ct2-translate")]
use ct2rs::{Config, Device, TranslationOptions, Translator};
#[cfg(feature = "ct2-translate")]
use mn_core::domain::GlossEntry;
#[cfg(feature = "ct2-translate")]
use mn_core::glossary::WordGlossary;
#[cfg(feature = "ct2-translate")]
use mn_core::ports::TranslatorPort;
#[cfg(feature = "ct2-translate")]
use parking_lot::Mutex;

#[cfg(feature = "ct2-translate")]
struct SentenceWaitGuard<'a>(&'a AtomicUsize);

#[cfg(feature = "ct2-translate")]
impl<'a> SentenceWaitGuard<'a> {
    fn new(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::AcqRel);
        Self(counter)
    }
}

#[cfg(feature = "ct2-translate")]
impl Drop for SentenceWaitGuard<'_> {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

#[cfg(feature = "ct2-translate")]
pub struct Ct2Translator {
    model_id: String,
    inner: Mutex<Translator<ct2rs::tokenizers::auto::Tokenizer>>,
    sentence_waiting: AtomicUsize,
    glossary: WordGlossary,
}

#[cfg(feature = "ct2-translate")]
impl Ct2Translator {
    pub fn load(model_dir: &Path, model_id: impl Into<String>) -> Result<Self> {
        let mut cfg = Config::default();
        cfg.device = Device::CPU;
        let translator = Translator::new(model_dir, &cfg).with_context(|| {
            format!(
                "Failed to load CTranslate2 model from {}",
                model_dir.display()
            )
        })?;
        Ok(Self {
            model_id: model_id.into(),
            inner: Mutex::new(translator),
            sentence_waiting: AtomicUsize::new(0),
            glossary: WordGlossary::default(),
        })
    }

    fn greedy_options() -> TranslationOptions {
        TranslationOptions {
            beam_size: 1,
            ..Default::default()
        }
    }

    fn yield_to_sentences(&self) {
        let mut spins = 0u8;
        while self.sentence_waiting.load(Ordering::Acquire) > 0 && spins < 32 {
            std::thread::yield_now();
            spins += 1;
        }
    }
}

#[cfg(feature = "ct2-translate")]
impl TranslatorPort for Ct2Translator {
    fn provider_name(&self) -> &str {
        &self.model_id
    }

    fn translate(&self, text: &str, _source_lang: &str, _target_lang: &str) -> Result<String> {
        let _priority = SentenceWaitGuard::new(&self.sentence_waiting);
        let opts = Self::greedy_options();
        let guard = self.inner.lock();
        let results = guard.translate_batch(&[text], &opts, None)?;
        Ok(results
            .into_iter()
            .next()
            .map(|(s, _)| s)
            .unwrap_or_default())
    }

    fn translate_token(
        &self,
        token: &str,
        source_lang: &str,
        target_lang: &str,
    ) -> Result<String> {
        let trimmed = token.trim();
        if trimmed.is_empty() || source_lang == target_lang {
            return Ok(String::new());
        }
        if let Some(cached) = self.glossary.get_cached(source_lang, target_lang, trimmed) {
            return Ok(cached);
        }
        self.yield_to_sentences();
        let opts = Self::greedy_options();
        let guard = self.inner.lock();
        let results = guard.translate_batch(&[trimmed], &opts, None)?;
        drop(guard);
        let out = results
            .into_iter()
            .next()
            .map(|(s, _)| s)
            .unwrap_or_default();
        if !out.is_empty() {
            self.glossary
                .insert_cache(source_lang, target_lang, trimmed, out.clone());
        }
        Ok(out)
    }

    fn supports_batch_tokens(&self) -> bool {
        true
    }

    fn translate_tokens_batch(
        &self,
        tokens: &[&str],
        source_lang: &str,
        target_lang: &str,
    ) -> Result<Vec<String>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if source_lang == target_lang {
            return Ok(vec![String::new(); tokens.len()]);
        }

        let mut results = vec![String::new(); tokens.len()];
        let mut uncached_order: Vec<String> = Vec::new();
        let mut uncached_indices: HashMap<String, Vec<usize>> = HashMap::new();

        for (idx, raw) in tokens.iter().enumerate() {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            if let Some(cached) = self.glossary.get_cached(source_lang, target_lang, trimmed) {
                results[idx] = cached;
                continue;
            }
            let key = trimmed.to_string();
            let entry = uncached_indices.entry(key.clone()).or_default();
            if entry.is_empty() {
                uncached_order.push(key);
            }
            entry.push(idx);
        }

        if uncached_order.is_empty() {
            return Ok(results);
        }

        self.yield_to_sentences();
        let refs: Vec<&str> = uncached_order.iter().map(String::as_str).collect();
        let opts = Self::greedy_options();
        let translated = {
            let guard = self.inner.lock();
            guard.translate_batch(&refs, &opts, None)?
        };

        let mut to_cache = Vec::with_capacity(uncached_order.len());
        for (tok, (out, _)) in uncached_order.into_iter().zip(translated) {
            let clean = out.trim().to_string();
            if !clean.is_empty() {
                to_cache.push((tok.clone(), clean.clone()));
                if let Some(idxs) = uncached_indices.get(&tok) {
                    for &idx in idxs {
                        results[idx] = clean.clone();
                    }
                }
            }
        }
        if !to_cache.is_empty() {
            self.glossary
                .insert_cache_batch(source_lang, target_lang, &to_cache);
        }
        Ok(results)
    }

    fn gloss(&self, text: &str, source_lang: &str, target_lang: &str) -> Vec<GlossEntry> {
        self.glossary
            .gloss_sentence_for(text, source_lang, target_lang, |word| {
                self.translate_token(word, source_lang, target_lang)
                    .unwrap_or_default()
            })
    }
}
