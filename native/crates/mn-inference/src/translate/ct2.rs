#[cfg(feature = "ct2-translate")]
use std::collections::HashMap;
#[cfg(feature = "ct2-translate")]
use std::path::Path;
#[cfg(feature = "ct2-translate")]
use std::sync::atomic::{AtomicUsize, Ordering};
#[cfg(feature = "ct2-translate")]
use std::time::Duration;

#[cfg(feature = "ct2-translate")]
use anyhow::{Context, Result};
#[cfg(feature = "ct2-translate")]
use ct2rs::{ComputeType, Config, Device, TranslationOptions, Translator};
#[cfg(feature = "ct2-translate")]
use mn_core::domain::GlossEntry;
#[cfg(feature = "ct2-translate")]
use mn_core::glossary::WordGlossary;
#[cfg(feature = "ct2-translate")]
use mn_core::ports::TranslatorPort;
#[cfg(feature = "ct2-translate")]
use parking_lot::{Mutex, RwLock};

#[cfg(feature = "ct2-translate")]
use crate::translate::OnlineTranslator;

#[cfg(feature = "ct2-translate")]
const CT2_SENTENCE_CACHE_MAX: usize = 1024;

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
enum Ct2Backend {
    Auto(Translator<ct2rs::tokenizers::auto::Tokenizer>),
    M2m100(Translator<ct2rs::tokenizers::sentencepiece::Tokenizer>),
}

#[cfg(feature = "ct2-translate")]
pub struct Ct2Translator {
    model_id: String,
    inner: Mutex<Ct2Backend>,
    sentence_waiting: AtomicUsize,
    sentence_cache: RwLock<HashMap<(String, String, String), String>>,
    glossary: WordGlossary,
    online_fallback: Option<OnlineTranslator>,
}

#[cfg(feature = "ct2-translate")]
impl Ct2Translator {
    pub fn load(model_dir: &Path, model_id: impl Into<String>) -> Result<Self> {
        let model_id = model_id.into();
        let mut cfg = Config::default();
        cfg.device = Device::CPU;
        // opus-mt is stored as float: int8 halves its latency and uses less memory.
        cfg.compute_type = ComputeType::INT8;

        let spm_bpe = model_dir.join("sentencepiece.bpe.model");
        let backend = if spm_bpe.is_file() {
            let tok = ct2rs::tokenizers::sentencepiece::Tokenizer::from_file(&spm_bpe, &spm_bpe)
                .with_context(|| {
                    format!(
                        "Failed to load SentencePiece BPE tokenizer from {}",
                        spm_bpe.display()
                    )
                })?;
            let translator = Translator::with_tokenizer(model_dir, tok, &cfg).with_context(|| {
                format!(
                    "Failed to load M2M100 CTranslate2 model from {}",
                    model_dir.display()
                )
            })?;
            Ct2Backend::M2m100(translator)
        } else {
            let translator = Translator::new(model_dir, &cfg).with_context(|| {
                format!(
                    "Failed to load CTranslate2 model from {}",
                    model_dir.display()
                )
            })?;
            Ct2Backend::Auto(translator)
        };

        Ok(Self {
            model_id,
            inner: Mutex::new(backend),
            sentence_waiting: AtomicUsize::new(0),
            sentence_cache: RwLock::new(HashMap::new()),
            glossary: WordGlossary::default(),
            online_fallback: OnlineTranslator::new().ok(),
        })
    }

    fn greedy_options() -> TranslationOptions<String, String> {
        TranslationOptions {
            beam_size: 1,
            ..Default::default()
        }
    }

    fn supports_pair(&self, source_lang: &str, target_lang: &str) -> bool {
        if self.model_id == "opus-mt-en-id" {
            matches!(source_lang, "en" | "auto") && target_lang == "id"
        } else {
            true
        }
    }

    fn m2m_lang_token(code: &str) -> String {
        let norm = match code {
            "auto" => "en",
            "zh-CN" | "zh" => "zh",
            other => other,
        };
        format!("__{norm}__")
    }

    fn translate_batch_internal(
        &self,
        texts: &[&str],
        source_lang: &str,
        target_lang: &str,
    ) -> Result<Vec<String>> {
        let opts = Self::greedy_options();
        let guard = self.inner.lock();
        let raw = match &*guard {
            Ct2Backend::Auto(translator) => translator.translate_batch(texts, &opts, None)?,
            Ct2Backend::M2m100(translator) => {
                let src_tok = Self::m2m_lang_token(source_lang);
                let tgt_tok = Self::m2m_lang_token(target_lang);
                let src_prefixes = vec![vec![src_tok]; texts.len()];
                let tgt_prefixes = vec![vec![tgt_tok]; texts.len()];
                translator.translate_batch_with_source_and_target_prefix(
                    texts,
                    &src_prefixes,
                    &tgt_prefixes,
                    &opts,
                    None,
                )?
            }
        };
        Ok(raw
            .into_iter()
            .map(|(s, _)| {
                let trimmed = s.trim();
                if let Some(rest) = trimmed.strip_prefix("__")
                    && let Some((_, after)) = rest.split_once("__")
                {
                    return after.trim().to_string();
                }
                trimmed.to_string()
            })
            .collect())
    }

    fn yield_to_sentences(&self) {
        let mut spins = 0u8;
        while self.sentence_waiting.load(Ordering::Acquire) > 0 && spins < 30 {
            std::thread::sleep(Duration::from_millis(2));
            spins += 1;
        }
    }

    fn translate_sentence_cached(
        &self,
        text: &str,
        source_lang: &str,
        target_lang: &str,
        is_partial: bool,
    ) -> Result<String> {
        let trimmed = text.trim();
        if trimmed.is_empty() || source_lang == target_lang {
            return Ok(trimmed.to_string());
        }
        if !self.supports_pair(source_lang, target_lang) {
            if let Some(online) = &self.online_fallback {
                return if is_partial {
                    online.translate_partial(trimmed, source_lang, target_lang)
                } else {
                    online.translate(trimmed, source_lang, target_lang)
                };
            }
            return Ok(String::new());
        }

        let key = (
            source_lang.to_string(),
            target_lang.to_string(),
            trimmed.to_string(),
        );
        if let Some(hit) = self.sentence_cache.read().get(&key).cloned() {
            return Ok(hit);
        }

        let _priority = SentenceWaitGuard::new(&self.sentence_waiting);
        let out = self
            .translate_batch_internal(&[trimmed], source_lang, target_lang)?
            .into_iter()
            .next()
            .unwrap_or_default();

        if !out.is_empty() {
            let mut cache = self.sentence_cache.write();
            if cache.len() >= CT2_SENTENCE_CACHE_MAX {
                cache.clear();
            }
            cache.insert(key, out.clone());
        }
        Ok(out)
    }
}

#[cfg(feature = "ct2-translate")]
impl TranslatorPort for Ct2Translator {
    fn provider_name(&self) -> &str {
        &self.model_id
    }

    fn translate(&self, text: &str, source_lang: &str, target_lang: &str) -> Result<String> {
        self.translate_sentence_cached(text, source_lang, target_lang, false)
    }

    fn translate_partial(
        &self,
        text: &str,
        source_lang: &str,
        target_lang: &str,
    ) -> Result<String> {
        self.translate_sentence_cached(text, source_lang, target_lang, true)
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
        if !self.supports_pair(source_lang, target_lang) {
            if let Some(online) = &self.online_fallback {
                return online.translate_token(trimmed, source_lang, target_lang);
            }
            return Ok(String::new());
        }
        if let Some(cached) = self.glossary.get_cached(source_lang, target_lang, trimmed) {
            return Ok(cached);
        }
        self.yield_to_sentences();
        let out = self
            .translate_batch_internal(&[trimmed], source_lang, target_lang)?
            .into_iter()
            .next()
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
        if !self.supports_pair(source_lang, target_lang) {
            if let Some(online) = &self.online_fallback {
                return online.translate_tokens_batch(tokens, source_lang, target_lang);
            }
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
        let translated = self.translate_batch_internal(&refs, source_lang, target_lang)?;

        let mut to_cache = Vec::with_capacity(uncached_order.len());
        for (tok, out) in uncached_order.into_iter().zip(translated) {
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
