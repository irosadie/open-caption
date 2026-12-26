use std::collections::HashMap;
use std::time::Duration;

use anyhow::Result;
use mn_core::domain::GlossEntry;
use mn_core::glossary::WordGlossary;
use mn_core::ports::TranslatorPort;
use parking_lot::RwLock;
use reqwest::blocking::Client;
use serde_json::Value;

const ONLINE_CACHE_MAX: usize = 2000;
const GOOGLE_FULL_TIMEOUT: Duration = Duration::from_millis(2500);
const GOOGLE_PARTIAL_TIMEOUT: Duration = Duration::from_millis(1500);
const TOKEN_BATCH_CHUNK: usize = 16;

#[derive(Default)]
struct TranslationCacheState {
    entries: HashMap<(String, String, String), (String, u64)>,
    clock: u64,
}

pub struct OnlineTranslator {
    sentence_client: Client,
    token_client: Client,
    cache: RwLock<TranslationCacheState>,
    glossary: WordGlossary,
}

impl OnlineTranslator {
    pub fn new() -> Result<Self> {
        let sentence_client = Client::builder()
            .timeout(GOOGLE_FULL_TIMEOUT)
            .connect_timeout(Duration::from_millis(1000))
            .tcp_nodelay(true)
            .pool_max_idle_per_host(6)
            .pool_idle_timeout(Duration::from_secs(90))
            .build()?;
        let token_client = Client::builder()
            .timeout(GOOGLE_FULL_TIMEOUT)
            .connect_timeout(Duration::from_millis(1000))
            .tcp_nodelay(true)
            .pool_max_idle_per_host(8)
            .pool_idle_timeout(Duration::from_secs(60))
            .build()?;
        Ok(Self {
            sentence_client,
            token_client,
            cache: RwLock::new(TranslationCacheState::default()),
            glossary: WordGlossary::default(),
        })
    }

    fn cache_get(&self, source: &str, target: &str, text: &str) -> Option<String> {
        let key = (source.to_string(), target.to_string(), text.to_string());
        self.cache.read().entries.get(&key).map(|(v, _)| v.clone())
    }

    fn cache_insert(&self, source: &str, target: &str, text: &str, translated: String) {
        let mut state = self.cache.write();
        if state.entries.len() >= ONLINE_CACHE_MAX {
            let remove_count = (ONLINE_CACHE_MAX / 4).max(1);
            let mut stamps: Vec<u64> = state.entries.values().map(|(_, s)| *s).collect();
            stamps.sort_unstable();
            if let Some(&cutoff) = stamps.get(remove_count.saturating_sub(1)) {
                state.entries.retain(|_, (_, s)| *s > cutoff);
            }
        }
        state.clock = state.clock.wrapping_add(1);
        let stamp = state.clock;
        state.entries.insert(
            (source.to_string(), target.to_string(), text.to_string()),
            (translated, stamp),
        );
    }

    fn google_lang(code: &str) -> &str {
        match code {
            "auto" => "auto",
            "zh-CN" | "zh" => "zh-CN",
            other => other,
        }
    }

    fn translate_google_gtx_with_client(
        client: &Client,
        text: &str,
        source: &str,
        target: &str,
        timeout: Duration,
    ) -> Option<String> {
        let resp = client
            .get("https://translate.googleapis.com/translate_a/single")
            .timeout(timeout)
            .query(&[
                ("client", "gtx"),
                ("sl", Self::google_lang(source)),
                ("tl", Self::google_lang(target)),
                ("dt", "t"),
                ("q", text),
            ])
            .send()
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let data: Value = resp.json().ok()?;
        let segments = data.get(0)?.as_array()?;
        let mut combined = String::new();
        for seg in segments {
            if let Some(part) = seg.get(0).and_then(|v| v.as_str()) {
                combined.push_str(part);
            }
        }
        let trimmed = combined.trim().to_string();
        if trimmed.is_empty() {
            None
        } else {
            Some(trimmed)
        }
    }

    fn translate_google_gtx(
        &self,
        text: &str,
        source: &str,
        target: &str,
        timeout: Duration,
    ) -> Option<String> {
        Self::translate_google_gtx_with_client(&self.sentence_client, text, source, target, timeout)
    }

    fn translate_google_gtx_token(
        &self,
        text: &str,
        source: &str,
        target: &str,
        timeout: Duration,
    ) -> Option<String> {
        Self::translate_google_gtx_with_client(&self.token_client, text, source, target, timeout)
    }

    fn mymemory_lang(code: &str) -> &str {
        match code {
            "en" => "en-US",
            "id" => "id-ID",
            "ja" => "ja-JP",
            "zh-CN" => "zh-CN",
            "es" => "es-ES",
            "fr" => "fr-FR",
            "de" => "de-DE",
            "ko" => "ko-KR",
            "ar" => "ar-SA",
            other => other,
        }
    }

    fn translate_mymemory(&self, text: &str, source: &str, target: &str) -> Option<String> {
        let pair = format!(
            "{}|{}",
            Self::mymemory_lang(source),
            Self::mymemory_lang(target)
        );
        let resp = self
            .sentence_client
            .get("https://api.mymemory.translated.net/get")
            .timeout(GOOGLE_FULL_TIMEOUT)
            .query(&[("langpair", pair.as_str()), ("q", text)])
            .send()
            .ok()?;
        if !resp.status().is_success() {
            return None;
        }
        let data: Value = resp.json().ok()?;
        let status_ok = data
            .get("responseStatus")
            .and_then(|v| v.as_i64().or_else(|| v.as_str()?.parse().ok()))
            == Some(200);
        if !status_ok {
            return None;
        }
        let translated = data
            .get("responseData")
            .and_then(|d| d.get("translatedText"))
            .and_then(|t| t.as_str())?
            .trim()
            .to_string();
        if translated.is_empty() || translated.to_ascii_uppercase().starts_with("MYMEMORY WARNING") {
            None
        } else {
            Some(translated)
        }
    }
}

fn parse_batch_lines(translated: &str, expected: usize) -> Option<Vec<String>> {
    if expected == 0 {
        return Some(Vec::new());
    }
    let lines: Vec<String> = translated
        .lines()
        .map(|line| line.trim().to_string())
        .filter(|line| !line.is_empty())
        .collect();
    if lines.len() == expected {
        Some(lines)
    } else {
        None
    }
}

impl TranslatorPort for OnlineTranslator {
    fn provider_name(&self) -> &str {
        "online"
    }

    fn translate(&self, text: &str, source_lang: &str, target_lang: &str) -> Result<String> {
        let trimmed = text.trim();
        if trimmed.is_empty() || source_lang == target_lang {
            return Ok(trimmed.to_string());
        }
        if let Some(hit) = self.cache_get(source_lang, target_lang, trimmed) {
            return Ok(hit);
        }

        let out = self
            .translate_google_gtx(trimmed, source_lang, target_lang, GOOGLE_FULL_TIMEOUT)
            .or_else(|| self.translate_mymemory(trimmed, source_lang, target_lang))
            .unwrap_or_default();
        if !out.is_empty() {
            self.cache_insert(source_lang, target_lang, trimmed, out.clone());
        }
        Ok(out)
    }

    fn translate_partial(
        &self,
        text: &str,
        source_lang: &str,
        target_lang: &str,
    ) -> Result<String> {
        let trimmed = text.trim();
        if trimmed.is_empty() || source_lang == target_lang {
            return Ok(trimmed.to_string());
        }
        if let Some(hit) = self.cache_get(source_lang, target_lang, trimmed) {
            return Ok(hit);
        }
        let out = self
            .translate_google_gtx(trimmed, source_lang, target_lang, GOOGLE_PARTIAL_TIMEOUT)
            .unwrap_or_default();
        if !out.is_empty() {
            self.cache_insert(source_lang, target_lang, trimmed, out.clone());
        }
        Ok(out)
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
        let out = self
            .translate_google_gtx_token(trimmed, source_lang, target_lang, GOOGLE_FULL_TIMEOUT)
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

        for chunk in uncached_order.chunks(TOKEN_BATCH_CHUNK) {
            let joined = chunk.join("\n");
            let Some(raw) = self.translate_google_gtx_token(
                &joined,
                source_lang,
                target_lang,
                GOOGLE_FULL_TIMEOUT,
            ) else {
                // Offline or rate limited: retrying token by token would only stall this worker
                // for up to `chunk.len()` more timeouts. Later captions will look them up again.
                break;
            };

            if let Some(lines) = parse_batch_lines(&raw, chunk.len()) {
                let mut to_cache = Vec::with_capacity(chunk.len());
                for (tok, translated) in chunk.iter().zip(lines) {
                    if !translated.is_empty() {
                        to_cache.push((tok.clone(), translated.clone()));
                        if let Some(idxs) = uncached_indices.get(tok) {
                            for &idx in idxs {
                                results[idx] = translated.clone();
                            }
                        }
                    }
                }
                if !to_cache.is_empty() {
                    self.glossary
                        .insert_cache_batch(source_lang, target_lang, &to_cache);
                }
            } else {
                for tok in chunk {
                    let translated = self
                        .translate_token(tok, source_lang, target_lang)
                        .unwrap_or_default();
                    if let Some(idxs) = uncached_indices.get(tok) {
                        for &idx in idxs {
                            results[idx] = translated.clone();
                        }
                    }
                }
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_batch_lines_matches_exact_count_and_rejects_mismatch() {
        let ok = parse_batch_lines("halo\nrapat\ntim\n", 3).expect("should match 3 lines");
        assert_eq!(ok, vec!["halo", "rapat", "tim"]);

        assert!(parse_batch_lines("halo\nrapat", 3).is_none());
        assert!(parse_batch_lines("halo\n\nrapat\nekstra", 2).is_none());
        assert_eq!(parse_batch_lines("", 0), Some(Vec::new()));
    }

    #[test]
    fn cache_evicts_oldest_quarter_instead_of_clearing_all() {
        let translator = OnlineTranslator::new().expect("client should build");
        for i in 0..ONLINE_CACHE_MAX {
            translator.cache_insert("en", "id", &format!("k{i}"), format!("v{i}"));
        }
        // Trigger one more insert to invoke partial eviction
        translator.cache_insert("en", "id", "k_new", "v_new".to_string());
        let len = translator.cache.read().entries.len();
        assert!(len >= (ONLINE_CACHE_MAX * 3) / 4);
        assert!(len < ONLINE_CACHE_MAX);
        assert_eq!(
            translator.cache_get("en", "id", "k_new").as_deref(),
            Some("v_new")
        );
        assert!(translator.cache_get("en", "id", "k0").is_none());
    }
}
