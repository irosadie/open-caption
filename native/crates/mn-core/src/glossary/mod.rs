use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use parking_lot::RwLock;

use crate::domain::GlossEntry;

const MAX_CACHE_ENTRIES: usize = 4000;
const EVICT_FRACTION_DIVISOR: usize = 4;

/// Longer phrases MUST appear before shorter prefixes with the same starting words.
const PHRASES_EN_ID: &[(&[&str], &str)] = &[
    (&["by", "the", "way"], "ngomong-ngomong"),
    (&["good", "morning"], "selamat pagi"),
    (&["good", "afternoon"], "selamat siang"),
    (&["good", "evening"], "selamat malam"),
    (&["good", "night"], "selamat malam"),
    (&["thank", "you"], "terima kasih"),
    (&["follow", "up"], "tindak lanjuti"),
    (&["action", "items"], "daftar tindak lanjut"),
    (&["action", "item"], "tindak lanjut"),
    (&["next", "steps"], "langkah berikutnya"),
    (&["next", "step"], "langkah berikutnya"),
    (&["next", "week"], "minggu depan"),
    (&["last", "week"], "minggu lalu"),
    (&["this", "week"], "minggu ini"),
    (&["right", "now"], "sekarang"),
    (&["so", "far"], "sejauh ini"),
    (&["make", "sure"], "pastikan"),
    (&["of", "course"], "tentu saja"),
    (&["at", "least"], "setidaknya"),
    (&["in", "progress"], "sedang berjalan"),
    (&["on", "track"], "sesuai jadwal"),
    (&["for", "example"], "misalnya"),
    (&["to", "discuss"], "membahas"),
    (&["to", "review"], "meninjau"),
    (&["to", "make"], "membuat"),
    (&["to", "check"], "memeriksa"),
    (&["to", "update"], "memperbarui"),
    (&["to", "confirm"], "mengonfirmasi"),
    (&["to", "share"], "membagikan"),
    (&["to", "finish"], "menyelesaikan"),
    (&["to", "start"], "memulai"),
    (&["to", "work"], "bekerja"),
    (&["to", "help"], "membantu"),
    (&["to", "build"], "membangun"),
    (&["to", "fix"], "memperbaiki"),
    (&["to", "test"], "menguji"),
    (&["to", "send"], "mengirim"),
];

const COMMON_EN_ID: &[(&str, &str)] = &[
    ("i", "saya"),
    ("we", "kita"),
    ("you", "kamu"),
    ("they", "mereka"),
    ("he", "dia"),
    ("she", "dia"),
    ("it", "itu"),
    ("my", "saya"),
    ("our", "kita"),
    ("your", "kamu"),
    ("their", "mereka"),
    ("this", "ini"),
    ("that", "itu"),
    ("these", "ini"),
    ("those", "itu"),
    ("hi", "hai"),
    ("hello", "halo"),
    ("yes", "ya"),
    ("no", "tidak"),
    ("not", "tidak"),
    ("please", "tolong"),
    ("thanks", "terima kasih"),
    ("everyone", "semuanya"),
    ("is", "adalah"),
    ("are", "adalah"),
    ("was", "adalah"),
    ("were", "adalah"),
    ("think", "pikir"),
    ("need", "perlu"),
    ("want", "ingin"),
    ("should", "sebaiknya"),
    ("will", "akan"),
    ("can", "bisa"),
    ("could", "bisa"),
    ("would", "akan"),
    ("must", "harus"),
    ("have", "punya"),
    ("has", "punya"),
    ("had", "punya"),
    ("let's", "ayo"),
    ("really", "sangat"),
    ("very", "sangat"),
    ("useful", "berguna"),
    ("idea", "ide"),
    ("project", "proyek"),
    ("team", "tim"),
    ("meeting", "rapat"),
    ("today", "hari ini"),
    ("tomorrow", "besok"),
    ("yesterday", "kemarin"),
    ("now", "sekarang"),
    ("later", "nanti"),
    ("soon", "segera"),
    ("before", "sebelum"),
    ("after", "setelah"),
    ("sprint", "sprint"),
    ("review", "tinjauan"),
    ("update", "pembaruan"),
    ("issue", "masalah"),
    ("problem", "masalah"),
    ("feature", "fitur"),
    ("release", "rilis"),
    ("deadline", "tenggat"),
    ("schedule", "jadwal"),
    ("plan", "rencana"),
    ("task", "tugas"),
    ("tasks", "tugas"),
    ("priority", "prioritas"),
    ("important", "penting"),
    ("design", "desain"),
    ("report", "laporan"),
    ("summary", "ringkasan"),
    ("question", "pertanyaan"),
    ("answer", "jawaban"),
    ("client", "klien"),
    ("user", "pengguna"),
    ("users", "pengguna"),
    ("agreed", "disepakati"),
    ("confirmed", "dikonfirmasi"),
    ("decided", "diputuskan"),
    ("approved", "disetujui"),
    ("done", "selesai"),
    ("ready", "siap"),
    ("good", "bagus"),
    ("great", "hebat"),
    ("new", "baru"),
    ("first", "pertama"),
    ("last", "terakhir"),
    ("next", "berikutnya"),
    ("more", "lebih"),
    ("also", "juga"),
    ("just", "hanya"),
    ("still", "masih"),
    ("already", "sudah"),
    ("here", "di sini"),
    ("there", "di sana"),
    ("and", "dan"),
    ("but", "tapi"),
    ("or", "atau"),
    ("because", "karena"),
    ("about", "tentang"),
    ("with", "dengan"),
    ("from", "dari"),
    ("for", "untuk"),
    ("what", "apa"),
    ("when", "kapan"),
    ("where", "di mana"),
    ("why", "mengapa"),
    ("how", "bagaimana"),
    ("who", "siapa"),
    ("discuss", "bahas"),
    ("check", "periksa"),
    ("share", "bagikan"),
    ("help", "bantu"),
    ("start", "mulai"),
    ("finish", "selesai"),
    ("work", "kerja"),
    ("working", "bekerja"),
    ("change", "ubah"),
    ("changes", "perubahan"),
    ("fix", "perbaiki"),
    ("fixed", "diperbaiki"),
    ("test", "uji"),
    ("testing", "pengujian"),
    ("build", "bangun"),
    ("deploy", "rilis"),
    ("launch", "luncurkan"),
    ("time", "waktu"),
    ("day", "hari"),
    ("week", "minggu"),
    ("month", "bulan"),
    ("year", "tahun"),
];

static COMMON_EN_ID_MAP: LazyLock<HashMap<&'static str, &'static str>> = LazyLock::new(|| {
    COMMON_EN_ID.iter().copied().collect()
});

static PHRASES_EN_ID_INDEX: LazyLock<HashMap<&'static str, Vec<(&'static [&'static str], &'static str)>>> =
    LazyLock::new(|| {
        let mut index: HashMap<&'static str, Vec<(&'static [&'static str], &'static str)>> =
            HashMap::new();
        for &(words, meaning) in PHRASES_EN_ID {
            if let Some(&first) = words.first() {
                index.entry(first).or_default().push((words, meaning));
            }
        }
        index
    });

const SUPPRESSED_FUNCTION_WORDS_EN: &[&str] = &["a", "an", "the"];

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TokenMiss {
    pub key: String,
    pub lookup_text: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SeededGloss {
    pub entries: Vec<GlossEntry>,
    pub misses: Vec<TokenMiss>,
}

#[derive(Default)]
struct GlossaryCacheState {
    /// Small list of `(source_lang, target_lang, token_key -> (translation, clock))`
    /// allowing zero-allocation lookup by `&str` language pair & token key.
    pairs: Vec<(String, String, HashMap<String, (String, u64)>)>,
    total_entries: usize,
    clock: u64,
}

impl GlossaryCacheState {
    fn find_pair(&self, source_lang: &str, target_lang: &str) -> Option<&HashMap<String, (String, u64)>> {
        self.pairs
            .iter()
            .find(|(s, t, _)| s == source_lang && t == target_lang)
            .map(|(_, _, map)| map)
    }

    fn insert_one(&mut self, source_lang: &str, target_lang: &str, key: &str, value: String) {
        let trimmed = value.trim();
        if key.is_empty() || trimmed.is_empty() {
            return;
        }
        if self.total_entries >= MAX_CACHE_ENTRIES {
            self.evict_oldest_fraction();
        }
        self.clock = self.clock.wrapping_add(1);
        let stamp = self.clock;
        let map = if let Some((_, _, m)) = self
            .pairs
            .iter_mut()
            .find(|(s, t, _)| s == source_lang && t == target_lang)
        {
            m
        } else {
            self.pairs
                .push((source_lang.to_string(), target_lang.to_string(), HashMap::new()));
            &mut self.pairs.last_mut().unwrap().2
        };

        let is_new = !map.contains_key(key);
        map.insert(key.to_string(), (trimmed.to_string(), stamp));
        if is_new {
            self.total_entries += 1;
        }
    }

    /// Evict the oldest 25% of entries rather than clearing the entire cache.
    fn evict_oldest_fraction(&mut self) {
        let to_evict = (self.total_entries / EVICT_FRACTION_DIVISOR).max(1);
        let mut stamps: Vec<u64> = Vec::with_capacity(self.total_entries);
        for (_, _, map) in &self.pairs {
            for (_, stamp) in map.values() {
                stamps.push(*stamp);
            }
        }
        if stamps.len() <= to_evict {
            self.pairs.clear();
            self.total_entries = 0;
            return;
        }
        stamps.select_nth_unstable(to_evict);
        let cutoff = stamps[to_evict];
        let mut remaining = 0usize;
        for (_, _, map) in &mut self.pairs {
            map.retain(|_, (_, stamp)| *stamp > cutoff);
            remaining += map.len();
        }
        self.total_entries = remaining;
    }
}

pub struct WordGlossary {
    source_lang: String,
    target_lang: String,
    cache: RwLock<GlossaryCacheState>,
}

impl Default for WordGlossary {
    fn default() -> Self {
        Self::new("en", "id")
    }
}

impl WordGlossary {
    pub fn new(source_lang: &str, target_lang: &str) -> Self {
        Self {
            source_lang: source_lang.to_string(),
            target_lang: target_lang.to_string(),
            cache: RwLock::new(GlossaryCacheState::default()),
        }
    }

    pub fn set_languages(&mut self, source_lang: &str, target_lang: &str) {
        self.source_lang = source_lang.to_string();
        self.target_lang = target_lang.to_string();
    }

    pub fn clean_token(raw: &str) -> String {
        raw.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'' && c != '-')
            .to_ascii_lowercase()
    }

    pub fn normalized_entry_key(raw: &str) -> String {
        raw.split_whitespace()
            .map(Self::clean_token)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join(" ")
    }

    pub fn is_suppressed_function_word(source_lang: &str, key: &str) -> bool {
        source_lang == "en" && SUPPRESSED_FUNCTION_WORDS_EN.contains(&key)
    }

    pub fn should_skip_lookup(source_lang: &str, key: &str) -> bool {
        key.is_empty()
            || key.chars().all(|c| c.is_ascii_digit())
            || Self::is_suppressed_function_word(source_lang, key)
    }

    pub fn get_cached(&self, source_lang: &str, target_lang: &str, key: &str) -> Option<String> {
        let guard = self.cache.read();
        guard
            .find_pair(source_lang, target_lang)
            .and_then(|map| map.get(key))
            .map(|(val, _)| val.clone())
    }

    pub fn insert_cache(&self, source_lang: &str, target_lang: &str, key: &str, value: String) {
        let trimmed = value.trim();
        if key.is_empty() || trimmed.is_empty() {
            return;
        }
        let mut guard = self.cache.write();
        guard.insert_one(source_lang, target_lang, key, trimmed.to_string());
    }

    /// Insert multiple resolved `(key, translation)` pairs under a single write lock.
    pub fn insert_cache_batch(
        &self,
        source_lang: &str,
        target_lang: &str,
        entries: &[(String, String)],
    ) {
        if entries.is_empty() {
            return;
        }
        let mut guard = self.cache.write();
        for (key, value) in entries {
            guard.insert_one(source_lang, target_lang, key, value.clone());
        }
    }

    /// Hydrate the in-memory glossary cache from persisted `(source_lang, target_lang, key, value)` rows.
    pub fn seed_cache_entries(&self, entries: &[(String, String, String, String)]) {
        if entries.is_empty() {
            return;
        }
        let mut guard = self.cache.write();
        for (src, tgt, key, value) in entries {
            guard.insert_one(src, tgt, key, value.clone());
        }
    }

    /// Patches all entries whose normalized source key matches `key`.
    /// Returns `true` if at least one entry changed.
    pub fn patch_token(entries: &mut [GlossEntry], key: &str, translation: &str) -> bool {
        let trimmed = translation.trim();
        if key.is_empty() || trimmed.is_empty() {
            return false;
        }
        let mut changed = false;
        for entry in entries.iter_mut() {
            if Self::normalized_entry_key(&entry.en) == key && entry.id != trimmed {
                entry.id = trimmed.to_string();
                changed = true;
            }
        }
        changed
    }

    /// Synchronously tokenizes `text` with phrase grouping and seeds any matches
    /// from the local lexicon or shared cache. Uncached lookup-eligible tokens are
    /// emitted with `id: ""` and returned in `misses` (deduplicated in encounter order).
    pub fn tokenize_and_seed(
        &self,
        text: &str,
        source_lang: &str,
        target_lang: &str,
    ) -> SeededGloss {
        if source_lang == target_lang {
            return SeededGloss {
                entries: Vec::new(),
                misses: Vec::new(),
            };
        }
        let tokens: Vec<&str> = text.split_whitespace().collect();
        if tokens.is_empty() {
            return SeededGloss {
                entries: Vec::new(),
                misses: Vec::new(),
            };
        }

        let cleaned: Vec<String> = tokens.iter().map(|t| Self::clean_token(t)).collect();
        let mut entries = Vec::with_capacity(tokens.len());
        let mut misses = Vec::new();
        let mut seen_misses = HashSet::new();
        let mut idx = 0usize;

        let is_en_id = source_lang == "en" && target_lang == "id";
        let cache_guard = self.cache.read();
        let pair_cache = cache_guard.find_pair(source_lang, target_lang);

        while idx < tokens.len() {
            let mut matched_phrase = None;
            if is_en_id
                && let Some(candidates) = PHRASES_EN_ID_INDEX.get(cleaned[idx].as_str())
            {
                for &(phrase_words, meaning) in candidates {
                    let plen = phrase_words.len();
                    if idx + plen <= cleaned.len()
                        && cleaned[idx..idx + plen]
                            .iter()
                            .zip(phrase_words.iter())
                            .all(|(a, b)| a == b)
                    {
                        matched_phrase = Some((plen, meaning));
                        break;
                    }
                }
            }

            if let Some((plen, meaning)) = matched_phrase {
                entries.push(GlossEntry {
                    en: tokens[idx..idx + plen].join(" "),
                    id: meaning.to_string(),
                });
                idx += plen;
                continue;
            }

            let raw = tokens[idx];
            let key = &cleaned[idx];
            let mut gloss = String::new();

            if !Self::should_skip_lookup(source_lang, key) {
                if let Some((cached, _)) = pair_cache.and_then(|map| map.get(key.as_str())) {
                    gloss = cached.clone();
                } else {
                    if is_en_id
                        && let Some(&val) = COMMON_EN_ID_MAP.get(key.as_str())
                    {
                        gloss = val.to_string();
                    }
                    if gloss.is_empty() && seen_misses.insert(key.clone()) {
                        misses.push(TokenMiss {
                            key: key.clone(),
                            lookup_text: key.clone(),
                        });
                    }
                }
            }

            entries.push(GlossEntry {
                en: raw.to_string(),
                id: gloss,
            });
            idx += 1;
        }

        SeededGloss { entries, misses }
    }

    pub fn gloss_sentence<F>(&self, text: &str, mut lookup: F) -> Vec<GlossEntry>
    where
        F: FnMut(&str) -> String,
    {
        self.gloss_sentence_for(text, &self.source_lang, &self.target_lang, &mut lookup)
    }

    pub fn gloss_sentence_for<F>(
        &self,
        text: &str,
        source_lang: &str,
        target_lang: &str,
        mut lookup: F,
    ) -> Vec<GlossEntry>
    where
        F: FnMut(&str) -> String,
    {
        let mut seeded = self.tokenize_and_seed(text, source_lang, target_lang);
        for miss in seeded.misses {
            let resolved = lookup(&miss.lookup_text).trim().to_string();
            if !resolved.is_empty() {
                self.insert_cache(source_lang, target_lang, &miss.key, resolved.clone());
                Self::patch_token(&mut seeded.entries, &miss.key, &resolved);
            }
        }
        seeded.entries
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokenize_and_seed_groups_phrases_and_suppresses_articles() {
        let glossary = WordGlossary::default();
        let seeded = glossary.tokenize_and_seed("We need to discuss the architecture today.", "en", "id");

        assert_eq!(
            seeded.entries,
            vec![
                GlossEntry { en: "We".into(), id: "kita".into() },
                GlossEntry { en: "need".into(), id: "perlu".into() },
                GlossEntry { en: "to discuss".into(), id: "membahas".into() },
                GlossEntry { en: "the".into(), id: "".into() },
                GlossEntry { en: "architecture".into(), id: "".into() },
                GlossEntry { en: "today.".into(), id: "hari ini".into() },
            ]
        );
        assert_eq!(
            seeded.misses,
            vec![TokenMiss {
                key: "architecture".into(),
                lookup_text: "architecture".into(),
            }]
        );
    }

    #[test]
    fn shared_cache_hits_and_isolates_language_pairs() {
        let glossary = WordGlossary::default();
        glossary.insert_cache("en", "id", "benchmark", "tolok ukur".into());
        glossary.insert_cache("en", "ja", "benchmark", "ベンチマーク".into());

        let id_seeded = glossary.tokenize_and_seed("benchmark a benchmark", "en", "id");
        assert!(id_seeded.misses.is_empty());
        assert_eq!(id_seeded.entries[0].id, "tolok ukur");
        assert_eq!(id_seeded.entries[1].id, "");
        assert_eq!(id_seeded.entries[2].id, "tolok ukur");

        let ja_seeded = glossary.tokenize_and_seed("benchmark", "en", "ja");
        assert!(ja_seeded.misses.is_empty());
        assert_eq!(ja_seeded.entries[0].id, "ベンチマーク");

        let same_lang = glossary.tokenize_and_seed("benchmark", "en", "en");
        assert!(same_lang.entries.is_empty());
        assert!(same_lang.misses.is_empty());
    }

    #[test]
    fn patch_token_updates_all_matching_occurrences() {
        let mut entries = vec![
            GlossEntry { en: "latency".into(), id: "".into() },
            GlossEntry { en: "and".into(), id: "dan".into() },
            GlossEntry { en: "Latency.".into(), id: "".into() },
        ];
        assert!(WordGlossary::patch_token(&mut entries, "latency", "latensi"));
        assert_eq!(entries[0].id, "latensi");
        assert_eq!(entries[2].id, "latensi");
        assert!(!WordGlossary::patch_token(&mut entries, "latency", "latensi"));
    }

    #[test]
    fn seed_and_partial_eviction_keep_recent_entries() {
        let glossary = WordGlossary::default();
        glossary.seed_cache_entries(&[
            ("en".into(), "id".into(), "throughput".into(), "kapasitas".into()),
            ("en".into(), "id".into(), "shard".into(), "pecahan".into()),
        ]);
        assert_eq!(
            glossary.get_cached("en", "id", "throughput").as_deref(),
            Some("kapasitas")
        );

        let batch: Vec<(String, String)> = (0..MAX_CACHE_ENTRIES)
            .map(|i| (format!("word{i}"), format!("kata{i}")))
            .collect();
        glossary.insert_cache_batch("en", "id", &batch);
        glossary.insert_cache("en", "id", "newest_word", "kata_terbaru".into());

        assert_eq!(
            glossary.get_cached("en", "id", "newest_word").as_deref(),
            Some("kata_terbaru")
        );
        // Oldest seeded entries should have been evicted while recent ones remain
        assert!(glossary.get_cached("en", "id", "throughput").is_none());
        assert!(
            glossary
                .get_cached("en", "id", &format!("word{}", MAX_CACHE_ENTRIES - 1))
                .is_some()
        );
    }
}
