pub mod ct2;
pub mod online;

use std::path::Path;
use std::sync::Arc;

use anyhow::Result;
use mn_core::domain::GlossEntry;
use mn_core::glossary::WordGlossary;
use mn_core::ports::TranslatorPort;

#[cfg(feature = "ct2-translate")]
pub use ct2::Ct2Translator;
pub use online::OnlineTranslator;

pub fn create_translator(model_id: &str, model_dir: Option<&Path>) -> Arc<dyn TranslatorPort> {
    #[cfg(feature = "ct2-translate")]
    if model_id != "online"
        && let Some(dir) = model_dir
    {
        match Ct2Translator::load(dir, model_id) {
            Ok(ct2) => return Arc::new(ct2),
            Err(err) => {
                tracing::warn!("Fallback ke OnlineTranslator ({model_id}): {err}");
            }
        }
    }
    let _ = (model_id, model_dir);
    match OnlineTranslator::new() {
        Ok(online) => Arc::new(online),
        Err(err) => {
            tracing::warn!("Gagal menginisialisasi OnlineTranslator: {err}");
            Arc::new(OfflineGlossaryFallback::default())
        }
    }
}

#[derive(Default)]
struct OfflineGlossaryFallback {
    glossary: WordGlossary,
}

impl TranslatorPort for OfflineGlossaryFallback {
    fn provider_name(&self) -> &str {
        "glossary-fallback"
    }

    fn translate(&self, text: &str, _source_lang: &str, _target_lang: &str) -> Result<String> {
        Ok(text.to_string())
    }

    fn translate_token(
        &self,
        _token: &str,
        _source_lang: &str,
        _target_lang: &str,
    ) -> Result<String> {
        Ok(String::new())
    }

    fn gloss(&self, text: &str, source_lang: &str, target_lang: &str) -> Vec<GlossEntry> {
        self.glossary
            .gloss_sentence_for(text, source_lang, target_lang, |_| String::new())
    }
}
