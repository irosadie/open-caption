use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow};
use directories::ProjectDirs;
use hf_hub::HFClientSync;
use serde::{Deserialize, Serialize};

pub const PARAKEET_MODEL_ID: &str = "parakeet-tdt-0.6b-v3";
const PARAKEET_REPO_ID: &str = "istupakov/parakeet-tdt-0.6b-v3-onnx";
const PARAKEET_REVISION: &str = "8f23f0c03c8761650bdb5b40aaf3e40d2c15f1ce";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ModelKind {
    Speech,
    Translation,
    Speaker,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelCatalogEntry {
    pub id: String,
    pub kind: ModelKind,
    pub name: String,
    pub repo_id: Option<String>,
    pub filename: Option<String>,
    pub size_label: String,
    pub badge: String,
    pub description: String,
    pub builtin: bool,
    pub downloaded: bool,
    pub active: bool,
    #[serde(default)]
    pub custom: bool,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ActiveModelSelection {
    pub speech: String,
    pub translation: String,
    pub speaker: String,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
struct PersistedRegistryConfig {
    #[serde(default)]
    active: ActiveModelSelection,
    #[serde(default)]
    custom: Vec<ModelCatalogEntry>,
}

pub struct ModelRegistry {
    cache_dir: PathBuf,
    config_path: PathBuf,
    active: ActiveModelSelection,
    custom_models: Vec<ModelCatalogEntry>,
}

impl ModelRegistry {
    pub fn new() -> Result<Self> {
        let proj = ProjectDirs::from("dev", "meeting-note", "meeting-note")
            .ok_or_else(|| anyhow!("Could not determine user cache directory"))?;
        let cache_dir = proj.cache_dir().join("models");
        fs::create_dir_all(&cache_dir)?;
        let config_path = proj.config_dir().join("native_models.json");
        if let Some(parent) = config_path.parent() {
            fs::create_dir_all(parent)?;
        }

        let (active, custom_models) = if config_path.is_file() {
            let raw = fs::read_to_string(&config_path).unwrap_or_default();
            if let Ok(full) = serde_json::from_str::<PersistedRegistryConfig>(&raw)
                && !full.active.speech.is_empty()
            {
                (full.active, full.custom)
            } else if let Ok(legacy) = serde_json::from_str::<ActiveModelSelection>(&raw)
                && !legacy.speech.is_empty()
            {
                (legacy, Vec::new())
            } else {
                (Self::default_selection(), Vec::new())
            }
        } else {
            (Self::default_selection(), Vec::new())
        };

        Ok(Self {
            cache_dir,
            config_path,
            active,
            custom_models,
        })
    }

    fn default_selection() -> ActiveModelSelection {
        ActiveModelSelection {
            speech: "auto".to_string(),
            translation: "auto".to_string(),
            speaker: "auto".to_string(),
        }
    }

    fn save_config(&self) -> Result<()> {
        let payload = PersistedRegistryConfig {
            active: self.active.clone(),
            custom: self.custom_models.clone(),
        };
        let body = serde_json::to_string_pretty(&payload)?;
        fs::write(&self.config_path, body)?;
        Ok(())
    }

    pub fn active(&self) -> &ActiveModelSelection {
        &self.active
    }

    pub fn set_active(&mut self, kind: ModelKind, model_id: &str) -> Result<()> {
        match kind {
            ModelKind::Speech => self.set_active_models(Some(model_id), None, None),
            ModelKind::Translation => self.set_active_models(None, Some(model_id), None),
            ModelKind::Speaker => self.set_active_models(None, None, Some(model_id)),
        }
    }

    pub fn set_active_models(
        &mut self,
        speech: Option<&str>,
        translation: Option<&str>,
        speaker: Option<&str>,
    ) -> Result<()> {
        if speech.is_none() && translation.is_none() && speaker.is_none() {
            return Ok(());
        }

        let previous = self.active.clone();
        if let Some(model_id) = speech {
            self.active.speech = model_id.to_string();
        }
        if let Some(model_id) = translation {
            self.active.translation = model_id.to_string();
        }
        if let Some(model_id) = speaker {
            self.active.speaker = model_id.to_string();
        }

        if let Err(err) = self.save_config() {
            self.active = previous;
            return Err(err);
        }
        Ok(())
    }

    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    fn builtin_specs() -> Vec<ModelCatalogEntry> {
        vec![
            // === Speech Models (Whisper.cpp GGML + Metal) ===
            ModelCatalogEntry {
                id: "auto".to_string(),
                kind: ModelKind::Speech,
                name: "Otomatis (Rekomendasi)".to_string(),
                repo_id: None,
                filename: None,
                size_label: "Adaptif".to_string(),
                badge: "Rekomendasi".to_string(),
                description: "Memilih model Whisper GGML terbaik yang sudah terpasang secara otomatis."
                    .to_string(),
                builtin: true,
                downloaded: true,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: PARAKEET_MODEL_ID.to_string(),
                kind: ModelKind::Speech,
                name: "Parakeet TDT 0.6B v3 (ONNX INT8)".to_string(),
                repo_id: Some(PARAKEET_REPO_ID.to_string()),
                filename: Some("encoder-model.int8.onnx".to_string()),
                size_label: "~670 MB".to_string(),
                badge: "Lintas Platform · ONNX".to_string(),
                description: "Transkripsi lokal multibahasa bertimestamp menggunakan ONNX Runtime (INT8, tanpa Python)."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "whisper-large-v3-turbo".to_string(),
                kind: ModelKind::Speech,
                name: "Whisper Large v3 Turbo (Q5_0 GGML)".to_string(),
                repo_id: Some("ggerganov/whisper.cpp".to_string()),
                filename: Some("ggml-large-v3-turbo-q5_0.bin".to_string()),
                size_label: "~574 MB".to_string(),
                badge: "Rekomendasi Multibahasa".to_string(),
                description: "Akurasi tinggi & cepat dengan kuantisasi Q5_0 untuk Indonesia, Inggris, Jepang, Mandarin, dll."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "whisper-large-v3-turbo-f16".to_string(),
                kind: ModelKind::Speech,
                name: "Whisper Large v3 Turbo (F16 GGML)".to_string(),
                repo_id: Some("ggerganov/whisper.cpp".to_string()),
                filename: Some("ggml-large-v3-turbo.bin".to_string()),
                size_label: "~1.62 GB".to_string(),
                badge: "Kualitas Turbo Penuh".to_string(),
                description: "Versi full F16 dari Large v3 Turbo untuk akurasi maksimal di Apple Silicon Metal."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "whisper-large-v3".to_string(),
                kind: ModelKind::Speech,
                name: "Whisper Large v3 (Q5_0 GGML)".to_string(),
                repo_id: Some("ggerganov/whisper.cpp".to_string()),
                filename: Some("ggml-large-v3-q5_0.bin".to_string()),
                size_label: "~1.08 GB".to_string(),
                badge: "Akurasi Maksimal".to_string(),
                description: "Model Large v3 lengkap terkuantisasi Q5_0 untuk meeting kompleks multibahasa."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "whisper-medium".to_string(),
                kind: ModelKind::Speech,
                name: "Whisper Medium Multibahasa (GGML)".to_string(),
                repo_id: Some("ggerganov/whisper.cpp".to_string()),
                filename: Some("ggml-medium.bin".to_string()),
                size_label: "~1.53 GB".to_string(),
                badge: "Pro Multibahasa".to_string(),
                description: "Model Medium multibahasa klasik yang kuat untuk aksen beragam."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "whisper-medium.en".to_string(),
                kind: ModelKind::Speech,
                name: "Whisper Medium (English GGML)".to_string(),
                repo_id: Some("ggerganov/whisper.cpp".to_string()),
                filename: Some("ggml-medium.en.bin".to_string()),
                size_label: "~1.53 GB".to_string(),
                badge: "Pro EN".to_string(),
                description: "Whisper Medium khusus bahasa Inggris dengan akurasi tinggi."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "whisper-small".to_string(),
                kind: ModelKind::Speech,
                name: "Whisper Small Multibahasa (GGML)".to_string(),
                repo_id: Some("ggerganov/whisper.cpp".to_string()),
                filename: Some("ggml-small.bin".to_string()),
                size_label: "~488 MB".to_string(),
                badge: "Seimbang Multibahasa".to_string(),
                description: "Seimbang & responsif untuk bahasa Indonesia, Inggris, Jepang, Mandarin, Korea, dll."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "whisper-small.en".to_string(),
                kind: ModelKind::Speech,
                name: "Whisper Small (English GGML)".to_string(),
                repo_id: Some("ggerganov/whisper.cpp".to_string()),
                filename: Some("ggml-small.en.bin".to_string()),
                size_label: "~488 MB".to_string(),
                badge: "Akurat EN".to_string(),
                description: "Whisper Small khusus bahasa Inggris di Metal GPU / CPU."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "whisper-base".to_string(),
                kind: ModelKind::Speech,
                name: "Whisper Base Multibahasa (GGML)".to_string(),
                repo_id: Some("ggerganov/whisper.cpp".to_string()),
                filename: Some("ggml-base.bin".to_string()),
                size_label: "~148 MB".to_string(),
                badge: "Ringan Multibahasa".to_string(),
                description: "Model ringan dan hemat RAM untuk Indonesia, Inggris, dan multibahasa."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "whisper-base.en".to_string(),
                kind: ModelKind::Speech,
                name: "Whisper Base (English GGML)".to_string(),
                repo_id: Some("ggerganov/whisper.cpp".to_string()),
                filename: Some("ggml-base.en.bin".to_string()),
                size_label: "~148 MB".to_string(),
                badge: "Ringan EN".to_string(),
                description: "Model Whisper.cpp GGML cepat untuk bahasa Inggris."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "whisper-tiny".to_string(),
                kind: ModelKind::Speech,
                name: "Whisper Tiny Multibahasa (GGML)".to_string(),
                repo_id: Some("ggerganov/whisper.cpp".to_string()),
                filename: Some("ggml-tiny.bin".to_string()),
                size_label: "~75 MB".to_string(),
                badge: "Ultra Ringan".to_string(),
                description: "Ukuran paling kecil & startup instan untuk pengujian multibahasa."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "whisper-tiny.en".to_string(),
                kind: ModelKind::Speech,
                name: "Whisper Tiny (English GGML)".to_string(),
                repo_id: Some("ggerganov/whisper.cpp".to_string()),
                filename: Some("ggml-tiny.en.bin".to_string()),
                size_label: "~75 MB".to_string(),
                badge: "Ultra Ringan EN".to_string(),
                description: "Ukuran terkecil (~75 MB) khusus bahasa Inggris."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            // === Translation Models ===
            ModelCatalogEntry {
                id: "auto".to_string(),
                kind: ModelKind::Translation,
                name: "Otomatis (Rekomendasi)".to_string(),
                repo_id: None,
                filename: None,
                size_label: "Adaptif".to_string(),
                badge: "Rekomendasi".to_string(),
                description: "Gunakan model offline CT2 bila terpasang (jika fitur ct2-translate aktif), lalu fallback Online + Glossary."
                    .to_string(),
                builtin: true,
                downloaded: true,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "online".to_string(),
                kind: ModelKind::Translation,
                name: "Terjemahan Online (Google + MyMemory)".to_string(),
                repo_id: None,
                filename: None,
                size_label: "0 MB".to_string(),
                badge: "Siap Pakai".to_string(),
                description: "Terjemahan cepat multi-bahasa + glosarium lokal tanpa unduhan tambahan."
                    .to_string(),
                builtin: true,
                downloaded: true,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "opus-mt-en-id".to_string(),
                kind: ModelKind::Translation,
                name: "OPUS-MT (EN -> ID Offline CTranslate2)".to_string(),
                repo_id: Some("Sams200/opus-mt-en-id".to_string()),
                filename: Some("model.bin".to_string()),
                size_label: "~75 MB".to_string(),
                badge: "Offline EN->ID".to_string(),
                description: "Penerjemah offline Inggris ke Indonesia (membutuhkan build fitur ct2-translate)."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "m2m100-418m".to_string(),
                kind: ModelKind::Translation,
                name: "M2M100 418M (Multibahasa Offline)".to_string(),
                repo_id: Some("gn64/M2M100_418M_CTranslate2".to_string()),
                filename: Some("model.bin".to_string()),
                size_label: "~420 MB".to_string(),
                badge: "Offline 100 Bahasa".to_string(),
                description: "Terjemahan offline antar 100 bahasa (membutuhkan build fitur ct2-translate)."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            // === Speaker Diarization Models (ONNX) ===
            ModelCatalogEntry {
                id: "auto".to_string(),
                kind: ModelKind::Speaker,
                name: "Otomatis (Rekomendasi)".to_string(),
                repo_id: None,
                filename: None,
                size_label: "Adaptif".to_string(),
                badge: "Rekomendasi".to_string(),
                description: "Gunakan model speaker ONNX lokal jika terpasang untuk membedakan Speaker 1, Speaker 2, dst."
                    .to_string(),
                builtin: true,
                downloaded: true,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "wespeaker-campplus".to_string(),
                kind: ModelKind::Speaker,
                name: "WeSpeaker CAM++ (ONNX)".to_string(),
                repo_id: Some("Wespeaker/wespeaker-voxceleb-campplus".to_string()),
                filename: Some("voxceleb_CAM++.onnx".to_string()),
                size_label: "~28 MB".to_string(),
                badge: "Rekomendasi Akurat".to_string(),
                description: "Ekstraktor sidik suara 512-dim cepat berbasis ONNX Runtime."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "wespeaker-resnet34".to_string(),
                kind: ModelKind::Speaker,
                name: "WeSpeaker ResNet34-LM (ONNX)".to_string(),
                repo_id: Some("Wespeaker/wespeaker-voxceleb-resnet34-LM".to_string()),
                filename: Some("voxceleb_resnet34_LM.onnx".to_string()),
                size_label: "~26 MB".to_string(),
                badge: "Akurat".to_string(),
                description: "Model speaker embedding ResNet34-LM dengan pemisahan suara stabil."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "wespeaker-resnet34-plain".to_string(),
                kind: ModelKind::Speaker,
                name: "WeSpeaker ResNet34 (ONNX)".to_string(),
                repo_id: Some("Wespeaker/wespeaker-voxceleb-resnet34".to_string()),
                filename: Some("voxceleb_resnet34.onnx".to_string()),
                size_label: "~25 MB".to_string(),
                badge: "Ringan".to_string(),
                description: "Model ResNet34 ringan untuk klastering pembicara offline."
                    .to_string(),
                builtin: false,
                downloaded: false,
                active: false,
                custom: false,
            },
            ModelCatalogEntry {
                id: "off".to_string(),
                kind: ModelKind::Speaker,
                name: "Nonaktif (Dual-Mic saja)".to_string(),
                repo_id: None,
                filename: None,
                size_label: "0 MB".to_string(),
                badge: "Hemat CPU".to_string(),
                description: "Memisahkan pembicara hanya dari kanal Mic ('Saya') vs Loopback ('Lawan Bicara')."
                    .to_string(),
                builtin: true,
                downloaded: true,
                active: false,
                custom: false,
            },
        ]
    }

    fn all_specs(&self) -> Vec<ModelCatalogEntry> {
        let mut all = Self::builtin_specs();
        all.extend(self.custom_models.iter().cloned());
        all
    }

    fn required_files(entry: &ModelCatalogEntry) -> Vec<String> {
        match entry.id.as_str() {
            PARAKEET_MODEL_ID => vec![
                "nemo128.onnx".to_string(),
                "encoder-model.int8.onnx".to_string(),
                "decoder_joint-model.int8.onnx".to_string(),
                "vocab.txt".to_string(),
            ],
            "opus-mt-en-id" => vec![
                "model.bin".to_string(),
                "config.json".to_string(),
                "source.spm".to_string(),
                "target.spm".to_string(),
                "shared_vocabulary.json".to_string(),
            ],
            "m2m100-418m" => vec![
                "model.bin".to_string(),
                "config.json".to_string(),
                "sentencepiece.bpe.model".to_string(),
                "shared_vocabulary.json".to_string(),
            ],
            _ => entry.filename.iter().cloned().collect(),
        }
    }

    pub fn local_file_path(&self, id: &str) -> Option<PathBuf> {
        let entry = self.all_specs().into_iter().find(|e| e.id == id)?;
        let filename = entry.filename.as_ref()?;
        let required_files = Self::required_files(&entry);
        let direct_dir = self.cache_dir.join(id);
        if required_files
            .iter()
            .all(|file| direct_dir.join(file).is_file())
        {
            return Some(direct_dir.join(filename));
        }

        // Also check shared HuggingFace cache (~/.cache/huggingface/hub/models--<org>--<repo>/snapshots/*/...).
        if let Some(repo) = entry.repo_id
            && let Some(home) = directories::BaseDirs::new().map(|b| b.home_dir().to_path_buf())
        {
            let hf_dir = home
                .join(".cache/huggingface/hub")
                .join(format!("models--{}", repo.replace('/', "--")))
                .join("snapshots");
            if let Ok(snaps) = fs::read_dir(hf_dir) {
                for snap in snaps.flatten() {
                    let snapshot_dir = snap.path();
                    if required_files
                        .iter()
                        .all(|file| snapshot_dir.join(file).is_file())
                    {
                        return Some(snapshot_dir.join(filename));
                    }
                }
            }
        }
        None
    }

    pub fn list_catalog(&self) -> Vec<ModelCatalogEntry> {
        self.all_specs()
            .into_iter()
            .map(|mut entry| {
                if !entry.builtin {
                    entry.downloaded = self.local_file_path(&entry.id).is_some();
                }
                entry.active = match entry.kind {
                    ModelKind::Speech => self.active.speech == entry.id,
                    ModelKind::Translation => self.active.translation == entry.id,
                    ModelKind::Speaker => self.active.speaker == entry.id,
                };
                entry
            })
            .collect()
    }

    pub fn resolve_speech_model(&self, choice: &str) -> Option<(String, PathBuf)> {
        if choice == "auto" {
            let priority = [
                "whisper-large-v3-turbo-f16",
                "whisper-large-v3-turbo",
                "whisper-large-v3",
                "whisper-medium",
                "whisper-small",
                "whisper-medium.en",
                "whisper-small.en",
                "whisper-base",
                "whisper-base.en",
                "whisper-tiny",
                "whisper-tiny.en",
            ];
            for cand in priority {
                if let Some(p) = self.local_file_path(cand) {
                    return Some((cand.to_string(), p));
                }
            }
            for custom in self
                .custom_models
                .iter()
                .filter(|c| c.kind == ModelKind::Speech)
            {
                if let Some(p) = self.local_file_path(&custom.id) {
                    return Some((custom.id.clone(), p));
                }
            }
            return None;
        }
        self.local_file_path(choice)
            .map(|p| (choice.to_string(), p))
    }

    pub fn resolve_translation_model(&self, choice: &str) -> (String, Option<PathBuf>) {
        if choice == "online" {
            return ("online".to_string(), None);
        }
        if choice == "auto" {
            for cand in ["opus-mt-en-id", "m2m100-418m"] {
                if let Some(p) = self.local_file_path(cand) {
                    return (cand.to_string(), Some(p));
                }
            }
            return ("online".to_string(), None);
        }
        (choice.to_string(), self.local_file_path(choice))
    }

    pub fn resolve_speaker_onnx(&self, choice: &str) -> Option<(String, PathBuf)> {
        if choice == "off" {
            return None;
        }
        if choice == "auto" {
            for cand in [
                "wespeaker-campplus",
                "wespeaker-resnet34",
                "wespeaker-resnet34-plain",
            ] {
                if let Some(p) = self.local_file_path(cand) {
                    return Some((cand.to_string(), p));
                }
            }
            for custom in self
                .custom_models
                .iter()
                .filter(|c| c.kind == ModelKind::Speaker)
            {
                if let Some(p) = self.local_file_path(&custom.id) {
                    return Some((custom.id.clone(), p));
                }
            }
            return None;
        }
        self.local_file_path(choice)
            .map(|p| (choice.to_string(), p))
    }

    pub fn add_custom_model(
        &mut self,
        kind: ModelKind,
        raw_repo: &str,
        raw_filename: &str,
    ) -> Result<ModelCatalogEntry> {
        let (repo_id, inferred_file) = normalize_repo_and_file(raw_repo)?;
        let filename = if raw_filename.trim().is_empty() {
            inferred_file.ok_or_else(|| {
                anyhow!("Isi nama file model (contoh: ggml-medium-q5_0.bin atau model.onnx)")
            })?
        } else {
            raw_filename.trim().to_string()
        };

        let slug = format!(
            "custom-{}-{}",
            repo_id.replace(['/', '.'], "-"),
            filename.replace(['/', '.'], "-")
        );

        let entry = ModelCatalogEntry {
            id: slug.clone(),
            kind,
            name: format!("{repo_id} ({filename})"),
            repo_id: Some(repo_id),
            filename: Some(filename),
            size_label: "Kustom".to_string(),
            badge: "HuggingFace Kustom".to_string(),
            description: "Model kustom yang ditambahkan pengguna dari HuggingFace Hub.".to_string(),
            builtin: false,
            downloaded: false,
            active: false,
            custom: true,
        };

        if let Some(existing) = self.custom_models.iter_mut().find(|c| c.id == slug) {
            *existing = entry.clone();
        } else {
            self.custom_models.push(entry.clone());
        }
        self.save_config()?;
        Ok(entry)
    }

    pub fn prepare_download(
        &self,
        id: &str,
    ) -> Result<(PathBuf, Option<(ModelCatalogEntry, PathBuf)>)> {
        if let Some(existing) = self.local_file_path(id) {
            return Ok((existing, None));
        }
        let entry = self
            .all_specs()
            .into_iter()
            .find(|e| e.id == id)
            .ok_or_else(|| anyhow!("Model tidak dikenal: {id}"))?;
        if entry.repo_id.is_none() || entry.filename.is_none() {
            return Err(anyhow!("Model builtin tidak perlu diunduh: {id}"));
        }
        let target_dir = self.cache_dir.join(id);
        Ok((target_dir.clone(), Some((entry, target_dir))))
    }

    pub fn download_entry(entry: &ModelCatalogEntry, target_dir: &Path) -> Result<PathBuf> {
        let repo_id = entry
            .repo_id
            .as_deref()
            .ok_or_else(|| anyhow!("Model builtin tidak perlu diunduh: {}", entry.id))?;
        let filename = entry
            .filename
            .as_deref()
            .ok_or_else(|| anyhow!("Nama file model tidak tersedia untuk {}", entry.id))?;
        let required_files = Self::required_files(entry);

        let (owner, name) = repo_id
            .split_once('/')
            .ok_or_else(|| anyhow!("Format repo_id tidak valid: {repo_id}"))?;
        fs::create_dir_all(target_dir)?;

        let client = HFClientSync::new()
            .map_err(|e| anyhow!("Gagal menginisialisasi klien HuggingFace Hub: {e}"))?;
        for file in required_files {
            let revision = (entry.id == PARAKEET_MODEL_ID).then(|| PARAKEET_REVISION.to_string());
            let downloaded_path = client
                .model(owner, name)
                .download_file()
                .filename(file.clone())
                .maybe_revision(revision)
                .local_dir(target_dir)
                .send()
                .with_context(|| format!("Gagal mengunduh {file} untuk {}", entry.id))?;

            let target_path = target_dir.join(&file);
            if downloaded_path != target_path && !target_path.exists() {
                if let Some(parent) = target_path.parent() {
                    fs::create_dir_all(parent)?;
                }
                fs::copy(&downloaded_path, &target_path)?;
            }
        }
        Ok(target_dir.join(filename))
    }

    pub fn download_model(&self, id: &str) -> Result<PathBuf> {
        let (path, pending) = self.prepare_download(id)?;
        match pending {
            None => Ok(path),
            Some((entry, target_dir)) => Self::download_entry(&entry, &target_dir),
        }
    }
}

fn normalize_repo_and_file(raw: &str) -> Result<(String, Option<String>)> {
    let mut val = raw.trim().to_string();
    if let Some(rest) = val.strip_prefix("https://huggingface.co/") {
        val = rest.to_string();
    } else if let Some(rest) = val.strip_prefix("http://huggingface.co/") {
        val = rest.to_string();
    }
    let trimmed = val.trim_matches('/');
    let parts: Vec<&str> = trimmed.split('/').collect();
    if parts.len() < 2 || parts[0].is_empty() || parts[1].is_empty() {
        return Err(anyhow!(
            "Format repo HuggingFace harus 'pemilik/nama-model' (contoh: ggerganov/whisper.cpp)"
        ));
    }
    let repo_id = format!("{}/{}", parts[0], parts[1]);
    let file_from_url = if parts.len() >= 5 && matches!(parts[2], "blob" | "resolve") {
        Some(parts[4..].join("/"))
    } else {
        None
    };
    Ok((repo_id, file_from_url))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_registry() -> (PathBuf, ModelRegistry) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let root = std::env::temp_dir().join(format!("mn-registry-test-{nanos}"));
        let cache_dir = root.join("models");
        let config_path = root.join("native_models.json");
        fs::create_dir_all(&cache_dir).unwrap();
        let registry = ModelRegistry {
            cache_dir,
            config_path,
            active: ModelRegistry::default_selection(),
            custom_models: Vec::new(),
        };
        (root, registry)
    }

    #[test]
    fn parakeet_catalog_requires_all_onnx_artifacts() {
        let (root, registry) = temp_registry();
        let entry = registry
            .list_catalog()
            .into_iter()
            .find(|e| e.id == PARAKEET_MODEL_ID)
            .expect("Parakeet catalog entry should exist");
        assert_eq!(entry.repo_id.as_deref(), Some(PARAKEET_REPO_ID));
        assert_eq!(entry.filename.as_deref(), Some("encoder-model.int8.onnx"));
        assert_eq!(
            ModelRegistry::required_files(&entry),
            vec![
                "nemo128.onnx",
                "encoder-model.int8.onnx",
                "decoder_joint-model.int8.onnx",
                "vocab.txt",
            ]
        );

        let parakeet_dir = registry.cache_dir().join(PARAKEET_MODEL_ID);
        fs::create_dir_all(&parakeet_dir).unwrap();
        // Legacy MLX files or partial ONNX files must not satisfy local_file_path.
        fs::write(parakeet_dir.join("config.json"), b"{}").unwrap();
        fs::write(parakeet_dir.join("model.safetensors"), b"mlx").unwrap();
        fs::write(parakeet_dir.join("encoder-model.int8.onnx"), b"enc").unwrap();
        assert!(registry.local_file_path(PARAKEET_MODEL_ID).is_none());
        let catalog_partial = registry
            .list_catalog()
            .into_iter()
            .find(|e| e.id == PARAKEET_MODEL_ID)
            .unwrap();
        assert!(!catalog_partial.downloaded);

        for file in ModelRegistry::required_files(&entry) {
            fs::write(parakeet_dir.join(file), b"onnx").unwrap();
        }
        let resolved = registry
            .local_file_path(PARAKEET_MODEL_ID)
            .expect("Complete ONNX cache should resolve");
        assert_eq!(resolved, parakeet_dir.join("encoder-model.int8.onnx"));
        let catalog_complete = registry
            .list_catalog()
            .into_iter()
            .find(|e| e.id == PARAKEET_MODEL_ID)
            .unwrap();
        assert!(catalog_complete.downloaded);

        let _ = fs::remove_dir_all(&root);
    }
}
