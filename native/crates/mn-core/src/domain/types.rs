use serde::{Deserialize, Serialize};

pub const SAMPLE_RATE: usize = 16_000;
pub const BLOCK_SIZE: usize = 1024;
pub const LOCAL_SELF_ID: &str = "local_self";
pub const LOCAL_SELF_COLOR: &str = "#10b981";
pub const SPEAKER_COLORS: &[&str] = &[
    "#38bdf8",
    "#a78bfa",
    "#f472b6",
    "#fb923c",
    "#facc15",
    "#2dd4bf",
    "#f87171",
    "#818cf8",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelRole {
    Mixed,
    Mic,
    Loopback,
}

impl ChannelRole {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Mixed => "mixed",
            Self::Mic => "mic",
            Self::Loopback => "loopback",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AudioDeviceDescriptor {
    pub id: String,
    pub name: String,
    pub is_default: bool,
    pub is_loopback: bool,
    pub is_system_capture: bool,
}

#[derive(Debug, Clone)]
pub struct AudioSlice {
    pub speech_start: usize,
    pub audio_start: usize,
    pub speech_end: usize,
    pub samples: Vec<f32>,
    pub r#final: bool,
    pub continued: bool,
    pub channel_role: ChannelRole,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SpokenWord {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GlossEntry {
    pub en: String,
    pub id: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TranslationStatus {
    Pending,
    Ready,
    Unavailable,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerSource {
    Unknown,
    Mic,
    Voice,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpeakerConfidence {
    None,
    Low,
    Medium,
    High,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptionItem {
    pub id: u64,
    pub timestamp: String,
    pub relative_time: String,
    pub duration: f64,
    pub english: String,
    pub indonesian: String,
    pub words: Option<Vec<GlossEntry>>,
    pub source_lang: String,
    pub target_lang: String,
    pub revision: u64,
    pub translation_status: TranslationStatus,
    pub epoch: u64,
    pub speaker_id: Option<String>,
    pub speaker_label: Option<String>,
    pub speaker_color: Option<String>,
    pub speaker_source: SpeakerSource,
    pub speaker_confidence: SpeakerConfidence,
    #[serde(default)]
    pub start_ms: i64,
    #[serde(default)]
    pub end_ms: i64,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LanguagePair {
    pub source: String,
    pub target: String,
    pub revision: u64,
}

impl Default for LanguagePair {
    fn default() -> Self {
        Self {
            source: "en".to_string(),
            target: "id".to_string(),
            revision: 0,
        }
    }
}

pub fn normalize_language_code(code: &str) -> String {
    match code.trim().to_ascii_lowercase().as_str() {
        "en" | "english" | "en-us" => "en".to_string(),
        "id" | "indonesian" | "indonesia" | "id-id" => "id".to_string(),
        "ja" | "japanese" => "ja".to_string(),
        "zh" | "zh-cn" | "chinese" => "zh-CN".to_string(),
        "es" | "spanish" => "es".to_string(),
        "fr" | "french" => "fr".to_string(),
        "de" | "german" => "de".to_string(),
        "ko" | "korean" => "ko".to_string(),
        "ar" | "arabic" => "ar".to_string(),
        other => other.to_string(),
    }
}

pub fn language_display_name(code: &str) -> &'static str {
    match code {
        "en" => "English",
        "id" => "Indonesia",
        "ja" => "Japanese",
        "zh-CN" => "Chinese",
        "es" => "Spanish",
        "fr" => "French",
        "de" => "German",
        "ko" => "Korean",
        "ar" => "Arabic",
        _ => "Unknown",
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SpeakerSummary {
    pub id: String,
    pub label: String,
    pub color: String,
    pub count: usize,
    pub locked: bool,
    pub source: SpeakerSource,
}

#[derive(Debug, Clone)]
pub enum PipelineEvent {
    /// Captions after this event belong to `session_id`. Travels in the same queue as the captions
    /// so late events of a previous session are never attributed to the next one.
    SessionStarted { session_id: String },
    CaptionPartial(CaptionItem),
    CaptionAdded(CaptionItem),
    CaptionUpdated(CaptionItem),
    AudioLevel { role: ChannelRole, rms: f32 },
    SpeakersUpdated { epoch: u64, speakers: Vec<SpeakerSummary> },
    Cleared { epoch: u64 },
    LanguagesChanged(LanguagePair),
    GlossaryCached(Vec<(String, String, String, String)>),
}
