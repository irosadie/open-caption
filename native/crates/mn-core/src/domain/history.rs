use serde::{Deserialize, Serialize};

use super::{CaptionItem, ChannelRole};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum VttSubtitleMode {
    #[default]
    DualBilingual,
    SourceOnly,
    TargetOnly,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct VttExportOptions {
    pub mode: VttSubtitleMode,
    pub include_speaker: bool,
    pub title: Option<String>,
}

impl Default for VttExportOptions {
    fn default() -> Self {
        Self {
            mode: VttSubtitleMode::DualBilingual,
            include_speaker: true,
            title: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionRecord {
    pub id: String,
    pub title: String,
    pub started_at: i64,
    pub ended_at: Option<i64>,
    pub duration_ms: i64,
    pub source_lang: String,
    pub target_lang: String,
    pub audio_file_path: Option<String>,
    pub created_at: i64,
}

impl SessionRecord {
    pub fn new(id: impl Into<String>, title: impl Into<String>, source_lang: &str, target_lang: &str) -> Self {
        let now = chrono::Utc::now().timestamp_millis();
        Self {
            id: id.into(),
            title: title.into(),
            started_at: now,
            ended_at: None,
            duration_ms: 0,
            source_lang: source_lang.to_string(),
            target_lang: target_lang.to_string(),
            audio_file_path: None,
            created_at: now,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionSummary {
    pub id: String,
    pub title: String,
    pub started_at: i64,
    pub ended_at: Option<i64>,
    pub duration_ms: i64,
    pub source_lang: String,
    pub target_lang: String,
    pub audio_file_path: Option<String>,
    pub created_at: i64,
    pub segment_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TranscriptSegmentRecord {
    pub id: Option<i64>,
    pub session_id: String,
    pub segment_id: u64,
    pub speaker_id: Option<String>,
    pub speaker_label: Option<String>,
    pub speaker_color: Option<String>,
    pub channel: ChannelRole,
    pub start_ms: i64,
    pub end_ms: i64,
    pub duration_ms: i64,
    pub text: String,
    pub translation: Option<String>,
    pub revision: u64,
    pub created_at: i64,
}

impl TranscriptSegmentRecord {
    pub fn from_caption_item(session_id: &str, item: &CaptionItem, default_channel: ChannelRole) -> Self {
        let now = chrono::Utc::now().timestamp_millis();
        let (start_ms, end_ms, dur_ms) = if item.start_ms > 0 || item.end_ms > 0 {
            let dur = if item.end_ms >= item.start_ms {
                item.end_ms - item.start_ms
            } else {
                (item.duration * 1000.0).round() as i64
            };
            (item.start_ms, item.end_ms.max(item.start_ms + dur), dur)
        } else {
            let parsed_start = parse_relative_time_to_ms(&item.relative_time);
            let dur = (item.duration * 1000.0).max(0.0).round() as i64;
            let end = parsed_start + dur;
            (parsed_start, end, dur)
        };

        Self {
            id: None,
            session_id: session_id.to_string(),
            segment_id: item.id,
            speaker_id: item.speaker_id.clone(),
            speaker_label: item.speaker_label.clone(),
            speaker_color: item.speaker_color.clone(),
            channel: default_channel,
            start_ms,
            end_ms,
            duration_ms: dur_ms,
            text: item.english.clone(),
            translation: if item.indonesian.trim().is_empty() {
                None
            } else {
                Some(item.indonesian.clone())
            },
            revision: item.revision,
            created_at: now,
        }
    }
}

pub fn parse_relative_time_to_ms(rel: &str) -> i64 {
    let parts: Vec<&str> = rel.trim().split(':').collect();
    match parts.len() {
        2 => {
            // mm:ss
            let m: i64 = parts[0].parse().unwrap_or(0);
            let s: i64 = parts[1].parse().unwrap_or(0);
            (m * 60 + s) * 1000
        }
        3 => {
            // hh:mm:ss
            let h: i64 = parts[0].parse().unwrap_or(0);
            let m: i64 = parts[1].parse().unwrap_or(0);
            let s: i64 = parts[2].parse().unwrap_or(0);
            (h * 3600 + m * 60 + s) * 1000
        }
        _ => 0,
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SearchHit {
    pub session_id: String,
    pub session_title: String,
    pub segment_id: u64,
    pub speaker_label: Option<String>,
    pub start_ms: i64,
    pub end_ms: i64,
    pub text: String,
    pub translation: Option<String>,
    pub snippet: String,
    pub rank: f64,
}
