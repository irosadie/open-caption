use mn_core::domain::{TranscriptSegmentRecord, VttExportOptions, VttSubtitleMode};

/// Convert milliseconds into standard WebVTT timestamp format: `HH:MM:SS.mmm`.
pub fn format_vtt_timestamp(ms: i64) -> String {
    let ms_clamped = ms.max(0);
    let total_seconds = ms_clamped / 1000;
    let millis = ms_clamped % 1000;
    let hours = total_seconds / 3600;
    let minutes = (total_seconds % 3600) / 60;
    let seconds = total_seconds % 60;
    format!("{hours:02}:{minutes:02}:{seconds:02}.{millis:03}")
}

/// Generate a complete, valid WebVTT string from a session's segments.
pub fn generate_vtt(
    session_title: &str,
    segments: &[TranscriptSegmentRecord],
    options: &VttExportOptions,
) -> String {
    let mut out = String::new();
    out.push_str("WEBVTT\n");
    if let Some(ref title) = options.title {
        out.push_str(&format!("NOTE Title: {title}\n\n"));
    } else if !session_title.is_empty() {
        out.push_str(&format!("NOTE Session: {session_title}\n\n"));
    } else {
        out.push('\n');
    }

    for (idx, seg) in segments.iter().enumerate() {
        let text = seg.text.trim();
        let translation = seg.translation.as_deref().unwrap_or("").trim();
        if text.is_empty() && translation.is_empty() {
            continue;
        }

        let cue_id = idx + 1;
        let start_ts = format_vtt_timestamp(seg.start_ms);
        let end_ts = format_vtt_timestamp(seg.end_ms.max(seg.start_ms + 100));

        out.push_str(&format!("{cue_id}\n{start_ts} --> {end_ts}\n"));

        let speaker_tag = if options.include_speaker {
            if let Some(ref label) = seg.speaker_label {
                if !label.trim().is_empty() {
                    format!("<v {}>\n", label.trim())
                } else {
                    String::new()
                }
            } else {
                String::new()
            }
        } else {
            String::new()
        };

        match options.mode {
            VttSubtitleMode::SourceOnly => {
                out.push_str(&speaker_tag);
                out.push_str(text);
                out.push_str("\n\n");
            }
            VttSubtitleMode::TargetOnly => {
                out.push_str(&speaker_tag);
                let body = if !translation.is_empty() { translation } else { text };
                out.push_str(body);
                out.push_str("\n\n");
            }
            VttSubtitleMode::DualBilingual => {
                out.push_str(&speaker_tag);
                out.push_str(text);
                if !translation.is_empty() && translation != text {
                    out.push('\n');
                    out.push_str(translation);
                }
                out.push_str("\n\n");
            }
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use mn_core::domain::ChannelRole;

    use super::*;

    #[test]
    fn test_format_vtt_timestamp() {
        assert_eq!(format_vtt_timestamp(0), "00:00:00.000");
        assert_eq!(format_vtt_timestamp(1500), "00:00:01.500");
        assert_eq!(format_vtt_timestamp(75420), "00:01:15.420");
        assert_eq!(format_vtt_timestamp(3661123), "01:01:01.123");
    }

    #[test]
    fn test_generate_vtt_modes() {
        let segs = vec![
            TranscriptSegmentRecord {
                id: Some(1),
                session_id: "s1".to_string(),
                segment_id: 1,
                speaker_id: Some("spk_1".to_string()),
                speaker_label: Some("Alice".to_string()),
                speaker_color: None,
                channel: ChannelRole::Mic,
                start_ms: 1000,
                end_ms: 3500,
                duration_ms: 2500,
                text: "Hello team".to_string(),
                translation: Some("Halo tim".to_string()),
                revision: 1,
                created_at: 1000,
            },
            TranscriptSegmentRecord {
                id: Some(2),
                session_id: "s1".to_string(),
                segment_id: 2,
                speaker_id: Some("spk_2".to_string()),
                speaker_label: Some("Bob".to_string()),
                speaker_color: None,
                channel: ChannelRole::Loopback,
                start_ms: 4000,
                end_ms: 6000,
                duration_ms: 2000,
                text: "Good morning".to_string(),
                translation: Some("Selamat pagi".to_string()),
                revision: 1,
                created_at: 4000,
            },
        ];

        let opt_dual = VttExportOptions {
            mode: VttSubtitleMode::DualBilingual,
            include_speaker: true,
            title: Some("Morning Standup".to_string()),
        };
        let vtt_dual = generate_vtt("Morning Standup", &segs, &opt_dual);
        assert!(vtt_dual.starts_with("WEBVTT\nNOTE Title: Morning Standup\n\n"));
        assert!(vtt_dual.contains("00:00:01.000 --> 00:00:03.500"));
        assert!(vtt_dual.contains("<v Alice>\nHello team\nHalo tim\n\n"));
        assert!(vtt_dual.contains("<v Bob>\nGood morning\nSelamat pagi\n\n"));

        let opt_src = VttExportOptions {
            mode: VttSubtitleMode::SourceOnly,
            include_speaker: false,
            title: None,
        };
        let vtt_src = generate_vtt("Morning Standup", &segs, &opt_src);
        assert!(!vtt_src.contains("<v Alice>"));
        assert!(vtt_src.contains("Hello team\n\n"));
        assert!(!vtt_src.contains("Halo tim"));
    }
}
