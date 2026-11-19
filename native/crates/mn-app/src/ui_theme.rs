use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UiThemeMode {
    #[default]
    System,
    Light,
    Dark,
}

impl UiThemeMode {
    pub fn from_code(code: &str) -> Self {
        match code.trim().to_ascii_lowercase().as_str() {
            "light" => Self::Light,
            "dark" => Self::Dark,
            _ => Self::System,
        }
    }

    pub fn from_index(index: i32) -> Self {
        match index {
            1 => Self::Light,
            2 => Self::Dark,
            _ => Self::System,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::Light => "light",
            Self::Dark => "dark",
        }
    }

    pub fn index(self) -> i32 {
        match self {
            Self::System => 0,
            Self::Light => 1,
            Self::Dark => 2,
        }
    }

    /// Explicit Light/Dark choices override the OS theme; System follows the optional OS theme.
    /// Falls back to Light (`false`) when `System` mode is selected and OS appearance is unknown.
    pub fn resolve_is_dark(self, system_is_dark: Option<bool>) -> bool {
        match self {
            Self::System => system_is_dark.unwrap_or(false),
            Self::Light => false,
            Self::Dark => true,
        }
    }
}

pub struct UiThemePreferenceStore {
    path: PathBuf,
}

impl UiThemePreferenceStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn load(&self) -> io::Result<UiThemeMode> {
        match fs::read_to_string(&self.path) {
            Ok(value) => Ok(UiThemeMode::from_code(&value)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(UiThemeMode::default()),
            Err(error) => Err(error),
        }
    }

    pub fn save(&self, mode: UiThemeMode) -> io::Result<()> {
        let parent = self.path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let temporary_path = parent.join(format!(".ui-theme-{}-{nonce}.tmp", std::process::id()));

        let result = (|| {
            let mut temporary = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary_path)?;
            temporary.write_all(mode.code().as_bytes())?;
            temporary.sync_all()?;
            fs::rename(&temporary_path, &self.path)
        })();

        if result.is_err() {
            let _ = fs::remove_file(&temporary_path);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::{UiThemeMode, UiThemePreferenceStore};

    #[test]
    fn theme_codes_and_indices_default_to_system_and_round_trip() {
        assert_eq!(UiThemeMode::default(), UiThemeMode::System);
        assert_eq!(UiThemeMode::from_code("system"), UiThemeMode::System);
        assert_eq!(UiThemeMode::from_code(" LIGHT "), UiThemeMode::Light);
        assert_eq!(UiThemeMode::from_code("Dark\n"), UiThemeMode::Dark);
        assert_eq!(UiThemeMode::from_code("unknown"), UiThemeMode::System);
        assert_eq!(UiThemeMode::from_code(""), UiThemeMode::System);

        for mode in [UiThemeMode::System, UiThemeMode::Light, UiThemeMode::Dark] {
            assert_eq!(UiThemeMode::from_code(mode.code()), mode);
            assert_eq!(UiThemeMode::from_index(mode.index()), mode);
        }
        assert_eq!(UiThemeMode::from_index(-1), UiThemeMode::System);
        assert_eq!(UiThemeMode::from_index(99), UiThemeMode::System);
    }

    #[test]
    fn resolve_is_dark_respects_overrides_and_falls_back_to_light_when_unknown() {
        assert!(!UiThemeMode::Light.resolve_is_dark(Some(true)));
        assert!(!UiThemeMode::Light.resolve_is_dark(Some(false)));
        assert!(!UiThemeMode::Light.resolve_is_dark(None));

        assert!(UiThemeMode::Dark.resolve_is_dark(Some(false)));
        assert!(UiThemeMode::Dark.resolve_is_dark(Some(true)));
        assert!(UiThemeMode::Dark.resolve_is_dark(None));

        assert!(UiThemeMode::System.resolve_is_dark(Some(true)));
        assert!(!UiThemeMode::System.resolve_is_dark(Some(false)));
        assert!(!UiThemeMode::System.resolve_is_dark(None));
    }

    #[test]
    fn preference_store_defaults_to_system_and_restores_saved_modes() {
        let folder = std::env::temp_dir().join(format!(
            "meeting-note-ui-theme-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let path = folder.join("ui-theme");
        let store = UiThemePreferenceStore::new(&path);

        assert_eq!(store.load().unwrap(), UiThemeMode::System);

        store.save(UiThemeMode::Dark).unwrap();
        assert_eq!(store.load().unwrap(), UiThemeMode::Dark);

        store.save(UiThemeMode::Light).unwrap();
        assert_eq!(store.load().unwrap(), UiThemeMode::Light);

        store.save(UiThemeMode::System).unwrap();
        assert_eq!(store.load().unwrap(), UiThemeMode::System);

        fs::write(&path, "sepia").unwrap();
        assert_eq!(store.load().unwrap(), UiThemeMode::System);

        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn ui_slint_files_outside_theme_do_not_contain_unapproved_hardcoded_hex_colors() {
        const UI_FILES: &[(&str, &str)] = &[
            ("ui/app.slint", include_str!("../ui/app.slint")),
            (
                "ui/localization.slint",
                include_str!("../ui/localization.slint"),
            ),
            (
                "ui/components/caption_banner.slint",
                include_str!("../ui/components/caption_banner.slint"),
            ),
            (
                "ui/components/histories_view.slint",
                include_str!("../ui/components/histories_view.slint"),
            ),
            (
                "ui/components/language_pair.slint",
                include_str!("../ui/components/language_pair.slint"),
            ),
            (
                "ui/components/model_manager.slint",
                include_str!("../ui/components/model_manager.slint"),
            ),
            (
                "ui/components/overlay_hud.slint",
                include_str!("../ui/components/overlay_hud.slint"),
            ),
            (
                "ui/components/select_box.slint",
                include_str!("../ui/components/select_box.slint"),
            ),
            (
                "ui/components/settings_view.slint",
                include_str!("../ui/components/settings_view.slint"),
            ),
            (
                "ui/components/speaker_dialog.slint",
                include_str!("../ui/components/speaker_dialog.slint"),
            ),
            (
                "ui/components/timeline_list.slint",
                include_str!("../ui/components/timeline_list.slint"),
            ),
        ];

        for (file_name, source) in UI_FILES {
            for (line_idx, line) in source.lines().enumerate() {
                let code = line.split("//").next().unwrap_or(line);
                let bytes = code.as_bytes();
                let mut i = 0;
                while i < bytes.len() {
                    if bytes[i] == b'#' {
                        let start = i + 1;
                        let mut end = start;
                        while end < bytes.len() && bytes[end].is_ascii_hexdigit() {
                            end += 1;
                        }
                        let hex_len = end - start;
                        if matches!(hex_len, 3 | 4 | 6 | 8) {
                            let literal = &code[i..end];
                            let lower = literal.to_ascii_lowercase();
                            assert!(
                                matches!(lower.as_str(), "#ffffff00" | "#00000000" | "#0000"),
                                "unapproved hardcoded hex color `{literal}` in {file_name}:{} (`{}`)",
                                line_idx + 1,
                                line.trim()
                            );
                        }
                        i = end;
                    } else {
                        i += 1;
                    }
                }
            }
        }
    }
}
