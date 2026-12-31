use std::cell::RefCell;
use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use anyhow::Result;
use crossbeam_channel::{Receiver, Sender, unbounded};
use mn_audio::{
    MicrophonePermissionState, NativeAudioCapture, has_system_audio_permission,
    microphone_permission_state, request_microphone_permission,
};
#[cfg(target_os = "macos")]
use mn_audio::request_system_audio_permission;
use mn_core::audio::{NeuralDenoiser, compute_rms};
use mn_core::domain::{
    AudioDeviceDescriptor, CaptionItem, ChannelRole, GlossEntry, LOCAL_SELF_ID, PipelineEvent,
    SessionRecord, SpeakerConfidence, SpeakerSummary, TranscriptSegmentRecord, VttExportOptions,
    VttSubtitleMode,
};
use mn_core::pipeline::TranscribePipeline;
use mn_core::ports::{
    AudioCapturePort, HistoryRepositoryPort, SpeakerEmbedderPort, SpeechEnginePort, TranslatorPort,
};
use mn_inference::{
    ModelKind, ModelRegistry, OnnxSpeakerEmbedder, PARAKEET_MODEL_ID, ParakeetOnnxEngine,
    UnloadedSpeechEngine, WhisperEngine,
};
use mn_storage::{SqliteHistoryRepository, StorageHandle, StorageWorker};
use parking_lot::Mutex;
use slint::{
    ComponentHandle, Model, ModelRc, SharedString, VecModel, Weak,
    winit_030::{
        EventResult, WinitWindowAccessor,
        winit::{event::WindowEvent, window::Theme as WinitTheme},
    },
};
use tracing::{error, info, warn};

use crate::platform::{
    LANGUAGE_CODES, apply_native_window_theme, apply_winit_window_theme, default_config_dir,
    default_export_dir, default_storage_dir, format_device_label, language_code_at,
    parse_hex_color, pick_default_primary_index, pick_default_secondary_index,
    place_caption_overlay, query_os_dark_mode, query_window_system_is_dark,
};
use crate::ui_language::{UiLanguage, UiLanguagePreferenceStore, translate_code};
use crate::ui_theme::{UiThemeMode, UiThemePreferenceStore};
use crate::{
    AppWindow, CaptionRow, GlossLine, GlossRow, HistoryCaptionRow, Localization, ModelEntryItem,
    OverlayHudWindow, SessionHistoryItem, Theme,
};

const HISTORY_SESSIONS_PAGE_SIZE: usize = 10;
const HISTORY_CAPTIONS_PAGE_SIZE: usize = 50;
const LIVE_TIMELINE_WINDOW_SIZE: usize = 300;
const DEFAULT_BANNER_WIDTH_PX: f32 = 1120.0;
const AUDIO_LEVEL_UI_INTERVAL: Duration = Duration::from_millis(33);
const UI_EVENT_BATCH_LIMIT: usize = 256;
const GLOSSARY_HYDRATE_LIMIT: usize = 4000;

thread_local! {
    static OVERLAY_HUD: RefCell<Option<OverlayHudWindow>> = const { RefCell::new(None) };
}

/// Hash of every persisted column. Keeping only the hash avoids holding a third copy of the whole
/// transcript in memory just to skip redundant writes.
fn segment_fingerprint(rec: &TranscriptSegmentRecord) -> u64 {
    let mut hasher = DefaultHasher::new();
    (
        &rec.session_id,
        &rec.text,
        &rec.translation,
        &rec.speaker_id,
        &rec.speaker_label,
        &rec.speaker_color,
        (rec.start_ms, rec.end_ms, rec.duration_ms),
    )
        .hash(&mut hasher);
    hasher.finish()
}

type ResolvedModel = (String, PathBuf);

/// The models currently held in memory. `None` means "load again on the next apply".
#[derive(Default)]
struct LoadedModels {
    speech: Option<ResolvedModel>,
    translation: Option<(String, Option<PathBuf>)>,
    speaker: Option<ResolvedModel>,
}

struct ControllerData {
    devices: Vec<AudioDeviceDescriptor>,
    secondary_devices: Vec<AudioDeviceDescriptor>,
    merge_target_ids: Vec<String>,
    merge_target_labels: Vec<String>,
    editing_speaker_history_session_id: Option<String>,
    latest_live: Option<CaptionItem>,
    banner_width_px: f32,
    primary_is_system: bool,
    mic_check_active: bool,
    smoothed_system_level: f32,
    smoothed_mic_level: f32,
    current_session_id: String,
    history_selected_session_id: Option<String>,
    history_session_page: usize,
    history_caption_page: usize,
    ui_language: UiLanguage,
    ui_theme: UiThemeMode,
    system_is_dark: Option<bool>,
}

pub struct AppController {
    capture: Arc<Mutex<NativeAudioCapture>>,
    registry: Arc<Mutex<ModelRegistry>>,
    pipeline: Arc<TranscribePipeline>,
    _storage_worker: Arc<Mutex<StorageWorker>>,
    storage_handle: StorageHandle,
    repository: Arc<SqliteHistoryRepository>,
    event_tx: Sender<PipelineEvent>,
    data: Arc<Mutex<ControllerData>>,
    ui_language_preferences: UiLanguagePreferenceStore,
    ui_theme_preferences: UiThemePreferenceStore,
    history_sessions_req_seq: AtomicU64,
    history_captions_req_seq: AtomicU64,
    loaded_models: Mutex<LoadedModels>,
    /// A background stop is still finishing the transcript.
    stopping: AtomicBool,
    shut_down: AtomicBool,
}

impl AppController {
    pub fn bootstrap() -> Result<(Arc<Self>, Receiver<PipelineEvent>)> {
        let config_dir = default_config_dir()?;
        let ui_language_preferences =
            UiLanguagePreferenceStore::new(config_dir.join("ui-language"));
        let ui_language = match ui_language_preferences.load() {
            Ok(language) => language,
            Err(err) => {
                warn!("Failed to load interface language preference: {err}");
                UiLanguage::default()
            }
        };
        let ui_theme_preferences = UiThemePreferenceStore::new(config_dir.join("ui-theme"));
        let ui_theme = match ui_theme_preferences.load() {
            Ok(mode) => mode,
            Err(err) => {
                warn!("Failed to load appearance preference: {err}");
                UiThemeMode::default()
            }
        };
        let system_is_dark = query_os_dark_mode();

        let storage_dir = default_storage_dir()?;
        let db_path = storage_dir.join("meeting_notes.db");
        let repository = Arc::new(SqliteHistoryRepository::open(&db_path)?);
        let storage_worker = Arc::new(Mutex::new(StorageWorker::spawn(Arc::clone(&repository))));
        let storage_handle = storage_worker.lock().handle();

        let registry = Arc::new(Mutex::new(ModelRegistry::new()?));
        let capture = Arc::new(Mutex::new(NativeAudioCapture::new()));

        let mut loaded_models = LoadedModels::default();
        let (speech, translator, embedder) = {
            let reg = registry.lock();
            let active = reg.active();
            let speech_model = reg.resolve_speech_model(&active.speech);
            let translation_model = reg.resolve_translation_model(&active.translation);
            let speaker_model = reg.resolve_speaker_onnx(&active.speaker);
            (
                Self::load_speech(&active.speech, speech_model, &mut loaded_models),
                Self::load_translator(translation_model, &mut loaded_models),
                Self::load_embedder(speaker_model, &mut loaded_models),
            )
        };

        let (event_tx, event_rx) = unbounded::<PipelineEvent>();
        let pipeline = Arc::new(TranscribePipeline::new(
            speech,
            translator,
            embedder,
            event_tx.clone(),
        ));

        match repository.load_glossary_cache(GLOSSARY_HYDRATE_LIMIT) {
            Ok(entries) if !entries.is_empty() => {
                pipeline.seed_glossary_cache(&entries);
            }
            Ok(_) => {}
            Err(err) => {
                warn!("Failed to hydrate glossary cache from SQLite: {err}");
            }
        }

        // The database row is only created once a recording starts.
        let initial_session_id = uuid::Uuid::new_v4().to_string();
        let controller = Arc::new(Self {
            capture,
            registry,
            pipeline,
            _storage_worker: storage_worker,
            storage_handle,
            repository,
            event_tx,
            data: Arc::new(Mutex::new(ControllerData {
                devices: Vec::new(),
                secondary_devices: Vec::new(),
                merge_target_ids: Vec::new(),
                merge_target_labels: Vec::new(),
                editing_speaker_history_session_id: None,
                latest_live: None,
                banner_width_px: DEFAULT_BANNER_WIDTH_PX,
                primary_is_system: true,
                mic_check_active: false,
                smoothed_system_level: 0.0,
                smoothed_mic_level: 0.0,
                current_session_id: initial_session_id,
                history_selected_session_id: None,
                history_session_page: 1,
                history_caption_page: 1,
                ui_language,
                ui_theme,
                system_is_dark,
            })),
            ui_language_preferences,
            ui_theme_preferences,
            history_sessions_req_seq: AtomicU64::new(0),
            history_captions_req_seq: AtomicU64::new(0),
            loaded_models: Mutex::new(loaded_models),
            stopping: AtomicBool::new(false),
            shut_down: AtomicBool::new(false),
        });

        Ok((controller, event_rx))
    }

    fn current_ui_language(&self) -> UiLanguage {
        self.data.lock().ui_language
    }

    fn current_ui_theme(&self) -> UiThemeMode {
        self.data.lock().ui_theme
    }

    fn current_resolved_is_dark(&self) -> bool {
        let guard = self.data.lock();
        guard.ui_theme.resolve_is_dark(guard.system_is_dark)
    }

    fn localized_text(&self, key: &str) -> String {
        self.current_ui_language().text(key).into_owned()
    }

    fn localized_format(&self, key: &str, values: &[(&str, &str)]) -> String {
        self.current_ui_language().format(key, values)
    }

    fn refresh_device_labels_for_language(&self, ui: &AppWindow, language: UiLanguage) {
        let (devices, secondary_devices) = {
            let guard = self.data.lock();
            (guard.devices.clone(), guard.secondary_devices.clone())
        };
        let primary_labels: Vec<SharedString> = if devices.is_empty() {
            vec![SharedString::from(language.text("No audio input").as_ref())]
        } else {
            devices
                .iter()
                .map(|device| SharedString::from(format_device_label(device)))
                .collect()
        };
        let mut secondary_labels = vec![SharedString::from(
            language.text("Secondary microphone: Off").as_ref(),
        )];
        secondary_labels.extend(
            secondary_devices
                .iter()
                .map(|device| SharedString::from(format_device_label(device))),
        );

        let primary_index = ui
            .get_primary_device_index()
            .max(0)
            .min(primary_labels.len() as i32 - 1);
        let secondary_index = ui
            .get_secondary_device_index()
            .max(0)
            .min(secondary_labels.len() as i32 - 1);
        ui.set_primary_devices(ModelRc::from(Rc::new(VecModel::from(primary_labels))));
        ui.set_secondary_devices(ModelRc::from(Rc::new(VecModel::from(secondary_labels))));
        ui.set_primary_device_index(primary_index);
        ui.set_secondary_device_index(secondary_index);
    }

    fn set_main_localization(ui: &AppWindow, language: UiLanguage) {
        let localization = ui.global::<Localization>();
        localization.on_translate(|locale, key| {
            SharedString::from(translate_code(locale.as_str(), key.as_str()))
        });
        localization.set_locale_code(language.code().into());
    }

    fn set_overlay_localization_for_window(ui: &OverlayHudWindow, language: UiLanguage) {
        let localization = ui.global::<Localization>();
        localization.on_translate(|locale, key| {
            SharedString::from(translate_code(locale.as_str(), key.as_str()))
        });
        localization.set_locale_code(language.code().into());
    }

    fn set_overlay_localization(language: UiLanguage) {
        OVERLAY_HUD.with(|cell| {
            if let Some(overlay) = cell.borrow().as_ref() {
                Self::set_overlay_localization_for_window(overlay, language);
            }
        });
    }

    fn set_main_theme(ui: &AppWindow, mode: UiThemeMode, is_dark: bool) {
        ui.set_theme_mode_index(mode.index());
        ui.global::<Theme>()
            .invoke_apply_appearance(mode.index(), is_dark);
    }

    fn set_overlay_theme_for_window(ui: &OverlayHudWindow, mode: UiThemeMode, is_dark: bool) {
        ui.global::<Theme>()
            .invoke_apply_appearance(mode.index(), is_dark);
    }

    fn set_overlay_theme(mode: UiThemeMode, is_dark: bool) {
        OVERLAY_HUD.with(|cell| {
            if let Some(overlay) = cell.borrow().as_ref() {
                Self::set_overlay_theme_for_window(overlay, mode, is_dark);
            }
        });
    }

    fn apply_theme_to_windows(
        &self,
        ui: &AppWindow,
        mode: UiThemeMode,
        system_is_dark: Option<bool>,
    ) {
        let is_dark = mode.resolve_is_dark(system_is_dark);
        Self::set_main_theme(ui, mode, is_dark);
        Self::set_overlay_theme(mode, is_dark);
    }

    fn load_speech(
        choice: &str,
        model: Option<ResolvedModel>,
        loaded: &mut LoadedModels,
    ) -> Arc<dyn SpeechEnginePort> {
        loaded.speech = None;
        let Some((id, path)) = model else {
            return Arc::new(UnloadedSpeechEngine::new(format!(
                "{choice} (belum ada model terunduh)"
            )));
        };
        let result: Result<Arc<dyn SpeechEnginePort>> = if id == PARAKEET_MODEL_ID {
            path.parent()
                .ok_or_else(|| anyhow::anyhow!("Folder Parakeet tidak ditemukan"))
                .and_then(|dir| ParakeetOnnxEngine::load(dir, &id))
                .map(|engine| Arc::new(engine) as Arc<dyn SpeechEnginePort>)
        } else {
            WhisperEngine::load(&path, &id)
                .map(|engine| Arc::new(engine) as Arc<dyn SpeechEnginePort>)
        };
        match result {
            Ok(engine) => {
                loaded.speech = Some((id, path));
                engine
            }
            Err(err) => {
                warn!("Gagal memuat speech engine ({id}): {err}");
                Arc::new(UnloadedSpeechEngine::new(format!("{id} (gagal dimuat)")))
            }
        }
    }

    fn load_translator(
        model: (String, Option<PathBuf>),
        loaded: &mut LoadedModels,
    ) -> Arc<dyn TranslatorPort> {
        let translator = mn_inference::translate::create_translator(
            &model.0,
            model.1.as_deref().and_then(|p| p.parent()),
        );
        // `create_translator` falls back to another provider when the model cannot be loaded.
        loaded.translation = (translator.provider_name() == model.0).then_some(model);
        translator
    }

    fn load_embedder(
        model: Option<ResolvedModel>,
        loaded: &mut LoadedModels,
    ) -> Option<Arc<dyn SpeakerEmbedderPort>> {
        loaded.speaker = None;
        let (id, path) = model?;
        match OnnxSpeakerEmbedder::load(&path, &id) {
            Ok(embedder) => {
                loaded.speaker = Some((id, path));
                Some(Arc::new(embedder))
            }
            Err(err) => {
                warn!("Gagal memuat ONNX speaker embedder ({id}): {err}");
                None
            }
        }
    }

    pub fn active_summary_text(&self) -> String {
        let language = self.current_ui_language();
        let reg = self.registry.lock();
        let act = reg.active();
        let speech_ready = match reg.resolve_speech_model(&act.speech) {
            Some((id, _)) => id,
            None => language.format(
                "{model} (not downloaded)",
                &[("model", act.speech.as_str())],
            ),
        };
        let (trans_id, _) = reg.resolve_translation_model(&act.translation);
        let spk = match reg.resolve_speaker_onnx(&act.speaker) {
            Some((id, _)) => id,
            None if act.speaker == "off" => language.text("Off").into_owned(),
            None => language.text("auto (dual mic)").into_owned(),
        };
        format!(
            "{speech_ready} · {trans_id} · {} {spk}",
            language.text("Speaker")
        )
    }

    /// Bring the loaded models in line with the current selection. Only models whose selection
    /// changed are touched, and each old model is freed before its replacement is loaded, so
    /// switching never holds two multi-gigabyte models at once.
    pub fn reload_engines_into_pipeline(&self) {
        let mut loaded = self.loaded_models.lock();
        // Resolve under the registry lock but load without it: the UI thread needs the registry.
        let (speech_choice, speech, translation, speaker) = {
            let reg = self.registry.lock();
            let active = reg.active();
            (
                active.speech.clone(),
                reg.resolve_speech_model(&active.speech),
                reg.resolve_translation_model(&active.translation),
                reg.resolve_speaker_onnx(&active.speaker),
            )
        };
        if speech.is_none() || loaded.speech != speech {
            self.pipeline
                .replace_speech_engine(|| Self::load_speech(&speech_choice, speech, &mut loaded));
        }
        if loaded.translation.as_ref() != Some(&translation) {
            self.pipeline
                .replace_translator(|| Self::load_translator(translation, &mut loaded));
        }
        if loaded.speaker != speaker || speaker.is_none() {
            self.pipeline
                .replace_speaker_embedder(|| Self::load_embedder(speaker, &mut loaded));
        }
    }

    /// Stop capturing now and finish the transcript on a background thread: decoding what is still
    /// queued and re-clustering a long session can take seconds. `on_finished` runs on the UI thread
    /// with the number of captions. Returns false if a stop is already in progress.
    fn stop_recording(
        self: &Arc<Self>,
        win: &AppWindow,
        on_finished: impl FnOnce(&Arc<Self>, &AppWindow, usize) + Send + 'static,
    ) -> bool {
        if self.stopping.swap(true, Ordering::AcqRel) {
            return false;
        }
        self.capture.lock().stop();
        let ended_at = chrono::Utc::now().timestamp_millis();
        let session_id = {
            let mut guard = self.data.lock();
            guard.mic_check_active = false;
            guard.smoothed_system_level = 0.0;
            guard.smoothed_mic_level = 0.0;
            guard.current_session_id.clone()
        };
        win.set_is_recording(false);
        win.set_mic_check_active(false);
        win.set_audio_level(0.0);
        win.set_system_audio_level(0.0);
        win.set_mic_level(0.0);
        win.set_notification_text(SharedString::from(
            self.localized_text("Finishing transcript…"),
        ));

        let ctrl = Arc::clone(self);
        let ui_weak = win.as_weak();
        thread::spawn(move || {
            let count = ctrl.pipeline.stop_session().len();
            ctrl.storage_handle.end_session(&session_id, ended_at);
            let _ = slint::invoke_from_event_loop(move || {
                ctrl.stopping.store(false, Ordering::Release);
                if let Some(win) = ui_weak.upgrade() {
                    on_finished(&ctrl, &win, count);
                }
            });
        });
        true
    }

    /// Save everything and release the models before the process exits. Safe to call repeatedly.
    pub fn shutdown(&self) {
        if self.shut_down.swap(true, Ordering::AcqRel) {
            return;
        }
        self.capture.lock().stop();
        // Also when a background stop is under way: `stop_session` waits for it to finish.
        if self.pipeline.session_active() || self.stopping.load(Ordering::Acquire) {
            let ended_at = chrono::Utc::now().timestamp_millis();
            let session_id = self.data.lock().current_session_id.clone();
            // The event pump may not get to run again, so persist the final captions directly.
            for item in self.pipeline.stop_session() {
                self.storage_handle
                    .upsert_segment(segment_record(&session_id, &item));
            }
            self.storage_handle.end_session(&session_id, ended_at);
        }
        self._storage_worker.lock().stop();
        self.pipeline
            .replace_speech_engine(|| Arc::new(UnloadedSpeechEngine::new("shutdown")));
        info!("Shutdown complete: transcript saved, models released");
    }

    fn selected_device_ids(&self, ui: &AppWindow) -> (Option<String>, Option<String>) {
        let guard = self.data.lock();
        if guard.devices.is_empty() {
            return (None, None);
        }

        let primary = usize::try_from(ui.get_primary_device_index())
            .ok()
            .and_then(|i| guard.devices.get(i))
            .map(|device| device.id.clone());
        let secondary_index = ui.get_secondary_device_index();
        let secondary = if secondary_index == 0 {
            Some(String::new())
        } else {
            usize::try_from(secondary_index)
                .ok()
                .and_then(|i| i.checked_sub(1))
                .and_then(|i| guard.secondary_devices.get(i))
                .map(|device| device.id.clone())
        };
        (primary, secondary)
    }

    fn scan_device_list(&self) -> Result<(Vec<AudioDeviceDescriptor>, bool)> {
        let devices = self.capture.lock().list_devices()?;
        Ok((devices, has_system_audio_permission()))
    }

    fn apply_device_list(
        &self,
        ui: &AppWindow,
        prev_primary_id: Option<String>,
        prev_secondary_id: Option<String>,
        devices: Vec<AudioDeviceDescriptor>,
        sck_ok: bool,
    ) {
        let secondary_devices: Vec<AudioDeviceDescriptor> = devices
            .iter()
            .filter(|device| !device.is_system_capture)
            .cloned()
            .collect();
        let default_primary = prev_primary_id
            .as_deref()
            .and_then(|id| devices.iter().position(|device| device.id == id))
            .unwrap_or_else(|| pick_default_primary_index(&devices, sck_ok));
        let default_secondary = match prev_secondary_id.as_deref() {
            Some("") => 0,
            Some(id) => secondary_devices
                .iter()
                .position(|device| device.id == id)
                .map(|idx| idx + 1)
                .unwrap_or_else(|| {
                    pick_default_secondary_index(&devices, &secondary_devices, default_primary)
                }),
            None => pick_default_secondary_index(&devices, &secondary_devices, default_primary),
        };

        {
            let mut guard = self.data.lock();
            guard.devices = devices;
            guard.secondary_devices = secondary_devices;
        }
        self.refresh_device_labels_for_language(ui, self.current_ui_language());
        ui.set_primary_device_index(default_primary as i32);
        ui.set_secondary_device_index(default_secondary as i32);
    }

    pub fn refresh_devices_on_ui(&self, ui: &AppWindow) {
        let (prev_primary_id, prev_secondary_id) = self.selected_device_ids(ui);
        match self.scan_device_list() {
            Ok((devices, sck_ok)) => {
                self.apply_device_list(ui, prev_primary_id, prev_secondary_id, devices, sck_ok);
            }
            Err(err) => {
                error!("Gagal membaca device audio: {err}");
                self.apply_device_list(
                    ui,
                    prev_primary_id,
                    prev_secondary_id,
                    Vec::new(),
                    has_system_audio_permission(),
                );
            }
        }
    }

    fn start_device_scan(self: &Arc<Self>, ui_weak: Weak<AppWindow>) {
        let Some(ui) = ui_weak.upgrade() else { return };
        if ui.get_is_scanning_devices() {
            return;
        }

        ui.set_is_scanning_devices(true);
        self.set_settings_status(
            &ui,
            self.localized_text("Scanning audio devices…"),
            false,
        );
        let (prev_primary_id, prev_secondary_id) = self.selected_device_ids(&ui);
        let ctrl = Arc::clone(self);
        thread::spawn(move || {
            let scan_result = ctrl.scan_device_list();
            let ctrl_ui = Arc::clone(&ctrl);
            let _ = slint::invoke_from_event_loop(move || {
                let Some(ui) = ui_weak.upgrade() else { return };
                ui.set_is_scanning_devices(false);

                match scan_result {
                    Ok((devices, sck_ok)) => {
                        ctrl_ui.apply_device_list(
                            &ui,
                            prev_primary_id,
                            prev_secondary_id,
                            devices,
                            sck_ok,
                        );
                        if ui.get_settings_page_open() {
                            let message = ctrl_ui.localized_text("Audio device list refreshed.");
                            ctrl_ui.set_settings_status(&ui, message, false);
                        }
                    }
                    Err(err) => {
                        error!("Gagal membaca device audio: {err}");
                        if ui.get_settings_page_open() {
                            let message = ctrl_ui.localized_text("Failed to refresh audio devices.");
                            ctrl_ui.set_settings_status(&ui, message, true);
                        }
                    }
                }
            });
        });
    }

    pub fn sync_catalog_to_ui(&self, ui: &AppWindow) {
        let language = self.current_ui_language();
        let catalog = self.registry.lock().list_catalog();
        let to_row = |kind_str: &str, kind: ModelKind| -> ModelRc<ModelEntryItem> {
            let rows: Vec<ModelEntryItem> = catalog
                .iter()
                .filter(|c| c.kind == kind)
                .map(|c| ModelEntryItem {
                    id: SharedString::from(c.id.as_str()),
                    kind: SharedString::from(kind_str),
                    name: SharedString::from(c.name.as_str()),
                    size_label: SharedString::from(c.size_label.as_str()),
                    badge: SharedString::from(language.catalog_text(&c.badge)),
                    description: SharedString::from(language.catalog_text(&c.description)),
                    downloaded: c.downloaded,
                    builtin: c.builtin,
                    active: c.active,
                })
                .collect();
            ModelRc::from(Rc::new(VecModel::from(rows)))
        };

        ui.set_speech_models(to_row("speech", ModelKind::Speech));
        ui.set_translation_models(to_row("translation", ModelKind::Translation));
        ui.set_speaker_models(to_row("speaker", ModelKind::Speaker));
        ui.set_active_models_text(SharedString::from(self.active_summary_text()));
    }

    pub fn bind_ui(self: &Arc<Self>, ui: &AppWindow, event_rx: Receiver<PipelineEvent>) {
        ui.set_app_version(SharedString::from(concat!("v", env!("CARGO_PKG_VERSION"))));
        let current_language = self.current_ui_language();
        Self::set_main_localization(ui, current_language);
        ui.set_interface_language_index(current_language.index());

        let (current_theme, initial_system_dark) = {
            let guard = self.data.lock();
            (guard.ui_theme, guard.system_is_dark)
        };
        self.apply_theme_to_windows(ui, current_theme, initial_system_dark);

        self.refresh_devices_on_ui(ui);
        self.sync_catalog_to_ui(ui);
        ui.set_active_models_text(SharedString::from(self.active_summary_text()));

        let ui_weak = ui.as_weak();
        self.spawn_event_pump(ui_weak.clone(), event_rx);

        // Prompt macOS permissions proactively shortly after launch so users don't have to dig
        // into Settings -> Microphone Check before the OS permission dialog appears.
        #[cfg(target_os = "macos")]
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            slint::Timer::single_shot(Duration::from_millis(350), move || {
                let Some(win) = ui_w.upgrade() else { return };
                ctrl.request_startup_permissions(&win);
            });
        }

        // Live OS theme change tracking (active only in System mode so manual overrides ignore OS/synthetic events)
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.window().on_winit_window_event(move |_window, event| {
                if let WindowEvent::ThemeChanged(winit_theme) = event {
                    let mode = ctrl.current_ui_theme();
                    let winit_is_dark = *winit_theme == WinitTheme::Dark;
                    if let Some(resolved_dark) = should_apply_os_theme_event(mode, winit_is_dark) {
                        ctrl.data.lock().system_is_dark = Some(resolved_dark);
                        if let Some(win) = ui_w.upgrade() {
                            ctrl.apply_theme_to_windows(&win, mode, Some(resolved_dark));
                        }
                    }
                }
                EventResult::Propagate
            });
        }

        // Sync native window chrome (e.g., macOS title bar) as soon as the winit window is realized
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            let _ = slint::spawn_local(async move {
                let Some(win) = ui_w.upgrade() else {
                    return;
                };
                if let Ok(native) = win.window().winit_window().await {
                    let mode = ctrl.current_ui_theme();
                    apply_winit_window_theme(&native, mode);
                    if mode == UiThemeMode::System {
                        let os_dark = native
                            .theme()
                            .map(|theme| theme == WinitTheme::Dark)
                            .or_else(query_os_dark_mode);
                        ctrl.data.lock().system_is_dark = os_dark;
                        ctrl.apply_theme_to_windows(&win, mode, os_dark);
                    }
                }
            });
        }

        // Appearance / Theme mode
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_theme_mode_changed(move |index| {
                let mode = UiThemeMode::from_index(index);
                let language = ctrl.current_ui_language();
                let save_result = ctrl.ui_theme_preferences.save(mode);

                if let Some(win) = ui_w.upgrade() {
                    apply_native_window_theme(win.window(), mode);
                    let system_dark = if mode == UiThemeMode::System {
                        let detected = query_window_system_is_dark(win.window());
                        let mut guard = ctrl.data.lock();
                        guard.ui_theme = mode;
                        guard.system_is_dark = detected;
                        detected
                    } else {
                        let mut guard = ctrl.data.lock();
                        guard.ui_theme = mode;
                        guard.system_is_dark
                    };
                    ctrl.apply_theme_to_windows(&win, mode, system_dark);

                    if let Err(err) = save_result {
                        warn!("Failed to save appearance preference: {err}");
                        let msg = language
                            .text("Could not save appearance preference; it will follow your system appearance on next launch.")
                            .into_owned();
                        win.set_notification_text(SharedString::from(msg.as_str()));
                        ctrl.set_settings_status(&win, msg, true);
                    } else {
                        let msg = language.text("Settings saved successfully.").into_owned();
                        win.set_notification_text(SharedString::from(msg.as_str()));
                        ctrl.set_settings_status(&win, msg, false);
                    }
                } else {
                    ctrl.data.lock().ui_theme = mode;
                }
            });
        }

        // Interface language
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_interface_language_changed(move |index| {
                let language = UiLanguage::from_index(index);
                ctrl.data.lock().ui_language = language;
                let save_result = ctrl.ui_language_preferences.save(language);

                if let Some(win) = ui_w.upgrade() {
                    win.set_interface_language_index(language.index());
                    Self::set_main_localization(&win, language);
                    Self::set_overlay_localization(language);
                    ctrl.refresh_device_labels_for_language(&win, language);
                    ctrl.sync_catalog_to_ui(&win);
                    if let Err(err) = save_result {
                        warn!("Failed to save interface language preference: {err}");
                        let msg = language
                            .text("Could not save interface language; it will use English on next launch.")
                            .into_owned();
                        win.set_notification_text(SharedString::from(msg.as_str()));
                        ctrl.set_settings_status(&win, msg, true);
                    } else {
                        let msg = language.text("Settings saved successfully.").into_owned();
                        win.set_notification_text(SharedString::from(msg.as_str()));
                        ctrl.set_settings_status(&win, msg, false);
                    }
                }
            });
        }

        // Toggle Recording
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_toggle_recording(move || {
                let Some(win) = ui_w.upgrade() else { return };
                ctrl.handle_toggle_recording(&win);
            });
        }

        // Export Notes (background thread so DB flush + file I/O never blocks UI)
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_export_notes(move || {
                let ctrl_bg = Arc::clone(&ctrl);
                let ui_bg = ui_w.clone();
                let session_id = ctrl.data.lock().current_session_id.clone();
                thread::spawn(move || {
                    ctrl_bg.storage_handle.flush_sync();
                    let vtt_opts = VttExportOptions {
                        mode: VttSubtitleMode::DualBilingual,
                        include_speaker: true,
                        title: Some(format!(
                            "Meeting {}",
                            chrono::Local::now().format("%Y-%m-%d %H:%M")
                        )),
                    };
                    let msg = match ctrl_bg.repository.export_vtt(&session_id, &vtt_opts) {
                        Ok(vtt_content) => {
                            let export_dir = default_export_dir()
                                .unwrap_or_else(|_| std::env::current_dir().unwrap());
                            let filename = format!(
                                "meeting_{}.vtt",
                                chrono::Local::now().format("%Y%m%d_%H%M%S")
                            );
                            let out_path = export_dir.join(filename);
                            if let Err(e) = std::fs::write(&out_path, vtt_content) {
                                ctrl_bg.localized_format(
                                    "Failed to write VTT file: {error}",
                                    &[("error", &e.to_string())],
                                )
                            } else {
                                ctrl_bg.localized_format(
                                    "WebVTT exported: {path}",
                                    &[("path", &out_path.display().to_string())],
                                )
                            }
                        }
                        Err(err) => ctrl_bg.localized_format(
                            "VTT export failed: {error}",
                            &[("error", &err.to_string())],
                        ),
                    };
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(win) = ui_bg.upgrade() {
                            win.set_notification_text(SharedString::from(msg));
                        }
                    });
                });
            });
        }

        // New Meeting / Clear Session
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_clear_session(move || {
                let Some(win) = ui_w.upgrade() else { return };
                ctrl.handle_new_meeting(&win);
            });
        }

        // Languages Changed
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_languages_changed(move |src_idx, tgt_idx| {
                let safe_tgt_idx = if tgt_idx == 9 { 1 } else { tgt_idx };
                let src = language_code_at(src_idx);
                let tgt = language_code_at(safe_tgt_idx);
                let pair = ctrl.pipeline.set_languages(src, tgt);
                info!(
                    "Languages switched live ({} to {})",
                    pair.source, pair.target
                );
                if let Some(win) = ui_w.upgrade() {
                    if safe_tgt_idx != tgt_idx {
                        win.set_target_lang_index(safe_tgt_idx);
                    }
                    ctrl.sync_overlay(&win);
                }
            });
        }

        // Refresh Devices
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_refresh_devices(move || {
                ctrl.start_device_scan(ui_w.clone());
            });
        }

        ui.on_open_external_url(move |url| {
            if let Err(err) = webbrowser::open(url.as_str()) {
                warn!("Failed to open external URL: {err}");
            }
        });

        // Devices Changed (inline sub-header or Settings)
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_devices_changed(move || {
                let Some(win) = ui_w.upgrade() else { return };
                ctrl.handle_devices_changed(&win);
            });
        }

        // Toggle Mic Check (pre-recording microphone level test)
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_toggle_mic_check(move |enabled| {
                let Some(win) = ui_w.upgrade() else { return };
                ctrl.handle_toggle_mic_check(&win, enabled);
            });
        }

        // Toggle Noise Canceling (RNNoise neural denoiser)
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_toggle_noise_canceling(move |enabled| {
                ctrl.pipeline.set_noise_canceling_enabled(enabled);
                if let Some(win) = ui_w.upgrade() {
                    win.set_noise_canceling_enabled(enabled);
                    let status = if enabled {
                        ctrl.localized_text("Noise canceling is active (RNNoise).")
                    } else {
                        ctrl.localized_text("Noise canceling is disabled.")
                    };
                    win.set_notification_text(SharedString::from(status.as_str()));
                    if win.get_settings_page_open() {
                        ctrl.set_settings_status(&win, status, false);
                    }
                }
            });
        }

        // Open Models Modal
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_open_models(move || {
                if let Some(win) = ui_w.upgrade() {
                    ctrl.sync_catalog_to_ui(&win);
                    win.set_model_status_message(SharedString::from(""));
                    win.set_model_modal_open(true);
                }
            });
        }

        // Apply Model Selection
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_apply_models(move |speech_id, translation_id, speaker_id| {
                let speech_id = (!speech_id.is_empty()).then(|| speech_id.to_string());
                let translation_id = (!translation_id.is_empty()).then(|| translation_id.to_string());
                let speaker_id = (!speaker_id.is_empty()).then(|| speaker_id.to_string());
                if speech_id.is_none() && translation_id.is_none() && speaker_id.is_none() {
                    if let Some(win) = ui_w.upgrade() {
                        win.set_model_apply_in_progress(false);
                    }
                    return;
                }
                if let Some(win) = ui_w.upgrade() {
                    win.set_model_status_message(SharedString::from(""));
                }

                let ctrl_bg = Arc::clone(&ctrl);
                let ui_bg = ui_w.clone();
                thread::spawn(move || {
                    let result = ctrl_bg.registry.lock().set_active_models(
                        speech_id.as_deref(),
                        translation_id.as_deref(),
                        speaker_id.as_deref(),
                    );
                    if let Err(err) = result {
                        let error = err.to_string();
                        let _ = slint::invoke_from_event_loop(move || {
                            if let Some(win) = ui_bg.upgrade() {
                                win.set_model_apply_in_progress(false);
                                win.set_model_status_message(SharedString::from(
                                    ctrl_bg.localized_format(
                                        "Error: {error}",
                                        &[("error", error.as_str())],
                                    ),
                                ));
                            }
                        });
                        return;
                    }

                    ctrl_bg.reload_engines_into_pipeline();
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(win) = ui_bg.upgrade() {
                            ctrl_bg.sync_catalog_to_ui(&win);
                            win.set_draft_speech_model_id(SharedString::from(""));
                            win.set_draft_translation_model_id(SharedString::from(""));
                            win.set_draft_speaker_model_id(SharedString::from(""));
                            win.set_model_apply_in_progress(false);
                            win.set_model_status_message(SharedString::from(
                                ctrl_bg.localized_text("Model selection applied."),
                            ));
                        }
                    });
                });
            });
        }

        // Download Model asynchronously (without holding registry mutex during download)
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_download_model(move |kind_str, id_str| {
                let Some(_kind) = parse_model_kind(&kind_str) else {
                    return;
                };
                let id_owned = id_str.to_string();
                let prepared = {
                    let reg = ctrl.registry.lock();
                    reg.prepare_download(&id_owned)
                };
                if let Some(win) = ui_w.upgrade() {
                    win.set_model_status_message(SharedString::from(ctrl.localized_format(
                        "Downloading {model} from Hugging Face Hub…",
                        &[("model", id_owned.as_str())],
                    )));
                }
                let ctrl_bg = Arc::clone(&ctrl);
                let ui_bg = ui_w.clone();
                thread::spawn(move || {
                    let res = match prepared {
                        Ok((existing_or_dir, None)) => Ok(existing_or_dir),
                        Ok((_, Some((entry, target_dir)))) => {
                            ModelRegistry::download_entry(&entry, &target_dir)
                        }
                        Err(e) => Err(e),
                    };
                    match res {
                        Ok(path) => {
                            let model = id_owned.clone();
                            let path = path.display().to_string();
                            let _ = slint::invoke_from_event_loop(move || {
                                if let Some(win) = ui_bg.upgrade() {
                                    ctrl_bg.sync_catalog_to_ui(&win);
                                    win.set_model_status_message(SharedString::from(
                                        ctrl_bg.localized_format(
                                            "Finished downloading {model} ({path})",
                                            &[("model", model.as_str()), ("path", path.as_str())],
                                        ),
                                    ));
                                }
                            });
                        }
                        Err(err) => {
                            let model = id_owned.clone();
                            let error = err.to_string();
                            let _ = slint::invoke_from_event_loop(move || {
                                if let Some(win) = ui_bg.upgrade() {
                                    win.set_model_status_message(SharedString::from(
                                        ctrl_bg.localized_format(
                                            "Download failed for {model}: {error}",
                                            &[("model", model.as_str()), ("error", error.as_str())],
                                        ),
                                    ));
                                }
                            });
                        }
                    }
                });
            });
        }

        // Add & Download Custom HuggingFace Model
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_add_custom_model(move |kind_str, repo_str, file_str| {
                let Some(kind) = parse_model_kind(&kind_str) else {
                    return;
                };
                let added = {
                    let mut reg = ctrl.registry.lock();
                    reg.add_custom_model(kind, &repo_str, &file_str)
                };
                let entry = match added {
                    Ok(e) => e,
                    Err(err) => {
                        if let Some(win) = ui_w.upgrade() {
                            win.set_model_status_message(SharedString::from(
                                ctrl.localized_format(
                                    "Error: {error}",
                                    &[("error", &err.to_string())],
                                ),
                            ));
                        }
                        return;
                    }
                };
                if let Some(win) = ui_w.upgrade() {
                    ctrl.sync_catalog_to_ui(&win);
                    win.set_model_status_message(SharedString::from(ctrl.localized_format(
                        "Downloading custom model {model}…",
                        &[("model", entry.name.as_str())],
                    )));
                }
                let prepared = {
                    let reg = ctrl.registry.lock();
                    reg.prepare_download(&entry.id)
                };
                let ctrl_bg = Arc::clone(&ctrl);
                let ui_bg = ui_w.clone();
                let custom_id = entry.id.clone();
                thread::spawn(move || {
                    let res = match prepared {
                        Ok((existing_or_dir, None)) => Ok(existing_or_dir),
                        Ok((_, Some((ent, target_dir)))) => {
                            ModelRegistry::download_entry(&ent, &target_dir)
                        }
                        Err(e) => Err(e),
                    };
                    match res {
                        Ok(path) => {
                            let model = custom_id.clone();
                            let path = path.display().to_string();
                            let _ = slint::invoke_from_event_loop(move || {
                                if let Some(win) = ui_bg.upgrade() {
                                    ctrl_bg.sync_catalog_to_ui(&win);
                                    win.set_model_status_message(SharedString::from(
                                        ctrl_bg.localized_format(
                                            "Custom model ready: {model} ({path})",
                                            &[("model", model.as_str()), ("path", path.as_str())],
                                        ),
                                    ));
                                }
                            });
                        }
                        Err(err) => {
                            let error = err.to_string();
                            let _ = slint::invoke_from_event_loop(move || {
                                if let Some(win) = ui_bg.upgrade() {
                                    win.set_model_status_message(SharedString::from(
                                        ctrl_bg.localized_format(
                                            "Custom model download failed: {error}",
                                            &[("error", error.as_str())],
                                        ),
                                    ));
                                }
                            });
                        }
                    }
                });
            });
        }

        // Speaker Badge Clicked -> open rename/merge modal
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_speaker_badge_clicked(move |speaker_id, speaker_label| {
                let Some(win) = ui_w.upgrade() else { return };
                let speakers: Vec<SpeakerSummary> = ctrl
                    .pipeline
                    .list_speakers()
                    .into_iter()
                    .filter(|s| s.id != speaker_id.as_str())
                    .collect();

                let target_ids: Vec<String> = speakers.iter().map(|s| s.id.clone()).collect();
                let merge_target_labels: Vec<String> = speakers
                    .iter()
                    .map(|s| s.label.clone())
                    .collect();
                let target_labels: Vec<SharedString> = merge_target_labels
                    .iter()
                    .map(|label| SharedString::from(label.as_str()))
                    .collect();

                {
                    let mut guard = ctrl.data.lock();
                    guard.merge_target_ids = target_ids;
                    guard.merge_target_labels = merge_target_labels;
                    guard.editing_speaker_history_session_id = None;
                }
                win.set_editing_speaker_id(speaker_id);
                win.set_editing_speaker_label(speaker_label);
                win.set_merge_target_labels(ModelRc::from(Rc::new(VecModel::from(target_labels))));
                win.set_merge_target_index(0);
                win.set_speaker_dialog_open(true);
            });
        }

        // History Speaker Badge Clicked -> open rename/merge modal scoped to that saved session
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_history_speaker_badge_clicked(move |session_id, speaker_id, speaker_label| {
                let Some(win) = ui_w.upgrade() else { return };
                let session_id = session_id.to_string();
                let speaker_id = speaker_id.to_string();
                if session_id.is_empty() || speaker_id.is_empty() {
                    return;
                }

                let speakers = match ctrl.repository.list_session_speakers(&session_id) {
                    Ok(speakers) => speakers
                        .into_iter()
                        .filter(|(id, _)| id != &speaker_id)
                        .collect::<Vec<_>>(),
                    Err(err) => {
                        error!("Failed to load speakers for history session {session_id}: {err}");
                        win.set_history_status_message(SharedString::from(
                            ctrl.localized_text("Could not load speakers for editing."),
                        ));
                        return;
                    }
                };

                let target_ids: Vec<String> = speakers.iter().map(|(id, _)| id.clone()).collect();
                let merge_target_labels: Vec<String> =
                    speakers.iter().map(|(_, label)| label.clone()).collect();
                let target_labels: Vec<SharedString> = merge_target_labels
                    .iter()
                    .map(|label| SharedString::from(label.as_str()))
                    .collect();

                {
                    let mut guard = ctrl.data.lock();
                    guard.merge_target_ids = target_ids;
                    guard.merge_target_labels = merge_target_labels;
                    guard.editing_speaker_history_session_id = Some(session_id);
                }
                win.set_editing_speaker_id(SharedString::from(speaker_id));
                win.set_editing_speaker_label(speaker_label);
                win.set_merge_target_labels(ModelRc::from(Rc::new(VecModel::from(target_labels))));
                win.set_merge_target_index(0);
                win.set_speaker_dialog_open(true);
            });
        }

        // Save Speaker Rename
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_save_speaker_rename(move |speaker_id, new_label| {
                let (history_session_id, current_session_id, history_page) = {
                    let mut guard = ctrl.data.lock();
                    (
                        guard.editing_speaker_history_session_id.take(),
                        guard.current_session_id.clone(),
                        guard.history_caption_page,
                    )
                };
                let session_id = history_session_id
                    .as_deref()
                    .unwrap_or(current_session_id.as_str());
                if history_session_id.is_none() {
                    let _ = ctrl.pipeline.rename_speaker(&speaker_id, &new_label);
                }
                ctrl.storage_handle
                    .rename_speaker(session_id, &speaker_id, &new_label);
                if let Some(win) = ui_w.upgrade() {
                    win.set_speaker_dialog_open(false);
                    if let Some(session_id) = history_session_id {
                        win.set_history_status_message(SharedString::from(
                            ctrl.localized_text("Speaker label updated."),
                        ));
                        ctrl.load_history_captions(ui_w.clone(), session_id, history_page);
                    }
                }
            });
        }

        // Merge Speaker
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_merge_speaker(move |source_id, target_idx| {
                let (target_id, target_label, history_session_id, current_session_id, history_page) = {
                    let mut guard = ctrl.data.lock();
                    let target_idx = usize::try_from(target_idx).ok();
                    let target_id = target_idx
                        .and_then(|index| guard.merge_target_ids.get(index).cloned());
                    let target_label = target_idx
                        .and_then(|index| guard.merge_target_labels.get(index).cloned())
                        .unwrap_or_else(|| "Speaker".to_string());
                    let history_session_id = guard.editing_speaker_history_session_id.take();
                    (
                        target_id,
                        target_label,
                        history_session_id,
                        guard.current_session_id.clone(),
                        guard.history_caption_page,
                    )
                };

                if let Some(target_id) = target_id {
                    if let Some(session_id) = history_session_id {
                        ctrl.storage_handle.merge_speakers(
                            &session_id,
                            &source_id,
                            &target_id,
                            &target_label,
                        );
                        if let Some(win) = ui_w.upgrade() {
                            win.set_history_status_message(SharedString::from(
                                ctrl.localized_text("Speakers merged."),
                            ));
                            ctrl.load_history_captions(ui_w.clone(), session_id, history_page);
                        }
                    } else {
                        let _ = ctrl.pipeline.merge_speakers(&source_id, &target_id);
                        ctrl.storage_handle.merge_speakers(
                            &current_session_id,
                            &source_id,
                            &target_id,
                            &target_label,
                        );
                    }
                }
                if let Some(win) = ui_w.upgrade() {
                    win.set_speaker_dialog_open(false);
                }
            });
        }

        // Floating captions
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_toggle_overlay(move || {
                let Some(win) = ui_w.upgrade() else { return };
                ctrl.toggle_overlay_window(&win, ui_w.clone());
            });
        }
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_overlay_settings_changed(move || {
                if let Some(win) = ui_w.upgrade() {
                    ctrl.refresh_live_banner(&win);
                    ctrl.sync_overlay(&win);
                }
            });
        }
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_caption_banner_width_changed(move |width_px| {
                let clamped = width_px.max(240.0);
                let changed = {
                    let mut guard = ctrl.data.lock();
                    if (guard.banner_width_px - clamped).abs() >= 4.0 {
                        guard.banner_width_px = clamped;
                        true
                    } else {
                        false
                    }
                };
                if changed && let Some(win) = ui_w.upgrade() {
                    ctrl.refresh_live_banner(&win);
                }
            });
        }

        // Open / Refresh Histories
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_open_histories(move || {
                if let Some(win) = ui_w.upgrade() {
                    win.set_history_status_message(SharedString::from(""));
                }
                ctrl.load_history_sessions(ui_w.clone(), 1, false);
            });
        }

        // Refresh History
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_refresh_history(move || {
                if let Some(win) = ui_w.upgrade() {
                    win.set_history_status_message(SharedString::from(""));
                }
                ctrl.load_history_sessions(ui_w.clone(), 1, true);
            });
        }

        // Select a History Session
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_select_history_session(move |session_id| {
                if let Some(win) = ui_w.upgrade() {
                    win.set_history_status_message(SharedString::from(""));
                }
                ctrl.load_history_captions(ui_w.clone(), session_id.to_string(), 1);
            });
        }

        // Paginate History Sessions
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_change_history_session_page(move |new_page| {
                ctrl.load_history_sessions(ui_w.clone(), new_page.max(1) as usize, false);
            });
        }

        // Paginate History Captions
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_change_history_caption_page(move |new_page| {
                let selected_id = ctrl.data.lock().history_selected_session_id.clone();
                if let Some(sid) = selected_id {
                    ctrl.load_history_captions(ui_w.clone(), sid, new_page.max(1) as usize);
                }
            });
        }

        // Export History Session to WebVTT
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_export_history_vtt(move |session_id, mode_idx| {
                ctrl.handle_export_history_vtt(ui_w.clone(), session_id.to_string(), mode_idx);
            });
        }

        // Rename History Session
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_rename_history_session(move |session_id, new_title| {
                ctrl.handle_rename_history_session(
                    ui_w.clone(),
                    session_id.to_string(),
                    new_title.to_string(),
                );
            });
        }

        // Delete History Session
        {
            let ctrl = Arc::clone(self);
            let ui_w = ui_weak.clone();
            ui.on_delete_history_session(move |session_id| {
                ctrl.handle_delete_history_session(ui_w.clone(), session_id.to_string());
            });
        }
    }

    fn set_settings_status(
        &self,
        win: &AppWindow,
        text: impl Into<SharedString>,
        is_error: bool,
    ) {
        win.set_settings_status_text(text.into());
        win.set_settings_status_is_error(is_error);
    }

    fn set_audio_error(&self, win: &AppWindow, msg: &str) {
        win.set_notification_text(SharedString::from(msg));
        win.set_error_banner_text(SharedString::from(msg));
        if win.get_settings_page_open() {
            self.set_settings_status(win, msg, true);
        }
    }

    fn clear_audio_error(win: &AppWindow) {
        win.set_error_banner_text(SharedString::from(""));
    }

    fn microphone_permission_error_message(&self, state: MicrophonePermissionState) -> String {
        match state {
            MicrophonePermissionState::MissingUsageDescription => {
                self.localized_text("App bundle is missing NSMicrophoneUsageDescription in Info.plist.")
            }
            MicrophonePermissionState::Denied | MicrophonePermissionState::Restricted => {
                #[cfg(target_os = "macos")]
                {
                    self.localized_text(
                        "Microphone permission is required. Enable Open Caption in System Settings → Privacy & Security → Microphone.",
                    )
                }
                #[cfg(target_os = "windows")]
                {
                    self.localized_text(
                        "Microphone permission is required. Enable microphone access for desktop apps in Settings → Privacy & security → Microphone.",
                    )
                }
                #[cfg(not(any(target_os = "macos", target_os = "windows")))]
                {
                    self.localized_text(
                        "Microphone permission is denied. Check PipeWire/PulseAudio permissions or ensure your user belongs to the audio group.",
                    )
                }
            }
            MicrophonePermissionState::Granted | MicrophonePermissionState::NotDetermined => {
                String::new()
            }
        }
    }

    fn resolve_selected_devices(
        &self,
        win: &AppWindow,
    ) -> (Option<String>, String, bool, Option<String>) {
        let guard = self.data.lock();
        let pri_idx = usize::try_from(win.get_primary_device_index()).ok();
        let sec_idx = usize::try_from(win.get_secondary_device_index()).ok();
        let pri_dev = pri_idx.and_then(|i| guard.devices.get(i));
        let pri = pri_dev.map(|d| d.id.clone());
        let pri_name = pri_dev
            .map(|d| {
                if d.is_system_capture {
                    guard.ui_language.text("macOS System Audio").into_owned()
                } else {
                    format_device_label(d)
                }
            })
            .unwrap_or_default();
        let pri_is_sys = pri_dev.is_some_and(|d| d.is_system_capture || d.is_loopback);
        let sec = sec_idx
            .and_then(|i| i.checked_sub(1))
            .and_then(|i| guard.secondary_devices.get(i))
            .map(|d| d.id.clone());
        (pri, pri_name, pri_is_sys, sec)
    }

    fn stop_mic_check(&self, win: &AppWindow) {
        self.capture.lock().stop_mic_check();
        {
            let mut guard = self.data.lock();
            guard.mic_check_active = false;
            guard.smoothed_mic_level = 0.0;
        }
        win.set_mic_check_active(false);
        win.set_mic_level(0.0);
    }

    fn handle_toggle_mic_check(self: &Arc<Self>, win: &AppWindow, enabled: bool) {
        self.start_mic_check_with_prompt(win, enabled, true);
    }

    fn start_mic_check_with_prompt(
        self: &Arc<Self>,
        win: &AppWindow,
        enabled: bool,
        allow_permission_prompt: bool,
    ) {
        if !enabled || self.pipeline.session_active() {
            self.stop_mic_check(win);
            return;
        }

        Self::clear_audio_error(win);

        let (primary_id, _primary_name, primary_is_system, mut secondary_id) =
            self.resolve_selected_devices(win);

        let target_id = if let Some(sec) = secondary_id.take() {
            Some(sec)
        } else if !primary_is_system && primary_id.is_some() {
            primary_id
        } else {
            let auto_mic = {
                let guard = self.data.lock();
                guard
                    .secondary_devices
                    .iter()
                    .enumerate()
                    .find(|(_, d)| d.is_default && !d.is_loopback)
                    .or_else(|| {
                        guard
                            .secondary_devices
                            .iter()
                            .enumerate()
                            .find(|(_, d)| !d.is_loopback)
                    })
                    .map(|(idx, d)| (idx, d.id.clone()))
            };
            if let Some((idx, id)) = auto_mic {
                win.set_secondary_device_index((idx + 1) as i32);
                Some(id)
            } else {
                None
            }
        };

        let Some(mic_id) = target_id else {
            self.stop_mic_check(win);
            let msg = self.localized_text("No microphone device is available.");
            self.set_audio_error(win, &msg);
            return;
        };

        match microphone_permission_state() {
            MicrophonePermissionState::Granted => {}
            MicrophonePermissionState::NotDetermined if allow_permission_prompt => {
                self.stop_mic_check(win);
                let pending_msg = self.localized_text("Requesting microphone permission…");
                win.set_notification_text(SharedString::from(pending_msg.as_str()));
                if win.get_settings_page_open() {
                    self.set_settings_status(win, pending_msg, false);
                }
                let ctrl = Arc::clone(self);
                let ui_weak = win.as_weak();
                request_microphone_permission(Box::new(move |granted| {
                    let _ = slint::invoke_from_event_loop(move || {
                        let Some(win) = ui_weak.upgrade() else { return };
                        if granted {
                            ctrl.start_mic_check_with_prompt(&win, true, false);
                        } else {
                            let detail = ctrl.microphone_permission_error_message(
                                MicrophonePermissionState::Denied,
                            );
                            let msg = ctrl.localized_format(
                                "Microphone check failed: {error}",
                                &[("error", detail.as_str())],
                            );
                            ctrl.set_audio_error(&win, &msg);
                            error!("Mic check failed: permission denied");
                        }
                    });
                }));
                return;
            }
            MicrophonePermissionState::NotDetermined => {}
            state @ (MicrophonePermissionState::Denied
            | MicrophonePermissionState::Restricted
            | MicrophonePermissionState::MissingUsageDescription) => {
                self.stop_mic_check(win);
                let detail = self.microphone_permission_error_message(state);
                let msg = self.localized_format(
                    "Microphone check failed: {error}",
                    &[("error", detail.as_str())],
                );
                self.set_audio_error(win, &msg);
                error!("Mic check blocked by macOS permission state: {state:?}");
                return;
            }
        }

        {
            let mut guard = self.data.lock();
            guard.smoothed_mic_level = 0.0;
        }
        win.set_mic_level(0.0);

        let tx = self.event_tx.clone();
        let pipe = Arc::clone(&self.pipeline);
        let mut mic_denoiser = NeuralDenoiser::new();
        let res = self.capture.lock().start_mic_check(
            Some(mic_id.as_str()),
            Box::new(move |role, samples| {
                let rms = if pipe.noise_canceling_enabled() {
                    let (denoised, _) = mic_denoiser.process_exact_length(samples);
                    compute_rms(&denoised)
                } else {
                    compute_rms(samples)
                };
                let _ = tx.try_send(PipelineEvent::AudioLevel { role, rms });
            }),
        );

        match res {
            Ok(()) => {
                Self::clear_audio_error(win);
                self.data.lock().mic_check_active = true;
                win.set_mic_check_active(true);
                if win.get_settings_page_open() {
                    self.set_settings_status(win, "", false);
                }
                info!("Mic check started (device={mic_id})");
            }
            Err(err) => {
                self.stop_mic_check(win);
                let msg = self.localized_format(
                    "Microphone check failed: {error}",
                    &[("error", &err.to_string())],
                );
                self.set_audio_error(win, &msg);
                error!("Mic check failed: {err}");
            }
        }
    }

    #[cfg(target_os = "macos")]
    fn request_startup_permissions(self: &Arc<Self>, win: &AppWindow) {
        static SCREEN_PROMPTED: AtomicBool = AtomicBool::new(false);

        let request_screen_once = |ctrl: &Arc<Self>, win: &AppWindow| {
            if has_system_audio_permission() || SCREEN_PROMPTED.swap(true, Ordering::SeqCst) {
                return;
            }
            if request_system_audio_permission() {
                if let Ok((devices, sck_ok)) = ctrl.scan_device_list() {
                    let (_, prev_secondary) = ctrl.selected_device_ids(win);
                    ctrl.apply_device_list(win, None, prev_secondary, devices, sck_ok);
                }
            }
        };

        if microphone_permission_state() == MicrophonePermissionState::NotDetermined {
            let ctrl = Arc::clone(self);
            let ui_weak = win.as_weak();
            request_microphone_permission(Box::new(move |_granted| {
                let _ = slint::invoke_from_event_loop(move || {
                    let Some(win) = ui_weak.upgrade() else { return };
                    if has_system_audio_permission() || SCREEN_PROMPTED.swap(true, Ordering::SeqCst) {
                        return;
                    }
                    if request_system_audio_permission() {
                        if let Ok((devices, sck_ok)) = ctrl.scan_device_list() {
                            let (_, prev_secondary) = ctrl.selected_device_ids(&win);
                            ctrl.apply_device_list(&win, None, prev_secondary, devices, sck_ok);
                        }
                    }
                });
            }));
        } else {
            request_screen_once(self, win);
        }
    }

    fn handle_devices_changed(self: &Arc<Self>, win: &AppWindow) {
        if self.stopping.load(Ordering::Acquire) {
            return;
        }
        let (primary_id, primary_name, primary_is_system, secondary_id) =
            self.resolve_selected_devices(win);

        #[cfg(target_os = "macos")]
        if !self.pipeline.session_active() && primary_is_system && !has_system_audio_permission() {
            if !request_system_audio_permission() {
                let msg = self.localized_text(
                    "Screen Recording permission is required for system audio. Enable Open Caption in System Settings → Privacy & Security → Screen Recording, then restart the app.",
                );
                win.set_notification_text(SharedString::from(msg.as_str()));
                if win.get_settings_page_open() {
                    self.set_settings_status(win, msg, true);
                }
            }
        }

        if !self.pipeline.session_active() {
            let mic_checking = {
                let mut guard = self.data.lock();
                guard.primary_is_system = primary_is_system;
                guard.mic_check_active
            };
            if mic_checking {
                if secondary_id.is_some() || !primary_is_system {
                    self.handle_toggle_mic_check(win, true);
                } else {
                    self.stop_mic_check(win);
                }
            }
            if !primary_name.is_empty() && win.get_error_banner_text().is_empty() {
                let msg = self.localized_format(
                    "Audio source: {name}",
                    &[("name", primary_name.as_str())],
                );
                win.set_notification_text(SharedString::from(msg.as_str()));
                if win.get_settings_page_open() {
                    self.set_settings_status(win, msg, false);
                }
            }
            return;
        }

        let dual_input = secondary_id
            .as_deref()
            .is_some_and(|s| primary_id.as_deref().is_none_or(|p| p != s));

        {
            let mut guard = self.data.lock();
            guard.primary_is_system = primary_is_system;
            guard.smoothed_system_level = 0.0;
            guard.smoothed_mic_level = 0.0;
        }
        win.set_audio_level(0.0);
        win.set_system_audio_level(0.0);
        win.set_mic_level(0.0);

        // Stop active capture first, flush & reconfigure segmenter channel roles (Loopback vs Mixed),
        // then immediately open the newly selected stream(s) without interrupting the recording session.
        self.capture.lock().stop();
        self.pipeline.reconfigure_audio_input(dual_input);

        let pipe_cb = Arc::clone(&self.pipeline);
        let start_res = self.capture.lock().start(
            primary_id.as_deref(),
            secondary_id.as_deref(),
            Box::new(move |role, samples| {
                pipe_cb.push_audio_block(role, samples);
            }),
        );

        match start_res {
            Ok(()) => {
                Self::clear_audio_error(win);
                let msg = self.localized_format(
                    "Audio active: {name}",
                    &[("name", primary_name.as_str())],
                );
                win.set_notification_text(SharedString::from(msg.as_str()));
                if win.get_settings_page_open() {
                    self.set_settings_status(win, msg, false);
                }
                info!(
                    "Audio devices switched live (dual_input={dual_input}, primary={primary_id:?}, secondary={secondary_id:?})"
                );
            }
            Err(err) => {
                self.stop_recording(win, |ctrl, win, count| ctrl.show_final_timeline(win, count));
                let msg = self.localized_format(
                    "Failed to switch audio: {error}",
                    &[("error", &err.to_string())],
                );
                self.set_audio_error(win, &msg);
                error!("Live audio device switch failed: {err}");
            }
        }
    }

    fn reset_meeting_view(&self, win: &AppWindow) {
        let _ = self.pipeline.clear();
        {
            let mut guard = self.data.lock();
            guard.latest_live = None;
            guard.mic_check_active = false;
            guard.smoothed_system_level = 0.0;
            guard.smoothed_mic_level = 0.0;
        }
        win.set_is_recording(false);
        win.set_mic_check_active(false);
        win.set_recording_seconds(0);
        win.set_audio_level(0.0);
        win.set_system_audio_level(0.0);
        win.set_mic_level(0.0);
        win.set_timeline_rows(ModelRc::from(Rc::new(VecModel::<CaptionRow>::default())));
        win.set_timeline_total_count(0);
        win.set_live_has_caption(false);
        win.set_live_source_text(SharedString::from(self.localized_text("Waiting…")));
        win.set_live_translated_text(SharedString::from(""));
        win.set_live_timestamp(SharedString::from("--:--"));
        win.set_live_has_speaker(false);
        win.set_live_gloss_lines(ModelRc::from(Rc::new(VecModel::<GlossLine>::default())));
        self.sync_overlay(win);
    }

    fn show_final_timeline(&self, win: &AppWindow, count: usize) {
        let items = self.pipeline.recent_history(LIVE_TIMELINE_WINDOW_SIZE);
        Self::replace_timeline(win, &items, count);
    }

    fn handle_new_meeting(self: &Arc<Self>, win: &AppWindow) {
        if self.pipeline.session_active() {
            self.stop_recording(win, |ctrl, win, _| ctrl.begin_new_meeting(win));
        } else if !self.stopping.load(Ordering::Acquire) {
            self.stop_mic_check(win);
            self.begin_new_meeting(win);
        }
    }

    fn begin_new_meeting(&self, win: &AppWindow) {
        self.reset_meeting_view(win);

        let new_session_id = uuid::Uuid::new_v4().to_string();
        self.data.lock().current_session_id = new_session_id;

        let cleared = self.localized_text("Session cleared.");
        win.set_notification_text(SharedString::from(cleared.as_str()));
        if win.get_settings_page_open() {
            self.set_settings_status(win, cleared, false);
        }
    }

    fn handle_toggle_recording(self: &Arc<Self>, win: &AppWindow) {
        self.toggle_recording_with_prompt(win, true);
    }

    fn toggle_recording_with_prompt(
        self: &Arc<Self>,
        win: &AppWindow,
        allow_permission_prompt: bool,
    ) {
        if self.pipeline.session_active() {
            self.stop_recording(win, |ctrl, win, count| {
                ctrl.show_final_timeline(win, count);
                win.set_notification_text(SharedString::from(ctrl.localized_format(
                    "Session stopped ({count} segments).",
                    &[("count", &count.to_string())],
                )));
            });
            return;
        }
        if self.stopping.load(Ordering::Acquire) {
            return;
        }

        Self::clear_audio_error(win);
        self.stop_mic_check(win);

        let (primary_id, primary_name, primary_is_system, secondary_id) =
            self.resolve_selected_devices(win);

        #[cfg(target_os = "macos")]
        if primary_is_system && !has_system_audio_permission() {
            if !request_system_audio_permission() {
                let msg = self.localized_text(
                    "Screen Recording permission is required for system audio. Enable Open Caption in System Settings → Privacy & Security → Screen Recording, then restart the app.",
                );
                self.set_audio_error(win, &msg);
                return;
            }
        }

        let uses_coreaudio_input = secondary_id.is_some()
            || primary_id.as_deref() != Some(mn_audio::device::MACOS_SCK_DEVICE_ID);
        if uses_coreaudio_input {
            match microphone_permission_state() {
                MicrophonePermissionState::Granted => {}
                MicrophonePermissionState::NotDetermined if allow_permission_prompt => {
                    let pending_msg = self.localized_text("Requesting microphone permission…");
                    win.set_notification_text(SharedString::from(pending_msg.as_str()));
                    if win.get_settings_page_open() {
                        self.set_settings_status(win, pending_msg, false);
                    }
                    let ctrl = Arc::clone(self);
                    let ui_weak = win.as_weak();
                    request_microphone_permission(Box::new(move |granted| {
                        let _ = slint::invoke_from_event_loop(move || {
                            let Some(win) = ui_weak.upgrade() else { return };
                            if granted {
                                if !ctrl.pipeline.session_active() {
                                    ctrl.toggle_recording_with_prompt(&win, false);
                                }
                            } else {
                                let detail = ctrl.microphone_permission_error_message(
                                    MicrophonePermissionState::Denied,
                                );
                                let msg = ctrl.localized_format(
                                    "Failed to open audio: {error}",
                                    &[("error", detail.as_str())],
                                );
                                ctrl.set_audio_error(&win, &msg);
                                error!("Audio start failed: microphone permission denied");
                            }
                        });
                    }));
                    return;
                }
                MicrophonePermissionState::NotDetermined => {}
                state @ (MicrophonePermissionState::Denied
                | MicrophonePermissionState::Restricted
                | MicrophonePermissionState::MissingUsageDescription) => {
                    let detail = self.microphone_permission_error_message(state);
                    let msg = self.localized_format(
                        "Failed to open audio: {error}",
                        &[("error", detail.as_str())],
                    );
                    self.set_audio_error(win, &msg);
                    error!("Audio start blocked by macOS permission state: {state:?}");
                    return;
                }
            }
        }

        if self.pipeline.history_len() > 0
            || win.get_timeline_total_count() > 0
            || win.get_live_has_caption()
        {
            self.reset_meeting_view(win);
        }
        win.set_recording_seconds(0);

        let new_session_id = uuid::Uuid::new_v4().to_string();
        {
            let mut guard = self.data.lock();
            guard.primary_is_system = primary_is_system;
            guard.smoothed_system_level = 0.0;
            guard.smoothed_mic_level = 0.0;
            guard.current_session_id = new_session_id.clone();
        }

        let languages = self.pipeline.languages();
        let session = SessionRecord::new(
            &new_session_id,
            format!("Meeting {}", chrono::Local::now().format("%Y-%m-%d %H:%M")),
            &languages.source,
            &languages.target,
        );
        self.storage_handle.start_session(session);
        let _ = self.event_tx.send(PipelineEvent::SessionStarted {
            session_id: new_session_id.clone(),
        });

        let dual_input = secondary_id
            .as_deref()
            .is_some_and(|s| primary_id.as_deref().is_none_or(|p| p != s));

        self.pipeline.start_session(dual_input);

        let pipe_cb = Arc::clone(&self.pipeline);
        let start_res = self.capture.lock().start(
            primary_id.as_deref(),
            secondary_id.as_deref(),
            Box::new(move |role, samples| {
                pipe_cb.push_audio_block(role, samples);
            }),
        );

        match start_res {
            Ok(()) => {
                Self::clear_audio_error(win);
                win.set_is_recording(true);
                win.set_notification_text(SharedString::from(
                    self.localized_format("Recording: {name}", &[("name", primary_name.as_str())]),
                ));
                info!(
                    "Recording started (dual_input={dual_input}, primary={primary_id:?}, secondary={secondary_id:?})"
                );
            }
            Err(err) => {
                let _ = self.pipeline.stop_session();
                self.discard_unused_session(new_session_id);
                win.set_is_recording(false);
                win.set_audio_level(0.0);
                win.set_system_audio_level(0.0);
                win.set_mic_level(0.0);
                let msg = self.localized_format(
                    "Failed to open audio: {error}",
                    &[("error", &err.to_string())],
                );
                self.set_audio_error(win, &msg);
                error!("Audio start failed: {err}");
            }
        }
    }

    /// Remove the row of a recording that never produced audio.
    fn discard_unused_session(self: &Arc<Self>, session_id: String) {
        let ctrl = Arc::clone(self);
        thread::spawn(move || {
            ctrl.storage_handle.flush_sync();
            if let Err(err) = ctrl.repository.delete_session(&session_id) {
                warn!("Failed to remove unused session {session_id}: {err}");
            }
        });
    }

    #[cfg(target_os = "macos")]
    fn apply_overlay_pin(overlay: &OverlayHudWindow, pinned: bool) {
        crate::platform::set_caption_overlay_spaces(overlay.window(), pinned);
        // Re-assert NSStatusWindowLevel after Slint/winit completes its always-on-top sync pass.
        let weak = overlay.as_weak();
        slint::Timer::single_shot(Duration::from_millis(25), move || {
            if let Some(overlay) = weak.upgrade() {
                crate::platform::set_caption_overlay_spaces(overlay.window(), overlay.get_pinned());
            }
        });
    }

    fn toggle_overlay_window(&self, main_win: &AppWindow, main_weak: Weak<AppWindow>) {
        if main_win.get_overlay_open() {
            OVERLAY_HUD.with(|cell| {
                if let Some(overlay) = cell.borrow().as_ref() {
                    overlay.set_language_menu_open(false);
                    let _ = overlay.hide();
                }
            });
            main_win.set_overlay_open(false);
            return;
        }

        let result = OVERLAY_HUD.with(|cell| -> Result<()> {
            if let Some(overlay) = cell.borrow().as_ref() {
                Self::set_overlay_theme_for_window(
                    overlay,
                    self.current_ui_theme(),
                    self.current_resolved_is_dark(),
                );
                overlay.show()?;
                #[cfg(target_os = "macos")]
                Self::apply_overlay_pin(overlay, overlay.get_pinned());
                return Ok(());
            }

            let overlay = OverlayHudWindow::new()?;
            Self::set_overlay_localization_for_window(&overlay, self.current_ui_language());
            Self::set_overlay_theme_for_window(
                &overlay,
                self.current_ui_theme(),
                self.current_resolved_is_dark(),
            );
            let codes: Vec<SharedString> = LANGUAGE_CODES
                .iter()
                .map(|code| SharedString::from(code.to_ascii_uppercase()))
                .collect();
            overlay.set_language_codes(ModelRc::from(Rc::new(VecModel::from(codes))));
            overlay.set_language_options(main_win.get_language_options());

            let main = main_weak.clone();
            overlay.on_languages_changed(move |source, target| {
                if let Some(win) = main.upgrade() {
                    win.set_source_lang_index(source);
                    win.set_target_lang_index(target);
                    win.invoke_languages_changed(source, target);
                }
            });

            let main = main_weak.clone();
            overlay.on_toggle_gloss(move || {
                if let Some(win) = main.upgrade() {
                    win.set_gloss_enabled(!win.get_gloss_enabled());
                }
            });

            #[cfg(target_os = "macos")]
            {
                let weak = overlay.as_weak();
                overlay.on_pin_changed(move |pinned| {
                    if let Some(overlay) = weak.upgrade() {
                        Self::apply_overlay_pin(&overlay, pinned);
                    }
                });
            }

            {
                let weak = overlay.as_weak();
                overlay.on_resize_started(move |_edge| {
                    if let Some(overlay) = weak.upgrade() {
                        crate::platform::begin_caption_overlay_resize(overlay.window());
                    }
                });
            }
            {
                let weak = overlay.as_weak();
                overlay.on_resize_moved(move |edge| {
                    if let Some(overlay) = weak.upgrade() {
                        crate::platform::update_caption_overlay_resize(
                            overlay.window(),
                            edge.as_str(),
                        );
                    }
                });
            }
            overlay.on_resize_ended(|| {
                crate::platform::end_caption_overlay_resize();
            });

            {
                let weak = overlay.as_weak();
                let main = main_weak.clone();
                let data_ref = Arc::clone(&self.data);
                overlay.on_viewport_changed(move |_w, _h| {
                    if let (Some(overlay), Some(win)) = (weak.upgrade(), main.upgrade()) {
                        let data = data_ref.lock();
                        Self::render_overlay_content(&overlay, &win, &data);
                    }
                });
            }

            let main = main_weak.clone();
            let weak = overlay.as_weak();
            overlay.on_close_requested(move || {
                if let Some(overlay) = weak.upgrade() {
                    overlay.set_language_menu_open(false);
                    let _ = overlay.hide();
                }
                if let Some(win) = main.upgrade() {
                    win.set_overlay_open(false);
                }
            });

            let weak = overlay.as_weak();
            overlay.window().on_close_requested(move || {
                if let Some(overlay) = weak.upgrade() {
                    overlay.set_language_menu_open(false);
                }
                if let Some(win) = main_weak.upgrade() {
                    win.set_overlay_open(false);
                }
                slint::CloseRequestResponse::HideWindow
            });

            overlay.show()?;
            place_caption_overlay(
                overlay.window(),
                main_win.window(),
                slint::LogicalSize::new(overlay.get_panel_width(), overlay.get_panel_height()),
            );
            #[cfg(target_os = "macos")]
            Self::apply_overlay_pin(&overlay, overlay.get_pinned());
            *cell.borrow_mut() = Some(overlay);
            Ok(())
        });

        match result {
            Ok(()) => {
                main_win.set_overlay_open(true);
                self.sync_overlay(main_win);
            }
            Err(err) => {
                warn!("Failed to show caption overlay: {err}");
                let msg = self.localized_text("Failed to open floating caption.");
                main_win.set_notification_text(SharedString::from(msg.as_str()));
                if main_win.get_settings_page_open() {
                    self.set_settings_status(main_win, msg, true);
                }
            }
        }
    }

    fn render_overlay_content(overlay: &OverlayHudWindow, win: &AppWindow, data: &ControllerData) {
        let source_idx = win.get_source_lang_index();
        let target_idx = win.get_target_lang_index();
        overlay.set_source_lang_index(source_idx);
        overlay.set_target_lang_index(target_idx);
        overlay.set_gloss_enabled(win.get_gloss_enabled());
        overlay.set_recording(win.get_is_recording());

        let source = language_code_at(source_idx);
        let target = language_code_at(target_idx);
        let waiting = data.ui_language.text("Waiting…");
        let item = data
            .latest_live
            .as_ref()
            .filter(|item| item.source_lang == source);
        let has_caption = item.is_some_and(|it| !it.english.trim().is_empty());
        let text = if has_caption {
            item.map_or(waiting.as_ref(), |it| it.english.as_str())
        } else {
            waiting.as_ref()
        };
        let speaker = item
            .and_then(|item| item.speaker_label.as_deref())
            .unwrap_or("");
        let translation = item
            .filter(|item| source != target && item.target_lang == target)
            .map_or("", |item| item.indonesian.as_str());

        overlay.set_has_caption(has_caption);
        overlay.set_source_text(text.into());
        overlay.set_speaker_label(speaker.into());
        overlay.set_translated_text(translation.into());

        let gloss_words = item
            .filter(|item| has_caption && source != target && item.target_lang == target)
            .and_then(|item| item.words.as_deref())
            .unwrap_or(&[]);
        let content_width_px = overlay.get_caption_content_width().max(200.0);
        let effective_scale = (22.0 / 26.0) * overlay.get_font_scale().clamp(0.72, 2.2);
        let wrapped = wrap_gloss_lines_scaled(gloss_words, content_width_px, effective_scale);
        let gloss_lines: Vec<GlossLine> = wrapped
            .into_iter()
            .map(|line| {
                let rows: Vec<GlossRow> = line
                    .into_iter()
                    .map(|g| GlossRow {
                        en: SharedString::from(g.en.as_str()),
                        id: SharedString::from(g.id.as_str()),
                    })
                    .collect();
                GlossLine {
                    words: ModelRc::from(Rc::new(VecModel::from(rows))),
                }
            })
            .collect();
        overlay.set_gloss_lines(ModelRc::from(Rc::new(VecModel::from(gloss_lines))));
    }

    fn sync_overlay(&self, win: &AppWindow) {
        if !win.get_overlay_open() {
            return;
        }
        OVERLAY_HUD.with(|cell| {
            let overlay = cell.borrow();
            let Some(overlay) = overlay.as_ref() else {
                return;
            };
            let data = self.data.lock();
            Self::render_overlay_content(overlay, win, &data);
        });
    }

    fn persist_segment_if_changed(
        &self,
        persisted: &mut HashMap<u64, u64>,
        session_id: &str,
        item: &CaptionItem,
    ) {
        let rec = segment_record(session_id, item);
        let fingerprint = segment_fingerprint(&rec);
        if persisted.insert(item.id, fingerprint) != Some(fingerprint) {
            self.storage_handle.upsert_segment(rec);
        }
    }

    fn spawn_event_pump(self: &Arc<Self>, ui_weak: Weak<AppWindow>, rx: Receiver<PipelineEvent>) {
        let ctrl = Arc::clone(self);
        thread::Builder::new()
            .name("mn-ui-events".to_string())
            .spawn(move || {
                let mut persisted_segments: HashMap<u64, u64> = HashMap::new();
                let mut session_id = ctrl.data.lock().current_session_id.clone();
                let mut pending_audio: HashMap<ChannelRole, f32> = HashMap::new();
                let mut last_audio_ui_at = Instant::now() - AUDIO_LEVEL_UI_INTERVAL;

                while let Ok(first_evt) = rx.recv() {
                    let mut raw_batch = Vec::with_capacity(16);
                    raw_batch.push(first_evt);
                    while raw_batch.len() < UI_EVENT_BATCH_LIMIT {
                        match rx.try_recv() {
                            Ok(next) => raw_batch.push(next),
                            Err(_) => break,
                        }
                    }

                    let mut ui_batch: Vec<PipelineEvent> = Vec::with_capacity(raw_batch.len());
                    let mut partial_pos: HashMap<u64, usize> = HashMap::new();
                    let mut updated_pos: HashMap<u64, usize> = HashMap::new();

                    for evt in raw_batch {
                        match evt {
                            PipelineEvent::SessionStarted { session_id: started } => {
                                session_id = started;
                                persisted_segments = HashMap::new();
                            }
                            PipelineEvent::GlossaryCached(entries) => {
                                ctrl.storage_handle.cache_glossary_entries(entries);
                            }
                            PipelineEvent::AudioLevel { role, rms } => {
                                pending_audio.insert(role, rms);
                            }
                            PipelineEvent::Cleared { epoch } => {
                                persisted_segments.clear();
                                partial_pos.clear();
                                updated_pos.clear();
                                ui_batch.push(PipelineEvent::Cleared { epoch });
                            }
                            PipelineEvent::CaptionPartial(item) => {
                                let id = item.id;
                                if let Some(&pos) = partial_pos.get(&id) {
                                    ui_batch[pos] = PipelineEvent::CaptionPartial(item);
                                } else {
                                    partial_pos.insert(id, ui_batch.len());
                                    ui_batch.push(PipelineEvent::CaptionPartial(item));
                                }
                            }
                            PipelineEvent::CaptionAdded(item) => {
                                ctrl.persist_segment_if_changed(
                                    &mut persisted_segments,
                                    &session_id,
                                    &item,
                                );
                                ui_batch.push(PipelineEvent::CaptionAdded(item));
                            }
                            PipelineEvent::CaptionUpdated(item) => {
                                ctrl.persist_segment_if_changed(
                                    &mut persisted_segments,
                                    &session_id,
                                    &item,
                                );
                                let id = item.id;
                                if let Some(&pos) = updated_pos.get(&id) {
                                    ui_batch[pos] = PipelineEvent::CaptionUpdated(item);
                                } else {
                                    updated_pos.insert(id, ui_batch.len());
                                    ui_batch.push(PipelineEvent::CaptionUpdated(item));
                                }
                            }
                            other => {
                                ui_batch.push(other);
                            }
                        }
                    }

                    if !pending_audio.is_empty()
                        && (!ui_batch.is_empty()
                            || last_audio_ui_at.elapsed() >= AUDIO_LEVEL_UI_INTERVAL)
                    {
                        for (role, rms) in pending_audio.drain() {
                            ui_batch.push(PipelineEvent::AudioLevel { role, rms });
                        }
                        last_audio_ui_at = Instant::now();
                    }

                    if ui_batch.is_empty() {
                        continue;
                    }

                    let ui_w = ui_weak.clone();
                    let ctrl_ui = Arc::clone(&ctrl);
                    let _ = slint::invoke_from_event_loop(move || {
                        let Some(win) = ui_w.upgrade() else { return };
                        for evt in ui_batch {
                            ctrl_ui.apply_pipeline_event(&win, evt);
                        }
                    });
                }
            })
            .expect("spawn mn-ui-events thread");
    }

    fn apply_pipeline_event(&self, win: &AppWindow, evt: PipelineEvent) {
        match evt {
            PipelineEvent::AudioLevel { role, rms } => {
                let session_active = self.pipeline.session_active();
                let target = rms_to_meter(rms);
                let (sys_lvl, mic_lvl) = {
                    let mut guard = self.data.lock();
                    if !session_active && !guard.mic_check_active {
                        return;
                    }
                    match role {
                        ChannelRole::Mic => {
                            guard.smoothed_mic_level =
                                smooth_level(guard.smoothed_mic_level, target);
                        }
                        ChannelRole::Loopback => {
                            guard.smoothed_system_level =
                                smooth_level(guard.smoothed_system_level, target);
                        }
                        ChannelRole::Mixed => {
                            guard.smoothed_system_level =
                                smooth_level(guard.smoothed_system_level, target);
                            if !guard.primary_is_system {
                                guard.smoothed_mic_level =
                                    smooth_level(guard.smoothed_mic_level, target);
                            }
                        }
                    }
                    (guard.smoothed_system_level, guard.smoothed_mic_level)
                };
                win.set_system_audio_level(sys_lvl);
                win.set_mic_level(mic_lvl);
                win.set_audio_level(sys_lvl.max(mic_lvl));
            }
            PipelineEvent::CaptionPartial(item) => {
                self.update_live_banner(win, &item);
            }
            PipelineEvent::CaptionAdded(item) => {
                self.update_live_banner(win, &item);
                let row = Self::to_caption_row(&item);
                let model = win.get_timeline_rows();
                if let Some(vec_model) = model.as_any().downcast_ref::<VecModel<CaptionRow>>() {
                    prepend_capped_timeline_row(vec_model, row, LIVE_TIMELINE_WINDOW_SIZE);
                } else {
                    win.set_timeline_rows(ModelRc::from(Rc::new(VecModel::from(vec![row]))));
                }
                let total = self.pipeline.history_len().max(win.get_timeline_rows().row_count());
                win.set_timeline_total_count(total as i32);
            }
            PipelineEvent::CaptionUpdated(item) => {
                if self
                    .data
                    .lock()
                    .latest_live
                    .as_ref()
                    .is_some_and(|cur| cur.id == item.id)
                {
                    self.update_live_banner(win, &item);
                }
                let updated_row = Self::to_caption_row(&item);
                let model = win.get_timeline_rows();
                if let Some(vec_model) = model.as_any().downcast_ref::<VecModel<CaptionRow>>() {
                    for idx in 0..vec_model.row_count() {
                        if let Some(existing) = vec_model.row_data(idx)
                            && existing.id == updated_row.id
                        {
                            vec_model.set_row_data(idx, updated_row);
                            break;
                        }
                    }
                }
            }
            PipelineEvent::SpeakersUpdated { .. } => {
                let total = self.pipeline.history_len();
                let items = self.pipeline.recent_history(LIVE_TIMELINE_WINDOW_SIZE);
                Self::replace_timeline(win, &items, total);
            }
            PipelineEvent::Cleared { .. } => {
                win.set_timeline_rows(ModelRc::from(Rc::new(VecModel::<CaptionRow>::default())));
                win.set_timeline_total_count(0);
                self.data.lock().latest_live = None;
                win.set_live_has_caption(false);
                win.set_live_source_text(SharedString::from(self.localized_text("Waiting…")));
                win.set_live_translated_text(SharedString::from(""));
                win.set_live_timestamp(SharedString::from("--:--"));
                win.set_live_has_speaker(false);
                win.set_live_gloss_lines(ModelRc::from(Rc::new(VecModel::<GlossLine>::default())));
                self.sync_overlay(win);
            }
            PipelineEvent::LanguagesChanged(_) => {}
            PipelineEvent::GlossaryCached(_) => {}
            PipelineEvent::SessionStarted { .. } => {}
        }
    }

    fn update_live_banner(&self, win: &AppWindow, item: &CaptionItem) {
        let (merged, banner_width_px) = {
            let mut guard = self.data.lock();
            let merged = merge_live_caption(guard.latest_live.as_ref(), item);
            guard.latest_live = Some(merged.clone());
            (merged, guard.banner_width_px)
        };
        self.sync_overlay(win);
        Self::render_live_banner(win, &merged, banner_width_px);
    }

    fn refresh_live_banner(&self, win: &AppWindow) {
        let snapshot = {
            let guard = self.data.lock();
            guard
                .latest_live
                .clone()
                .map(|item| (item, guard.banner_width_px))
        };
        if let Some((item, banner_width_px)) = snapshot {
            Self::render_live_banner(win, &item, banner_width_px);
        }
    }

    fn render_live_banner(win: &AppWindow, item: &CaptionItem, banner_width_px: f32) {
        let has_caption = !item.english.trim().is_empty();
        win.set_live_has_caption(has_caption);
        win.set_live_source_text(SharedString::from(item.english.as_str()));
        win.set_live_translated_text(SharedString::from(item.indonesian.as_str()));
        win.set_live_timestamp(SharedString::from(item.relative_time.as_str()));

        let has_spk = item.speaker_label.as_ref().is_some_and(|s| !s.is_empty());
        win.set_live_has_speaker(has_spk);
        win.set_live_speaker_id(SharedString::from(item.speaker_id.as_deref().unwrap_or("")));
        win.set_live_speaker_label(SharedString::from(
            item.speaker_label.as_deref().unwrap_or(""),
        ));
        if let Some(col) = &item.speaker_color {
            win.set_live_speaker_color(parse_hex_color(col));
        }

        let wrapped = wrap_gloss_lines(item.words.as_deref().unwrap_or(&[]), banner_width_px);
        let gloss_lines: Vec<GlossLine> = wrapped
            .into_iter()
            .map(|line| {
                let rows: Vec<GlossRow> = line
                    .into_iter()
                    .map(|g| GlossRow {
                        en: SharedString::from(g.en.as_str()),
                        id: SharedString::from(g.id.as_str()),
                    })
                    .collect();
                GlossLine {
                    words: ModelRc::from(Rc::new(VecModel::from(rows))),
                }
            })
            .collect();
        win.set_live_gloss_lines(ModelRc::from(Rc::new(VecModel::from(gloss_lines))));
    }

    fn replace_timeline(win: &AppWindow, items: &[CaptionItem], total_count: usize) {
        let rows: Vec<CaptionRow> = items
            .iter()
            .rev()
            .take(LIVE_TIMELINE_WINDOW_SIZE)
            .map(Self::to_caption_row)
            .collect();
        let total = total_count.max(rows.len());
        win.set_timeline_rows(ModelRc::from(Rc::new(VecModel::from(rows))));
        win.set_timeline_total_count(total as i32);
    }

    fn to_caption_row(item: &CaptionItem) -> CaptionRow {
        let has_spk = item.speaker_label.as_ref().is_some_and(|s| !s.is_empty());
        let color = item
            .speaker_color
            .as_deref()
            .map(parse_hex_color)
            .unwrap_or_else(|| parse_hex_color("#38bdf8"));
        CaptionRow {
            id: item.id as i32,
            relative_time: SharedString::from(item.relative_time.as_str()),
            duration: SharedString::from(format!("{:.1}s", item.duration)),
            source_language: SharedString::from(item.source_lang.to_ascii_uppercase()),
            target_language: SharedString::from(item.target_lang.to_ascii_uppercase()),
            english: SharedString::from(item.english.as_str()),
            indonesian: SharedString::from(item.indonesian.as_str()),
            speaker_id: SharedString::from(item.speaker_id.as_deref().unwrap_or("")),
            speaker_label: SharedString::from(item.speaker_label.as_deref().unwrap_or("")),
            speaker_color: color,
            has_speaker: has_spk,
            low_confidence: item.speaker_confidence == SpeakerConfidence::Low,
        }
    }

    fn load_history_sessions(
        self: &Arc<Self>,
        ui_weak: Weak<AppWindow>,
        requested_page: usize,
        notify_on_success: bool,
    ) {
        if let Some(win) = ui_weak.upgrade() {
            win.set_history_is_fetching(true);
        }
        let req_seq = self
            .history_sessions_req_seq
            .fetch_add(1, Ordering::AcqRel)
            + 1;
        let ctrl = Arc::clone(self);
        thread::spawn(move || {
            ctrl.storage_handle.flush_sync();

            let total_count = match ctrl.repository.count_sessions() {
                Ok(c) => c,
                Err(err) => {
                    let msg = ctrl.localized_format(
                        "Failed to count sessions: {error}",
                        &[("error", &err.to_string())],
                    );
                    let ctrl_ui = Arc::clone(&ctrl);
                    let _ = slint::invoke_from_event_loop(move || {
                        if req_seq != ctrl_ui.history_sessions_req_seq.load(Ordering::Acquire) {
                            return;
                        }
                        if let Some(win) = ui_weak.upgrade() {
                            win.set_history_is_fetching(false);
                            win.set_history_status_message(SharedString::from(msg));
                        }
                    });
                    return;
                }
            };

            let total_pages = total_count.div_ceil(HISTORY_SESSIONS_PAGE_SIZE).max(1);
            let page = requested_page.clamp(1, total_pages);
            let offset = (page - 1) * HISTORY_SESSIONS_PAGE_SIZE;

            let summaries = match ctrl
                .repository
                .list_sessions_summary(HISTORY_SESSIONS_PAGE_SIZE, offset)
            {
                Ok(list) => list,
                Err(err) => {
                    let msg = ctrl.localized_format(
                        "Failed to load session history: {error}",
                        &[("error", &err.to_string())],
                    );
                    let ctrl_ui = Arc::clone(&ctrl);
                    let _ = slint::invoke_from_event_loop(move || {
                        if req_seq != ctrl_ui.history_sessions_req_seq.load(Ordering::Acquire) {
                            return;
                        }
                        if let Some(win) = ui_weak.upgrade() {
                            win.set_history_is_fetching(false);
                            win.set_history_status_message(SharedString::from(msg));
                        }
                    });
                    return;
                }
            };

            if req_seq != ctrl.history_sessions_req_seq.load(Ordering::Acquire) {
                return;
            }

            let ctrl_ui = Arc::clone(&ctrl);
            let _ = slint::invoke_from_event_loop(move || {
                if req_seq != ctrl_ui.history_sessions_req_seq.load(Ordering::Acquire) {
                    return;
                }
                let Some(win) = ui_weak.upgrade() else { return };
                win.set_history_is_fetching(false);
                if notify_on_success {
                    win.set_history_status_message(SharedString::from(
                        ctrl_ui.localized_text("History refreshed."),
                    ));
                }

                let rows: Vec<SessionHistoryItem> = summaries
                    .iter()
                    .map(|s| SessionHistoryItem {
                        id: SharedString::from(s.id.as_str()),
                        title: SharedString::from(s.title.as_str()),
                        date_formatted: SharedString::from(format_session_date(s.started_at)),
                        duration_formatted: SharedString::from(format_duration_ms(s.duration_ms)),
                        source_language: SharedString::from(s.source_lang.to_ascii_uppercase()),
                        target_language: SharedString::from(s.target_lang.to_ascii_uppercase()),
                        segment_count: s.segment_count as i32,
                    })
                    .collect();

                let range_text = format_page_range(
                    offset,
                    rows.len(),
                    total_count,
                    "sessions",
                    ctrl_ui.current_ui_language(),
                );

                win.set_history_sessions(ModelRc::from(Rc::new(VecModel::from(rows))));
                win.set_history_session_page(page as i32);
                win.set_history_session_total_pages(total_pages as i32);
                win.set_history_session_total_count(total_count as i32);
                win.set_history_session_range_text(SharedString::from(range_text));

                let (selected_to_load, caption_page) = {
                    let mut guard = ctrl_ui.data.lock();
                    guard.history_session_page = page;
                    let keep_existing = guard
                        .history_selected_session_id
                        .as_ref()
                        .filter(|id| summaries.iter().any(|s| &s.id == *id))
                        .cloned();
                    if let Some(id) = keep_existing {
                        (Some(id), guard.history_caption_page)
                    } else if let Some(first) = summaries.first() {
                        guard.history_selected_session_id = Some(first.id.clone());
                        guard.history_caption_page = 1;
                        (Some(first.id.clone()), 1)
                    } else {
                        guard.history_selected_session_id = None;
                        guard.history_caption_page = 1;
                        (None, 1)
                    }
                };

                match selected_to_load {
                    Some(sid) => ctrl_ui.load_history_captions(ui_weak, sid, caption_page),
                    None => ctrl_ui.clear_history_detail(&win),
                }
            });
        });
    }

    fn load_history_captions(
        self: &Arc<Self>,
        ui_weak: Weak<AppWindow>,
        session_id: String,
        requested_page: usize,
    ) {
        let req_seq = self
            .history_captions_req_seq
            .fetch_add(1, Ordering::AcqRel)
            + 1;
        let ctrl = Arc::clone(self);
        thread::spawn(move || {
            ctrl.storage_handle.flush_sync();
            let session = match ctrl.repository.get_session(&session_id) {
                Ok(Some(s)) => s,
                Ok(None) => {
                    let ctrl_ui = Arc::clone(&ctrl);
                    let _ = slint::invoke_from_event_loop(move || {
                        if req_seq != ctrl_ui.history_captions_req_seq.load(Ordering::Acquire) {
                            return;
                        }
                        if let Some(win) = ui_weak.upgrade() {
                            ctrl_ui.clear_history_detail(&win);
                        }
                    });
                    return;
                }
                Err(err) => {
                    let msg = ctrl.localized_format(
                        "Failed to read session details: {error}",
                        &[("error", &err.to_string())],
                    );
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(win) = ui_weak.upgrade() {
                            win.set_history_status_message(SharedString::from(msg));
                        }
                    });
                    return;
                }
            };

            let total_segments = match ctrl.repository.count_segments(&session_id) {
                Ok(c) => c,
                Err(err) => {
                    let msg = ctrl.localized_format(
                        "Failed to count session captions: {error}",
                        &[("error", &err.to_string())],
                    );
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(win) = ui_weak.upgrade() {
                            win.set_history_status_message(SharedString::from(msg));
                        }
                    });
                    return;
                }
            };

            let total_pages = total_segments.div_ceil(HISTORY_CAPTIONS_PAGE_SIZE).max(1);
            let page = requested_page.clamp(1, total_pages);
            let offset = (page - 1) * HISTORY_CAPTIONS_PAGE_SIZE;

            let segments = match ctrl.repository.get_segments_paged(
                &session_id,
                HISTORY_CAPTIONS_PAGE_SIZE,
                offset,
            ) {
                Ok(list) => list,
                Err(err) => {
                    let msg = ctrl.localized_format(
                        "Failed to load captions: {error}",
                        &[("error", &err.to_string())],
                    );
                    let _ = slint::invoke_from_event_loop(move || {
                        if let Some(win) = ui_weak.upgrade() {
                            win.set_history_status_message(SharedString::from(msg));
                        }
                    });
                    return;
                }
            };

            if req_seq != ctrl.history_captions_req_seq.load(Ordering::Acquire) {
                return;
            }

            let ctrl_ui = Arc::clone(&ctrl);
            let _ = slint::invoke_from_event_loop(move || {
                if req_seq != ctrl_ui.history_captions_req_seq.load(Ordering::Acquire) {
                    return;
                }
                let Some(win) = ui_weak.upgrade() else { return };

                {
                    let mut guard = ctrl_ui.data.lock();
                    guard.history_selected_session_id = Some(session_id);
                    guard.history_caption_page = page;
                }

                let caption_rows: Vec<HistoryCaptionRow> = segments
                    .iter()
                    .map(|seg| {
                        let has_spk = seg.speaker_label.as_ref().is_some_and(|s| !s.is_empty());
                        let color = seg
                            .speaker_color
                            .as_deref()
                            .map(parse_hex_color)
                            .unwrap_or_else(|| parse_hex_color("#38bdf8"));
                        let start_s = format_ms_short(seg.start_ms);
                        let end_s = format_ms_short(seg.end_ms.max(seg.start_ms));
                        HistoryCaptionRow {
                            id: seg.segment_id as i32,
                            time_range: SharedString::from(format!("{start_s} – {end_s}")),
                            duration: SharedString::from(format!(
                                "{:.1}s",
                                (seg.duration_ms.max(0) as f64) / 1000.0
                            )),
                            speaker_id: SharedString::from(
                                seg.speaker_id.as_deref().unwrap_or(""),
                            ),
                            speaker_label: SharedString::from(
                                seg.speaker_label.as_deref().unwrap_or(""),
                            ),
                            speaker_color: color,
                            has_speaker: has_spk,
                            english: SharedString::from(seg.text.as_str()),
                            indonesian: SharedString::from(
                                seg.translation.as_deref().unwrap_or(""),
                            ),
                        }
                    })
                    .collect();

                let language = ctrl_ui.current_ui_language();
                let caption_count = language.format(
                    "{count} captions",
                    &[("count", &total_segments.to_string())],
                );
                let selected_date = format_session_date(session.started_at);
                let selected_duration = format_duration_ms(session.duration_ms);
                let range_text = format_page_range(
                    offset,
                    caption_rows.len(),
                    total_segments,
                    "captions",
                    language,
                );

                win.set_history_selected_session_id(SharedString::from(session.id.as_str()));
                win.set_history_selected_title(SharedString::from(session.title.as_str()));
                win.set_history_selected_date(SharedString::from(selected_date));
                win.set_history_selected_duration(SharedString::from(selected_duration));
                win.set_history_selected_source_language(SharedString::from(
                    session.source_lang.to_ascii_uppercase(),
                ));
                win.set_history_selected_target_language(SharedString::from(
                    session.target_lang.to_ascii_uppercase(),
                ));
                win.set_history_selected_caption_count(SharedString::from(caption_count));
                win.set_history_captions(ModelRc::from(Rc::new(VecModel::from(caption_rows))));
                win.set_history_caption_page(page as i32);
                win.set_history_caption_total_pages(total_pages as i32);
                win.set_history_caption_range_text(SharedString::from(range_text));
            });
        });
    }

    fn clear_history_detail(&self, win: &AppWindow) {
        {
            let mut guard = self.data.lock();
            guard.history_selected_session_id = None;
            guard.history_caption_page = 1;
        }
        win.set_history_selected_session_id(SharedString::from(""));
        win.set_history_selected_title(SharedString::from(""));
        win.set_history_selected_date(SharedString::from(""));
        win.set_history_selected_duration(SharedString::from(""));
        win.set_history_selected_source_language(SharedString::from(""));
        win.set_history_selected_target_language(SharedString::from(""));
        win.set_history_selected_caption_count(SharedString::from(""));
        win.set_history_captions(ModelRc::from(Rc::new(
            VecModel::<HistoryCaptionRow>::default(),
        )));
        win.set_history_caption_page(1);
        win.set_history_caption_total_pages(1);
        win.set_history_caption_range_text(SharedString::from(self.localized_text("0 captions")));
    }

    fn handle_export_history_vtt(
        self: &Arc<Self>,
        ui_weak: Weak<AppWindow>,
        session_id: String,
        mode_idx: i32,
    ) {
        if session_id.is_empty() {
            return;
        }

        let Some(win) = ui_weak.upgrade() else {
            return;
        };
        let selected_title = win.get_history_selected_title().to_string();
        let session_title = if selected_title.trim().is_empty() {
            "meeting".to_string()
        } else {
            selected_title
        };
        let filename = format!(
            "{}_{}.vtt",
            sanitize_filename(&session_title),
            chrono::Local::now().format("%Y%m%d_%H%M%S")
        );
        let dialog_title = self.localized_text("Save WebVTT subtitle");
        let filter_label = self.localized_text("WebVTT subtitle");
        let export_dir = default_export_dir().ok();

        let ctrl = Arc::clone(self);
        let _ = slint::spawn_local(async move {
            let Some(win) = ui_weak.upgrade() else {
                return;
            };
            let native_window = win.window().winit_window().await.ok();

            let mut dialog = rfd::AsyncFileDialog::new()
                .set_title(dialog_title)
                .set_file_name(filename)
                .add_filter(filter_label, &["vtt"]);
            if let Some(native_window) = native_window.as_ref() {
                dialog = dialog.set_parent(native_window);
            }
            if let Some(export_dir) = export_dir {
                dialog = dialog.set_directory(export_dir);
            }

            let Some(selected_file) = dialog.save_file().await else {
                return;
            };
            let mut out_path = selected_file.path().to_path_buf();
            if !out_path
                .extension()
                .and_then(|extension| extension.to_str())
                .is_some_and(|extension| extension.eq_ignore_ascii_case("vtt"))
            {
                out_path.set_extension("vtt");
            }

            let ui_weak = ui_weak.clone();
            thread::spawn(move || {
                ctrl.storage_handle.flush_sync();

                let mode = match mode_idx {
                    1 => VttSubtitleMode::SourceOnly,
                    2 => VttSubtitleMode::TargetOnly,
                    _ => VttSubtitleMode::DualBilingual,
                };

                let vtt_opts = VttExportOptions {
                    mode,
                    include_speaker: true,
                    title: Some(session_title),
                };

                let (status_msg, notify) = match ctrl.repository.export_vtt(&session_id, &vtt_opts) {
                    Ok(vtt_content) => {
                        if let Err(e) = std::fs::write(&out_path, vtt_content) {
                            (
                                ctrl.localized_format(
                                    "Failed to write VTT file: {error}",
                                    &[("error", &e.to_string())],
                                ),
                                false,
                            )
                        } else {
                            (
                                ctrl.localized_format(
                                    "WebVTT exported: {path}",
                                    &[("path", &out_path.display().to_string())],
                                ),
                                true,
                            )
                        }
                    }
                    Err(err) => (
                        ctrl.localized_format(
                            "VTT export failed: {error}",
                            &[("error", &err.to_string())],
                        ),
                        false,
                    ),
                };

                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(win) = ui_weak.upgrade() {
                        win.set_history_status_message(SharedString::from(status_msg.as_str()));
                        if notify {
                            win.set_notification_text(SharedString::from(status_msg));
                        }
                    }
                });
            });
        });
    }

    fn handle_rename_history_session(
        self: &Arc<Self>,
        ui_weak: Weak<AppWindow>,
        session_id: String,
        new_title: String,
    ) {
        if session_id.is_empty() {
            return;
        }
        let trimmed = new_title.trim().to_string();
        if trimmed.is_empty() {
            if let Some(win) = ui_weak.upgrade() {
                win.set_history_status_message(SharedString::from(
                    self.localized_text("Meeting name cannot be empty."),
                ));
            }
            return;
        }

        let ctrl = Arc::clone(self);
        thread::spawn(move || {
            ctrl.storage_handle.flush_sync();
            if let Err(err) = ctrl.repository.rename_session(&session_id, &trimmed) {
                let msg = ctrl.localized_format(
                    "Failed to rename meeting: {error}",
                    &[("error", &err.to_string())],
                );
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(win) = ui_weak.upgrade() {
                        win.set_history_status_message(SharedString::from(msg));
                    }
                });
                return;
            }

            let current_page = ctrl.data.lock().history_session_page;
            let status_msg = ctrl.localized_text("Meeting name updated.");
            let ctrl_ui = Arc::clone(&ctrl);
            let _ = slint::invoke_from_event_loop(move || {
                if let Some(win) = ui_weak.upgrade() {
                    win.set_history_status_message(SharedString::from(status_msg));
                }
                ctrl_ui.load_history_sessions(ui_weak, current_page, false);
            });
        });
    }

    fn handle_delete_history_session(
        self: &Arc<Self>,
        ui_weak: Weak<AppWindow>,
        session_id: String,
    ) {
        if session_id.is_empty() {
            return;
        }
        let is_active_recording = {
            let guard = self.data.lock();
            self.pipeline.session_active() && guard.current_session_id == session_id
        };
        if is_active_recording {
            if let Some(win) = ui_weak.upgrade() {
                win.set_history_status_message(SharedString::from(
                    self.localized_text("Cannot delete a session while it is recording."),
                ));
            }
            return;
        }

        let ctrl = Arc::clone(self);
        thread::spawn(move || {
            ctrl.storage_handle.flush_sync();
            if let Err(err) = ctrl.repository.delete_session(&session_id) {
                let msg = ctrl.localized_format(
                    "Failed to delete session: {error}",
                    &[("error", &err.to_string())],
                );
                let _ = slint::invoke_from_event_loop(move || {
                    if let Some(win) = ui_weak.upgrade() {
                        win.set_history_status_message(SharedString::from(msg));
                    }
                });
                return;
            }

            let current_page = {
                let mut guard = ctrl.data.lock();
                if guard.history_selected_session_id.as_deref() == Some(session_id.as_str()) {
                    guard.history_selected_session_id = None;
                    guard.history_caption_page = 1;
                }
                guard.history_session_page
            };

            let status_msg = ctrl.localized_text("Session history deleted.");
            let ctrl_ui = Arc::clone(&ctrl);
            let _ = slint::invoke_from_event_loop(move || {
                if let Some(win) = ui_weak.upgrade() {
                    win.set_history_status_message(SharedString::from(status_msg));
                }
                ctrl_ui.load_history_sessions(ui_weak, current_page, false);
            });
        });
    }
}

fn segment_record(session_id: &str, item: &CaptionItem) -> TranscriptSegmentRecord {
    let channel = if item.speaker_id.as_deref() == Some(LOCAL_SELF_ID) {
        ChannelRole::Mic
    } else {
        ChannelRole::Loopback
    };
    TranscriptSegmentRecord::from_caption_item(session_id, item, channel)
}

fn format_session_date(millis: i64) -> String {
    match chrono::DateTime::from_timestamp_millis(millis) {
        Some(utc) => utc
            .with_timezone(&chrono::Local)
            .format("%Y-%m-%d %H:%M")
            .to_string(),
        None => "--".to_string(),
    }
}

fn format_duration_ms(duration_ms: i64) -> String {
    let total_secs = (duration_ms.max(0)) / 1000;
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;
    if hours > 0 {
        format!("{hours:02}:{mins:02}:{secs:02}")
    } else {
        format!("{mins:02}:{secs:02}")
    }
}

fn format_ms_short(ms: i64) -> String {
    let clamped = ms.max(0);
    let total_secs = clamped / 1000;
    let tenths = (clamped % 1000) / 100;
    let hours = total_secs / 3600;
    let mins = (total_secs % 3600) / 60;
    let secs = total_secs % 60;
    if hours > 0 {
        format!("{hours:02}:{mins:02}:{secs:02}.{tenths}")
    } else {
        format!("{mins:02}:{secs:02}.{tenths}")
    }
}

fn format_page_range(
    offset: usize,
    count: usize,
    total: usize,
    noun: &str,
    language: UiLanguage,
) -> String {
    let noun = language.text(noun);
    if total == 0 || count == 0 {
        language.format("0 {noun}", &[("noun", noun.as_ref())])
    } else {
        let start = offset + 1;
        let end = (offset + count).min(total);
        language.format(
            "{start}–{end} of {total} {noun}",
            &[
                ("start", &start.to_string()),
                ("end", &end.to_string()),
                ("total", &total.to_string()),
                ("noun", noun.as_ref()),
            ],
        )
    }
}

fn sanitize_filename(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else if ch.is_whitespace() && !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "meeting".to_string()
    } else {
        trimmed.chars().take(48).collect()
    }
}

fn parse_model_kind(kind: &str) -> Option<ModelKind> {
    match kind {
        "speech" => Some(ModelKind::Speech),
        "translation" => Some(ModelKind::Translation),
        "speaker" => Some(ModelKind::Speaker),
        _ => None,
    }
}

fn rms_to_meter(rms: f32) -> f32 {
    if !rms.is_finite() || rms < 0.0015 {
        return 0.0;
    }
    let db = 20.0 * rms.log10();
    ((db + 54.0) / 48.0).clamp(0.0, 1.0)
}

fn smooth_level(prev: f32, target: f32) -> f32 {
    if target >= prev {
        prev * 0.25 + target * 0.75
    } else {
        let next = prev * 0.72 + target * 0.28;
        if next < 0.02 { 0.0 } else { next }
    }
}

fn normalize_gloss_key(raw: &str) -> String {
    raw.split_whitespace()
        .map(|part| {
            part.trim_matches(|c: char| !c.is_alphanumeric() && c != '\'')
                .to_ascii_lowercase()
        })
        .filter(|part| !part.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn is_suppressed_article_key(key: &str) -> bool {
    matches!(key, "a" | "an" | "the")
}

/// Merge an incoming partial/updated live caption with the previously displayed live caption
/// so that already-resolved word meanings (including out-of-order token patches) never blink
/// back to empty when a newer partial transcript arrives for the same segment & language pair.
fn merge_live_caption(previous: Option<&CaptionItem>, incoming: &CaptionItem) -> CaptionItem {
    let mut merged = incoming.clone();
    let Some(prev) = previous else {
        return merged;
    };

    let same_segment_and_pair = prev.id == incoming.id
        && prev.source_lang == incoming.source_lang
        && prev.target_lang == incoming.target_lang;
    if !same_segment_and_pair {
        return merged;
    }

    if merged.indonesian.is_empty() && !prev.indonesian.is_empty() {
        merged.indonesian = prev.indonesian.clone();
    }

    if let (Some(prev_words), Some(next_words)) = (&prev.words, &mut merged.words) {
        let mut resolved_by_key: HashMap<String, &str> = HashMap::new();
        for entry in prev_words {
            if !entry.id.is_empty() {
                let key = normalize_gloss_key(&entry.en);
                if !key.is_empty() {
                    resolved_by_key.entry(key).or_insert(entry.id.as_str());
                }
            }
        }
        if !resolved_by_key.is_empty() {
            for entry in next_words.iter_mut() {
                if entry.id.is_empty() {
                    let key = normalize_gloss_key(&entry.en);
                    if let Some(existing_id) = resolved_by_key.get(&key) {
                        entry.id = (*existing_id).to_string();
                    }
                }
            }
        }
    }

    merged
}

fn estimate_text_width_px(text: &str, avg_char_px: f32) -> f32 {
    let mut width = 0.0f32;
    for ch in text.chars() {
        let factor = if ch.is_whitespace() {
            0.48
        } else if matches!(
            ch,
            'i' | 'l' | 'I' | 'j' | 't' | 'f' | 'r' | '1' | '.' | ',' | ';' | ':' | '\'' | '!'
        ) {
            0.55
        } else if matches!(ch, 'm' | 'w' | 'M' | 'W' | '@' | '%') {
            1.35
        } else if ch >= '\u{2E80}' {
            1.65
        } else {
            1.0
        };
        width += avg_char_px * factor;
    }
    width
}

fn estimate_gloss_token_width_px(entry: &GlossEntry, scale: f32) -> f32 {
    const SOURCE_CHAR_PX: f32 = 15.0;
    const MEANING_CHAR_PX: f32 = 7.8;
    const TOKEN_HORIZONTAL_PAD_PX: f32 = 2.0;
    const MIN_COLUMN_PX: f32 = 14.0;
    const PENDING_LOOKAHEAD_PX: f32 = 36.0;

    let s = scale.max(0.5);
    let source_w = estimate_text_width_px(&entry.en, SOURCE_CHAR_PX * s);
    let meaning_w = if !entry.id.is_empty() {
        estimate_text_width_px(&entry.id, MEANING_CHAR_PX * s)
    } else if is_suppressed_article_key(&normalize_gloss_key(&entry.en)) {
        0.0
    } else {
        // Reserve modest lookahead width for pending translations to reduce line re-wrapping.
        (PENDING_LOOKAHEAD_PX * s).max(source_w * 1.05)
    };

    source_w.max(meaning_w).max(MIN_COLUMN_PX * s) + TOKEN_HORIZONTAL_PAD_PX
}

fn wrap_gloss_lines_scaled(
    words: &[GlossEntry],
    max_width_px: f32,
    scale: f32,
) -> Vec<Vec<GlossEntry>> {
    let s = scale.max(0.5);
    let token_spacing_px = 6.0 * s;
    const SAFETY_MARGIN_PX: f32 = 16.0;

    if words.is_empty() {
        return Vec::new();
    }

    let usable_width = (max_width_px - SAFETY_MARGIN_PX).max(160.0);
    let mut lines: Vec<Vec<GlossEntry>> = Vec::new();
    let mut current_line: Vec<GlossEntry> = Vec::new();
    let mut current_width = 0.0f32;

    for word in words {
        let token_w = estimate_gloss_token_width_px(word, s);
        let projected = if current_line.is_empty() {
            token_w
        } else {
            current_width + token_spacing_px + token_w
        };

        if !current_line.is_empty() && projected > usable_width {
            lines.push(std::mem::take(&mut current_line));
            current_line.push(word.clone());
            current_width = token_w;
        } else {
            current_line.push(word.clone());
            current_width = projected;
        }
    }

    if !current_line.is_empty() {
        lines.push(current_line);
    }

    lines
}

fn wrap_gloss_lines(words: &[GlossEntry], max_width_px: f32) -> Vec<Vec<GlossEntry>> {
    wrap_gloss_lines_scaled(words, max_width_px, 1.0)
}

fn prepend_capped_timeline_row<T: Clone + 'static>(
    model: &VecModel<T>,
    row: T,
    max_rows: usize,
) {
    if max_rows == 0 {
        while model.row_count() > 0 {
            model.remove(model.row_count() - 1);
        }
        return;
    }
    model.insert(0, row);
    while model.row_count() > max_rows {
        model.remove(model.row_count() - 1);
    }
}

fn should_apply_os_theme_event(mode: UiThemeMode, winit_is_dark: bool) -> Option<bool> {
    (mode == UiThemeMode::System).then_some(winit_is_dark)
}

#[cfg(test)]
mod tests {
    use mn_core::domain::{
        CaptionItem, GlossEntry, SpeakerConfidence, SpeakerSource, TranslationStatus,
    };
    use slint::{Model, VecModel};

    use crate::ui_language::UiLanguage;
    use crate::ui_theme::UiThemeMode;

    use super::{
        format_duration_ms, format_ms_short, format_page_range, merge_live_caption,
        prepend_capped_timeline_row, rms_to_meter, sanitize_filename, should_apply_os_theme_event,
        smooth_level, wrap_gloss_lines,
    };

    #[test]
    fn os_theme_events_apply_only_in_system_mode() {
        assert_eq!(should_apply_os_theme_event(UiThemeMode::System, true), Some(true));
        assert_eq!(should_apply_os_theme_event(UiThemeMode::System, false), Some(false));
        assert_eq!(should_apply_os_theme_event(UiThemeMode::Light, true), None);
        assert_eq!(should_apply_os_theme_event(UiThemeMode::Light, false), None);
        assert_eq!(should_apply_os_theme_event(UiThemeMode::Dark, true), None);
        assert_eq!(should_apply_os_theme_event(UiThemeMode::Dark, false), None);
    }

    fn sample_caption(
        id: u64,
        source_lang: &str,
        target_lang: &str,
        english: &str,
        indonesian: &str,
        words: Vec<(&str, &str)>,
    ) -> CaptionItem {
        CaptionItem {
            id,
            timestamp: "10:00:01".to_string(),
            relative_time: "00:01".to_string(),
            duration: 1.5,
            source_lang: source_lang.to_string(),
            target_lang: target_lang.to_string(),
            english: english.to_string(),
            indonesian: indonesian.to_string(),
            words: Some(
                words
                    .into_iter()
                    .map(|(en, id)| GlossEntry {
                        en: en.to_string(),
                        id: id.to_string(),
                    })
                    .collect(),
            ),
            revision: 1,
            translation_status: TranslationStatus::Pending,
            epoch: 1,
            speaker_id: None,
            speaker_label: None,
            speaker_color: None,
            speaker_source: SpeakerSource::Unknown,
            speaker_confidence: SpeakerConfidence::High,
            start_ms: 0,
            end_ms: 1500,
        }
    }

    #[test]
    fn rms_to_meter_maps_silence_and_speech() {
        assert_eq!(rms_to_meter(0.0), 0.0);
        assert_eq!(rms_to_meter(0.001), 0.0);
        let soft = rms_to_meter(0.01);
        let normal = rms_to_meter(0.05);
        let loud = rms_to_meter(0.30);
        assert!(soft > 0.2 && soft < normal);
        assert!(normal < loud && loud <= 1.0);
    }

    #[test]
    fn smooth_level_attacks_fast_and_decays_to_zero() {
        let rising = smooth_level(0.0, 0.8);
        assert!(rising >= 0.55);
        let mut falling = rising;
        for _ in 0..20 {
            falling = smooth_level(falling, 0.0);
        }
        assert_eq!(falling, 0.0);
    }

    #[test]
    fn history_formatting_helpers_work() {
        assert_eq!(format_duration_ms(0), "00:00");
        assert_eq!(format_duration_ms(125_000), "02:05");
        assert_eq!(format_duration_ms(3_661_000), "01:01:01");
        assert_eq!(format_ms_short(65_400), "01:05.4");
        assert_eq!(
            format_page_range(0, 10, 25, "sessions", UiLanguage::English),
            "1–10 of 25 sessions"
        );
        assert_eq!(
            format_page_range(20, 5, 25, "sessions", UiLanguage::English),
            "21–25 of 25 sessions"
        );
        assert_eq!(
            format_page_range(0, 0, 0, "sessions", UiLanguage::English),
            "0 sessions"
        );
        assert_eq!(
            format_page_range(0, 10, 25, "sessions", UiLanguage::Indonesian),
            "1–10 dari 25 sesi"
        );
        assert_eq!(
            sanitize_filename("Meeting 2026-11-18 15:09"),
            "Meeting_2026-11-18_1509"
        );
        assert_eq!(sanitize_filename("   "), "meeting");
    }

    #[test]
    fn wrap_gloss_lines_wraps_long_sentences_into_multiple_rows_intact() {
        let words: Vec<GlossEntry> = [
            ("We", "Kita"),
            ("need to", "perlu"),
            ("review", "meninjau"),
            ("the", ""),
            ("quarterly", "kuartalan"),
            ("roadmap", "peta jalan"),
            ("timeline", "linimasa"),
            ("before", "sebelum"),
            ("next week", "minggu depan"),
            ("presentation", "presentasi"),
        ]
        .into_iter()
        .map(|(en, id)| GlossEntry {
            en: en.to_string(),
            id: id.to_string(),
        })
        .collect();

        let narrow_lines = wrap_gloss_lines(&words, 480.0);
        let wide_lines = wrap_gloss_lines(&words, 1360.0);

        assert!(
            narrow_lines.len() >= 3,
            "narrow banner should wrap into multiple lines, got {}",
            narrow_lines.len()
        );
        assert!(
            wide_lines.len() < narrow_lines.len(),
            "wider banner should require fewer lines ({} vs {})",
            wide_lines.len(),
            narrow_lines.len()
        );

        let flattened: Vec<&str> = narrow_lines
            .iter()
            .flat_map(|line| line.iter().map(|w| w.en.as_str()))
            .collect();
        let expected: Vec<&str> = words.iter().map(|w| w.en.as_str()).collect();
        assert_eq!(flattened, expected);
    }

    #[test]
    fn merge_live_caption_preserves_out_of_order_resolved_tokens_across_partials() {
        // Token 5 resolved out-of-order while tokens 1..3 are still pending.
        let prev = sample_caption(
            42,
            "en",
            "id",
            "alpha beta gamma delta epsilon",
            "",
            vec![
                ("alpha", ""),
                ("beta", ""),
                ("gamma", ""),
                ("delta", ""),
                ("epsilon", "epsilon_id"),
            ],
        );

        // A new partial arrives with an appended 6th token and token 2 resolved,
        // while token 5 happened to be unseeded in the incoming snapshot.
        let incoming = sample_caption(
            42,
            "en",
            "id",
            "alpha beta gamma delta epsilon zeta",
            "",
            vec![
                ("alpha", ""),
                ("beta", "beta_id"),
                ("gamma", ""),
                ("delta", ""),
                ("epsilon", ""),
                ("zeta", ""),
            ],
        );

        let merged = merge_live_caption(Some(&prev), &incoming);
        let words = merged.words.expect("merged words present");
        assert_eq!(words.len(), 6);
        assert_eq!(words[0].id, "");
        assert_eq!(words[1].id, "beta_id");
        assert_eq!(words[2].id, "");
        assert_eq!(words[4].id, "epsilon_id");
        assert_eq!(words[5].id, "");
    }

    #[test]
    fn merge_live_caption_does_not_carry_glosses_across_language_pair_changes() {
        let prev = sample_caption(
            42,
            "en",
            "id",
            "project roadmap",
            "peta jalan proyek",
            vec![("project", "proyek"), ("roadmap", "peta jalan")],
        );
        let incoming_ja = sample_caption(
            42,
            "en",
            "ja",
            "project roadmap",
            "",
            vec![("project", ""), ("roadmap", "")],
        );

        let merged = merge_live_caption(Some(&prev), &incoming_ja);
        assert_eq!(merged.indonesian, "");
        let words = merged.words.expect("words present");
        assert_eq!(words[0].id, "");
        assert_eq!(words[1].id, "");
    }

    #[test]
    fn prepend_capped_timeline_row_evicts_oldest_entries_beyond_limit() {
        let model = VecModel::<i32>::default();
        for id in 1..=10 {
            prepend_capped_timeline_row(&model, id, 4);
        }
        assert_eq!(model.row_count(), 4);
        let collected: Vec<i32> = (0..model.row_count())
            .filter_map(|i| model.row_data(i))
            .collect();
        assert_eq!(collected, vec![10, 9, 8, 7]);
    }
}
