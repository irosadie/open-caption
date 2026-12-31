use std::borrow::Cow;
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum UiLanguage {
    #[default]
    English,
    Indonesian,
}

impl UiLanguage {
    pub fn from_code(code: &str) -> Self {
        match code.trim().to_ascii_lowercase().as_str() {
            "id" | "id-id" | "indonesian" | "bahasa indonesia" => Self::Indonesian,
            _ => Self::English,
        }
    }

    pub fn from_index(index: i32) -> Self {
        if index == 1 {
            Self::Indonesian
        } else {
            Self::English
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::English => "en",
            Self::Indonesian => "id",
        }
    }

    pub fn index(self) -> i32 {
        match self {
            Self::English => 0,
            Self::Indonesian => 1,
        }
    }

    pub fn text<'a>(self, key: &'a str) -> Cow<'a, str> {
        if self == Self::English {
            return Cow::Borrowed(key);
        }

        Cow::Borrowed(
            INDONESIAN_TEXT
                .iter()
                .find_map(|(source, translated)| (*source == key).then_some(*translated))
                .unwrap_or(key),
        )
    }

    pub fn format(self, key: &str, values: &[(&str, &str)]) -> String {
        let mut message = self.text(key).into_owned();
        for (name, value) in values {
            message = message.replace(&format!("{{{name}}}"), value);
        }
        message
    }

    pub fn catalog_text(self, value: &str) -> String {
        let copy = MODEL_CATALOG_COPY
            .iter()
            .find(|(stored, _)| *stored == value);
        match (self, copy) {
            (Self::Indonesian, Some((stored, _))) => (*stored).to_string(),
            (_, Some((_, english))) => (*english).to_string(),
            _ => self.text(value).into_owned(),
        }
    }
}

pub fn translate_code(language_code: &str, key: &str) -> String {
    UiLanguage::from_code(language_code).text(key).into_owned()
}

pub struct UiLanguagePreferenceStore {
    path: PathBuf,
}

const MODEL_CATALOG_COPY: &[(&str, &str)] = &[
    ("Rekomendasi", "Recommended"),
    ("Lintas Platform · ONNX", "Cross-Platform · ONNX"),
    ("Rekomendasi Multibahasa", "Recommended multilingual"),
    ("Kualitas Turbo Penuh", "Full Turbo quality"),
    ("Akurasi Maksimal", "Maximum accuracy"),
    ("Pro Multibahasa", "Multilingual Pro"),
    ("Pro EN", "Pro EN"),
    ("Seimbang Multibahasa", "Balanced multilingual"),
    ("Akurat EN", "Accurate EN"),
    ("Ringan Multibahasa", "Lightweight multilingual"),
    ("Ringan EN", "Lightweight EN"),
    ("Ultra Ringan", "Ultra lightweight"),
    ("Ultra Ringan EN", "Ultra lightweight EN"),
    ("Siap Pakai", "Ready to use"),
    ("Offline EN->ID", "Offline EN->ID"),
    ("Offline 100 Bahasa", "Offline 100 languages"),
    ("Rekomendasi Akurat", "Accurate recommended"),
    ("Akurat", "Accurate"),
    ("Ringan", "Lightweight"),
    ("Hemat CPU", "CPU efficient"),
    ("HuggingFace Kustom", "Custom Hugging Face"),
    (
        "Memilih model Whisper GGML terbaik yang sudah terpasang secara otomatis.",
        "Automatically selects the best installed Whisper GGML model.",
    ),
    (
        "Transkripsi lokal multibahasa bertimestamp menggunakan ONNX Runtime (INT8, tanpa Python).",
        "Local multilingual timestamped transcription using ONNX Runtime (INT8, no Python required).",
    ),
    (
        "Akurasi tinggi & cepat dengan kuantisasi Q5_0 untuk Indonesia, Inggris, Jepang, Mandarin, dll.",
        "Fast, accurate Q5_0 quantized model for Indonesian, English, Japanese, Chinese, and more.",
    ),
    (
        "Versi full F16 dari Large v3 Turbo untuk akurasi maksimal di Apple Silicon Metal.",
        "Full F16 version of Large v3 Turbo for maximum accuracy on Apple Silicon Metal.",
    ),
    (
        "Model Large v3 lengkap terkuantisasi Q5_0 untuk meeting kompleks multibahasa.",
        "Complete Q5_0 quantized Large v3 model for complex multilingual meetings.",
    ),
    (
        "Model Medium multibahasa klasik yang kuat untuk aksen beragam.",
        "Classic multilingual Medium model with strong support for varied accents.",
    ),
    (
        "Whisper Medium khusus bahasa Inggris dengan akurasi tinggi.",
        "Whisper Medium for English with high accuracy.",
    ),
    (
        "Seimbang & responsif untuk bahasa Indonesia, Inggris, Jepang, Mandarin, Korea, dll.",
        "Balanced and responsive for Indonesian, English, Japanese, Chinese, Korean, and more.",
    ),
    (
        "Whisper Small khusus bahasa Inggris di Metal GPU / CPU.",
        "Whisper Small for English on Metal GPU or CPU.",
    ),
    (
        "Model ringan dan hemat RAM untuk Indonesia, Inggris, dan multibahasa.",
        "Lightweight, memory-efficient model for Indonesian, English, and multilingual use.",
    ),
    (
        "Model Whisper.cpp GGML cepat untuk bahasa Inggris.",
        "Fast Whisper.cpp GGML model for English.",
    ),
    (
        "Ukuran paling kecil & startup instan untuk pengujian multibahasa.",
        "Smallest size and instant startup for multilingual testing.",
    ),
    (
        "Ukuran terkecil (~75 MB) khusus bahasa Inggris.",
        "Smallest size (~75 MB), for English.",
    ),
    (
        "Gunakan model offline CT2 bila terpasang (jika fitur ct2-translate aktif), lalu fallback Online + Glossary.",
        "Use the installed CT2 offline model (when ct2-translate is enabled), then fall back to Online + Glossary.",
    ),
    (
        "Terjemahan cepat multi-bahasa + glosarium lokal tanpa unduhan tambahan.",
        "Fast multilingual translation with a local glossary and no additional downloads.",
    ),
    (
        "Penerjemah offline Inggris ke Indonesia (membutuhkan build fitur ct2-translate).",
        "Offline English to Indonesian translator (requires the ct2-translate build feature).",
    ),
    (
        "Terjemahan offline antar 100 bahasa (membutuhkan build fitur ct2-translate).",
        "Offline translation across 100 languages (requires the ct2-translate build feature).",
    ),
    (
        "Gunakan model speaker ONNX lokal jika terpasang untuk membedakan Speaker 1, Speaker 2, dst.",
        "Use the installed local ONNX speaker model to distinguish Speaker 1, Speaker 2, and others.",
    ),
    (
        "Ekstraktor sidik suara 512-dim cepat berbasis ONNX Runtime.",
        "Fast 512-dimensional voice embedding extractor based on ONNX Runtime.",
    ),
    (
        "Model speaker embedding ResNet34-LM dengan pemisahan suara stabil.",
        "ResNet34-LM speaker embedding model with stable speaker separation.",
    ),
    (
        "Model ResNet34 ringan untuk klastering pembicara offline.",
        "Lightweight ResNet34 model for offline speaker clustering.",
    ),
    (
        "Memisahkan pembicara hanya dari kanal Mic ('Saya') vs Loopback ('Lawan Bicara').",
        "Separates speakers using only the Mic ('Me') and Loopback ('Other speaker') channels.",
    ),
    (
        "Model kustom yang ditambahkan pengguna dari HuggingFace Hub.",
        "Custom model added by the user from Hugging Face Hub.",
    ),
];

impl UiLanguagePreferenceStore {
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    pub fn load(&self) -> io::Result<UiLanguage> {
        match fs::read_to_string(&self.path) {
            Ok(value) => Ok(UiLanguage::from_code(&value)),
            Err(error) if error.kind() == io::ErrorKind::NotFound => Ok(UiLanguage::default()),
            Err(error) => Err(error),
        }
    }

    pub fn save(&self, language: UiLanguage) -> io::Result<()> {
        let parent = self.path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;

        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos();
        let temporary_path =
            parent.join(format!(".ui-language-{}-{nonce}.tmp", std::process::id()));

        let result = (|| {
            let mut temporary = OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temporary_path)?;
            temporary.write_all(language.code().as_bytes())?;
            temporary.sync_all()?;
            fs::rename(&temporary_path, &self.path)
        })();

        if result.is_err() {
            let _ = fs::remove_file(&temporary_path);
        }
        result
    }
}

const INDONESIAN_TEXT: &[(&str, &str)] = &[
    ("History", "Riwayat"),
    ("System audio:", "Audio sistem:"),
    ("Microphone:", "Mikrofon:"),
    ("Settings", "Pengaturan"),
    ("System audio source", "Sumber audio sistem"),
    ("Microphone input", "Input mikrofon"),
    ("Noise canceling", "Peredam bising"),
    ("Languages", "Bahasa"),
    ("Swap", "Tukar"),
    ("Source", "Sumber"),
    ("Translate to", "Terjemahkan ke"),
    ("Edit speaker label", "Ubah label pembicara"),
    ("Speaker label updated.", "Label pembicara diperbarui."),
    ("Speakers merged.", "Pembicara berhasil digabung."),
    (
        "Could not load speakers for editing.",
        "Daftar pembicara tidak dapat dimuat untuk diedit.",
    ),
    ("Close", "Tutup"),
    ("Speaker name…", "Nama pembicara…"),
    (
        "Or merge into another speaker:",
        "Atau gabungkan dengan pembicara lain:",
    ),
    ("Target speaker", "Pembicara tujuan"),
    ("Save", "Simpan"),
    ("Merge", "Gabungkan"),
    ("Local Model Manager", "Pengelola Model Lokal"),
    (
        "Choose models for transcription, translation, and speaker identification.",
        "Pilih model untuk transkripsi, terjemahan, dan identifikasi pembicara.",
    ),
    ("Translation", "Terjemahan"),
    ("Speakers", "Pembicara"),
    ("Add a custom model", "Tambah model kustom"),
    (
        "Add a custom model for this category",
        "Tambah model kustom untuk kategori ini",
    ),
    ("Active", "Aktif"),
    ("Select", "Pilih"),
    ("Selected", "Dipilih"),
    ("Apply", "Terapkan"),
    ("Applying…", "Menerapkan…"),
    ("Download", "Unduh"),
    (
        "Hugging Face repository (e.g. owner/model)",
        "Repositori Hugging Face (mis. pemilik/model)",
    ),
    (
        "Model file (optional for a direct file URL)",
        "File model (opsional untuk URL file langsung)",
    ),
    ("Add & Download", "Tambah & Unduh"),
    ("Transcript", "Transkrip"),
    ("No transcript yet.", "Belum ada transkrip."),
    ("Live Caption Overlay", "Overlay Caption Langsung"),
    ("Waiting…", "Menunggu…"),
    ("LIVE CAPTIONS", "CAPTION LANGSUNG"),
    ("Caption languages", "Bahasa caption"),
    ("Unpin captions", "Lepas pin caption"),
    ("Keep captions on top", "Pertahankan caption di atas"),
    ("Close captions", "Tutup caption"),
    ("Target", "Target"),
    ("Show caption translation", "Tampilkan terjemahan caption"),
    ("Word translations on", "Terjemahan kata aktif"),
    ("Word translations off", "Terjemahan kata nonaktif"),
    ("Live caption", "Caption langsung"),
    ("Floating caption", "Caption mengambang"),
    ("Word translations", "Terjemahan kata"),
    ("Page", "Halaman"),
    ("Back to meeting", "Kembali ke rapat"),
    ("Refresh", "Muat ulang"),
    ("Sessions", "Sesi"),
    ("No session history yet.", "Belum ada riwayat sesi."),
    (
        "Start recording to automatically save transcripts to the database.",
        "Mulai rekaman untuk menyimpan transkrip ke database secara otomatis.",
    ),
    ("Select a meeting session", "Pilih sesi rapat"),
    (
        "Click a history item on the left to view captions and export WebVTT (.vtt).",
        "Klik riwayat di sebelah kiri untuk melihat caption dan mengekspor WebVTT (.vtt).",
    ),
    ("Enter meeting name...", "Masukkan nama rapat..."),
    ("Cancel", "Batal"),
    ("VTT:", "VTT:"),
    ("Dual", "Dua bahasa"),
    ("Export .vtt", "Ekspor .vtt"),
    ("Save WebVTT subtitle", "Simpan subtitle WebVTT"),
    ("WebVTT subtitle", "Subtitle WebVTT"),
    ("Confirm", "Konfirmasi"),
    (
        "No captions are saved for this session.",
        "Tidak ada caption yang tersimpan pada sesi ini.",
    ),
    ("Audio", "Audio"),
    ("Captions", "Caption"),
    ("Advanced", "Lanjutan"),
    ("Audio & transcription", "Audio & transkripsi"),
    (
        "Configure audio sources and live translation.",
        "Atur sumber audio dan terjemahan langsung.",
    ),
    ("Languages & translation", "Bahasa & terjemahan"),
    (
        "Manage speech recognition and translation language pairs.",
        "Atur pasangan bahasa untuk pengenalan ucapan dan terjemahan.",
    ),
    ("Live captions overlay", "Overlay caption langsung"),
    (
        "Floating HUD, subtitle appearance and word translations.",
        "HUD mengambang, tampilan subtitle, dan terjemahan kata.",
    ),
    ("Advanced settings", "Pengaturan lanjutan"),
    (
        "Model storage, audio diagnostics, and system settings.",
        "Penyimpanan model, diagnostik audio, dan pengaturan sistem.",
    ),
    ("Audio sources", "Sumber audio"),
    ("System audio", "Audio sistem"),
    ("Capture other participants", "Rekam suara peserta lain"),
    ("Microphone", "Mikrofon"),
    ("Include your voice", "Sertakan suara Anda"),
    ("Off (No microphone)", "Mati (tanpa mikrofon)"),
    (
        "Pure-Rust RNNoise neural denoiser for microphone",
        "Peredam bising neural RNNoise berbasis Rust untuk mikrofon",
    ),
    ("Mic input level", "Level input mikrofon"),
    ("Check mic", "Periksa mikrofon"),
    ("Source language", "Bahasa sumber"),
    ("Transcription", "Transkripsi"),
    ("Speech model", "Model ucapan"),
    ("Engine active", "Mesin aktif"),
    ("Manage models", "Kelola model"),
    ("Language Configuration", "Pengaturan Bahasa"),
    (
        "Choose the meeting speech language and the target language for instant translation. The source language supports auto-detection, and translation runs in real time.",
        "Pilih bahasa percakapan rapat dan bahasa tujuan untuk terjemahan instan. Bahasa sumber mendukung deteksi otomatis, dan terjemahan berjalan secara langsung.",
    ),
    ("Source Language", "Bahasa Sumber"),
    ("Target Language", "Bahasa Tujuan"),
    (
        "Caption Display & Overlay HUD",
        "Tampilan Caption & Overlay HUD",
    ),
    (
        "Movable live captions with a pin to keep them above other apps.",
        "Caption langsung yang dapat dipindahkan dan disematkan di atas aplikasi lain.",
    ),
    (
        "Show word meanings in the main view and sentence translations in floating captions.",
        "Tampilkan arti kata di tampilan utama dan terjemahan kalimat pada caption mengambang.",
    ),
    ("System & Models", "Sistem & Model"),
    ("AI Models Catalog", "Katalog Model AI"),
    (
        "Download Whisper GGUF, MarianMT, and speaker embedding models.",
        "Unduh model Whisper GGUF, MarianMT, dan embedding pembicara.",
    ),
    ("Model Catalog", "Katalog Model"),
    ("Refresh Audio Devices", "Muat Ulang Perangkat Audio"),
    (
        "Re-scan CoreAudio inputs and ScreenCaptureKit permissions.",
        "Pindai ulang input CoreAudio dan izin ScreenCaptureKit.",
    ),
    ("Scan Devices", "Pindai Perangkat"),
    ("Save changes", "Simpan perubahan"),
    ("Interface language", "Bahasa antarmuka"),
    (
        "Select the language used for menus and settings.",
        "Pilih bahasa untuk menu dan pengaturan.",
    ),
    ("Appearance", "Tampilan"),
    (
        "Choose whether the interface follows your system appearance or uses Light or Dark mode.",
        "Pilih apakah antarmuka mengikuti tampilan sistem atau menggunakan mode Terang atau Gelap.",
    ),
    ("System", "Sistem"),
    ("Light", "Terang"),
    ("Dark", "Gelap"),
    (
        "Settings saved successfully.",
        "Pengaturan berhasil disimpan.",
    ),
    ("No audio input", "Tidak ada input audio"),
    ("Secondary microphone: Off", "Mikrofon kedua: Mati"),
    ("Speaker", "Pembicara"),
    ("not downloaded", "belum diunduh"),
    ("{model} (not downloaded)", "{model} (belum diunduh)"),
    ("auto (dual mic)", "otomatis (dua mikrofon)"),
    ("1 caption", "1 caption"),
    ("Floating caption overlay", "Overlay caption mengambang"),
    ("Idle", "Siaga"),
    ("Listening for voice…", "Mendengarkan suara…"),
    ("Low", "Rendah"),
    ("Low voice detected", "Suara pelan terdeteksi"),
    ("Microphone is turned off", "Mikrofon dinonaktifkan"),
    ("Normal", "Normal"),
    ("Normal voice level", "Level suara normal"),
    ("Off", "Mati"),
    ("Ready", "Siap"),
    ("Recording", "Merekam"),
    (
        "Select Check mic to test your voice, or start recording to activate it.",
        "Pilih Periksa mikrofon untuk menguji suara Anda, atau mulai rekaman untuk mengaktifkannya.",
    ),
    ("Silent", "Hening"),
    ("Start recording", "Mulai rekaman"),
    ("Stop recording", "Hentikan rekaman"),
    ("Strong", "Kuat"),
    ("Strong voice detected", "Suara kuat terdeteksi"),
    ("Target language", "Bahasa tujuan"),
    ("You", "Anda"),
    ("saved", "tersimpan"),
    (
        "Audio device list refreshed.",
        "Daftar perangkat audio diperbarui.",
    ),
    (
        "Failed to refresh audio devices.",
        "Gagal memindai perangkat audio.",
    ),
    ("History refreshed.", "Riwayat berhasil diperbarui."),
    ("Scanning audio devices…", "Memindai perangkat audio…"),
    (
        "Could not save interface language; it will use English on next launch.",
        "Bahasa antarmuka tidak dapat disimpan; aplikasi akan memakai English saat dibuka kembali.",
    ),
    (
        "Could not save appearance preference; it will follow your system appearance on next launch.",
        "Preferensi tampilan tidak dapat disimpan; aplikasi akan mengikuti tampilan sistem saat dibuka kembali.",
    ),
    ("Session cleared.", "Sesi dibersihkan."),
    ("Finishing transcript…", "Menyelesaikan transkrip…"),
    (
        "Audio device list updated.",
        "Daftar perangkat audio diperbarui.",
    ),
    (
        "Noise canceling is active (RNNoise).",
        "Peredam bising aktif (RNNoise).",
    ),
    (
        "Noise canceling is disabled.",
        "Peredam bising dinonaktifkan.",
    ),
    ("Model active: {model}", "Model aktif: {model}"),
    ("Model selection applied.", "Pilihan model diterapkan."),
    (
        "Downloading {model} from Hugging Face Hub…",
        "Mengunduh {model} dari Hugging Face Hub…",
    ),
    (
        "Finished downloading {model} ({path})",
        "Selesai mengunduh {model} ({path})",
    ),
    (
        "Download failed for {model}: {error}",
        "Gagal mengunduh {model}: {error}",
    ),
    ("Error: {error}", "Kesalahan: {error}"),
    (
        "Downloading custom model {model}…",
        "Mengunduh model kustom {model}…",
    ),
    (
        "Custom model ready: {model} ({path})",
        "Model kustom siap: {model} ({path})",
    ),
    (
        "Custom model download failed: {error}",
        "Gagal mengunduh model kustom: {error}",
    ),
    (
        "Failed to write VTT file: {error}",
        "Gagal menulis file VTT: {error}",
    ),
    ("WebVTT exported: {path}", "WebVTT diekspor: {path}"),
    ("VTT export failed: {error}", "Ekspor VTT gagal: {error}"),
    (
        "Showing latest 300 · All saved",
        "Menampilkan 300 terbaru · Semua tersimpan",
    ),
    ("View all in History", "Lihat semua di Riwayat"),
    ("New meeting", "Rapat baru"),
    (
        "No microphone device is available.",
        "Tidak ada perangkat mikrofon yang tersedia.",
    ),
    (
        "Microphone check failed: {error}",
        "Pemeriksaan mikrofon gagal: {error}",
    ),
    (
        "Requesting microphone permission…",
        "Meminta izin mikrofon…",
    ),
    (
        "Microphone permission is required. Enable Open Caption in System Settings → Privacy & Security → Microphone.",
        "Izin mikrofon diperlukan. Aktifkan Open Caption di System Settings → Privacy & Security → Microphone.",
    ),
    (
        "Microphone permission is required. Enable microphone access for desktop apps in Settings → Privacy & security → Microphone.",
        "Izin mikrofon diperlukan. Aktifkan akses mikrofon untuk aplikasi desktop di Settings → Privacy & security → Microphone.",
    ),
    (
        "Microphone permission is denied. Check PipeWire/PulseAudio permissions or ensure your user belongs to the audio group.",
        "Izin mikrofon ditolak. Periksa izin PipeWire/PulseAudio atau pastikan pengguna Anda tergabung dalam grup audio.",
    ),
    (
        "App bundle is missing NSMicrophoneUsageDescription in Info.plist.",
        "Bundel aplikasi tidak memiliki NSMicrophoneUsageDescription di Info.plist.",
    ),
    (
        "Screen Recording permission is required for system audio. Enable Open Caption in System Settings → Privacy & Security → Screen Recording, then restart the app.",
        "Izin Screen Recording diperlukan untuk audio sistem. Aktifkan Open Caption di System Settings → Privacy & Security → Screen Recording, lalu buka ulang aplikasi.",
    ),
    ("Audio source: {name}", "Sumber audio: {name}"),
    ("Audio active: {name}", "Audio aktif: {name}"),
    ("macOS System Audio", "Audio Sistem macOS"),
    (
        "Failed to switch audio: {error}",
        "Gagal mengganti audio: {error}",
    ),
    (
        "Session stopped ({count} segments).",
        "Sesi berhenti ({count} segmen).",
    ),
    ("Recording: {name}", "Merekam: {name}"),
    (
        "Failed to open audio: {error}",
        "Gagal membuka audio: {error}",
    ),
    (
        "Failed to open floating caption.",
        "Gagal membuka caption mengambang.",
    ),
    (
        "Failed to count sessions: {error}",
        "Gagal menghitung sesi: {error}",
    ),
    (
        "Failed to load session history: {error}",
        "Gagal memuat riwayat sesi: {error}",
    ),
    (
        "Failed to read session details: {error}",
        "Gagal membaca detail sesi: {error}",
    ),
    (
        "Failed to count session captions: {error}",
        "Gagal menghitung caption sesi: {error}",
    ),
    (
        "Failed to load captions: {error}",
        "Gagal memuat caption: {error}",
    ),
    ("0 captions", "0 caption"),
    (
        "Failed to prepare export folder: {error}",
        "Gagal menyiapkan folder ekspor: {error}",
    ),
    (
        "Meeting name cannot be empty.",
        "Nama rapat tidak boleh kosong.",
    ),
    (
        "Failed to rename meeting: {error}",
        "Gagal mengganti nama rapat: {error}",
    ),
    ("Meeting name updated.", "Nama rapat diperbarui."),
    (
        "Cannot delete a session while it is recording.",
        "Sesi yang sedang direkam tidak dapat dihapus.",
    ),
    (
        "Failed to delete session: {error}",
        "Gagal menghapus sesi: {error}",
    ),
    ("Session history deleted.", "Riwayat sesi dihapus."),
    ("0 {noun}", "0 {noun}"),
    (
        "{start}–{end} of {total} {noun}",
        "{start}–{end} dari {total} {noun}",
    ),
    ("{count} captions", "{count} caption"),
    ("sessions", "sesi"),
    ("captions", "caption"),
];

#[cfg(test)]
mod tests {
    use std::fs;

    use super::{INDONESIAN_TEXT, UiLanguage, UiLanguagePreferenceStore};

    #[test]
    fn language_codes_default_to_english_and_accept_indonesian() {
        assert_eq!(UiLanguage::from_code("unknown"), UiLanguage::English);
        assert_eq!(UiLanguage::from_code("id"), UiLanguage::Indonesian);
        assert_eq!(UiLanguage::from_code(" ID-id "), UiLanguage::Indonesian);
    }

    #[test]
    fn preference_store_defaults_then_restores_saved_language() {
        let folder = std::env::temp_dir().join(format!(
            "meeting-note-ui-language-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let path = folder.join("ui-language");
        let store = UiLanguagePreferenceStore::new(&path);

        assert_eq!(store.load().unwrap(), UiLanguage::English);
        store.save(UiLanguage::Indonesian).unwrap();
        assert_eq!(store.load().unwrap(), UiLanguage::Indonesian);
        store.save(UiLanguage::English).unwrap();
        assert_eq!(store.load().unwrap(), UiLanguage::English);
        store.save(UiLanguage::Indonesian).unwrap();
        assert_eq!(store.load().unwrap(), UiLanguage::Indonesian);
        fs::write(&path, "fr").unwrap();
        assert_eq!(store.load().unwrap(), UiLanguage::English);

        fs::remove_dir_all(folder).unwrap();
    }

    #[test]
    fn every_fixed_ui_string_has_an_indonesian_translation() {
        const UI_SOURCES: &[&str] = &[
            include_str!("../ui/app.slint"),
            include_str!("../ui/components/caption_banner.slint"),
            include_str!("../ui/components/histories_view.slint"),
            include_str!("../ui/components/model_manager.slint"),
            include_str!("../ui/components/overlay_hud.slint"),
            include_str!("../ui/components/settings_view.slint"),
            include_str!("../ui/components/speaker_dialog.slint"),
            include_str!("../ui/components/timeline_list.slint"),
        ];
        const MARKER: &str = "Localization.text(\"";

        for source in UI_SOURCES {
            let mut remaining = *source;
            while let Some((_, after_marker)) = remaining.split_once(MARKER) {
                let (key, after_key) = after_marker
                    .split_once('\"')
                    .expect("localized key is terminated");
                assert!(
                    INDONESIAN_TEXT.iter().any(|(source, _)| *source == key),
                    "missing Indonesian translation for fixed UI text: {key}"
                );
                remaining = after_key;
            }
        }
    }

    #[test]
    fn missing_indonesian_translation_falls_back_to_english_key() {
        assert_eq!(
            UiLanguage::Indonesian.text("untranslated key"),
            "untranslated key"
        );
        assert_eq!(UiLanguage::Indonesian.text("Settings"), "Pengaturan");
        assert_eq!(
            UiLanguage::Indonesian.text("Word translations"),
            "Terjemahan kata"
        );
        assert_eq!(
            UiLanguage::Indonesian.text("Word translations on"),
            "Terjemahan kata aktif"
        );
        assert_eq!(
            UiLanguage::Indonesian.text("Word translations off"),
            "Terjemahan kata nonaktif"
        );
        assert_eq!(
            UiLanguage::English.catalog_text("Rekomendasi"),
            "Recommended"
        );
        assert_eq!(
            UiLanguage::Indonesian.catalog_text("Rekomendasi"),
            "Rekomendasi"
        );
    }
}
