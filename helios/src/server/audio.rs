/*
 * SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
 * SPDX-License-Identifier: Apache-2.0
 */

//! OpenAI & vLLM-Omni Speech HTTP API (`/v1/audio/speech`, `/v1/audio/voices`)
//! backed by autoregressive `AUDIO_PCM_F32` streaming and a filesystem voice store.

use std::collections::HashMap;
use std::collections::hash_map::RandomState;
use std::fs::{self, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use axum::{
    Extension, Json,
    body::Body,
    extract::{Multipart, Path as AxumPath, Request, State},
    http::{HeaderMap, StatusCode, header},
    response::{IntoResponse, Response},
};
use base64::Engine;
use serde::{Deserialize, Serialize};
use serde_json::json;

use super::{
    HttpState, ServingRuntime,
    protocol::Protocol,
    runtime::{GenerationEvent, ModelRuntime, Prompt},
};
use crate::{
    AdmissionError, Error, ExecutionError, Result,
    model::{
        CoreParameters, PreparedAudioInput, PromptData, SamplingParameters, SamplingRange,
        SpeechCapabilities,
    },
};

/// Maximum aggregate bytes retained in the custom voice store (1 GiB).
pub const DEFAULT_VOICE_STORE_MAX_BYTES: u64 = 1 << 30;
/// Maximum number of stored custom voices.
pub const DEFAULT_VOICE_STORE_MAX_VOICES: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct VoiceRecord {
    pub id: String,
    pub object: String,
    pub name: String,
    pub created_at: u64,
    pub sample_rate: u32,
    pub channels: u8,
    pub samples: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub ref_text: Option<String>,
}

#[derive(Default)]
struct VoiceNameIndex {
    name_to_id: HashMap<String, String>,
    generation: u64,
}

/// Filesystem-indexed store for uploaded zero-shot voice-cloning references.
///
/// Each voice is persisted as `<dir>/<id>.json` and `<dir>/<id>.wav`.
pub struct VoiceStore {
    dir: PathBuf,
    max_bytes: u64,
    max_voices: usize,
    run_nonce: u32,
    counter: AtomicU64,
    write_lock: Mutex<()>,
    name_index: Mutex<VoiceNameIndex>,
}

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(1);

impl VoiceStore {
    pub fn new(dir: PathBuf) -> Result<Self> {
        fs::create_dir_all(&dir)
            .map_err(|e| Error::from(format!("failed to create audio voices directory: {e}")))?;
        let mut hasher = RandomState::new().build_hasher();
        hasher.write_u32(std::process::id());
        hasher.write_u128(
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos()),
        );
        let run_nonce = hasher.finish() as u32;
        Ok(Self {
            dir,
            max_bytes: DEFAULT_VOICE_STORE_MAX_BYTES,
            max_voices: DEFAULT_VOICE_STORE_MAX_VOICES,
            run_nonce,
            counter: AtomicU64::new(1),
            write_lock: Mutex::new(()),
            name_index: Mutex::new(VoiceNameIndex::default()),
        })
    }

    fn next_id(&self) -> String {
        let now = unix_now_secs();
        let seq = self.counter.fetch_add(1, Ordering::Relaxed);
        format!("voice_{now:x}_{:08x}_{seq:04x}", self.run_nonce)
    }

    fn validate_id(id: &str) -> Result<()> {
        if !id.starts_with("voice_")
            || id.len() > 80
            || !id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "invalid voice identifier",
            ));
        }
        Ok(())
    }

    fn validate_name(name: &str) -> Result<()> {
        let trimmed = name.trim();
        if trimmed.is_empty()
            || trimmed != name
            || name.contains('/')
            || name.contains('\\')
            || name.contains("..")
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "invalid voice name: must be non-empty and must not contain '/', '\\', or '..'",
            ));
        }
        Ok(())
    }

    fn meta_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.json"))
    }

    fn wav_path(&self, id: &str) -> PathBuf {
        self.dir.join(format!("{id}.wav"))
    }

    pub fn list(&self) -> Vec<VoiceRecord> {
        let mut out: Vec<VoiceRecord> = self
            .list_on_disk()
            .into_iter()
            .filter(|record| self.wav_path(&record.id).is_file())
            .collect();
        out.sort_by(|a, b| b.created_at.cmp(&a.created_at).then_with(|| a.id.cmp(&b.id)));
        out
    }

    #[cfg(test)]
    pub fn get(&self, id: &str) -> Result<Option<(VoiceRecord, PreparedAudioInput)>> {
        Self::validate_id(id)?;
        self.load_by_id(id)
    }

    /// Resolve a stored reference voice by its generated ID (`voice_...`) or user-chosen name.
    pub fn resolve(&self, id_or_name: &str) -> Result<Option<(VoiceRecord, PreparedAudioInput)>> {
        let key = id_or_name.trim();
        if key.is_empty() {
            return Ok(None);
        }
        if key.contains('/') || key.contains('\\') || key.contains("..") {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "invalid voice identifier",
            ));
        }
        if Self::validate_id(key).is_ok()
            && let Some(found) = self.load_by_id(key)?
        {
            return Ok(Some(found));
        }

        let (cached_id, mut scan_generation) = {
            let index = self.name_index.lock().unwrap_or_else(|e| e.into_inner());
            (index.name_to_id.get(key).cloned(), index.generation)
        };
        if let Some(id) = cached_id {
            if let Some(record) = self.read_metadata_by_id(&id)?
                && record.name == key
                && let Some(audio) = self.load_audio_by_id(&id)?
            {
                return Ok(Some((record, audio)));
            }
            let mut index = self.name_index.lock().unwrap_or_else(|e| e.into_inner());
            if index.name_to_id.get(key).is_some_and(|cur| cur == &id) {
                index.name_to_id.remove(key);
            }
            scan_generation = index.generation;
        }

        let Some((record, audio)) = self.find_by_name_on_disk(key)? else {
            return Ok(None);
        };
        let mut index = self.name_index.lock().unwrap_or_else(|e| e.into_inner());
        if index.generation == scan_generation {
            index.name_to_id.insert(record.name.clone(), record.id.clone());
        }
        Ok(Some((record, audio)))
    }

    fn read_metadata_by_id(&self, id: &str) -> Result<Option<VoiceRecord>> {
        let meta_path = self.meta_path(id);
        let meta_bytes = match fs::read(&meta_path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Error::from(format!("failed to read voice metadata: {e}"))),
        };
        let record: VoiceRecord = serde_json::from_slice(&meta_bytes)
            .map_err(|e| Error::from(format!("corrupt voice metadata: {e}")))?;
        if Self::validate_id(&record.id).is_err() || record.id != id {
            return Err(Error::from("corrupt voice metadata: identifier mismatch"));
        }
        Ok(Some(record))
    }

    fn load_audio_by_id(&self, id: &str) -> Result<Option<PreparedAudioInput>> {
        let wav_path = self.wav_path(id);
        let wav_bytes = match fs::read(&wav_path) {
            Ok(bytes) => bytes,
            Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(Error::from(format!("failed to read voice audio: {e}"))),
        };
        let decoded = tinymp4::decode_wav(&wav_bytes)
            .map_err(|e| Error::from(format!("corrupt stored voice WAV: {e}")))?;
        let channels = usize::from(decoded.channels);
        if channels == 0
            || decoded.sample_rate == 0
            || !decoded.planar.len().is_multiple_of(channels)
        {
            return Err(Error::from("corrupt stored voice WAV geometry"));
        }
        let samples_per_channel = decoded.planar.len() / channels;
        if samples_per_channel < 16 {
            return Err(Error::from("corrupt stored voice WAV: fewer than 16 samples"));
        }
        Ok(Some(PreparedAudioInput {
            sample_rate: decoded.sample_rate,
            channels: decoded.channels,
            samples_per_channel,
            planar: decoded.planar,
        }))
    }

    fn load_by_id(&self, id: &str) -> Result<Option<(VoiceRecord, PreparedAudioInput)>> {
        let Some(record) = self.read_metadata_by_id(id)? else {
            return Ok(None);
        };
        let Some(audio) = self.load_audio_by_id(id)? else {
            return Ok(None);
        };
        Ok(Some((record, audio)))
    }

    fn find_by_name_on_disk(&self, name: &str) -> Result<Option<(VoiceRecord, PreparedAudioInput)>> {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return Ok(None);
        };
        for entry in entries.flatten() {
            let path = entry.path();
            let Some(record) = Self::read_indexed_metadata(&path) else {
                continue;
            };
            if record.name != name {
                continue;
            }
            if let Some(audio) = self.load_audio_by_id(&record.id)? {
                return Ok(Some((record, audio)));
            }
        }
        Ok(None)
    }

    fn find_id_by_name_on_disk(&self, name: &str) -> Option<String> {
        let entries = fs::read_dir(&self.dir).ok()?;
        for entry in entries.flatten() {
            let path = entry.path();
            if let Some(record) = Self::read_indexed_metadata(&path)
                && record.name == name
            {
                return Some(record.id);
            }
        }
        None
    }

    fn read_indexed_metadata(path: &Path) -> Option<VoiceRecord> {
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            return None;
        }
        let bytes = fs::read(path).ok()?;
        let record = serde_json::from_slice::<VoiceRecord>(&bytes).ok()?;
        if Self::validate_id(&record.id).is_err()
            || path.file_stem().and_then(|s| s.to_str()) != Some(record.id.as_str())
        {
            return None;
        }
        Some(record)
    }

    pub fn insert(
        &self,
        name: String,
        ref_text: Option<String>,
        audio: &PreparedAudioInput,
    ) -> Result<VoiceRecord> {
        Self::validate_name(&name)?;
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let existing = self.list_on_disk();
        if existing.iter().any(|r| r.name == name) {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("a voice named {name:?} already exists"),
            ));
        }
        if existing.len() >= self.max_voices {
            return Err(Error::admission(
                AdmissionError::Capacity,
                "custom voice store is full; delete unused voices first",
            ));
        }
        let wav_bytes = tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate: audio.sample_rate,
            channels: audio.channels,
            planar: &audio.planar,
        })
        .map_err(|e| Error::from(format!("failed to encode reference WAV: {e}")))?;
        let current_bytes: u64 = existing
            .iter()
            .filter_map(|r| fs::metadata(self.wav_path(&r.id)).ok().map(|m| m.len()))
            .sum();
        if current_bytes.saturating_add(wav_bytes.len() as u64) > self.max_bytes {
            return Err(Error::admission(
                AdmissionError::Capacity,
                "custom voice store byte quota exceeded; delete unused voices first",
            ));
        }
        let mut id = self.next_id();
        for _ in 0..16 {
            if !self.wav_path(&id).exists() && !self.meta_path(&id).exists() {
                break;
            }
            id = self.next_id();
        }
        let wav_path = self.wav_path(&id);
        let meta_path = self.meta_path(&id);
        if wav_path.exists() || meta_path.exists() {
            return Err(Error::from("failed to allocate unique voice identifier"));
        }
        let record = VoiceRecord {
            id: id.clone(),
            object: "audio.voice".to_owned(),
            name,
            created_at: unix_now_secs(),
            sample_rate: audio.sample_rate,
            channels: audio.channels,
            samples: audio.samples_per_channel,
            ref_text,
        };
        let meta_bytes = serde_json::to_vec_pretty(&record)
            .map_err(|e| Error::from(format!("failed to serialize voice metadata: {e}")))?;
        atomic_write(&wav_path, &wav_bytes)?;
        if let Err(error) = atomic_write(&meta_path, &meta_bytes) {
            let _ = fs::remove_file(&wav_path);
            return Err(error);
        }
        {
            let mut index = self.name_index.lock().unwrap_or_else(|e| e.into_inner());
            index.generation = index.generation.wrapping_add(1);
            index.name_to_id.insert(record.name.clone(), record.id.clone());
        }
        Ok(record)
    }

    pub fn delete(&self, id_or_name: &str) -> Result<Option<String>> {
        if id_or_name.contains('/') || id_or_name.contains('\\') || id_or_name.contains("..") {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "invalid voice identifier",
            ));
        }
        let key = id_or_name.trim();
        if key.is_empty() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "invalid voice identifier",
            ));
        }
        let _guard = self.write_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut stale_cached_id: Option<String> = None;
        let target_id = if Self::validate_id(key).is_ok()
            && (self.meta_path(key).is_file() || self.wav_path(key).is_file())
        {
            key.to_owned()
        } else {
            let cached = {
                let index = self.name_index.lock().unwrap_or_else(|e| e.into_inner());
                index.name_to_id.get(key).cloned()
            };
            let matched = cached.as_deref().and_then(|id| {
                self.read_metadata_by_id(id)
                    .ok()
                    .flatten()
                    .filter(|record| record.name == key)
                    .map(|record| record.id)
            });
            if matched.is_none() {
                stale_cached_id = cached;
            }
            match matched.or_else(|| self.find_id_by_name_on_disk(key)) {
                Some(id) => id,
                None => {
                    if let Some(stale) = stale_cached_id {
                        let mut index = self.name_index.lock().unwrap_or_else(|e| e.into_inner());
                        if index.name_to_id.get(key).is_some_and(|cur| cur == &stale) {
                            index.name_to_id.remove(key);
                        }
                    }
                    return Ok(None);
                }
            }
        };
        let meta_path = self.meta_path(&target_id);
        let wav_path = self.wav_path(&target_id);
        if !meta_path.is_file() && !wav_path.is_file() {
            return Ok(None);
        }
        let _ = fs::remove_file(&meta_path);
        let _ = fs::remove_file(&wav_path);
        {
            let mut index = self.name_index.lock().unwrap_or_else(|e| e.into_inner());
            index.generation = index.generation.wrapping_add(1);
            index.name_to_id.retain(|_, id| id != &target_id);
        }
        Ok(Some(target_id))
    }

    fn list_on_disk(&self) -> Vec<VoiceRecord> {
        let mut out = Vec::new();
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return out;
        };
        for entry in entries.flatten() {
            if let Some(record) = Self::read_indexed_metadata(&entry.path()) {
                out.push(record);
            }
        }
        out
    }
}

fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("voice");
    let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| Error::from(format!("failed to create temp file: {e}")))?;
    let write_result = (|| -> Result<()> {
        file.write_all(bytes)
            .map_err(|e| Error::from(format!("failed to write temp file: {e}")))?;
        file.sync_all()
            .map_err(|e| Error::from(format!("failed to sync temp file: {e}")))?;
        Ok(())
    })();
    drop(file);
    if let Err(error) = write_result {
        let _ = fs::remove_file(&tmp);
        return Err(error);
    }
    if let Err(e) = fs::rename(&tmp, path) {
        let _ = fs::remove_file(&tmp);
        return Err(Error::from(format!("failed to rename temp file: {e}")));
    }
    Ok(())
}

fn unix_now_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AudioResponseFormat {
    Wav,
    Pcm,
    Flac,
}

impl AudioResponseFormat {
    fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.unwrap_or("wav").trim().to_ascii_lowercase().as_str() {
            "wav" => Ok(Self::Wav),
            "pcm" => Ok(Self::Pcm),
            "flac" => Ok(Self::Flac),
            "mp3" | "opus" | "aac" => Err(Error::admission(
                AdmissionError::Feature,
                "unsupported audio response_format; supported formats are wav, pcm, and flac",
            )),
            other => Err(Error::admission(
                AdmissionError::Invalid,
                format!("unknown audio response_format {other:?}"),
            )),
        }
    }

    fn content_type(self) -> &'static str {
        match self {
            Self::Wav => "audio/wav",
            Self::Pcm => "audio/pcm",
            Self::Flac => "audio/flac",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StreamFormat {
    Audio,
    Sse,
}

impl StreamFormat {
    fn parse(raw: Option<&str>) -> Result<Self> {
        match raw.unwrap_or("audio").trim().to_ascii_lowercase().as_str() {
            "audio" => Ok(Self::Audio),
            "sse" => Ok(Self::Sse),
            other => Err(Error::admission(
                AdmissionError::Invalid,
                format!("unsupported stream_format {other:?}; expected \"audio\" or \"sse\""),
            )),
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum VoiceSelector {
    Name(String),
    Object { id: String },
}

#[derive(Debug, Deserialize)]
struct SpeechRequest {
    #[serde(default)]
    model: Option<String>,
    input: String,
    #[serde(default)]
    voice: Option<VoiceSelector>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    instructions: Option<String>,
    #[serde(default)]
    response_format: Option<String>,
    #[serde(default)]
    speed: Option<f32>,
    #[serde(default)]
    stream: Option<bool>,
    #[serde(default)]
    stream_format: Option<String>,
    #[serde(default)]
    ref_audio: Option<String>,
    #[serde(default)]
    ref_text: Option<String>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    #[serde(default)]
    top_k: Option<i32>,
    #[serde(default)]
    repetition_penalty: Option<f32>,
    #[serde(default)]
    seed: Option<u64>,
    #[serde(default)]
    max_tokens: Option<u32>,
    #[serde(default)]
    core_parameters: Option<CoreParameters>,
}

fn require_audio_speech(state: &HttpState) -> Result<&Arc<ModelRuntime>> {
    if !state.capabilities.serves_audio_speech() {
        return Err(Error::admission(
            AdmissionError::Feature,
            "audio speech generation is not supported by this model core",
        ));
    }
    match &state.runtime {
        ServingRuntime::Text { model, .. } => Ok(model),
        ServingRuntime::Diffusion(_) => Err(Error::admission(
            AdmissionError::Feature,
            "autoregressive audio speech generation is not supported by this model core",
        )),
    }
}

fn prepare_reference_audio_pcm(
    speech: &SpeechCapabilities,
    channels: u8,
    sample_rate: u32,
    planar: &[f32],
) -> Result<PreparedAudioInput> {
    if !speech.voice_cloning {
        return Err(Error::admission(
            AdmissionError::Feature,
            "voice cloning is not supported by this model core",
        ));
    }
    let ch_usize = usize::from(channels);
    if ch_usize == 0 || sample_rate == 0 || !planar.len().is_multiple_of(ch_usize) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "invalid reference audio PCM geometry",
        ));
    }
    let in_samples = planar.len() / ch_usize;
    let target_channels = usize::from(speech.audio_input_channels);
    if target_channels == 0 {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "resampled reference audio geometry is invalid",
        ));
    }
    let resampled = if channels == speech.audio_input_channels
        && sample_rate == speech.audio_input_sample_rate
    {
        if in_samples < 16 || in_samples > speech.audio_input_max_samples {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "reference audio length ({in_samples} samples at {} Hz) must be between 16 and {} samples",
                    speech.audio_input_sample_rate, speech.audio_input_max_samples
                ),
            ));
        }
        planar.to_vec()
    } else {
        if in_samples == 0
            || (in_samples as u128).saturating_mul(u128::from(speech.audio_input_sample_rate))
                > (speech.audio_input_max_samples as u128)
                    .saturating_add(2)
                    .saturating_mul(u128::from(sample_rate))
        {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!(
                    "reference audio length exceeds maximum {} samples at {} Hz",
                    speech.audio_input_max_samples, speech.audio_input_sample_rate
                ),
            ));
        }
        tinymp4::resample_planar_f32(
            planar,
            channels,
            sample_rate,
            speech.audio_input_channels,
            speech.audio_input_sample_rate,
        )
        .map_err(|e| {
            Error::admission(
                AdmissionError::Invalid,
                format!("failed to resample reference audio: {e}"),
            )
        })?
    };
    if !resampled.len().is_multiple_of(target_channels) {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "resampled reference audio geometry is invalid",
        ));
    }
    let samples = resampled.len() / target_channels;
    if samples < 16 || samples > speech.audio_input_max_samples {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!(
                "reference audio length ({samples} samples at {} Hz) must be between 16 and {} samples",
                speech.audio_input_sample_rate, speech.audio_input_max_samples
            ),
        ));
    }
    Ok(PreparedAudioInput {
        sample_rate: speech.audio_input_sample_rate,
        channels: speech.audio_input_channels,
        planar: resampled,
        samples_per_channel: samples,
    })
}

fn decode_and_prepare_reference_audio(
    speech: &SpeechCapabilities,
    wav_bytes: &[u8],
) -> Result<PreparedAudioInput> {
    if !speech.voice_cloning {
        return Err(Error::admission(
            AdmissionError::Feature,
            "voice cloning is not supported by this model core",
        ));
    }
    let decoded = tinymp4::decode_wav(wav_bytes).map_err(|e| {
        Error::admission(
            AdmissionError::Invalid,
            format!("invalid reference WAV audio: {e}"),
        )
    })?;
    prepare_reference_audio_pcm(
        speech,
        decoded.channels,
        decoded.sample_rate,
        &decoded.planar,
    )
}

async fn resolve_stored_voice(
    state: &HttpState,
    speech: Option<&SpeechCapabilities>,
    id: &str,
    not_found_prefix: &str,
) -> Result<(VoiceRecord, PreparedAudioInput)> {
    let speech = speech.filter(|s| s.voice_cloning).cloned().ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "voice cloning is not supported by this model core",
        )
    })?;
    let store = state.voice_store.clone().ok_or_else(|| {
        Error::admission(
            AdmissionError::Feature,
            "custom voice storage is not configured",
        )
    })?;
    let id_owned = id.to_owned();
    let label = not_found_prefix.to_owned();
    tokio::task::spawn_blocking(move || {
        let Some((record, raw_audio)) = store.resolve(&id_owned)? else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                format!("{label} {id_owned:?} not found"),
            ));
        };
        let prepared = prepare_reference_audio_pcm(
            &speech,
            raw_audio.channels,
            raw_audio.sample_rate,
            &raw_audio.planar,
        )?;
        Ok((record, prepared))
    })
    .await
    .map_err(|e| Error::from(format!("voice lookup task failed: {e}")))?
}

fn decode_base64_audio(raw: &str) -> Result<Vec<u8>> {
    let trimmed = raw.trim();
    let payload = if let Some(rest) = trimmed.strip_prefix("data:") {
        let Some((_, b64)) = rest.split_once(";base64,") else {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "ref_audio data URI must be base64-encoded",
            ));
        };
        b64
    } else {
        trimmed
    };
    base64::engine::general_purpose::STANDARD
        .decode(payload)
        .map_err(|e| {
            Error::admission(
                AdmissionError::Invalid,
                format!("invalid base64 in ref_audio: {e}"),
            )
        })
}

fn error_response(error: &Error) -> Response {
    (super::status(error), Json(Protocol::Chat.failure(error))).into_response()
}

/// `GET /v1/audio/voices`
pub(super) async fn list_voices(State(state): State<Arc<HttpState>>) -> Response {
    if let Err(error) = require_audio_speech(&state) {
        return error_response(&error);
    }
    let speech = state.capabilities.speech.as_ref();
    let uploaded = match state.voice_store.clone() {
        Some(store) => match tokio::task::spawn_blocking(move || store.list()).await {
            Ok(list) => list,
            Err(e) => return error_response(&Error::from(format!("voice list task failed: {e}"))),
        },
        None => Vec::new(),
    };
    let body = json!({
        "object": "list",
        "voices": uploaded,
        "languages": speech.map(|s| s.languages.clone()).unwrap_or_default(),
        "default_language": speech.map(|s| s.default_language.clone()).unwrap_or_default(),
        "supports_instructions": speech.is_some_and(|s| s.supports_instructions),
        "supports_ref_text": speech.is_some_and(|s| s.supports_ref_text),
        "voice_cloning": speech.is_some_and(|s| s.voice_cloning),
    });
    (StatusCode::OK, Json(body)).into_response()
}

/// `POST /v1/audio/voices`
pub(super) async fn create_voice(
    State(state): State<Arc<HttpState>>,
    mut multipart: Multipart,
) -> Response {
    if let Err(error) = require_audio_speech(&state) {
        return error_response(&error);
    }
    let Some(speech) = state
        .capabilities
        .speech
        .as_ref()
        .filter(|s| s.voice_cloning)
        .cloned()
    else {
        return error_response(&Error::admission(
            AdmissionError::Feature,
            "voice cloning is not supported by this model core",
        ));
    };
    let Some(store) = state.voice_store.clone() else {
        return error_response(&Error::admission(
            AdmissionError::Feature,
            "custom voice storage is not configured",
        ));
    };

    let mut name: Option<String> = None;
    let mut audio_bytes: Option<Vec<u8>> = None;
    let mut ref_text: Option<String> = None;
    let mut total_bytes: usize = 0;

    loop {
        let field = match multipart.next_field().await {
            Ok(Some(field)) => field,
            Ok(None) => break,
            Err(e) => {
                return error_response(&Error::admission(
                    AdmissionError::Invalid,
                    format!("invalid multipart form data: {e}"),
                ));
            }
        };
        let Some(field_name) = field.name().map(str::to_owned) else {
            return error_response(&Error::admission(
                AdmissionError::Invalid,
                "multipart field is missing a name",
            ));
        };
        let bytes = match field.bytes().await {
            Ok(bytes) => bytes,
            Err(e) => {
                return error_response(&Error::admission(
                    AdmissionError::Invalid,
                    format!("failed reading multipart field {field_name:?}: {e}"),
                ));
            }
        };
        total_bytes = total_bytes.saturating_add(bytes.len());
        if total_bytes > state.max_body_bytes {
            return error_response(&Error::admission(
                AdmissionError::Invalid,
                "request body exceeds maximum allowed size",
            ));
        }
        match field_name.as_str() {
            "name" => match std::str::from_utf8(&bytes) {
                Ok(text) => name = Some(text.trim().to_owned()),
                Err(e) => {
                    return error_response(&Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid name: {e}"),
                    ));
                }
            },
            "audio_sample" | "audio" => {
                if audio_bytes.is_some() {
                    return error_response(&Error::admission(
                        AdmissionError::Invalid,
                        "only one audio sample field is supported",
                    ));
                }
                audio_bytes = Some(bytes.to_vec());
            }
            "ref_text" => match std::str::from_utf8(&bytes) {
                Ok(text) => {
                    let trimmed = text.trim().to_owned();
                    if !trimmed.is_empty() {
                        ref_text = Some(trimmed);
                    }
                }
                Err(e) => {
                    return error_response(&Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid ref_text: {e}"),
                    ));
                }
            },
            // Accepted for OpenAI SDK compatibility; require valid UTF-8.
            "type" | "consent" => {
                if let Err(e) = std::str::from_utf8(&bytes) {
                    return error_response(&Error::admission(
                        AdmissionError::Invalid,
                        format!("invalid {field_name}: {e}"),
                    ));
                }
            }
            other => {
                return error_response(&Error::admission(
                    AdmissionError::Invalid,
                    format!("unknown multipart field {other:?}"),
                ));
            }
        }
    }

    let Some(name) = name.filter(|n| !n.is_empty()) else {
        return error_response(&Error::admission(
            AdmissionError::Invalid,
            "name is required",
        ));
    };
    if let Err(error) = VoiceStore::validate_name(&name) {
        return error_response(&error);
    }
    let Some(wav_bytes) = audio_bytes.filter(|b| !b.is_empty()) else {
        return error_response(&Error::admission(
            AdmissionError::Invalid,
            "audio_sample is required",
        ));
    };
    if ref_text.is_some() && !speech.supports_ref_text {
        return error_response(&Error::admission(
            AdmissionError::Feature,
            "ref_text is not supported by this model core",
        ));
    }

    let inserted = tokio::task::spawn_blocking(move || {
        let prepared = decode_and_prepare_reference_audio(&speech, &wav_bytes)?;
        store.insert(name, ref_text, &prepared)
    })
    .await;
    match inserted {
        Ok(Ok(record)) => (StatusCode::OK, Json(record)).into_response(),
        Ok(Err(error)) => error_response(&error),
        Err(e) => error_response(&Error::from(format!("voice insert task failed: {e}"))),
    }
}

/// `DELETE /v1/audio/voices/{voice_id}`
pub(super) async fn delete_voice(
    State(state): State<Arc<HttpState>>,
    AxumPath(voice_id): AxumPath<String>,
) -> Response {
    if let Err(error) = require_audio_speech(&state) {
        return error_response(&error);
    }
    let Some(store) = state.voice_store.clone() else {
        return error_response(&Error::admission(
            AdmissionError::Feature,
            "custom voice storage is not configured",
        ));
    };
    let id_for_delete = voice_id.clone();
    let deleted = tokio::task::spawn_blocking(move || store.delete(&id_for_delete)).await;
    match deleted {
        Ok(Ok(Some(deleted_id))) => (
            StatusCode::OK,
            Json(json!({
                "id": deleted_id,
                "object": "audio.voice.deleted",
                "deleted": true,
            })),
        )
            .into_response(),
        Ok(Ok(None)) => (
            StatusCode::NOT_FOUND,
            Json(json!({
                "error": {
                    "message": format!("voice {voice_id:?} not found"),
                    "type": "invalid_request_error",
                    "code": "not_found",
                }
            })),
        )
            .into_response(),
        Ok(Err(error)) => error_response(&error),
        Err(e) => error_response(&Error::from(format!("voice delete task failed: {e}"))),
    }
}

/// `POST /v1/audio/speech`
pub(super) async fn create_speech(
    State(state): State<Arc<HttpState>>,
    Extension(model_catalog): Extension<Arc<super::models::ModelCatalog>>,
    Extension(ingress): Extension<Arc<tokio::sync::OwnedSemaphorePermit>>,
    request: Request,
) -> Response {
    let body = match axum::body::to_bytes(request.into_body(), state.max_body_bytes).await {
        Ok(bytes) => bytes,
        Err(e) => {
            return error_response(
                &Error::admission(AdmissionError::Invalid, format!("invalid request body: {e}")),
            );
        }
    };
    let req: SpeechRequest = match serde_json::from_slice(&body) {
        Ok(req) => req,
        Err(e) => {
            return error_response(
                &Error::admission(AdmissionError::Invalid, format!("invalid JSON: {e}")),
            );
        }
    };
    match handle_speech(state, &model_catalog, ingress, req).await {
        Ok(response) => response,
        Err(error) => error_response(&error),
    }
}

async fn handle_speech(
    state: Arc<HttpState>,
    model_catalog: &super::models::ModelCatalog,
    ingress: Arc<tokio::sync::OwnedSemaphorePermit>,
    req: SpeechRequest,
) -> Result<Response> {
    let runtime = require_audio_speech(&state)?.clone();
    if let Some(model) = req.model.as_deref()
        && !model_catalog.accepts(model)
    {
        return Err(Error::admission(
            AdmissionError::Invalid,
            format!("unknown model {model:?}"),
        ));
    }
    if req.input.trim().is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "input text must not be empty",
        ));
    }

    let format = AudioResponseFormat::parse(req.response_format.as_deref())?;
    let stream_format = StreamFormat::parse(req.stream_format.as_deref())?;
    let streaming = req.stream.unwrap_or(false) || stream_format == StreamFormat::Sse;

    let speech = state.capabilities.speech.as_ref();
    let audio_variant = state
        .capabilities
        .default_streaming_audio_output()
        .ok_or_else(|| {
            Error::admission(
                AdmissionError::Feature,
                "no streaming audio output variant declared by this model core",
            )
        })?
        .clone();

    if req.instructions.as_deref().is_some_and(|s| !s.is_empty())
        && !speech.is_some_and(|s| s.supports_instructions)
    {
        return Err(Error::admission(
            AdmissionError::Feature,
            "instructions are not supported by this model core",
        ));
    }

    // Resolve reference audio from inline `ref_audio` or a registered voice in `voice_store`.
    let voice_cloning = speech.is_some_and(|s| s.voice_cloning);
    let mut audio_reference: Option<PreparedAudioInput> = None;
    let mut resolved_ref_text: Option<String> = req
        .ref_text
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_owned);

    if let Some(ref_audio_b64) = req.ref_audio.as_deref() {
        let speech_owned = speech.cloned().ok_or_else(|| {
            Error::admission(
                AdmissionError::Feature,
                "voice cloning is not supported by this model core",
            )
        })?;
        let wav_bytes = decode_base64_audio(ref_audio_b64)?;
        let prepared = tokio::task::spawn_blocking(move || {
            decode_and_prepare_reference_audio(&speech_owned, &wav_bytes)
        })
        .await
        .map_err(|e| Error::from(format!("reference audio decode task failed: {e}")))??;
        audio_reference = Some(prepared);
    }

    let requested_voice = match req.voice {
        Some(VoiceSelector::Object { id }) => Some((id, "custom voice")),
        Some(VoiceSelector::Name(name)) if !name.trim().is_empty() => Some((name, "voice")),
        _ => None,
    };
    if let Some((voice_key, label)) = requested_voice {
        if audio_reference.is_some() {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "cannot specify both a registered voice and inline ref_audio",
            ));
        }
        let (record, audio) = resolve_stored_voice(&state, speech, &voice_key, label).await?;
        audio_reference = Some(audio);
        if resolved_ref_text.is_none() {
            resolved_ref_text = record.ref_text;
        }
    }

    if voice_cloning && audio_reference.is_none() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "reference audio is required: pass ref_audio or a registered voice",
        ));
    }

    if resolved_ref_text.is_some() && !speech.is_some_and(|s| s.supports_ref_text) {
        return Err(Error::admission(
            AdmissionError::Feature,
            "ref_text is not supported by this model core",
        ));
    }

    let mut language_index: Option<i32> = None;
    let requested_language = req
        .language
        .as_deref()
        .map(str::trim)
        .filter(|l| !l.is_empty());
    if let Some(s) = speech.filter(|s| !s.languages.is_empty()) {
        let lang = requested_language.unwrap_or(s.default_language.as_str());
        if !lang.is_empty() {
            let idx = s
                .languages
                .iter()
                .position(|l| l.eq_ignore_ascii_case(lang))
                .ok_or_else(|| {
                    Error::admission(
                        AdmissionError::Invalid,
                        format!("unsupported language {lang:?}"),
                    )
                })?;
            language_index = Some(idx as i32);
        }
    } else if requested_language.is_some() {
        return Err(Error::admission(
            AdmissionError::Feature,
            "language selection is not supported by this model core",
        ));
    }

    let mut requested_core_params = req.core_parameters.unwrap_or_default();
    if let Some(speed) = req.speed {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "speed must be a positive finite number",
            ));
        }
        if runtime.config().contract.core_parameter("speed").is_some() {
            requested_core_params.insert("speed".to_owned(), speed);
        } else if (speed - 1.0).abs() > 1e-4 {
            return Err(Error::admission(
                AdmissionError::Feature,
                "speed adjustment is not supported by this model core",
            ));
        }
    }
    let core_parameters = runtime
        .config()
        .contract
        .resolve_core_parameters(&requested_core_params)?;

    let defaults = &runtime.config().sampling_defaults;
    let ranges = &runtime.config().sampling_ranges;
    ranges.validate(defaults)?;
    let clamp_f32 = |name: &str, value: Option<f32>, default: f32, range: Option<SamplingRange<f32>>| -> Result<f32> {
        match value {
            None => Ok(default),
            Some(v) if !v.is_finite() => Err(Error::admission(
                AdmissionError::Invalid,
                format!("{name} must be a finite number"),
            )),
            Some(v) => {
                let r = range.unwrap_or_else(|| SamplingRange::fixed(default));
                Ok(v.clamp(r.min, r.max))
            }
        }
    };
    let top_k_range = ranges
        .top_k
        .unwrap_or_else(|| SamplingRange::fixed(defaults.top_k));
    let sampling = SamplingParameters {
        seed: req.seed.unwrap_or(defaults.seed),
        temperature: clamp_f32("temperature", req.temperature, defaults.temperature, ranges.temperature)?,
        top_k: req
            .top_k
            .map_or(defaults.top_k, |v| v.clamp(top_k_range.min, top_k_range.max)),
        top_p: clamp_f32("top_p", req.top_p, defaults.top_p, ranges.top_p)?,
        min_p: defaults.min_p,
        repetition_penalty: clamp_f32(
            "repetition_penalty",
            req.repetition_penalty,
            defaults.repetition_penalty,
            ranges.repetition_penalty,
        )?,
        presence_penalty: defaults.presence_penalty,
        frequency_penalty: defaults.frequency_penalty,
    };
    sampling.validate()?;

    let mut prompt_text = req.input;
    if let Some(ref_text) = resolved_ref_text.as_deref().filter(|s| !s.is_empty()) {
        prompt_text = format!("{ref_text}\n{prompt_text}");
    }
    if let Some(inst) = req.instructions.as_deref().filter(|s| !s.is_empty()) {
        prompt_text = format!("{inst}\n{prompt_text}");
    }
    let encoding = state
        .frontend
        .tokenizer()
        .encode(prompt_text, true)
        .map_err(|e| Error::admission(AdmissionError::Invalid, format!("tokenization failed: {e}")))?;
    let tokens: Vec<u32> = encoding.get_ids().to_vec();
    if tokens.is_empty() {
        return Err(Error::admission(
            AdmissionError::Invalid,
            "input produced zero tokens",
        ));
    }

    let max_new_tokens = match req.max_tokens {
        Some(0) => {
            return Err(Error::admission(
                AdmissionError::Invalid,
                "max_tokens must be at least 1",
            ));
        }
        Some(limit) => limit,
        None => runtime
            .config()
            .limits
            .max_sequence_tokens
            .saturating_sub(tokens.len())
            .min(4096)
            .max(1) as u32,
    };

    let prompt = Prompt {
        tokens,
        message_boundaries: Vec::new(),
        data: PromptData {
            language_index,
            audio_reference,
            ..PromptData::default()
        },
        conditioned_inputs: Vec::new(),
        conditioning: Vec::new(),
        sampling,
        core_parameters,
        max_new_tokens,
        reasoning_cut: None,
        stop_sequences: Vec::new(),
        stop_strings: Vec::new(),
        grammar: None,
        tml_guard: None,
        ignore_eos: false,
        cache_salt: None,
        logprobs: false,
        logprob_token_ids: Vec::new(),
        prompt_logprobs: false,
        preserve_message_anchor: false,
        defer_uneconomical_anchor: false,
    };

    let mut generation = runtime.generate(prompt)?;

    let mut headers = HeaderMap::new();
    headers.insert(
        "x-audio-sample-rate",
        audio_variant.sample_rate.to_string().parse().unwrap(),
    );
    headers.insert(
        "x-audio-channels",
        audio_variant.channels.to_string().parse().unwrap(),
    );

    if !streaming {
        let _ingress = ingress;
        let expected_sr = audio_variant.sample_rate;
        let expected_ch = audio_variant.channels;
        let expected_ch_usize = usize::from(expected_ch);
        let mut channels_planar: Vec<Vec<f32>> = vec![Vec::new(); expected_ch_usize];
        let mut finished = false;
        while let Some(event) = generation.events.recv().await {
            match event {
                GenerationEvent::AudioChunk {
                    sample_rate,
                    channels,
                    planar,
                } => {
                    if sample_rate != expected_sr
                        || channels != expected_ch
                        || expected_ch_usize == 0
                        || !planar.len().is_multiple_of(expected_ch_usize)
                    {
                        return Err(Error::execution(
                            ExecutionError::Completion,
                            "audio chunk geometry changed mid-stream",
                        ));
                    }
                    let n = planar.len() / expected_ch_usize;
                    for (ch, channel_buf) in channels_planar.iter_mut().enumerate() {
                        channel_buf.extend_from_slice(&planar[ch * n..(ch + 1) * n]);
                    }
                }
                GenerationEvent::Finished { .. } => {
                    finished = true;
                    generation.complete_output();
                    break;
                }
                GenerationEvent::AdmissionRejected(e) | GenerationEvent::Error(e) => {
                    return Err(e);
                }
                _ => {}
            }
        }
        if !finished {
            return Err(Error::execution(
                ExecutionError::Completion,
                "audio generation stream ended unexpectedly before completion",
            ));
        }
        let mut combined = Vec::new();
        for ch in &channels_planar {
            combined.extend_from_slice(ch);
        }
        let encoded = match format {
            AudioResponseFormat::Wav => tinymp4::encode_wav(tinymp4::AudioPcmF32 {
                sample_rate: expected_sr,
                channels: expected_ch,
                planar: &combined,
            })
            .map_err(|e| Error::from(format!("WAV encode failed: {e}")))?,
            AudioResponseFormat::Pcm => tinymp4::encode_pcm_s16le(expected_sr, expected_ch, &combined)
                .map_err(|e| Error::from(format!("PCM encode failed: {e}")))?,
            AudioResponseFormat::Flac => {
                if combined.is_empty() {
                    tinymp4::FlacStreamEncoder::new(expected_sr, expected_ch)
                        .and_then(|e| e.header())
                        .map_err(|e| Error::from(format!("FLAC init failed: {e}")))?
                } else {
                    tinymp4::encode_verbatim_flac(tinymp4::AudioPcmF32 {
                        sample_rate: expected_sr,
                        channels: expected_ch,
                        planar: &combined,
                    })
                    .map_err(|e| Error::from(format!("FLAC encode failed: {e}")))?
                    .to_standalone_flac()
                }
            }
        };
        headers.insert(header::CONTENT_TYPE, format.content_type().parse().unwrap());
        headers.insert(
            header::CONTENT_LENGTH,
            encoded.len().to_string().parse().unwrap(),
        );
        return Ok((StatusCode::OK, headers, encoded).into_response());
    }

    let expected_sr = audio_variant.sample_rate;
    let expected_ch = audio_variant.channels;
    let mut flac_enc = if format == AudioResponseFormat::Flac {
        Some(
            tinymp4::FlacStreamEncoder::new(expected_sr, expected_ch)
                .map_err(|e| Error::from(format!("FLAC init failed: {e}")))?,
        )
    } else {
        None
    };
    let initial_header = match format {
        AudioResponseFormat::Wav => Some(
            tinymp4::encode_wav_header(expected_sr, expected_ch, None)
                .map_err(|e| Error::from(format!("WAV header encode failed: {e}")))?
                .to_vec(),
        ),
        AudioResponseFormat::Flac => Some(
            flac_enc
                .as_ref()
                .expect("FLAC encoder initialized")
                .header()
                .map_err(|e| Error::from(format!("FLAC header encode failed: {e}")))?,
        ),
        AudioResponseFormat::Pcm => None,
    };

    if stream_format == StreamFormat::Sse {
        headers.insert(header::CONTENT_TYPE, "text/event-stream".parse().unwrap());
        headers.insert(header::CACHE_CONTROL, "no-cache".parse().unwrap());
        let stream_state = state.clone();
        let stream = async_stream::stream! {
            let _ingress = ingress;
            let mut pending_header = initial_header;
            let mut terminal = false;
            while let Some(event) = generation.events.recv().await {
                match event {
                    GenerationEvent::AudioChunk { sample_rate, channels, planar } => {
                        if sample_rate != expected_sr
                            || channels != expected_ch
                            || channels == 0
                            || !planar.len().is_multiple_of(usize::from(channels))
                        {
                            let payload = json!({
                                "type": "error",
                                "error": { "message": "audio chunk geometry changed mid-stream" }
                            });
                            yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
                            terminal = true;
                            break;
                        }
                        let mut bytes = pending_header.take().unwrap_or_default();
                        let encoded = match format {
                            AudioResponseFormat::Wav | AudioResponseFormat::Pcm => {
                                tinymp4::encode_pcm_s16le(sample_rate, channels, &planar)
                                    .map_err(|e| format!("PCM encode failed: {e}"))
                            }
                            AudioResponseFormat::Flac => flac_enc
                                .as_mut()
                                .expect("FLAC encoder initialized")
                                .push_chunk(&planar)
                                .map_err(|e| format!("FLAC encode failed: {e}")),
                        };
                        match encoded {
                            Ok(chunk_bytes) => {
                                bytes.extend_from_slice(&chunk_bytes);
                                if !bytes.is_empty() {
                                    let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
                                    let payload = json!({
                                        "type": "speech.audio.delta",
                                        "audio": b64,
                                    });
                                    yield Ok::<_, std::io::Error>(format!("event: speech.audio.delta\ndata: {payload}\n\n"));
                                }
                            }
                            Err(msg) => {
                                let payload = json!({
                                    "type": "error",
                                    "error": { "message": msg }
                                });
                                yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
                                terminal = true;
                                break;
                            }
                        }
                    }
                    GenerationEvent::Finished { prompt_tokens, generated_tokens, .. } => {
                        terminal = true;
                        generation.complete_output();
                        let payload = json!({
                            "type": "speech.audio.done",
                            "usage": {
                                "input_tokens": prompt_tokens,
                                "output_tokens": generated_tokens,
                                "total_tokens": prompt_tokens + generated_tokens as usize,
                            }
                        });
                        yield Ok::<_, std::io::Error>(format!("event: speech.audio.done\ndata: {payload}\n\n"));
                        break;
                    }
                    GenerationEvent::AdmissionRejected(e) | GenerationEvent::Error(e) => {
                        terminal = true;
                        let payload = json!({
                            "type": "error",
                            "error": { "message": e.to_string() }
                        });
                        yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
                        break;
                    }
                    _ => {}
                }
            }
            if !terminal {
                let payload = json!({
                    "type": "error",
                    "error": { "message": "audio generation stream ended unexpectedly" }
                });
                yield Ok::<_, std::io::Error>(format!("event: error\ndata: {payload}\n\n"));
            }
            stream_state.touch_activity();
        };
        return Ok((StatusCode::OK, headers, Body::from_stream(stream)).into_response());
    }

    // Raw chunked binary audio stream (`stream: true`, `stream_format: "audio"`).
    headers.insert(header::CONTENT_TYPE, format.content_type().parse().unwrap());
    let stream_state = state.clone();
    let stream = async_stream::stream! {
        let _ingress = ingress;
        if let Some(header_bytes) = initial_header {
            yield Ok::<_, std::io::Error>(header_bytes);
        }
        let mut finished = false;
        while let Some(event) = generation.events.recv().await {
            match event {
                GenerationEvent::AudioChunk { sample_rate, channels, planar } => {
                    if sample_rate != expected_sr
                        || channels != expected_ch
                        || channels == 0
                        || !planar.len().is_multiple_of(usize::from(channels))
                    {
                        yield Err(std::io::Error::other("audio chunk geometry changed mid-stream"));
                        finished = true;
                        break;
                    }
                    let encoded = match format {
                        AudioResponseFormat::Wav | AudioResponseFormat::Pcm => {
                            tinymp4::encode_pcm_s16le(sample_rate, channels, &planar)
                                .map_err(|e| std::io::Error::other(format!("PCM encode failed: {e}")))
                        }
                        AudioResponseFormat::Flac => flac_enc
                            .as_mut()
                            .expect("FLAC encoder initialized")
                            .push_chunk(&planar)
                            .map_err(|e| std::io::Error::other(format!("FLAC encode failed: {e}"))),
                    };
                    match encoded {
                        Ok(bytes) => {
                            if !bytes.is_empty() {
                                yield Ok::<_, std::io::Error>(bytes);
                            }
                        }
                        Err(err) => {
                            yield Err(err);
                            finished = true;
                            break;
                        }
                    }
                }
                GenerationEvent::Finished { .. } => {
                    finished = true;
                    generation.complete_output();
                    break;
                }
                GenerationEvent::AdmissionRejected(e) | GenerationEvent::Error(e) => {
                    yield Err(std::io::Error::other(e.to_string()));
                    finished = true;
                    break;
                }
                _ => {}
            }
        }
        if !finished {
            yield Err(std::io::Error::other("audio generation stream ended unexpectedly"));
        }
        stream_state.touch_activity();
    };
    Ok((StatusCode::OK, headers, Body::from_stream(stream)).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn voice_store_roundtrip_and_path_traversal_rejection() {
        let dir = std::env::temp_dir().join(format!(
            "flare-voice-store-test-{}-{}",
            std::process::id(),
            unix_now_secs()
        ));
        let _ = fs::remove_dir_all(&dir);
        let store = VoiceStore::new(dir.clone()).unwrap();
        let audio = PreparedAudioInput {
            sample_rate: 24_000,
            channels: 1,
            samples_per_channel: 64,
            planar: (0..64).map(|i| (i as f32 / 64.0) * 0.5).collect(),
        };
        let record = store
            .insert("alice".to_owned(), Some("hello world".to_owned()), &audio)
            .unwrap();
        assert!(record.id.starts_with("voice_"));
        assert_eq!(record.object, "audio.voice");
        assert_eq!(record.name, "alice");
        assert_eq!(record.ref_text.as_deref(), Some("hello world"));

        let listed = store.list();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, record.id);

        let (loaded_rec, loaded_audio) = store.get(&record.id).unwrap().unwrap();
        assert_eq!(loaded_rec.id, record.id);
        assert_eq!(loaded_audio.sample_rate, 24_000);
        assert_eq!(loaded_audio.channels, 1);
        assert_eq!(loaded_audio.samples_per_channel, 64);

        assert!(store.get("../etc/passwd").is_err());
        assert!(store.delete("voice_../../bad").is_err());
        assert!(store.insert("bad/name".into(), None, &audio).is_err());
        assert!(store.insert("bad\\name".into(), None, &audio).is_err());
        assert!(store.insert("speaker..v2".into(), None, &audio).is_err());

        // Voices whose user-chosen name starts with `voice_` must resolve and delete by name.
        let prefixed = store
            .insert("voice_alice".to_owned(), None, &audio)
            .unwrap();
        assert_ne!(prefixed.id, "voice_alice");
        assert_eq!(
            store.resolve("voice_alice").unwrap().unwrap().0.id,
            prefixed.id
        );
        assert_eq!(
            store.delete("voice_alice").unwrap().as_deref(),
            Some(prefixed.id.as_str())
        );
        assert!(store.delete("voice_alice").unwrap().is_none());

        // Corrupt/hand-edited JSON with a traversal `record.id` must be ignored by list/resolve/delete.
        let corrupt = VoiceRecord {
            id: "../escape".into(),
            object: "audio.voice".into(),
            name: "corrupt_target".into(),
            created_at: 1,
            sample_rate: 24_000,
            channels: 1,
            samples: 64,
            ref_text: None,
        };
        fs::write(
            dir.join("corrupt.json"),
            serde_json::to_vec(&corrupt).unwrap(),
        )
        .unwrap();
        assert!(store.list().iter().all(|r| r.name != "corrupt_target"));
        assert!(store.resolve("corrupt_target").unwrap().is_none());
        assert!(store.delete("corrupt_target").unwrap().is_none());

        assert_eq!(
            store.delete(&record.id).unwrap().as_deref(),
            Some(record.id.as_str())
        );
        assert!(store.delete(&record.id).unwrap().is_none());
        assert!(store.list().is_empty());

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn prepare_reference_audio_bounds_length_before_resampling() {
        let speech = SpeechCapabilities {
            languages: vec![],
            default_language: String::new(),
            supports_instructions: false,
            supports_ref_text: false,
            voice_cloning: true,
            audio_input_sample_rate: 24_000,
            audio_input_channels: 1,
            audio_input_max_samples: 4_096,
        };
        // 50,000 samples at 1 Hz upsampled to 24 kHz would allocate ~4.8 GiB if unbounded.
        let low_rate = vec![0.1f32; 50_000];
        let err = prepare_reference_audio_pcm(&speech, 1, 1, &low_rate)
            .expect_err("low-rate oversized WAV must fail before resampling");
        assert!(matches!(err, Error::Admission(AdmissionError::Invalid(_))));

        // Matching geometry exceeding max_samples is rejected before cloning.
        let exact_too_long = vec![0.1f32; 4_097];
        let err = prepare_reference_audio_pcm(&speech, 1, 24_000, &exact_too_long)
            .expect_err("matching geometry exceeding max_samples must fail");
        assert!(matches!(err, Error::Admission(AdmissionError::Invalid(_))));

        // Valid resampling within bounds succeeds.
        let ok = prepare_reference_audio_pcm(&speech, 1, 16_000, &vec![0.25f32; 1_000]).unwrap();
        assert_eq!(ok.sample_rate, 24_000);
        assert_eq!(ok.channels, 1);
        assert_eq!(ok.samples_per_channel, 1_500);
    }

    #[test]
    fn prompt_cache_salt_separates_raw_and_speech_namespaces_and_chunks_pcm() {
        let base_prompt = |cache_salt: Option<&str>, audio: Option<PreparedAudioInput>| Prompt {
            tokens: vec![1, 2, 3],
            message_boundaries: vec![],
            data: PromptData {
                audio_reference: audio,
                ..Default::default()
            },
            conditioned_inputs: vec![],
            conditioning: vec![],
            sampling: SamplingParameters::default(),
            core_parameters: Default::default(),
            max_new_tokens: 4,
            reasoning_cut: None,
            stop_sequences: vec![],
            stop_strings: vec![],
            grammar: None,
            tml_guard: None,
            ignore_eos: false,
            cache_salt: cache_salt.map(str::to_owned),
            logprobs: false,
            logprob_token_ids: vec![],
            prompt_logprobs: false,
            preserve_message_anchor: false,
            defer_uneconomical_anchor: false,
        };

        // Ordinary non-speech salt borrows without allocation.
        let ordinary = base_prompt(Some("tenant-a"), None);
        assert!(ordinary.derive_cache_salt().is_none());
        assert_eq!(
            ordinary.effective_cache_salt(),
            Some(std::borrow::Cow::Borrowed("tenant-a"))
        );

        // Multi-chunk PCM (>1024 f32 samples) hashes deterministically, normalizes -0.0,
        // and detects differences in later chunks.
        let mut pcm_a = vec![0.0f32; 2_500];
        pcm_a[2_000] = 0.25;
        let mut pcm_neg_zero = pcm_a.clone();
        pcm_neg_zero[0] = -0.0;
        let mut pcm_b = pcm_a.clone();
        pcm_b[2_499] = 0.5;
        let mk_audio = |planar: Vec<f32>| PreparedAudioInput {
            sample_rate: 24_000,
            channels: 1,
            samples_per_channel: planar.len(),
            planar,
        };
        let speech_a = base_prompt(None, Some(mk_audio(pcm_a)));
        let speech_neg = base_prompt(None, Some(mk_audio(pcm_neg_zero)));
        let speech_b = base_prompt(None, Some(mk_audio(pcm_b)));
        let salt_a = speech_a.derive_cache_salt().unwrap();
        assert_eq!(salt_a, speech_neg.derive_cache_salt().unwrap());
        assert_ne!(salt_a, speech_b.derive_cache_salt().unwrap());

        // Non-speech prompt passing the literal speech salt cannot collide with speech_a.
        let spoofed = base_prompt(Some(&salt_a), None);
        let escaped = spoofed.derive_cache_salt().unwrap();
        assert_ne!(escaped, salt_a);
        assert!(escaped.starts_with("flare-raw-v1:"));

        // Escaping is injective on raw salts already starting with flare-raw-v1:.
        let raw_prefixed = base_prompt(Some(&escaped), None);
        assert_ne!(raw_prefixed.derive_cache_salt().unwrap(), escaped);
    }

    #[test]
    fn response_format_and_stream_format_parsing() {
        assert_eq!(AudioResponseFormat::parse(None).unwrap(), AudioResponseFormat::Wav);
        assert_eq!(AudioResponseFormat::parse(Some("wav")).unwrap(), AudioResponseFormat::Wav);
        assert_eq!(AudioResponseFormat::parse(Some("pcm")).unwrap(), AudioResponseFormat::Pcm);
        assert_eq!(AudioResponseFormat::parse(Some("flac")).unwrap(), AudioResponseFormat::Flac);
        assert!(matches!(
            AudioResponseFormat::parse(Some("mp3")),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            AudioResponseFormat::parse(Some("opus")),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert!(matches!(
            AudioResponseFormat::parse(Some("aac")),
            Err(Error::Admission(AdmissionError::Feature(_)))
        ));
        assert_eq!(StreamFormat::parse(None).unwrap(), StreamFormat::Audio);
        assert_eq!(StreamFormat::parse(Some("sse")).unwrap(), StreamFormat::Sse);
        assert!(StreamFormat::parse(Some("bogus")).is_err());
    }

    #[tokio::test]
    async fn error_response_uses_shared_server_status_codes() {
        for (error, expected_status, expected_code) in [
            (
                Error::admission(AdmissionError::Unavailable, "sleeping"),
                StatusCode::SERVICE_UNAVAILABLE,
                "server_unavailable",
            ),
            (
                Error::admission(AdmissionError::Capacity, "full"),
                StatusCode::SERVICE_UNAVAILABLE,
                "capacity_exhausted",
            ),
            (
                Error::admission(AdmissionError::Conflict, "busy"),
                StatusCode::CONFLICT,
                "conflict",
            ),
            (
                Error::admission(AdmissionError::Context, "too long"),
                StatusCode::BAD_REQUEST,
                "context_length_exceeded",
            ),
            (
                Error::admission(AdmissionError::Invalid, "bad"),
                StatusCode::BAD_REQUEST,
                "invalid_request",
            ),
            (
                Error::admission(AdmissionError::Feature, "unsupported"),
                StatusCode::BAD_REQUEST,
                "unsupported_feature",
            ),
            (
                Error::from("internal failure"),
                StatusCode::INTERNAL_SERVER_ERROR,
                "server_error",
            ),
        ] {
            let response = error_response(&error);
            assert_eq!(response.status(), expected_status);
            let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
                .await
                .unwrap();
            let body: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            assert_eq!(body["error"]["code"], expected_code);
        }
    }

    #[test]
    fn voice_store_enforces_quota_and_avoids_cross_instance_id_collisions() {
        let dir = std::env::temp_dir().join(format!(
            "flare-voice-store-quota-{}-{}",
            std::process::id(),
            super::super::images::os_random_seed()
        ));
        let _ = fs::remove_dir_all(&dir);
        let mut store_a = VoiceStore::new(dir.clone()).unwrap();
        let store_b = VoiceStore::new(dir.clone()).unwrap();
        store_a.max_voices = 2;
        let audio = PreparedAudioInput {
            sample_rate: 24_000,
            channels: 1,
            samples_per_channel: 32,
            planar: vec![0.25; 32],
        };
        let r1 = store_a.insert("first".into(), None, &audio).unwrap();
        let r2 = store_b.insert("second".into(), None, &audio).unwrap();
        assert_ne!(r1.id, r2.id);
        assert_eq!(store_a.list().len(), 2);
        let err = store_a.insert("third".into(), None, &audio).unwrap_err();
        assert!(matches!(err, Error::Admission(AdmissionError::Capacity(_))));
        let _ = fs::remove_dir_all(&dir);
    }

    #[derive(Clone, Debug)]
    struct RecordedAudioSub {
        kind: crate::execution::GraphKind,
        uploads: std::collections::HashMap<String, Vec<u8>>,
    }

    struct MockAudioConfig {
        /// Number of decode steps to emit before setting `status = 2` (finished).
        decode_steps: usize,
        /// Optional decode step (1-based) on which to inject a device error (`status = 3`).
        fail_on_decode_step: Option<usize>,
        /// Optional gate that stalls `poll()` while `true`.
        hold_poll: Option<Arc<std::sync::atomic::AtomicBool>>,
    }

    impl Default for MockAudioConfig {
        fn default() -> Self {
            Self {
                decode_steps: 2,
                fail_on_decode_step: None,
                hold_poll: None,
            }
        }
    }

    #[derive(Clone, Default)]
    struct SlotState {
        generation: i64,
        consumed: i64,
        generated: i64,
        decode_steps_done: usize,
    }

    struct MockAudioExecutor {
        manifest: crate::execution::ExecutionManifest,
        next_fence: u64,
        pending: std::collections::VecDeque<crate::execution::FrameCompletion>,
        slots: Vec<SlotState>,
        recorded: Arc<Mutex<Vec<RecordedAudioSub>>>,
        cfg: Arc<Mutex<MockAudioConfig>>,
        max_samples_per_step: usize,
    }

    impl MockAudioExecutor {
        fn new(
            manifest: crate::execution::ExecutionManifest,
            recorded: Arc<Mutex<Vec<RecordedAudioSub>>>,
            cfg: Arc<Mutex<MockAudioConfig>>,
            max_samples_per_step: usize,
        ) -> Self {
            let cap = manifest.request_capacity();
            Self {
                manifest,
                next_fence: 1,
                pending: std::collections::VecDeque::new(),
                slots: vec![SlotState::default(); cap],
                recorded,
                cfg,
                max_samples_per_step,
            }
        }
    }

    impl super::super::runtime::RuntimeExecutor for MockAudioExecutor {
        fn manifest(&self) -> &crate::execution::ExecutionManifest {
            &self.manifest
        }

        fn can_submit_step(&self, _graph: usize, _empty: bool, _feedback: bool) -> bool {
            self.pending.is_empty()
        }

        fn next_fence(&self) -> Result<crate::cache::Fence> {
            Ok(crate::cache::Fence(self.next_fence))
        }

        fn submit_step(
            &mut self,
            graph_index: usize,
            uploads: &[crate::execution::Upload<'_>],
            _empty: bool,
            _feedback: bool,
        ) -> Result<Option<crate::cache::Fence>> {
            use crate::execution::{
                BufferReadback, CompletionRecord, Dtype, ExecutionTiming, FrameCompletion,
                GraphKind, TokenVector,
            };
            let fence = crate::cache::Fence(self.next_fence);
            self.next_fence += 1;
            let graph = &self.manifest.graphs[graph_index];
            let mut upload_map: std::collections::HashMap<String, Vec<u8>> =
                std::collections::HashMap::new();
            for u in uploads {
                let entry = upload_map.entry(u.buffer.to_owned()).or_default();
                let end = u.offset + u.bytes.len();
                if entry.len() < end {
                    entry.resize(end, 0);
                }
                entry[u.offset..end].copy_from_slice(u.bytes);
            }
            self.recorded.lock().unwrap().push(RecordedAudioSub {
                kind: graph.kind,
                uploads: upload_map.clone(),
            });

            let read_i32_vec = |name: &str| -> Vec<i32> {
                upload_map
                    .get(name)
                    .map(|b| {
                        b.chunks_exact(4)
                            .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };
            let read_i64_vec = |name: &str| -> Vec<i64> {
                upload_map
                    .get(name)
                    .map(|b| {
                        b.chunks_exact(8)
                            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                            .collect()
                    })
                    .unwrap_or_default()
            };

            let cap = self.manifest.request_capacity();
            let mut records = vec![CompletionRecord::default(); cap];
            for rec in &mut records {
                rec.vector = Some(TokenVector {
                    emitted_count: 0,
                    offered_drafts: 0,
                    accepted_drafts: 0,
                    copy_offered_mask: 0,
                    model_reserved: -1,
                    draft_cache_consumed: -1,
                    verification_width: 1,
                    tokens: vec![-1; self.manifest.completion_token_capacity],
                });
            }

            let mut outputs = Vec::new();
            let audio_out_buf = graph.output_bindings.first().map(|o| o.buffer_name.as_str());
            let has_audio_out = audio_out_buf.is_some();

            if graph.kind == GraphKind::AudioEncode {
                let slot = read_i32_vec("ae_slot")[0] as usize;
                let generation = read_i64_vec("ae_gen")[0];
                let st = &mut self.slots[slot];
                st.generation = generation;
                records[slot] = CompletionRecord {
                    generation,
                    submission_sequence: fence.0 as i64,
                    consumed_tokens: st.consumed,
                    generated_tokens: st.generated,
                    token_id: -1,
                    status: 1,
                    error_code: 0,
                    reserved: 0,
                    vector: Some(TokenVector {
                        emitted_count: 0,
                        offered_drafts: 0,
                        accepted_drafts: 0,
                        copy_offered_mask: 0,
                        model_reserved: -1,
                        draft_cache_consumed: -1,
                        verification_width: 1,
                        tokens: vec![-1; self.manifest.completion_token_capacity],
                    }),
                };
            } else {
                let (live_rows, slots_row, gens_row) =
                    if matches!(graph.kind, GraphKind::Init | GraphKind::Restore) {
                        (
                            read_i32_vec("admission_count").first().copied().unwrap_or(0) as usize,
                            read_i32_vec("admission_slots"),
                            read_i64_vec("admission_generations"),
                        )
                    } else {
                        (
                            read_i32_vec("live_rows").first().copied().unwrap_or(0) as usize,
                            read_i32_vec("row_slot_ids"),
                            read_i64_vec("row_generations"),
                        )
                    };
                let q_lens = read_i32_vec("query_lengths");
                let sample_flags = read_i32_vec("sample_enabled");
                let expected_consumed = read_i32_vec("state_expected_consumed");
                let cfg_snap = self.cfg.lock().unwrap();
                let target_decode_steps = cfg_snap.decode_steps;
                let fail_step = cfg_snap.fail_on_decode_step;
                drop(cfg_snap);

                let mut audio_pcm = if has_audio_out {
                    vec![0.0f32; graph.batch_capacity * self.max_samples_per_step]
                } else {
                    Vec::new()
                };

                for row in 0..live_rows {
                    let slot = slots_row[row] as usize;
                    let generation = gens_row[row];
                    let st = &mut self.slots[slot];
                    if st.generation != generation {
                        *st = SlotState {
                            generation,
                            consumed: 0,
                            generated: 0,
                            decode_steps_done: 0,
                        };
                    }
                    let mut emitted_token: i64 = -1;
                    let mut emitted_count: i64 = 0;
                    let mut status: i64 = 1;
                    let mut error_code: i64 = 0;
                    let mut audio_samples: i64 = 0;

                    match graph.kind {
                        GraphKind::Init => {}
                        GraphKind::Restore => {
                            let restore_len = expected_consumed.get(row).copied().unwrap_or(0);
                            st.consumed = i64::from(restore_len);
                        }
                        GraphKind::Snapshot => {}
                        GraphKind::Prefill | GraphKind::TerminalPrefill => {
                            let q = i64::from(q_lens.get(row).copied().unwrap_or(0));
                            st.consumed += q;
                            if sample_flags.get(row).copied().unwrap_or(0) != 0 {
                                st.generated += 1;
                                emitted_token = 65;
                                emitted_count = 1;
                                if has_audio_out {
                                    audio_samples = 32;
                                    let base = row * self.max_samples_per_step;
                                    for i in 0..32 {
                                        audio_pcm[base + i] = 0.25;
                                    }
                                }
                            }
                        }
                        GraphKind::Resume => {
                            st.generated += 1;
                            emitted_token = 65;
                            emitted_count = 1;
                        }
                        GraphKind::Decode => {
                            st.decode_steps_done += 1;
                            if fail_step == Some(st.decode_steps_done) {
                                status = 3;
                                error_code = 7;
                            } else {
                                st.consumed += 1;
                                st.generated += 1;
                                emitted_token = 66 + (st.decode_steps_done as i64 % 20);
                                emitted_count = 1;
                                if st.decode_steps_done >= target_decode_steps {
                                    status = 2;
                                }
                                if has_audio_out {
                                    audio_samples = 32;
                                    let base = row * self.max_samples_per_step;
                                    let amp = (st.decode_steps_done as f32 * 0.1).min(0.9);
                                    for i in 0..32 {
                                        audio_pcm[base + i] = amp;
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                    let mut tokens = vec![-1; self.manifest.completion_token_capacity];
                    if emitted_count > 0 {
                        tokens[0] = emitted_token;
                    }
                    records[slot] = CompletionRecord {
                        generation,
                        submission_sequence: fence.0 as i64,
                        consumed_tokens: st.consumed,
                        generated_tokens: st.generated,
                        token_id: emitted_token,
                        status,
                        error_code,
                        reserved: audio_samples,
                        vector: Some(TokenVector {
                            emitted_count,
                            offered_drafts: 0,
                            accepted_drafts: 0,
                            copy_offered_mask: 0,
                            model_reserved: -1,
                            draft_cache_consumed: -1,
                            verification_width: 1,
                            tokens,
                        }),
                    };
                }

                if let Some(buf_name) = audio_out_buf {
                    let bytes: Vec<u8> = audio_pcm
                        .iter()
                        .flat_map(|s| s.to_le_bytes())
                        .collect();
                    outputs.push(BufferReadback {
                        buffer_name: buf_name.to_owned(),
                        dtype: Dtype::Float32,
                        shape: vec![graph.batch_capacity, 1, self.max_samples_per_step],
                        bytes,
                    });
                }
            }

            self.pending.push_back(FrameCompletion {
                fence,
                graph_index,
                records: records.into(),
                logprobs: None,
                prompt_logprobs: None,
                proposal_confidence: None,
                speculative_survival: None,
                outputs,
                video_outputs: Vec::new(),
                timing: ExecutionTiming {
                    wall_ns: 100_000,
                    ..Default::default()
                },
            });
            Ok(Some(fence))
        }

        fn poll(&mut self) -> Result<Option<crate::execution::FrameCompletion>> {
            if let Some(gate) = &self.cfg.lock().unwrap().hold_poll
                && gate.load(Ordering::Acquire)
            {
                return Ok(None);
            }
            Ok(self.pending.pop_front())
        }

        fn park(&self) -> bool {
            false
        }

        fn outstanding(&self) -> usize {
            self.pending.len()
        }

        fn has_copy_gate(&self) -> bool {
            false
        }

        fn set_offload_background_urgent(&self, _urgent: bool) {}

        fn close(&mut self) -> crate::Shutdown {
            crate::Shutdown {
                drained: true,
                error: None,
            }
        }
    }

    fn test_audio_frontend() -> crate::frontend::Frontend {
        let dir = std::env::temp_dir().join(format!(
            "flare-audio-http-tok-{}-{}",
            std::process::id(),
            super::super::images::os_random_seed()
        ));
        fs::create_dir_all(&dir).unwrap();
        let tok_path = dir.join("tokenizer.json");
        let vocab: serde_json::Map<String, serde_json::Value> = (0u32..128)
            .map(|i| (char::from(i as u8).to_string(), serde_json::Value::from(i)))
            .collect();
        let tok_json = json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": { "type": "Split", "pattern": { "Regex": "." }, "behavior": "Isolated", "invert": false },
            "post_processor": null,
            "decoder": null,
            "model": { "type": "WordLevel", "vocab": vocab, "unk_token": "?" }
        });
        let raw = serde_json::to_vec(&tok_json).unwrap();
        use sha2::{Digest, Sha256};
        let digest = format!("{:x}", Sha256::digest(&raw));
        fs::write(&tok_path, &raw).unwrap();
        let settings = crate::frontend::FrontendSettings {
            prompt_encoder: crate::frontend::PromptEncoder::RawText,
            image_placeholder_token_id: None,
            tokenizer: crate::frontend::TokenizerSettings::default(),
            eos_token_ids: Vec::new(),
            template_encoding: crate::frontend::TemplateEncoding::default(),
            image: None,
        };
        let frontend = crate::frontend::Frontend::load_with_settings(
            crate::frontend::FrontendAssets {
                tokenizer: crate::frontend::Asset {
                    path: tok_path,
                    sha256: digest,
                    range: None,
                },
                tokens: crate::frontend::TokenizerSettings::default(),
                chat_template: None,
            },
            serde_json::Map::new(),
            &settings,
        )
        .unwrap();
        let _ = fs::remove_dir_all(&dir);
        frontend
    }

    fn audio_speech_manifest_and_config(
        voice_cloning: bool,
        languages: Vec<&str>,
        supports_instructions: bool,
        supports_ref_text: bool,
    ) -> (crate::execution::ExecutionManifest, crate::model::ModelConfig) {
        use crate::execution::{BufferDescriptor, Dtype, GraphKind, InputBinding, OutputReadback};
        use crate::model::contract::{
            AudioInputCapabilities, GraphContract, GraphOperation, InputIndexing, OutputBinding,
            OutputKind, SpeechFrontendContract, ValueSource,
        };
        use crate::model::{ModelConfig, SamplingRange, SamplingRanges};

        let mut cfg = ModelConfig {
            completion_token_capacity: 16,
            max_top_logprobs: 0,
            logprob_token_id_capacity: 0,
            prepared_sequence_tokens: 2048,
            contract: crate::model::testing::metadata(),
            identity: [1; 32],
            model_id: "tts-test".into(),
            limits: crate::scheduler::SchedulerLimits {
                request_slots: 4,
                max_active: 4,
                max_sequence_tokens: 2048,
                prefill_chunk_size: 512,
                pages: 64,
                snapshots: 40,
            },
            eos_token_ids: vec![127],
            sampling_ranges: Default::default(),
            sampling_defaults: SamplingParameters::default(),
            max_new_tokens: 256,
            speculative_widths: Vec::new(),
            speculative_fixed_width: None,
            speculative_token_capacity: 512,
            decode_weight_bytes: 0,
            device_pages: None,
        };
        cfg.contract.vocabulary = 128;
        cfg.contract.input_vocabulary = 128;
        cfg.contract.frontend.position_dimensions = 0;
        cfg.contract.frontend.assistant_marker = String::new();
        cfg.contract.frontend.speech = Some(SpeechFrontendContract {
            languages: languages.into_iter().map(str::to_owned).collect(),
            default_language: String::new(),
            supports_instructions,
        });
        if let Some(speech) = cfg.contract.frontend.speech.as_mut() {
            if let Some(first) = speech.languages.first() {
                speech.default_language = first.clone();
            }
        }
        if voice_cloning {
            cfg.contract.audio_input = AudioInputCapabilities {
                sample_rate: 24_000,
                channels: 1,
                max_samples: 256,
                feature_slots: 2,
                supports_ref_text,
            };
        }
        cfg.sampling_defaults.temperature = 0.7;
        cfg.sampling_defaults.top_k = 20;
        cfg.sampling_defaults.top_p = 0.9;
        cfg.sampling_ranges = SamplingRanges {
            temperature: Some(SamplingRange { min: 0.2, max: 1.0 }),
            top_k: Some(SamplingRange { min: 1, max: 50 }),
            top_p: Some(SamplingRange { min: 0.5, max: 0.95 }),
            ..Default::default()
        };

        cfg.contract
            .graphs
            .retain(|g| g.kind != GraphOperation::Speculative);
        // Drop PromptPosition bindings since position_dimensions == 0, and attach voice/language/audio bindings.
        let has_languages = cfg
            .contract
            .frontend
            .speech
            .as_ref()
            .is_some_and(|s| !s.languages.is_empty());
        let mut set_default_audio = false;
        for g in &mut cfg.contract.graphs {
            g.inputs.retain(|b| {
                !matches!(
                    b.source,
                    ValueSource::PromptPosition
                        | ValueSource::ImageFeatureIndex
                        | ValueSource::ImageFeatureSlot
                )
            });
            let batch: usize = g
                .graph
                .split('-')
                .nth(1)
                .and_then(|s| s.parse().ok())
                .unwrap_or(1);
            if g.kind == GraphOperation::Prefill {
                if has_languages {
                    g.inputs.push(crate::model::testing::binding(
                        "language_indices",
                        ValueSource::LanguageIndex,
                        InputIndexing::SubmissionRow,
                        0,
                        -1,
                    ));
                }
                if voice_cloning {
                    g.inputs.push(crate::model::testing::binding(
                        "audio_feature_slots",
                        ValueSource::AudioFeatureSlot,
                        InputIndexing::SubmissionRow,
                        0,
                        -1,
                    ));
                }
                let is_default = !set_default_audio && batch == 1;
                if is_default {
                    set_default_audio = true;
                }
                g.outputs.push(OutputBinding {
                    buffer: format!("audio_pcm_b{batch}"),
                    kind: OutputKind::AudioPcmF32,
                    rate_hz: 24_000,
                    default_variant: is_default,
                });
            } else if g.kind == GraphOperation::Decode {
                g.outputs.push(OutputBinding {
                    buffer: format!("audio_pcm_b{batch}"),
                    kind: OutputKind::AudioPcmF32,
                    rate_hz: 24_000,
                    default_variant: false,
                });
            }
        }
        let mut manifest = crate::model::testing::manifest(&cfg);
        if voice_cloning {
            cfg.contract.graphs.push(GraphContract {
                graph: "audio_encode".into(),
                kind: GraphOperation::AudioEncode,
                state_rows_per_request: 1,
                inputs: vec![
                    crate::model::testing::binding(
                        "ae_slot",
                        ValueSource::RequestSlot,
                        InputIndexing::Scalar,
                        0,
                        0,
                    ),
                    crate::model::testing::binding(
                        "ae_gen",
                        ValueSource::RequestGeneration,
                        InputIndexing::Scalar,
                        0,
                        0,
                    ),
                    crate::model::testing::binding(
                        "ae_feature_slot",
                        ValueSource::AudioFeatureSlot,
                        InputIndexing::Scalar,
                        0,
                        0,
                    ),
                    crate::model::testing::binding(
                        "ae_length",
                        ValueSource::AudioLength,
                        InputIndexing::Scalar,
                        0,
                        0,
                    ),
                    crate::model::testing::binding(
                        "ae_tensor",
                        ValueSource::AudioTensor,
                        InputIndexing::Scalar,
                        0,
                        0,
                    ),
                ],
                outputs: vec![],
                state: vec![],
                draft_cursor: None,
                embedding_tables: vec![],
                pending_token: None,
                tuned_bindings: vec![],
            });
        }
        let align = |off: usize, a: usize| (off + a - 1) & !(a - 1);
        let mut cursor = align(manifest.input_frame_bytes, 8);
        let mut next_addr = 0x2000_0000usize;
        let mut add_device_buf =
            |name: &str, dtype: Dtype, shape: Vec<usize>, is_input: bool| -> Option<InputBinding> {
                let elems: usize = shape.iter().product();
                let nbytes = elems * dtype.size();
                let mut strides = vec![1usize; shape.len()];
                for i in (0..shape.len().saturating_sub(1)).rev() {
                    strides[i] = strides[i + 1] * shape[i + 1];
                }
                let addr = next_addr;
                next_addr += (nbytes + 255) & !255;
                manifest.buffers.push(BufferDescriptor {
                    name: name.into(),
                    dtype,
                    shape,
                    strides,
                    nbytes,
                    address: addr,
                });
                if is_input {
                    cursor = align(cursor, dtype.size());
                    let off = cursor;
                    cursor += nbytes;
                    Some(InputBinding {
                        buffer_name: name.into(),
                        host_offset: off,
                        nbytes,
                    })
                } else {
                    None
                }
            };

        // Add AUDIO_PCM_F32 output buffers for every batch capacity present in the manifest.
        let max_samples = 64usize;
        let audio_batches: std::collections::BTreeSet<usize> = manifest
            .graphs
            .iter()
            .filter(|g| matches!(g.kind, GraphKind::Prefill | GraphKind::Decode))
            .map(|g| g.batch_capacity)
            .collect();
        for batch in audio_batches {
            add_device_buf(
                &format!("audio_pcm_b{batch}"),
                Dtype::Float32,
                vec![batch, 1, max_samples],
                false,
            );
        }
        for g in &mut manifest.graphs {
            if matches!(g.kind, GraphKind::Prefill | GraphKind::Decode) {
                g.output_bindings.push(OutputReadback {
                    buffer_name: format!("audio_pcm_b{}", g.batch_capacity),
                    rank_zero_only: true,
                });
            }
        }
        if voice_cloning {
            let reserved = manifest.graphs[0].input_bindings[..2].to_vec();
            let ae_bindings = vec![
                reserved[0].clone(),
                reserved[1].clone(),
                add_device_buf("ae_slot", Dtype::Int32, vec![1], true).unwrap(),
                add_device_buf("ae_gen", Dtype::Int64, vec![1], true).unwrap(),
                add_device_buf("ae_feature_slot", Dtype::Int32, vec![1], true).unwrap(),
                add_device_buf("ae_length", Dtype::Int32, vec![1], true).unwrap(),
                add_device_buf("ae_tensor", Dtype::Float32, vec![1, 256], true).unwrap(),
            ];
            let max_handle = manifest.graphs.iter().map(|g| g.handle).max().unwrap_or(1);
            manifest.graphs.push(crate::execution::GraphDescriptor {
                name: "audio_encode".into(),
                kind: GraphKind::AudioEncode,
                handle: max_handle + 1,
                batch_capacity: 1,
                token_capacity: 1,
                packed_token_capacity: 0,
                prefill_capacity: 0,
                input_bindings: ae_bindings,
                output_bindings: vec![],
                ..manifest.graphs[0].clone()
            });
        }
        manifest.input_frame_bytes = align(cursor, 8);
        for (i, g) in manifest.graphs.iter_mut().enumerate() {
            g.handle = i + 1;
        }
        manifest.bind_audio_outputs(&cfg.contract);
        manifest.validate().unwrap();
        crate::model::catalog::validate(&cfg, &manifest).unwrap();
        (manifest, cfg)
    }

    async fn http_call(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: &[u8],
    ) -> (u16, std::collections::HashMap<String, String>, Vec<u8>) {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let mut stream = tokio::net::TcpStream::connect(addr).await.unwrap();
        let mut req = format!(
            "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\nContent-Length: {}\r\n",
            body.len()
        );
        for (k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str("\r\n");
        stream.write_all(req.as_bytes()).await.unwrap();
        if !body.is_empty() {
            stream.write_all(body).await.unwrap();
        }
        let mut resp = Vec::new();
        stream.read_to_end(&mut resp).await.unwrap();
        let split = resp.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = std::str::from_utf8(&resp[..split]).unwrap();
        let mut lines = head.lines();
        let status: u16 = lines
            .next()
            .unwrap()
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse()
            .unwrap();
        let mut hdrs = std::collections::HashMap::new();
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                hdrs.insert(k.trim().to_ascii_lowercase(), v.trim().to_owned());
            }
        }
        (status, hdrs, resp[split + 4..].to_vec())
    }

    fn decode_chunked_body(raw: &[u8]) -> std::result::Result<Vec<u8>, &'static str> {
        let mut out = Vec::new();
        let mut pos = 0usize;
        loop {
            let line_end = raw[pos..]
                .windows(2)
                .position(|w| w == b"\r\n")
                .ok_or("truncated chunk size line")?
                + pos;
            let size_str = std::str::from_utf8(&raw[pos..line_end])
                .map_err(|_| "invalid chunk size utf8")?
                .split(';')
                .next()
                .unwrap()
                .trim();
            let size = usize::from_str_radix(size_str, 16).map_err(|_| "invalid chunk size hex")?;
            pos = line_end + 2;
            if size == 0 {
                if raw.get(pos..pos + 2) != Some(b"\r\n") {
                    return Err("missing terminal crlf");
                }
                return Ok(out);
            }
            if pos + size + 2 > raw.len() {
                return Err("truncated chunk payload");
            }
            out.extend_from_slice(&raw[pos..pos + size]);
            if &raw[pos + size..pos + size + 2] != b"\r\n" {
                return Err("missing chunk trailing crlf");
            }
            pos += size + 2;
        }
    }

    fn build_multipart(boundary: &str, parts: &[(&str, Option<&str>, &[u8])]) -> Vec<u8> {
        let mut body = Vec::new();
        for (name, filename, data) in parts {
            body.extend_from_slice(format!("--{boundary}\r\n").as_bytes());
            if let Some(fname) = filename {
                body.extend_from_slice(
                    format!(
                        "Content-Disposition: form-data; name=\"{name}\"; filename=\"{fname}\"\r\nContent-Type: audio/wav\r\n\r\n"
                    )
                    .as_bytes(),
                );
            } else {
                body.extend_from_slice(
                    format!("Content-Disposition: form-data; name=\"{name}\"\r\n\r\n").as_bytes(),
                );
            }
            body.extend_from_slice(data);
            body.extend_from_slice(b"\r\n");
        }
        body.extend_from_slice(format!("--{boundary}--\r\n").as_bytes());
        body
    }

    struct AudioTestServer {
        addr: std::net::SocketAddr,
        serving: tokio::task::JoinHandle<()>,
        runtime: Arc<ModelRuntime>,
        state: Arc<HttpState>,
        recorded: Arc<Mutex<Vec<RecordedAudioSub>>>,
        mock_cfg: Arc<Mutex<MockAudioConfig>>,
        dir: PathBuf,
    }

    impl AudioTestServer {
        async fn start(
            voice_cloning: bool,
            languages: Vec<&str>,
            supports_instructions: bool,
            supports_ref_text: bool,
            event_capacity: usize,
            max_body_bytes: usize,
            ingress_capacity: usize,
        ) -> Self {
            let (manifest, config) = audio_speech_manifest_and_config(
                voice_cloning,
                languages,
                supports_instructions,
                supports_ref_text,
            );
            let capabilities =
                Arc::new(crate::model::CoreCapabilities::from_contract(&config.contract, &manifest).unwrap());
            let frontend = Arc::new(test_audio_frontend());
            let recorded = Arc::new(Mutex::new(Vec::new()));
            let mock_cfg = Arc::new(Mutex::new(MockAudioConfig::default()));
            let rec_exec = recorded.clone();
            let cfg_exec = mock_cfg.clone();
            let runtime = Arc::new(
                ModelRuntime::start_with_executor(
                    manifest,
                    config,
                    8,
                    event_capacity,
                    frontend.clone(),
                    crate::scheduler::PolicyConfig::default(),
                    crate::scheduler::DiffusionPolicyConfig::default(),
                    move |m| {
                        Ok(MockAudioExecutor::new(m, rec_exec, cfg_exec, 64))
                    },
                )
                .unwrap(),
            );
            let dir = std::env::temp_dir().join(format!(
                "flare-audio-http-voices-{}-{}",
                std::process::id(),
                super::super::images::os_random_seed()
            ));
            let store = Arc::new(VoiceStore::new(dir.clone()).unwrap());
            let served_names = vec!["tts-alias".to_owned()];
            let response_model =
                super::super::models::response_name(runtime.config(), &served_names).to_owned();
            let state = Arc::new(HttpState {
                first_response: Arc::new(super::super::latency::FirstResponseSamples::default()),
                log_to_stderr: false,
                runtime: ServingRuntime::Text {
                    model: runtime.clone(),
                    grammar: None,
                },
                capabilities,
                frontend,
                images: None,
                frontend_slots: Arc::new(tokio::sync::Semaphore::new(2)),
                ingress_slots: Arc::new(tokio::sync::Semaphore::new(ingress_capacity)),
                max_body_bytes,
                frontend_capacity: 2,
                ingress_capacity,
                run: super::super::run_id(),
                ids: AtomicU64::new(1),
                api_key: None,
                videos: None,
                voice_store: Some(store),
                responses: Arc::new(crate::server::responses::ResponseStore::default()),
                thinking_token_budget: None,
                context_hint: String::new(),
                capacity_hint: String::new(),
                response_model,
                started: std::time::Instant::now(),
                generated: Mutex::new(std::collections::VecDeque::new()),
                accepting: Mutex::new(true),
                sleep_paused_admission: std::sync::atomic::AtomicBool::new(false),
                sleep_on_idle: None,
                sleep_on_idle_level: crate::execution::IdleSleepLevel::Auto,
                wake_on_request: false,
                last_activity_ms: AtomicU64::new(0),
                shutdown_tx: tokio::sync::watch::channel(false).0,
                admin_lock: Arc::new(tokio::sync::Mutex::new(())),
                in_flight_wake: Mutex::new(None),
                chat_prefixes: Mutex::new(crate::server::http::ChatPrefixCache::default()),
            });
            let app = super::super::router(state.clone(), &served_names, max_body_bytes);
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let serving = tokio::spawn(async move {
                let _ = axum::serve(listener, app).await;
            });
            Self {
                addr,
                serving,
                runtime,
                state,
                recorded,
                mock_cfg,
                dir,
            }
        }

        fn shutdown(self) {
            self.serving.abort();
            let _ = self.runtime.close();
            let _ = fs::remove_dir_all(&self.dir);
        }
    }

    fn make_wav(sample_rate: u32, channels: u8, samples_per_channel: usize, amp: f32) -> Vec<u8> {
        let planar: Vec<f32> = (0..usize::from(channels) * samples_per_channel)
            .map(|i| ((i as f32 * 0.1).sin()) * amp)
            .collect();
        tinymp4::encode_wav(tinymp4::AudioPcmF32 {
            sample_rate,
            channels,
            planar: &planar,
        })
        .unwrap()
    }

    #[tokio::test]
    async fn audio_voices_http_lifecycle_multipart_validation_and_models_discovery() {
        let srv = AudioTestServer::start(
            true,
            vec!["en", "es"],
            true,
            true,
            64,
            16 * 1024,
            4,
        )
        .await;

        // /v1/models advertises audio_speech endpoints and capabilities.
        let (st, _, b) = http_call(srv.addr, "GET", "/v1/models", &[], &[]).await;
        assert_eq!(st, 200);
        let models: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(models["data"][0]["id"], "tts-alias");

        let (st, _, b) = http_call(srv.addr, "GET", "/v1/model/info", &[], &[]).await;
        assert_eq!(st, 200);
        let info: serde_json::Value = serde_json::from_slice(&b).unwrap();
        let endpoints = info["data"][0]["model_info"]["supported_endpoints"]
            .as_array()
            .unwrap();
        assert!(endpoints.iter().any(|e| e == "/v1/audio/speech"));
        assert!(endpoints.iter().any(|e| e == "/v1/audio/voices"));

        // GET /v1/audio/voices returns registered reference voices (initially empty) and languages.
        let (st, _, b) = http_call(srv.addr, "GET", "/v1/audio/voices", &[], &[]).await;
        assert_eq!(st, 200);
        let list: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(list["voices"].as_array().unwrap().len(), 0);
        assert_eq!(list["languages"], json!(["en", "es"]));
        assert_eq!(list["voice_cloning"], true);
        assert_eq!(list["supports_ref_text"], true);

        // POST /v1/audio/voices with 16 kHz stereo WAV resamples to 24 kHz mono and accepts OpenAI type/consent.
        let wav_16k_stereo = make_wav(16_000, 2, 64, 0.5);
        let boundary = "flare-boundary-1";
        let body = build_multipart(
            boundary,
            &[
                ("name", None, b"cloned_speaker"),
                ("audio_sample", Some("ref.wav"), &wav_16k_stereo),
                ("ref_text", None, b"reference transcript"),
                ("type", None, b"audio"),
                ("consent", None, b"verified"),
            ],
        );
        let ct = format!("multipart/form-data; boundary={boundary}");
        let (st, _, b) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/voices",
            &[("Content-Type", &ct)],
            &body,
        )
        .await;
        assert_eq!(st, 200, "body: {}", String::from_utf8_lossy(&b));
        let rec: VoiceRecord = serde_json::from_slice(&b).unwrap();
        assert!(rec.id.starts_with("voice_"));
        assert_eq!(rec.sample_rate, 24_000);
        assert_eq!(rec.channels, 1);
        assert_eq!(rec.ref_text.as_deref(), Some("reference transcript"));

        // Duplicate name is rejected with 400.
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/voices",
            &[("Content-Type", &ct)],
            &body,
        )
        .await;
        assert_eq!(st, 400);

        // Reject unknown multipart field, malformed multipart, missing name, oversized WAV, and body > max_body_bytes.
        let bad_unknown = build_multipart(
            boundary,
            &[
                ("name", None, b"x"),
                ("audio_sample", Some("ref.wav"), &wav_16k_stereo),
                ("unexpected_field", None, b"nope"),
            ],
        );
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/voices",
            &[("Content-Type", &ct)],
            &bad_unknown,
        )
        .await;
        assert_eq!(st, 400);

        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/voices",
            &[("Content-Type", &ct)],
            b"--flare-boundary-1\r\nmalformed-without-headers",
        )
        .await;
        assert_eq!(st, 400);

        let wav_too_long = make_wav(24_000, 1, 300, 0.4);
        let too_long_body = build_multipart(
            boundary,
            &[
                ("name", None, b"too_long"),
                ("audio_sample", Some("long.wav"), &wav_too_long),
            ],
        );
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/voices",
            &[("Content-Type", &ct)],
            &too_long_body,
        )
        .await;
        assert_eq!(st, 400);

        // DELETE /v1/audio/voices/{id} deletes once, then returns 404; path traversal returns 400.
        let (st, _, b) =
            http_call(srv.addr, "DELETE", &format!("/v1/audio/voices/{}", rec.id), &[], &[]).await;
        assert_eq!(st, 200);
        let del: serde_json::Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(del["deleted"], true);
        let (st, _, _) =
            http_call(srv.addr, "DELETE", &format!("/v1/audio/voices/{}", rec.id), &[], &[]).await;
        assert_eq!(st, 404);
        let (st, _, _) =
            http_call(srv.addr, "DELETE", "/v1/audio/voices/..bad", &[], &[]).await;
        assert_eq!(st, 400);

        srv.shutdown();
    }

    #[tokio::test]
    async fn audio_speech_http_wav_pcm_flac_chunked_sse_and_permit_retention() {
        let srv = AudioTestServer::start(
            true,
            vec!["en", "es"],
            true,
            true,
            64,
            1024 * 1024,
            2,
        )
        .await;
        let wav_b64 =
            base64::engine::general_purpose::STANDARD.encode(make_wav(24_000, 1, 64, 0.5));

        // Buffered WAV, PCM, FLAC via inline ref_audio.
        for (fmt, expected_ct) in [
            ("wav", "audio/wav"),
            ("pcm", "audio/pcm"),
            ("flac", "audio/flac"),
        ] {
            let body = serde_json::to_vec(&json!({
                "model": "tts-alias",
                "input": "hello",
                "ref_audio": wav_b64,
                "language": "en",
                "response_format": fmt
            }))
            .unwrap();
            let (st, hdrs, bytes) = http_call(
                srv.addr,
                "POST",
                "/v1/audio/speech",
                &[("Content-Type", "application/json")],
                &body,
            )
            .await;
            assert_eq!(st, 200, "fmt={fmt} body={}", String::from_utf8_lossy(&bytes));
            assert_eq!(hdrs.get("content-type").map(String::as_str), Some(expected_ct));
            assert_eq!(hdrs.get("x-audio-sample-rate").map(String::as_str), Some("24000"));
            assert_eq!(hdrs.get("x-audio-channels").map(String::as_str), Some("1"));
            assert_eq!(
                hdrs.get("content-length").map(String::as_str),
                Some(bytes.len().to_string().as_str())
            );
            match fmt {
                "wav" => {
                    let decoded = tinymp4::decode_wav(&bytes).unwrap();
                    assert_eq!(decoded.sample_rate, 24_000);
                    assert_eq!(decoded.channels, 1);
                    assert!(decoded.planar.len() >= 64);
                }
                "pcm" => {
                    assert!(bytes.len() >= 64 * 2 && bytes.len() % 2 == 0);
                }
                "flac" => {
                    assert_eq!(&bytes[..4], b"fLaC");
                }
                _ => unreachable!(),
            }
        }

        // Chunked binary streaming for wav and flac, verifying ingress permit retention while held.
        let gate = Arc::new(std::sync::atomic::AtomicBool::new(true));
        srv.mock_cfg.lock().unwrap().hold_poll = Some(gate.clone());
        let stream_body = serde_json::to_vec(&json!({
            "model": "tts-alias",
            "input": "stream me",
            "ref_audio": wav_b64,
            "response_format": "flac",
            "stream": true,
            "stream_format": "audio"
        }))
        .unwrap();
        let addr = srv.addr;
        let stream_task = tokio::spawn(async move {
            http_call(
                addr,
                "POST",
                "/v1/audio/speech",
                &[("Content-Type", "application/json")],
                &stream_body,
            )
            .await
        });
        for _ in 0..100 {
            if srv.state.ingress_slots.available_permits() == 1 {
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(5)).await;
        }
        assert_eq!(
            srv.state.ingress_slots.available_permits(),
            1,
            "admit_http ingress permit must stay held while streaming audio response"
        );
        gate.store(false, Ordering::Release);
        let (st, hdrs, raw_chunked) = stream_task.await.unwrap();
        assert_eq!(st, 200);
        assert_eq!(hdrs.get("content-type").map(String::as_str), Some("audio/flac"));
        let decoded_stream = decode_chunked_body(&raw_chunked).unwrap();
        assert_eq!(&decoded_stream[..4], b"fLaC");
        assert_eq!(srv.state.ingress_slots.available_permits(), 2);
        srv.mock_cfg.lock().unwrap().hold_poll = None;

        // SSE streaming (`stream_format: "sse"`).
        let sse_body = serde_json::to_vec(&json!({
            "model": "tts-alias",
            "input": "sse audio",
            "ref_audio": wav_b64,
            "response_format": "pcm",
            "stream_format": "sse"
        }))
        .unwrap();
        let (st, hdrs, raw_sse) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &sse_body,
        )
        .await;
        assert_eq!(st, 200);
        assert_eq!(
            hdrs.get("content-type").map(String::as_str),
            Some("text/event-stream")
        );
        let sse_bytes = decode_chunked_body(&raw_sse).unwrap();
        let sse_text = String::from_utf8(sse_bytes).unwrap();
        assert!(sse_text.contains("event: speech.audio.delta"));
        assert!(sse_text.contains("event: speech.audio.done"));

        srv.shutdown();
    }

    #[tokio::test]
    async fn audio_speech_zero_shot_cloning_audio_encode_and_cross_model_voice_safety() {
        let srv = AudioTestServer::start(
            true,
            vec!["en"],
            true,
            true,
            64,
            1024 * 1024,
            4,
        )
        .await;

        // Upload a voice via HTTP.
        let wav_24k = make_wav(24_000, 1, 64, 0.5);
        let boundary = "flare-clone-b";
        let upload = build_multipart(
            boundary,
            &[
                ("name", None, b"speaker_one"),
                ("audio", Some("ref.wav"), &wav_24k),
            ],
        );
        let ct = format!("multipart/form-data; boundary={boundary}");
        let (st, _, b) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/voices",
            &[("Content-Type", &ct)],
            &upload,
        )
        .await;
        assert_eq!(st, 200);
        let rec: VoiceRecord = serde_json::from_slice(&b).unwrap();

        // Synthesize using `{ "id": voice_id }` and confirm AUDIO_ENCODE ran with exact length & slot 0.
        let body = serde_json::to_vec(&json!({
            "model": "tts-alias",
            "input": "clone test",
            "voice": { "id": rec.id },
            "response_format": "pcm"
        }))
        .unwrap();
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &body,
        )
        .await;
        assert_eq!(st, 200);
        {
            let subs = srv.recorded.lock().unwrap();
            let ae = subs
                .iter()
                .find(|s| s.kind == crate::execution::GraphKind::AudioEncode)
                .expect("expected GraphKind::AudioEncode submission");
            assert_eq!(
                i32::from_le_bytes(ae.uploads["ae_length"][0..4].try_into().unwrap()),
                64
            );
            assert_eq!(
                i32::from_le_bytes(ae.uploads["ae_feature_slot"][0..4].try_into().unwrap()),
                0
            );
            let prefill = subs
                .iter()
                .find(|s| s.kind == crate::execution::GraphKind::Prefill)
                .expect("expected Prefill after AudioEncode");
            assert_eq!(
                i32::from_le_bytes(
                    prefill.uploads["audio_feature_slots"][0..4]
                        .try_into()
                        .unwrap()
                ),
                0
            );
        }

        // Synthesize by user-chosen name ("speaker_one") directly.
        let by_name = serde_json::to_vec(&json!({
            "model": "tts-alias",
            "input": "clone by name",
            "voice": "speaker_one",
            "response_format": "pcm"
        }))
        .unwrap();
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &by_name,
        )
        .await;
        assert_eq!(st, 200);

        // Simulate a stored voice written by a different model (16 kHz stereo) directly in VoiceStore:
        // handle_speech must resample it cleanly and succeed with 200.
        let store = srv.state.voice_store.as_ref().unwrap();
        let foreign_ok = store
            .insert(
                "foreign_16k".into(),
                None,
                &PreparedAudioInput {
                    sample_rate: 16_000,
                    channels: 2,
                    samples_per_channel: 64,
                    planar: vec![0.2; 128],
                },
            )
            .unwrap();
        let body = serde_json::to_vec(&json!({
            "model": "tts-alias",
            "input": "foreign resampled",
            "voice": foreign_ok.id,
            "response_format": "pcm"
        }))
        .unwrap();
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &body,
        )
        .await;
        assert_eq!(st, 200);

        // Simulate a stored voice exceeding this core's max_samples (256):
        // must return HTTP 400 WITHOUT killing the worker thread.
        let foreign_too_long = store
            .insert(
                "foreign_too_long".into(),
                None,
                &PreparedAudioInput {
                    sample_rate: 24_000,
                    channels: 1,
                    samples_per_channel: 400,
                    planar: vec![0.1; 400],
                },
            )
            .unwrap();
        let bad_body = serde_json::to_vec(&json!({
            "model": "tts-alias",
            "input": "should fail 400",
            "voice": { "id": foreign_too_long.id },
            "response_format": "pcm"
        }))
        .unwrap();
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &bad_body,
        )
        .await;
        assert_eq!(st, 400);
        assert!(
            srv.runtime.healthy(),
            "oversized stored voice must not kill the worker thread"
        );

        // Subsequent valid request still succeeds with HTTP 200.
        let ok_body = serde_json::to_vec(&json!({
            "model": "tts-alias",
            "input": "still healthy",
            "voice": "speaker_one",
            "response_format": "pcm"
        }))
        .unwrap();
        let (st, _, _) = http_call(
            srv.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &ok_body,
        )
        .await;
        assert_eq!(st, 200);

        srv.shutdown();
    }

    #[tokio::test]
    async fn audio_speech_isolates_prefix_cache_across_language_and_ref_audio() {
        let srv = AudioTestServer::start(
            true,
            vec!["en", "es"],
            false,
            false,
            64,
            1024 * 1024,
            4,
        )
        .await;

        // Prompt length > page_tokens (16 in testing::config) so prefix checkpoints publish.
        let shared_text = "abcdefghijklmnopqrstuvwx";
        let wav_a = base64::engine::general_purpose::STANDARD.encode(make_wav(24_000, 1, 64, 0.25));
        let wav_b = base64::engine::general_purpose::STANDARD.encode(make_wav(24_000, 1, 64, 0.85));

        let call_and_count_prefills = |payload: serde_json::Value| {
            let addr = srv.addr;
            let recorded = srv.recorded.clone();
            async move {
                recorded.lock().unwrap().clear();
                let body = serde_json::to_vec(&payload).unwrap();
                let (st, _, resp) = http_call(
                    addr,
                    "POST",
                    "/v1/audio/speech",
                    &[("Content-Type", "application/json")],
                    &body,
                )
                .await;
                assert_eq!(st, 200, "resp: {}", String::from_utf8_lossy(&resp));
                let subs = recorded.lock().unwrap();
                let prefill_tokens: i32 = subs
                    .iter()
                    .filter(|s| s.kind == crate::execution::GraphKind::Prefill)
                    .map(|s| {
                        s.uploads
                            .get("query_lengths")
                            .map(|b| i32::from_le_bytes(b[0..4].try_into().unwrap()))
                            .unwrap_or(0)
                    })
                    .sum();
                let restores = subs
                    .iter()
                    .filter(|s| s.kind == crate::execution::GraphKind::Restore)
                    .count();
                (prefill_tokens, restores)
            }
        };

        // 1. Cold wav_a/en runs full prefill (24 tokens), 0 restores.
        let (pt1, r1) = call_and_count_prefills(json!({
            "input": shared_text, "ref_audio": wav_a, "language": "en", "response_format": "pcm"
        }))
        .await;
        assert_eq!(pt1, 24);
        assert_eq!(r1, 0);

        // 2. Same wav_a/en hits the prefix cache (restores >= 1, fewer prefill tokens).
        let (pt2, r2) = call_and_count_prefills(json!({
            "input": shared_text, "ref_audio": wav_a, "language": "en", "response_format": "pcm"
        }))
        .await;
        assert!(r2 >= 1 && pt2 < pt1, "expected prefix hit for same ref_audio/language: pt2={pt2} r2={r2}");

        // 3. Different language (wav_a/es) MUST NOT reuse wav_a/en's KV cache.
        let (pt3, r3) = call_and_count_prefills(json!({
            "input": shared_text, "ref_audio": wav_a, "language": "es", "response_format": "pcm"
        }))
        .await;
        assert_eq!(pt3, 24);
        assert_eq!(r3, 0);

        // 4. Different inline ref_audio waveform (wav_b/en) MUST NOT share KV cache.
        let (pt4, r4) = call_and_count_prefills(json!({
            "input": shared_text, "ref_audio": wav_b, "language": "en", "response_format": "pcm"
        }))
        .await;
        assert_eq!(pt4, 24);
        assert_eq!(r4, 0);

        srv.shutdown();
    }

    #[tokio::test]
    async fn audio_speech_rejections_clamping_backpressure_and_stream_error_abort() {
        // Server with empty language table and reference-audio cloning enabled.
        let minimal = AudioTestServer::start(
            true,
            vec![],
            false,
            false,
            4,
            1024 * 1024,
            4,
        )
        .await;
        let wav_b64 =
            base64::engine::general_purpose::STANDARD.encode(make_wav(24_000, 1, 64, 0.4));

        for (bad_payload, expected_code) in [
            (json!({ "input": "hi" }), "invalid_request"), // missing ref_audio / voice on voice-cloning core
            (
                json!({ "input": "hi", "ref_audio": wav_b64, "response_format": "mp3" }),
                "unsupported_feature",
            ),
            (
                json!({ "model": "wrong", "input": "hi", "ref_audio": wav_b64 }),
                "invalid_request",
            ),
            (
                json!({ "input": "   ", "ref_audio": wav_b64 }),
                "invalid_request",
            ),
            (
                json!({ "input": "hi", "ref_audio": wav_b64, "max_tokens": 0 }),
                "invalid_request",
            ),
            (
                json!({ "input": "hi", "voice": "unknown_voice" }),
                "invalid_request",
            ),
            (
                json!({ "input": "hi", "ref_audio": wav_b64, "language": "klingon" }),
                "unsupported_feature",
            ),
            (
                json!({ "input": "hi", "ref_audio": wav_b64, "instructions": "whisper" }),
                "unsupported_feature",
            ),
            (
                json!({ "input": "hi", "ref_audio": wav_b64, "speed": 1.5 }),
                "unsupported_feature",
            ),
            (
                json!({ "input": "hi", "ref_audio": wav_b64, "ref_text": "unsupported" }),
                "unsupported_feature",
            ),
        ] {
            let body = serde_json::to_vec(&bad_payload).unwrap();
            let (st, _, resp_body) = http_call(
                minimal.addr,
                "POST",
                "/v1/audio/speech",
                &[("Content-Type", "application/json")],
                &body,
            )
            .await;
            assert_eq!(st, 400, "expected 400 for payload {bad_payload}");
            let parsed: serde_json::Value = serde_json::from_slice(&resp_body).unwrap();
            assert_eq!(
                parsed["error"]["code"], expected_code,
                "unexpected error.code for payload {bad_payload}"
            );
        }

        // Empty ref_text ("") is normalized to absent and accepted even when supports_ref_text == false.
        // Out-of-range sampling parameters are clamped to core ranges (temperature 0.2..=1.0, top_k 1..=50, top_p 0.5..=0.95).
        // With event_capacity = 4 and decode_steps = 10 (emitting >= 20 events: Tokens + AudioChunks),
        // output_event_capacity must cover AudioChunk events without tripping event_budget_exceeded.
        minimal.mock_cfg.lock().unwrap().decode_steps = 10;
        let ok_body = serde_json::to_vec(&json!({
            "input": "clamp and budget",
            "ref_audio": wav_b64,
            "ref_text": "",
            "temperature": 9.0,
            "top_k": 500,
            "top_p": 0.1,
            "max_tokens": 12,
            "response_format": "pcm",
            "stream_format": "sse"
        }))
        .unwrap();
        let (st, _, raw_sse) = http_call(
            minimal.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &ok_body,
        )
        .await;
        assert_eq!(st, 200);
        let sse_text = String::from_utf8(decode_chunked_body(&raw_sse).unwrap()).unwrap();
        assert!(
            sse_text.contains("event: speech.audio.done"),
            "slow/small-event-capacity SSE stream must not trip event_budget_exceeded: {sse_text}"
        );
        {
            let subs = minimal.recorded.lock().unwrap();
            let init = subs
                .iter()
                .find(|s| s.kind == crate::execution::GraphKind::Init)
                .unwrap();
            let sp = &init.uploads["admission_parameters"];
            let temp = f32::from_le_bytes(sp[0..4].try_into().unwrap());
            let top_p = f32::from_le_bytes(sp[4..8].try_into().unwrap());
            let top_k = i32::from_le_bytes(init.uploads["admission_top_k"][0..4].try_into().unwrap());
            assert!((temp - 1.0).abs() < 1e-5, "temp={temp}");
            assert_eq!(top_k, 50, "top_k={top_k}");
            assert!((top_p - 0.5).abs() < 1e-5, "top_p={top_p}");
        }

        // Raw chunked streaming must abort visibly (incomplete chunked framing) on device error
        // instead of terminating cleanly as truncated HTTP 200 audio.
        minimal.mock_cfg.lock().unwrap().decode_steps = 4;
        minimal.mock_cfg.lock().unwrap().fail_on_decode_step = Some(2);
        let fail_stream_body = serde_json::to_vec(&json!({
            "input": "fail midstream",
            "ref_audio": wav_b64,
            "response_format": "pcm",
            "stream": true,
            "stream_format": "audio"
        }))
        .unwrap();
        let (st, _, raw_aborted) = http_call(
            minimal.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &fail_stream_body,
        )
        .await;
        assert_eq!(st, 200);
        assert!(
            decode_chunked_body(&raw_aborted).is_err(),
            "raw audio stream error must abort chunked transfer instead of ending cleanly"
        );

        // Registered voice combined with inline ref_audio must be rejected with 400.
        let store = minimal.state.voice_store.as_ref().unwrap();
        let rec = store
            .insert(
                "voice_combo".into(),
                None,
                &PreparedAudioInput {
                    sample_rate: 24_000,
                    channels: 1,
                    samples_per_channel: 64,
                    planar: vec![0.3; 64],
                },
            )
            .unwrap();
        let combo_body = serde_json::to_vec(&json!({
            "input": "combo",
            "voice": rec.name,
            "ref_audio": wav_b64
        }))
        .unwrap();
        let (st, _, _) = http_call(
            minimal.addr,
            "POST",
            "/v1/audio/speech",
            &[("Content-Type", "application/json")],
            &combo_body,
        )
        .await;
        assert_eq!(st, 400);

        // Deleting a `voice_`-prefixed user name by name succeeds and reports canonical ID.
        let (st, _, del_body) = http_call(
            minimal.addr,
            "DELETE",
            "/v1/audio/voices/voice_combo",
            &[],
            &[],
        )
        .await;
        assert_eq!(st, 200);
        let del_json: serde_json::Value = serde_json::from_slice(&del_body).unwrap();
        assert_eq!(del_json["id"], rec.id);
        assert_eq!(del_json["deleted"], true);
        minimal.shutdown();
    }

    #[test]
    fn voice_store_name_cache_coherence_and_unlocked_resolve() {
        let dir = std::env::temp_dir().join(format!(
            "flare-voice-store-cache-{}-{}",
            std::process::id(),
            super::super::images::os_random_seed()
        ));
        let _ = fs::remove_dir_all(&dir);
        let store_a = Arc::new(VoiceStore::new(dir.clone()).unwrap());
        let store_b = Arc::new(VoiceStore::new(dir.clone()).unwrap());
        let audio_v1 = PreparedAudioInput {
            sample_rate: 24_000,
            channels: 1,
            samples_per_channel: 32,
            planar: vec![0.25; 32],
        };
        let audio_v2 = PreparedAudioInput {
            sample_rate: 24_000,
            channels: 1,
            samples_per_channel: 48,
            planar: vec![0.5; 48],
        };

        // Insert through store_a populates store_a's name cache and is discovered by store_b.
        let r1 = store_a.insert("narrator".into(), None, &audio_v1).unwrap();
        assert_eq!(
            store_a
                .name_index
                .lock()
                .unwrap()
                .name_to_id
                .get("narrator")
                .map(String::as_str),
            Some(r1.id.as_str())
        );
        let (resolved_b, resolved_audio_b) = store_b.resolve("narrator").unwrap().unwrap();
        assert_eq!(resolved_b.id, r1.id);
        assert_eq!(resolved_audio_b.samples_per_channel, 32);
        assert_eq!(
            store_b
                .name_index
                .lock()
                .unwrap()
                .name_to_id
                .get("narrator")
                .map(String::as_str),
            Some(r1.id.as_str())
        );

        // External delete + re-insert under the same name invalidates store_b's stale cache entry.
        assert_eq!(
            store_a.delete(&r1.id).unwrap().as_deref(),
            Some(r1.id.as_str())
        );
        assert!(
            !store_a
                .name_index
                .lock()
                .unwrap()
                .name_to_id
                .contains_key("narrator"),
            "delete by ID must evict the cached name mapping"
        );
        let r2 = store_a.insert("narrator".into(), None, &audio_v2).unwrap();
        assert_ne!(r1.id, r2.id);
        let (re_resolved_b, re_audio_b) = store_b.resolve("narrator").unwrap().unwrap();
        assert_eq!(re_resolved_b.id, r2.id);
        assert_eq!(re_audio_b.samples_per_channel, 48);
        assert_eq!(
            store_b
                .name_index
                .lock()
                .unwrap()
                .name_to_id
                .get("narrator")
                .map(String::as_str),
            Some(r2.id.as_str())
        );

        // Holding write_lock must not block resolve() on another thread.
        let write_guard = store_a.write_lock.lock().unwrap();
        let store_reader = store_a.clone();
        let handle = std::thread::spawn(move || store_reader.resolve("narrator"));
        let (unlocked_rec, unlocked_audio) = handle.join().unwrap().unwrap().unwrap();
        assert_eq!(unlocked_rec.id, r2.id);
        assert_eq!(unlocked_audio.samples_per_channel, 48);
        drop(write_guard);

        // Concurrent resolve + delete/re-insert must never surface a racing NotFound as Err.
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reader_stop = stop.clone();
        let reader_store = store_a.clone();
        let reader = std::thread::spawn(move || {
            for _ in 0..100 {
                if reader_stop.load(Ordering::Relaxed) {
                    break;
                }
                let res = reader_store.resolve("narrator");
                assert!(res.is_ok(), "racing resolve must not fail: {res:?}");
            }
        });
        for _ in 0..20 {
            let _ = store_a.delete("narrator").unwrap();
            let _ = store_a.insert("narrator".into(), None, &audio_v1).unwrap();
        }
        stop.store(true, Ordering::Relaxed);
        reader.join().unwrap();

        // External delete clears store_b's stale cache entry on miss.
        store_a.delete("narrator").unwrap();
        assert!(store_b.resolve("narrator").unwrap().is_none());
        assert!(
            !store_b
                .name_index
                .lock()
                .unwrap()
                .name_to_id
                .contains_key("narrator")
        );

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn server_start_rejects_unbound_streaming_audio_output_manifest() {
        let (mut manifest, config) =
            audio_speech_manifest_and_config(true, vec!["english"], false, false);
        manifest.audio_output_graphs.clear();
        let frontend = test_audio_frontend();
        let err = match unsafe {
            super::super::Server::start(
                manifest,
                config,
                frontend,
                None,
                super::super::ServerConfig::default(),
                None,
            )
        } {
            Ok(_) => panic!("expected Server::start to reject unbound streaming AUDIO_PCM_F32"),
            Err(err) => err,
        };
        assert!(err.drained);
        assert!(
            matches!(err.message, Error::Execution(ExecutionError::Manifest(_))),
            "expected ExecutionError::Manifest, got {:?}",
            err.message
        );
        let msg = err.message.to_string();
        assert!(
            msg.contains("AUDIO_PCM_F32 output") && msg.contains("is not bound in ExecutionManifest"),
            "unexpected error message: {msg}"
        );
    }
}
