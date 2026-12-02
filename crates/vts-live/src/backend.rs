//! The two models the conversation talks to, behind traits so tests run
//! the pipeline with fakes: the chat LLM (any OpenAI-compatible server
//! through vts-persona's client) and the voice (Qwen3-TTS through
//! vts-voice's streaming API, the project's voice primed once).

use std::path::Path;

use vts_persona::llm::{ChatRequest, Client, StreamEvent, Transport};
use vts_voice::{Checkpoint, DeviceChoice, LoadOptions, SpeakOptions, Speaker, VoiceProfile};

use crate::LiveError;
use crate::calibrate;

/// Streams a reply. Runs on a thread of its own per turn.
pub trait Llm: Send + Sync {
    /// Streams the reply to `request`, handing each piece of text to
    /// `on_delta`, which returns `false` to stop (the turn was cut).
    fn stream(&self, request: &ChatRequest, on_delta: &mut dyn FnMut(&str) -> bool) -> Result<(), String>;
}

impl<T: Transport + Send + Sync> Llm for Client<T> {
    fn stream(&self, request: &ChatRequest, on_delta: &mut dyn FnMut(&str) -> bool) -> Result<(), String> {
        let stream = self.chat_stream(request).map_err(|e| e.to_string())?;
        // Dropping the stream closes the connection, which stops the
        // server generating.
        for event in stream {
            if let StreamEvent::Delta(text) = event.map_err(|e| e.to_string())?
                && !on_delta(&text)
            {
                return Ok(());
            }
        }
        Ok(())
    }
}

/// Speaks segments one after another. Owned by the TTS worker thread,
/// which owns the model and its device.
pub trait Tts: Send {
    /// Where and what it runs, for the status line.
    fn describe(&self) -> String;
    /// The rate of the samples it hands over.
    fn sample_rate(&self) -> u32 {
        vts_voice::SAMPLE_RATE
    }
    /// Its expected real-time factor (generation time over audio time)
    /// before it has spoken: over 1, the conversation buffers each
    /// sentence's start so it plays without gaps.
    fn speed_hint(&self) -> f64 {
        0.5
    }
    /// A name for this voice in the cache of vowel templates the lip-sync
    /// measures on it (`None`: do not measure; the measured default
    /// templates, `VowelProfile::default`, are used).
    fn voice_key(&self) -> Option<String> {
        None
    }
    /// The language the voice holds the vowels in for that measurement.
    fn voice_language(&self) -> vts_voice::Language {
        vts_voice::Language::Korean
    }
    /// Speaks `text`, handing the audio over in pieces as it is made;
    /// `on_audio` returns `false` to stop (the turn was cut).
    fn speak(
        &mut self,
        text: &str,
        language: vts_voice::Language,
        on_audio: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<(), String>;
}

/// Builds the voice on the TTS worker thread (so the model is made where
/// it is used).
pub type TtsFactory = Box<dyn FnOnce() -> Result<Box<dyn Tts>, String> + Send>;

/// The project's voice spoken by a Qwen3-TTS Base model.
pub struct VoiceTts {
    speaker: Speaker,
    profile: VoiceProfile,
    options: SpeakOptions,
    /// Frames per piece handed over (80 ms each).
    chunk_frames: usize,
    place: String,
    /// The next utterance's seed (each one gets its own).
    seed: u64,
    /// The voice's name in the vowel-template cache.
    key: Option<String>,
    on_cpu: bool,
}

/// How the voice is loaded.
#[derive(Debug, Clone, PartialEq)]
pub struct VoiceSettings {
    pub checkpoint: Checkpoint,
    /// Where it runs: auto takes the GPU only with room for the model
    /// (`LoadOptions::choose_for`), else the CPU.
    pub device: DeviceChoice,
    /// Frames per piece handed over (80 ms each); 4 = 0.32 s.
    pub chunk_frames: usize,
    /// The first utterance's seed.
    pub seed: u64,
    /// Measure the lip-sync's vowel templates on the voice (once per
    /// voice, while the conversation is idle; kept in the user's cache).
    pub calibrate: bool,
}

impl Default for VoiceSettings {
    fn default() -> Self {
        Self { checkpoint: Checkpoint::Base0_6B, device: DeviceChoice::Auto, chunk_frames: 4, seed: 1, calibrate: true }
    }
}

impl VoiceTts {
    /// Loads the Base model on the device the settings pick, makes the
    /// voice ready for it in memory if the profile was prepared for
    /// another (its clip read from `clip_dir`, the profile's folder), and
    /// primes it: one short utterance decodes the reference clip into the
    /// codec's state and warms the model, so the first reply starts
    /// quickly.
    pub fn load(mut profile: VoiceProfile, clip_dir: &Path, settings: &VoiceSettings) -> Result<Self, LiveError> {
        let checkpoint = settings.checkpoint;
        let dir = checkpoint.locate().map_err(|e| {
            LiveError::Voice(format!(
                "{} is not downloaded ({e}): run `hf download {}`",
                checkpoint.repo_id(),
                checkpoint.repo_id()
            ))
        })?;
        let options = LoadOptions::choose_for(settings.device, &dir).map_err(voice_error)?;
        let place = format!(
            "{} on the {} ({:?})",
            short_name(checkpoint),
            vts_voice::describe_device(&options.device),
            options.dtype
        );
        let speaker = Speaker::load(checkpoint, Some(&dir), &options).map_err(voice_error)?;
        let needs_frames = profile.reference.as_ref().is_some_and(|r| r.frames.is_empty());
        if profile.embedding(checkpoint.repo_id()).is_none() || needs_frames {
            let clip = profile.reference_audio(clip_dir).map_err(voice_error)?;
            speaker.prepare(&mut profile, &clip).map_err(voice_error)?;
        }
        let key = settings.calibrate.then(|| voice_key(checkpoint, &profile));
        let mut tts = Self {
            speaker,
            profile,
            options: SpeakOptions::default(),
            chunk_frames: settings.chunk_frames.max(1),
            place,
            seed: settings.seed,
            key,
            on_cpu: options.device.is_cpu(),
        };
        tts.prime();
        Ok(tts)
    }

    /// Speaks two frames in the voice and drops them.
    fn prime(&mut self) {
        let language = self.profile.reference.as_ref().map_or(vts_voice::Language::Korean, |r| r.language);
        let text = match language {
            vts_voice::Language::Japanese => "はい。",
            _ => "네.",
        };
        let options = SpeakOptions { max_seconds: Some(0.16), ..self.options.clone() };
        if let Err(e) = self.speaker.speak_stream(text, language, &self.profile, &options, 2, |_| true) {
            eprintln!("vts-live: priming the voice failed: {e}");
        }
    }

    /// A factory for the TTS worker: loads the voice there.
    pub fn factory(profile: VoiceProfile, clip_dir: &Path, settings: VoiceSettings) -> TtsFactory {
        let clip_dir = clip_dir.to_owned();
        Box::new(move || {
            VoiceTts::load(profile, &clip_dir, &settings)
                .map(|t| Box::new(t) as Box<dyn Tts>)
                .map_err(|e| e.to_string())
        })
    }
}

impl Tts for VoiceTts {
    fn describe(&self) -> String {
        self.place.clone()
    }

    fn voice_key(&self) -> Option<String> {
        self.key.clone()
    }

    /// Measured on the development laptop (docs/design/voice.md): about 1.2
    /// for the 0.6B model on the CPU (1.8 for the 1.7B), 0.2 to 0.3 on a
    /// GPU in bf16.
    fn speed_hint(&self) -> f64 {
        match (self.on_cpu, self.speaker.checkpoint()) {
            (true, Checkpoint::Base0_6B) => 1.2,
            (true, _) => 1.8,
            (false, _) => 0.3,
        }
    }

    fn voice_language(&self) -> vts_voice::Language {
        self.profile.reference.as_ref().map_or(vts_voice::Language::Korean, |r| r.language)
    }

    fn speak(
        &mut self,
        text: &str,
        language: vts_voice::Language,
        on_audio: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<(), String> {
        let options = SpeakOptions { seed: self.seed, ..self.options.clone() };
        self.seed = self.seed.wrapping_add(1);
        self.speaker
            .speak_stream(text, language, &self.profile, &options, self.chunk_frames, |samples| on_audio(samples))
            .map(|_| ())
            .map_err(|e| e.to_string())
    }
}

/// The voice's name in the vowel-template cache: the checkpoint, the
/// reference clip (its transcript and codec frames) and the speaker
/// embedding the checkpoint speaks it with (all a voice is made of: two
/// voices with no clip differ only there).
fn voice_key(checkpoint: Checkpoint, profile: &VoiceProfile) -> String {
    let clip = profile.reference.as_ref();
    let frames: Vec<u8> =
        clip.map(|c| c.frames.iter().flatten().flat_map(|v| v.to_le_bytes()).collect()).unwrap_or_default();
    let text = clip.map_or("", |c| c.text.as_str());
    let embedding: Vec<u8> = profile
        .embedding(checkpoint.repo_id())
        .map(|e| e.iter().flat_map(|v| v.to_le_bytes()).collect())
        .unwrap_or_default();
    calibrate::fingerprint(&[checkpoint.repo_id().as_bytes(), text.as_bytes(), &frames, &embedding])
}

fn voice_error(e: vts_voice::Error) -> LiveError {
    LiveError::Voice(e.to_string())
}

fn short_name(checkpoint: Checkpoint) -> &'static str {
    match checkpoint {
        Checkpoint::Base0_6B => "Qwen3-TTS 0.6B",
        Checkpoint::Base1_7B => "Qwen3-TTS 1.7B",
        Checkpoint::VoiceDesign1_7B => "Qwen3-TTS 1.7B VoiceDesign",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn profile(embedding: Vec<f32>) -> VoiceProfile {
        let mut profile = VoiceProfile {
            format: "vts-voice".into(),
            version: VoiceProfile::VERSION,
            name: "v".into(),
            description: String::new(),
            reference: None,
            embeddings: Vec::new(),
        };
        profile.set_embedding(Checkpoint::Base0_6B.repo_id(), embedding);
        profile
    }

    /// Two voices without a reference clip are told apart by their speaker
    /// embeddings: they do not share measured vowel templates.
    #[test]
    fn voices_differing_only_in_their_embedding_have_their_own_key() {
        let (a, b) = (profile(vec![0.1, 0.2, 0.3]), profile(vec![0.1, 0.2, 0.4]));
        let key = |p: &VoiceProfile| voice_key(Checkpoint::Base0_6B, p);
        assert_ne!(key(&a), key(&b));
        assert_eq!(key(&a), key(&a.clone()));
        assert_ne!(key(&a), voice_key(Checkpoint::Base1_7B, &a), "the checkpoint counts");
    }
}
