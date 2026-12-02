//! Outputs that are not a sound device: a WAV file written in real time
//! (for headless runs and tests: what a listener would have heard,
//! silences included), or nothing (a silent output that still keeps the
//! playback clock running).

use std::fs::File;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use crate::playout::Playout;

/// A mono 16-bit PCM WAV file written as it goes; [`WavWriter::finish`]
/// fills in the sizes.
pub struct WavWriter {
    file: BufWriter<File>,
    samples: u64,
}

impl WavWriter {
    pub fn create(path: &Path, sample_rate: u32) -> io::Result<Self> {
        if let Some(dir) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
            std::fs::create_dir_all(dir)?;
        }
        let mut file = BufWriter::new(File::create(path)?);
        let byte_rate = sample_rate * 2;
        file.write_all(b"RIFF\0\0\0\0WAVEfmt ")?;
        file.write_all(&16u32.to_le_bytes())?;
        file.write_all(&1u16.to_le_bytes())?; // PCM
        file.write_all(&1u16.to_le_bytes())?; // mono
        file.write_all(&sample_rate.to_le_bytes())?;
        file.write_all(&byte_rate.to_le_bytes())?;
        file.write_all(&2u16.to_le_bytes())?; // block align
        file.write_all(&16u16.to_le_bytes())?; // bits
        file.write_all(b"data\0\0\0\0")?;
        Ok(Self { file, samples: 0 })
    }

    pub fn write(&mut self, samples: &[f32]) -> io::Result<()> {
        for s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0).round() as i16;
            self.file.write_all(&v.to_le_bytes())?;
        }
        self.samples += samples.len() as u64;
        Ok(())
    }

    /// Writes the sizes and closes the file; returns the samples written.
    pub fn finish(mut self) -> io::Result<u64> {
        let data = u32::try_from(self.samples * 2).unwrap_or(u32::MAX);
        self.file.seek(SeekFrom::Start(4))?;
        self.file.write_all(&data.saturating_add(36).to_le_bytes())?;
        self.file.seek(SeekFrom::Start(40))?;
        self.file.write_all(&data.to_le_bytes())?;
        self.file.flush()?;
        self.file.get_ref().sync_all()?;
        Ok(self.samples)
    }
}

/// Plays the playout in real time into a WAV file (or nowhere), 10 ms at
/// a time, as a sound device would. A file that cannot be written (a full
/// disk) stops being written, not played: the clock runs on, the
/// conversation goes on, and [`FileSink::finish`] reports the error.
pub struct FileSink {
    stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<io::Result<u64>>>,
    path: Option<PathBuf>,
}

impl FileSink {
    /// Starts taking `playout`'s samples in real time, writing them to
    /// `path` (`None`: dropping them).
    pub fn start(playout: Playout, path: Option<&Path>) -> io::Result<Self> {
        let rate = playout.sample_rate();
        let mut writer = path.map(|p| WavWriter::create(p, rate)).transpose()?;
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let thread = std::thread::Builder::new().name("vts-live file sink".into()).spawn(move || {
            let block = (rate as usize / 100).max(1);
            let period = Duration::from_secs_f64(block as f64 / f64::from(rate));
            let mut buffer = vec![0.0; block];
            let start = Instant::now();
            let mut blocks = 0u32;
            let mut failed: Option<io::Error> = None;
            while !flag.load(Ordering::SeqCst) {
                playout.render(&mut buffer, 0.0);
                if let Some(Err(e)) = writer.as_mut().map(|w| w.write(&buffer)) {
                    eprintln!("vts-live: the voice's WAV file: {e}; it plays on unwritten");
                    writer = None;
                    failed = Some(e);
                }
                blocks += 1;
                let due = start + period * blocks;
                if let Some(wait) = due.checked_duration_since(Instant::now()) {
                    std::thread::sleep(wait);
                }
            }
            match failed {
                Some(e) => Err(e),
                None => writer.map_or(Ok(0), WavWriter::finish),
            }
        })?;
        Ok(Self { stop, thread: Some(thread), path: path.map(Path::to_owned) })
    }

    /// The file written to, if any.
    pub fn path(&self) -> Option<&Path> {
        self.path.as_deref()
    }

    /// Stops and closes the file; returns the samples written.
    pub fn finish(mut self) -> io::Result<u64> {
        self.stop.store(true, Ordering::SeqCst);
        match self.thread.take().map(JoinHandle::join) {
            Some(Ok(result)) => result,
            Some(Err(_)) => Err(io::Error::other("the file sink panicked")),
            None => Ok(0),
        }
    }
}

impl Drop for FileSink {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::SystemClock;

    #[test]
    fn the_file_sink_plays_in_real_time_and_writes_a_wav() {
        let dir = std::env::temp_dir().join(format!("vts-live-sink-{}", std::process::id()));
        let path = dir.join("out.wav");
        let playout = Playout::new(24_000, Arc::new(SystemClock::new()));
        playout.push(&vec![0.25; 2400]);
        let sink = FileSink::start(playout.clone(), Some(&path)).unwrap();
        std::thread::sleep(Duration::from_millis(60));
        let heard = playout.heard();
        assert!(heard > 600 && heard < 2400, "about 50 ms heard: {heard}");
        std::thread::sleep(Duration::from_millis(100));
        assert_eq!(playout.heard(), 2400);
        let written = sink.finish().unwrap();
        assert!(written >= 2400 + 240, "silence after it too: {written}");
        let audio = vts_voice::Audio::read_wav(&path).unwrap();
        assert_eq!((audio.sample_rate, audio.samples.len() as u64), (24_000, written));
        assert!((audio.samples[100] - 0.25).abs() < 1e-3 && audio.samples[2400] == 0.0);
        std::fs::remove_dir_all(dir).unwrap();
    }

    /// A file that cannot be written (here `/dev/full`, a full disk) does
    /// not stop the clock: the reply is still heard to its end, and the
    /// error comes with `finish`.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_full_disk_stops_the_file_not_the_clock() {
        let full = Path::new("/dev/full");
        if !full.exists() {
            return eprintln!("skipped: no /dev/full");
        }
        let playout = Playout::new(24_000, Arc::new(SystemClock::new()));
        playout.push(&vec![0.25; 12_000]);
        let sink = FileSink::start(playout.clone(), Some(full)).unwrap();
        // The writer's buffer fills (about 4096 samples), then fails.
        let start = Instant::now();
        while playout.heard() < 12_000 && start.elapsed() < Duration::from_secs(3) {
            std::thread::sleep(Duration::from_millis(10));
        }
        assert_eq!(playout.heard(), 12_000, "heard to the end");
        assert!(sink.finish().is_err(), "the error is reported");
    }
}
