//! The playout: the queue of samples on their way to the speakers, and the
//! playback clock that says which of them is being heard.
//!
//! Every sample pushed has a position: the number of samples pushed before
//! it since the start (cut samples are taken back, so positions always
//! count samples that are, or will be, played). An output (a sound device,
//! a WAV file, a test) takes samples with [`Playout::render`], which also
//! stamps the time and the output's own delay; [`Playout::heard`] then
//! says which position is reaching the listener now. While the queue is
//! empty the output plays silence and the positions do not move, so a
//! value scheduled at a position (a mouth opening, an expression) shows
//! exactly when its sample is heard, however late the speech arrived.
//!
//! A playout can be held ([`Playout::set_held`]): the output plays silence
//! and the positions stand still, with what is queued kept, until it is
//! let go (the user started speaking: she pauses at once, and goes on if
//! it was only a cough).

use std::collections::VecDeque;
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

use crate::clock::Clock;

/// How long a cut or a hold fades out at 24 kHz (5 ms), so stopping does
/// not click. Other rates fade over the same 5 ms
/// ([`Playout::fade_samples`]).
pub const FADE_SAMPLES: usize = 120;

/// The fade's length, seconds.
const FADE_SECONDS: f64 = 0.005;

/// Renders remembered for the playback clock: more than an output's delay
/// spans (a few tens of milliseconds of blocks).
const STAMPS: usize = 64;

/// Where a cut left the playout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Cut {
    /// The position being heard when it was cut.
    pub heard: u64,
    /// Where the next sample pushed goes (after the short fade-out).
    pub end: u64,
}

/// The queue between the speech and the output, and its playback clock.
/// Cloning gives another handle to the same playout.
#[derive(Clone)]
pub struct Playout {
    shared: Arc<Shared>,
}

struct Shared {
    rate: u32,
    /// Samples a cut or a hold fades over.
    fade: usize,
    clock: Arc<dyn Clock>,
    state: Mutex<State>,
}

#[derive(Default)]
struct State {
    queue: VecDeque<f32>,
    /// Samples handed to the output since the start.
    consumed: u64,
    /// The recent renders that took samples, oldest first.
    stamps: VecDeque<Stamp>,
    /// The latest position reported heard: the clock never runs back.
    heard: u64,
    /// Held: the output plays silence (after a fade-out) and takes nothing.
    held: bool,
    /// Samples of the hold's fade-out still to play.
    fade_out: usize,
    /// Whether the hold faded anything out (else there is nothing to fade
    /// back in).
    faded: bool,
    /// Samples of the fade-in after a hold still to play.
    fade_in: usize,
}

/// One render: when it ran, the position of its first sample, how many
/// real samples it took (the rest of its block was silence), and how long
/// the output takes to play its first sample.
#[derive(Debug, Clone, Copy, Default)]
struct Stamp {
    at: f64,
    from: u64,
    real: u64,
    delay: f64,
}

impl fmt::Debug for Playout {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let state = self.lock();
        f.debug_struct("Playout")
            .field("rate", &self.shared.rate)
            .field("consumed", &state.consumed)
            .field("queued", &state.queue.len())
            .field("held", &state.held)
            .finish()
    }
}

impl Playout {
    /// An empty playout of `rate` samples per second (mono), timed by
    /// `clock`.
    pub fn new(rate: u32, clock: Arc<dyn Clock>) -> Self {
        let rate = rate.max(1);
        let fade = ((f64::from(rate) * FADE_SECONDS).round() as usize).max(1);
        let shared = Shared { rate, fade, clock, state: Mutex::new(State::default()) };
        Self { shared: Arc::new(shared) }
    }

    pub fn sample_rate(&self) -> u32 {
        self.shared.rate
    }

    /// Samples a cut or a hold fades over (5 ms).
    pub fn fade_samples(&self) -> usize {
        self.shared.fade
    }

    pub fn clock(&self) -> &Arc<dyn Clock> {
        &self.shared.clock
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.shared.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Queues `samples` after everything queued; returns the position of
    /// the first.
    pub fn push(&self, samples: &[f32]) -> u64 {
        let mut state = self.lock();
        let start = state.consumed + state.queue.len() as u64;
        state.queue.extend(samples.iter().map(|s| if s.is_finite() { s.clamp(-1.0, 1.0) } else { 0.0 }));
        start
    }

    /// Queues `seconds` of silence (a pause); returns its first position.
    pub fn push_silence(&self, seconds: f32) -> u64 {
        let n = (f64::from(seconds.max(0.0)) * f64::from(self.shared.rate)).round() as usize;
        self.push(&vec![0.0; n])
    }

    /// Stops what plays: everything queued is dropped but a short fade-out
    /// ([`Self::fade_samples`]; nothing while held, the output being
    /// silent already). The output's own buffer (a few tens of
    /// milliseconds on a sound device) still plays.
    pub fn cut(&self) -> Cut {
        let now = self.shared.clock.now();
        let mut state = self.lock();
        let heard = heard_at(&mut state, now, self.shared.rate);
        let keep = if state.held { 0 } else { state.queue.len().min(self.shared.fade) };
        state.queue.truncate(keep);
        for (i, sample) in state.queue.iter_mut().enumerate() {
            *sample *= 1.0 - (i + 1) as f32 / (keep + 1) as f32;
        }
        state.fade_out = 0;
        Cut { heard, end: state.consumed + state.queue.len() as u64 }
    }

    /// Holds the playout (`true`): what plays fades out over 5 ms, then
    /// the output plays silence and takes nothing, so the positions stand
    /// still and what is queued (or comes) waits. Let go (`false`), it goes
    /// on where it stopped (fading in).
    pub fn set_held(&self, held: bool) {
        let fade = self.shared.fade;
        let mut state = self.lock();
        if held && !state.held {
            state.held = true;
            // Nothing playing (still thinking, or a gap): nothing to fade,
            // and nothing of what comes is taken.
            state.fade_out = if state.queue.is_empty() { 0 } else { fade };
            state.faded = false;
            state.fade_in = 0;
        } else if !held && state.held {
            state.held = false;
            state.fade_in = if state.faded { fade } else { 0 };
            state.fade_out = 0;
        }
    }

    /// Whether the playout is held.
    pub fn held(&self) -> bool {
        self.lock().held
    }

    /// The position after the last sample queued: where the next push goes.
    pub fn end(&self) -> u64 {
        let state = self.lock();
        state.consumed + state.queue.len() as u64
    }

    /// Samples waiting to be played.
    pub fn queued(&self) -> usize {
        self.lock().queue.len()
    }

    /// Samples handed to the output so far.
    pub fn consumed(&self) -> u64 {
        self.lock().consumed
    }

    /// The position the listener hears now: the first sample of the latest
    /// render that is playing plus the time since it was due, within what
    /// that render took. It never moves back, and stands still while the
    /// output plays silence.
    pub fn heard(&self) -> u64 {
        let now = self.shared.clock.now();
        heard_at(&mut self.lock(), now, self.shared.rate)
    }

    /// Fills `out` (mono, at [`Self::sample_rate`]) with the next samples,
    /// silence where there are none (or while held), and stamps the
    /// playback clock: the output plays `out[0]` `delay` seconds from now.
    /// Returns how many real samples it took. Called by the output (the
    /// sound device's callback, the WAV sink's thread, a test).
    pub fn render(&self, out: &mut [f32], delay: f64) -> usize {
        let now = self.shared.clock.now();
        let fade = self.shared.fade;
        let mut state = self.lock();
        let state = &mut *state;
        let limit = if state.held { state.fade_out } else { usize::MAX };
        let n = out.len().min(state.queue.len()).min(limit);
        for (slot, sample) in out.iter_mut().zip(state.queue.drain(..n)) {
            *slot = sample;
        }
        out[n..].fill(0.0);
        if state.held {
            for slot in &mut out[..n] {
                let done = fade - state.fade_out;
                *slot *= 1.0 - (done + 1) as f32 / (fade + 1) as f32;
                state.fade_out -= 1;
            }
            state.faded |= n > 0;
        } else {
            for slot in out[..n].iter_mut().take(state.fade_in) {
                let done = fade - state.fade_in;
                *slot *= (done + 1) as f32 / (fade + 1) as f32;
                state.fade_in -= 1;
            }
        }
        let delay = if delay.is_finite() { delay.max(0.0) } else { 0.0 };
        // A block of silence only follows what played before: the blocks
        // with samples still say when they are heard (stamped again, its
        // delay would put them back in time).
        if n > 0 {
            if state.stamps.len() >= STAMPS {
                state.stamps.pop_front();
            }
            state.stamps.push_back(Stamp { at: now, from: state.consumed, real: n as u64, delay });
        }
        state.consumed += n as u64;
        n
    }
}

/// The position heard at `now`: within the latest render already playing
/// (an earlier block's samples are still heard while a later block, taken
/// since, waits out the output's delay).
fn heard_at(state: &mut State, now: f64, rate: u32) -> u64 {
    let playing = state.stamps.iter().rposition(|s| s.at + s.delay <= now);
    if let Some(index) = playing {
        // Older renders are heard to their end by now.
        state.stamps.drain(..index);
        let stamp = state.stamps[0];
        let into = (now - stamp.at - stamp.delay) * f64::from(rate);
        let at = if into.is_finite() { stamp.from as f64 + into } else { stamp.from as f64 };
        let at = at.clamp(stamp.from as f64, (stamp.from + stamp.real) as f64) as u64;
        state.heard = state.heard.max(at);
    }
    state.heard
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::clock::ManualClock;

    fn playout() -> (Playout, Arc<ManualClock>) {
        let clock = Arc::new(ManualClock::new());
        (Playout::new(1000, clock.clone()), clock)
    }

    #[test]
    fn positions_count_pushed_samples() {
        let (p, _) = playout();
        assert_eq!(p.push(&[0.1; 10]), 0);
        assert_eq!(p.push(&[0.2; 5]), 10);
        assert_eq!(p.end(), 15);
        assert_eq!(p.push_silence(0.01), 15);
        assert_eq!(p.end(), 25);
        // Out-of-range and broken samples are clamped and zeroed.
        p.push(&[3.0, f32::NAN]);
        let mut out = [0.0; 27];
        p.render(&mut out, 0.0);
        assert_eq!(&out[25..], &[1.0, 0.0]);
    }

    #[test]
    fn the_clock_follows_what_the_output_takes_and_its_delay() {
        let (p, clock) = playout();
        p.push(&[0.5; 30]);
        assert_eq!(p.heard(), 0, "nothing rendered yet");
        let mut block = [0.0; 10];
        assert_eq!(p.render(&mut block, 0.005), 10);
        assert_eq!(p.consumed(), 10);
        assert_eq!(p.heard(), 0, "the block is due in 5 ms");
        clock.advance(Duration::from_millis(8));
        assert_eq!(p.heard(), 3);
        clock.advance(Duration::from_millis(20));
        assert_eq!(p.heard(), 10, "no further than the block took");
        p.render(&mut block, 0.005);
        assert_eq!(p.heard(), 10, "never back");
        p.render(&mut block, 0.0);
        // The queue runs out; silent blocks with a delay of their own do
        // not hold the last samples back.
        p.render(&mut block, 0.02);
        clock.advance(Duration::from_millis(50));
        assert_eq!(p.heard(), 30, "the queue ran out");
        // Silence does not move the positions: what comes next is heard
        // when it is played, not before.
        assert_eq!(p.render(&mut block, 0.0), 0);
        assert_eq!(block, [0.0; 10]);
        clock.advance(Duration::from_millis(100));
        assert_eq!(p.heard(), 30);
        assert_eq!(p.push(&[0.5; 4]), 30);
        assert_eq!(p.render(&mut block, 0.0), 4);
        clock.advance(Duration::from_millis(2));
        assert_eq!(p.heard(), 32);
    }

    /// A block only partly filled, then a full one taken before the first
    /// is heard: the first block's samples are heard when they play, not
    /// when the second block's start would put them.
    #[test]
    fn a_partial_block_is_heard_before_the_next_one_plays() {
        let clock = Arc::new(ManualClock::new());
        let p = Playout::new(24_000, clock.clone());
        let mut block = vec![0.0; 240];
        p.push(&[0.5; 60]);
        assert_eq!(p.render(&mut block, 0.04), 60);
        clock.advance(Duration::from_millis(10));
        p.push(&[0.5; 240]);
        assert_eq!(p.render(&mut block, 0.04), 240);
        clock.advance(Duration::from_micros(31_250));
        assert_eq!(p.heard(), 30, "halfway through the first block's samples");
        clock.advance(Duration::from_micros(3_750));
        assert_eq!(p.heard(), 60, "the first block's samples, then its silence");
        clock.advance(Duration::from_millis(10));
        assert!((179..=180).contains(&p.heard()), "into the second block: {}", p.heard());
    }

    #[test]
    fn a_cut_drops_the_queue_but_a_short_fade() {
        let clock = Arc::new(ManualClock::new());
        let p = Playout::new(24_000, clock.clone());
        assert_eq!(p.fade_samples(), FADE_SAMPLES);
        p.push(&[1.0; 24_000]);
        let mut block = vec![0.0; 240];
        p.render(&mut block, 0.0);
        clock.advance(Duration::from_millis(5));
        let cut = p.cut();
        assert_eq!(cut.heard, 120);
        assert_eq!(cut.end, 240 + FADE_SAMPLES as u64);
        assert_eq!(p.end(), cut.end);
        let mut rest = vec![0.0; 400];
        assert_eq!(p.render(&mut rest, 0.0), FADE_SAMPLES);
        assert!(rest[0] < 1.0 && rest[0] > 0.9 && rest[FADE_SAMPLES - 1] < 0.01, "faded");
        assert!(rest[..FADE_SAMPLES].windows(2).all(|w| w[1] < w[0]));
        assert_eq!(p.push(&[0.5]), cut.end, "the next speech goes after the fade");
        // Another rate fades over the same 5 ms.
        let p = Playout::new(48_000, clock.clone());
        p.push(&[1.0; 4800]);
        assert_eq!(p.cut().end, 240);
    }

    #[test]
    fn a_hold_pauses_the_output_and_keeps_the_queue() {
        let clock = Arc::new(ManualClock::new());
        let p = Playout::new(24_000, clock.clone());
        p.push(&[0.5; 2400]);
        let mut block = vec![0.0; 240];
        p.render(&mut block, 0.0);
        clock.advance(Duration::from_millis(10));
        p.set_held(true);
        assert!(p.held());
        // A 5 ms fade, then silence; nothing more is taken.
        assert_eq!(p.render(&mut block, 0.0), FADE_SAMPLES);
        assert!(block[0] < 0.5 && block[0] > 0.45 && block[FADE_SAMPLES - 1] < 0.01, "faded");
        assert!(block[FADE_SAMPLES..].iter().all(|&s| s == 0.0));
        clock.advance(Duration::from_millis(10));
        for _ in 0..10 {
            assert_eq!(p.render(&mut block, 0.0), 0);
            assert!(block.iter().all(|&s| s == 0.0));
            clock.advance(Duration::from_millis(10));
        }
        let heard = p.heard();
        assert_eq!(heard, 240 + FADE_SAMPLES as u64, "the clock stands still while held");
        assert_eq!(p.queued(), 2400 - 240 - FADE_SAMPLES, "what was queued waits");
        // Let go: it goes on where it stopped, fading in.
        p.set_held(false);
        assert_eq!(p.render(&mut block, 0.0), 240);
        assert!(block[0] < 0.01 && (block[FADE_SAMPLES] - 0.5).abs() < 1e-6, "faded in");
        clock.advance(Duration::from_millis(5));
        assert_eq!(p.heard(), heard + 120);
        // A cut while held drops everything (the output is silent already).
        p.set_held(true);
        let cut = p.cut();
        assert_eq!(cut.end, p.consumed());
        assert_eq!(p.queued(), 0);
        p.set_held(false);
        // Held with nothing playing (she is still thinking): what comes
        // waits whole, not even a fade of it is taken.
        p.set_held(true);
        p.push(&[0.5; 480]);
        assert_eq!(p.render(&mut block, 0.0), 0);
        p.set_held(false);
        assert_eq!(p.render(&mut block, 0.0), 240);
        assert_eq!(block[0], 0.5, "and it starts as it is");
    }
}
