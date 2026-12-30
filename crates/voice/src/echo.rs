// RustCord addition (not from Serein); MIT OR Apache-2.0 like the rest of the crate.
//! "Echo Cancellation": what the speakers play is taken back out of the microphone, so the
//! others in the call don't hear themselves. This is WebRTC's AEC3, the canceller behind
//! Discord's own setting, through sonora, a pure-Rust port of WebRTC's audio processing.
//!
//! The reference is what the speaker callback actually played (the call, Go Live audio and
//! "Listen to Microphone", after the speaker volume), 20 ms at a time (`audio.rs`). The
//! worker hands over each turn's played frames before that turn's microphone frames, the
//! order the devices produced them in. AEC3 finds the delay between the two streams itself
//! (device buffers, Bluetooth: up to about 450 ms) and follows it when it changes.
//!
//! It works on 10 ms at 48 kHz, split into three bands as WebRTC does on desktop, and adds
//! about 9 ms to the microphone path.
//!
//! After speech stops, a tail is left: the room's reverb of the far end (nonlinear
//! speaker distortion the linear canceller cannot model) and the suppressor's release
//! after your own voice. Sent through the send gate's hold and raised by the gain
//! control, that tail is a blast of wind at the end of a sentence. So for a short
//! window after the reference or your own loud voice stops, quiet frames that are
//! neither voiced nor sibilant are ducked by 12 dB; a voiced frame (your next word)
//! releases the duck within 5 ms, so your voice is never cut. Your own ending gets
//! an 80 ms hangover first and the duck fades in over about 100 ms: a word's last
//! consonant and breath decay below the voiced test while they are still the word,
//! and ducking them at once cuts the ending off before the wind blast it prevents.
use crate::Frame;
use sonora::config::{EchoCanceller, EchoCanceller3Config, MaxProcessingRate, Pipeline, TransparentModeType};
use sonora::{AudioProcessing, Config, StreamConfig};

/// 10 ms at 48 kHz: the canceller's frame.
const HOP: usize = 480;

/// A played frame this loud (dBFS) counts as the far end talking.
const REFERENCE_LOUD_DB: f32 = -50.0;
/// The reverb tail window after the last loud reference frame, in frames: it starts
/// once a syllable gap is over (120 ms) and covers the echo delay plus the room's
/// decay (600 ms).
const REFERENCE_TAIL: std::ops::RangeInclusive<u64> = 6..=30;
/// Hangover after your own loud voice before any ducking, in frames (80 ms): the
/// word's unvoiced ending and breath decay through the tail ceiling while they are
/// still speech, and they go out whole.
const OWN_HANGOVER: u16 = 4;
/// The suppressor-release tail after your own loud voice stops, in frames (620 ms
/// including the hangover: the send gate's hold, and long enough for the denoiser
/// to settle on the ducked room instead of swelling when the duck releases).
const OWN_TAIL: u16 = 31;
/// Only frames quieter than this are ducked: louder than that is a voice or an echo
/// as loud as one, and ducking it would cut speech.
const TAIL_CEILING_DB: f32 = -38.0;
/// The duck itself: -12 dB. It fades in at most about 3 dB per frame (reaching
/// full depth in about 100 ms) so an ending is lowered, never chopped, and each
/// frame's gain change is ramped over 5 ms so it never clicks.
const DUCK: f32 = 0.25;
const DUCK_ATTACK: f32 = 0.7;
const DUCK_RAMP: usize = 240;

pub(crate) struct Canceller {
    apm: AudioProcessing,
    /// The 10 ms being processed: sonora reads and writes separate buffers.
    scratch: [f32; HOP],
    /// Stream positions (20 ms frames) of the two directions, and of the last loud
    /// played frame, so "the far end stopped N frames ago" survives the worker
    /// handing over played and microphone frames in batches.
    played_index: u64,
    capture_index: u64,
    last_loud_played: Option<u64>,
    /// Frames since your own loud voiced frame.
    own_loud_age: u16,
    /// The tail duck's current gain, and the gain this frame ramps to. The duck
    /// is decided here, on the canceller's output, but applied by
    /// [`Canceller::apply_duck`] after noise suppression (see `settings.rs`).
    duck: f32,
    duck_target: f32,
}
impl Default for Canceller {
    fn default() -> Self {
        let config = Config {
            pipeline: Pipeline {
                // The call's own rate: no resampling inside (32 kHz cost more).
                maximum_internal_processing_rate: MaxProcessingRate::Rate48kHz,
                multi_channel_render: false,
                multi_channel_capture: false,
                ..Pipeline::default()
            },
            // Includes the high-pass filter on the microphone that AEC3 expects.
            echo_canceller: Some(EchoCanceller {
                transparent_mode: TransparentModeType::Hmm,
                ..EchoCanceller::default()
            }),
            ..Config::default()
        };
        let mono = StreamConfig::new(48_000, 1);
        Self {
            apm: {
                // The residual suppressor's gain may only rise slowly
                // (1.2x per block instead of 2x): fast release is what
                // made the leftover echo swell and sink audibly
                // (ngueng-ngueng) between syllables. Measured on a
                // nonlinear echo path, frame-level modulation and
                // >6 dB jumps drop while residual level is unchanged.
                let mut aec3 = EchoCanceller3Config::default();
                aec3.suppressor.normal_tuning.max_inc_factor = 1.2;
                aec3.suppressor.nearend_tuning.max_inc_factor = 1.2;
                AudioProcessing::builder()
                    .config(config)
                    .echo_canceller3_config(aec3)
                    .capture_config(mono)
                    .render_config(mono)
                    .build()
            },
            scratch: [0.0; HOP],
            played_index: 0,
            capture_index: 0,
            last_loud_played: None,
            own_loud_age: u16::MAX,
            duck: 1.0,
            duck_target: 1.0,
        }
    }
}
impl Canceller {
    /// 20 ms the speakers played.
    pub fn played(&mut self, frame: &Frame) {
        if crate::activity::level_db(frame) > REFERENCE_LOUD_DB {
            self.last_loud_played = Some(self.played_index);
        }
        self.played_index += 1;
        for hop in frame.chunks_exact(HOP) {
            // Nothing changes the played audio, so its copy is discarded. (Only an invalid
            // stream format fails, and this one is fixed.)
            let _ = self.apm.process_render_f32(&[hop], &mut [&mut self.scratch]);
        }
    }
    /// 20 ms of microphone, with the echo taken out in place.
    pub fn capture(&mut self, frame: &mut Frame) {
        for hop in frame.chunks_exact_mut(HOP) {
            self.scratch.copy_from_slice(hop);
            let _ = self.apm.process_capture_f32(&[&self.scratch], &mut [hop]);
        }
        let reference_age = self
            .last_loud_played
            .map(|loud| self.capture_index.saturating_sub(loud));
        self.capture_index += 1;
        let level = crate::activity::level_db(frame);
        let (crest, low, periodic) = crate::settings::voice_features(frame);
        let voiced = periodic && low > 0.3 && crest < 0.6;
        if voiced && level > TAIL_CEILING_DB {
            self.own_loud_age = 0;
        } else {
            self.own_loud_age = self.own_loud_age.saturating_add(1);
        }
        // The tail: quiet, not a voice, not a sibilant onset (mostly high), not a
        // plosive burst (all its energy in one slice), in the window after the far
        // end or your own voice stopped.
        let in_tail = reference_age.is_some_and(|age| REFERENCE_TAIL.contains(&age))
            || (OWN_HANGOVER + 1..=OWN_TAIL).contains(&self.own_loud_age);
        let target = if in_tail && !voiced && low > 0.15 && crest < 0.6 && level < TAIL_CEILING_DB {
            DUCK
        } else {
            1.0
        };
        // Attack fades over about 100 ms. Release in 5 ms for your voice, but
        // slowly (about 700 ms) into silence, so the room does not swell back
        // when the tail window ends: that swell is the wind blast returning.
        let own_voice = voiced && level > TAIL_CEILING_DB;
        let target = if target < self.duck {
            target.max(self.duck * DUCK_ATTACK)
        } else if target > self.duck && !own_voice {
            target.min(self.duck * 1.04)
        } else {
            target
        };
        self.duck_target = target;
    }
    /// Whether the far end played loudly within the last 200 ms: the
    /// gain control must not adapt then, or it learns the echo
    /// residual as speech and raises it (measured +24 dB).
    pub fn reference_recently_loud(&self) -> bool {
        self.last_loud_played
            .is_some_and(|loud| self.capture_index.saturating_sub(loud) <= 10)
    }
    /// Apply this frame's tail duck, after noise suppression has seen the
    /// steady room. Ramps over 5 ms so it never clicks.
    pub fn apply_duck(&mut self, frame: &mut Frame) {
        let target = self.duck_target;
        if self.duck != target {
            let step = (target - self.duck) / DUCK_RAMP as f32;
            for (index, sample) in frame.iter_mut().enumerate() {
                if index < DUCK_RAMP {
                    self.duck += step;
                }
                *sample *= self.duck;
            }
            self.duck = target;
        } else if self.duck != 1.0 {
            for sample in frame {
                *sample *= self.duck;
            }
        }
    }
}

/// A test call: `seconds` of something like speech from the far end (noise through a 500 Hz
/// resonance, in syllable-rate bursts) and its echo `delay_ms` later, through a speaker,
/// room and microphone path with two reflections.
#[cfg(test)]
pub(crate) fn test_call(seconds: usize, delay_ms: usize) -> (Vec<f32>, Vec<f32>) {
    let total = 48_000 * seconds;
    let mut seed = 0x1234_5678_9abc_def1u64;
    let mut noise = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 40) as f32 / (1u64 << 24) as f32 * 2.0 - 1.0
    };
    let (radius, angle) = (0.98f32, 2.0 * std::f32::consts::PI * 500.0 / 48_000.0);
    let (mut y1, mut y2) = (0.0f32, 0.0f32);
    let far: Vec<f32> = (0..total)
        .map(|n| {
            let y = noise() + 2.0 * radius * angle.cos() * y1 - radius * radius * y2;
            (y2, y1) = (y1, y);
            let syllables = 0.5 + 0.5 * (n as f32 * 2.0 * std::f32::consts::PI * 4.0 / 48_000.0).sin();
            y * 0.02 * syllables * syllables
        })
        .collect();
    let delay = 48 * delay_ms;
    let at = |n: usize, back: usize| n.checked_sub(back).map_or(0.0, |i| far[i]);
    let echo = (0..total)
        .map(|n| 0.1 * (at(n, delay) + 0.4 * at(n, delay + 48 * 7) + 0.1 * at(n, delay + 48 * 23)))
        .collect();
    (far, echo)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame(samples: &[f32], k: usize) -> Frame {
        samples[k * 960..(k + 1) * 960].try_into().unwrap()
    }
    fn energy_db(samples: &[f32]) -> f64 {
        let energy: f64 = samples.iter().map(|s| f64::from(*s).powi(2)).sum();
        10.0 * (energy / samples.len() as f64).max(1e-20).log10()
    }

    #[test]
    fn removes_the_echo_and_keeps_your_voice() {
        // Four seconds of the far end talking, then one of you talking alone (a 1 kHz tone).
        let (far, echo) = test_call(5, 80);
        let voice = |n: usize| 0.05 * (2.0 * std::f32::consts::PI * 1_000.0 * n as f32 / 48_000.0).sin();
        let mic: Vec<f32> = (0..far.len()).map(|n| if n < 4 * 48_000 { echo[n] } else { voice(n) }).collect();
        let mut canceller = Canceller::default();
        let mut out = Vec::with_capacity(mic.len());
        for k in 0..far.len() / 960 {
            let played = if k < 200 { frame(&far, k) } else { [0.0; 960] };
            canceller.played(&played);
            let mut heard = frame(&mic, k);
            canceller.capture(&mut heard);
            canceller.apply_duck(&mut heard);
            out.extend_from_slice(&heard);
        }
        let second = 3 * 48_000..4 * 48_000;
        let removed = energy_db(&mic[second.clone()]) - energy_db(&out[second]);
        assert!(removed > 25.0, "the echo is only {removed:.1} dB quieter");
        let alone = 4 * 48_000 + 4_800..5 * 48_000;
        let kept = energy_db(&out[alone.clone()]) - energy_db(&mic[alone]);
        assert!(kept.abs() < 1.0, "your voice changed by {kept:.1} dB");
    }

    #[test]
    fn finds_a_long_echo_delay() {
        // A Bluetooth headset: the echo comes back 300 ms later.
        let (far, echo) = test_call(4, 300);
        let mut canceller = Canceller::default();
        let mut out = Vec::with_capacity(echo.len());
        for k in 0..far.len() / 960 {
            canceller.played(&frame(&far, k));
            let mut heard = frame(&echo, k);
            canceller.capture(&mut heard);
            canceller.apply_duck(&mut heard);
            out.extend_from_slice(&heard);
        }
        let second = 3 * 48_000..4 * 48_000;
        let removed = energy_db(&echo[second.clone()]) - energy_db(&out[second]);
        assert!(removed > 25.0, "the echo is only {removed:.1} dB quieter");
    }
    #[test]
    fn the_tail_after_speech_stops_is_ducked_and_your_voice_is_not() {
        // Two seconds of the far end, then it stops and only a quiet reverb tail
        // (-48 dBFS of low noise) is left in the microphone. In the tail window it
        // must come out about 12 dB down; your voice starting in that window must
        // come out whole.
        let (far, echo) = test_call(2, 80);
        let mut canceller = Canceller::default();
        let mut seed = 7u32;
        let mut last = 0.0f32;
        let mut tail_frame = || {
            std::array::from_fn(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                let white = seed as i32 as f32 / i32::MAX as f32;
                last += 0.08 * (white - last);
                last * 0.09
            }
)
        };
        for k in 0..100 {
            canceller.played(&frame(&far, k));
            let mut heard = frame(&echo, k);
            canceller.capture(&mut heard);
            canceller.apply_duck(&mut heard);
        }
        let (mut heard, mut ducked) = (0.0f64, 0.0f64);
        for k in 0..30 {
            canceller.played(&[0.0; 960]);
            let mut mic = tail_frame();
            let input = mic;
            canceller.capture(&mut mic);
            canceller.apply_duck(&mut mic);
            if (10..25).contains(&k) {
                heard += input.iter().map(|s| f64::from(*s).powi(2)).sum::<f64>();
                ducked += mic.iter().map(|s| f64::from(*s).powi(2)).sum::<f64>();
            }
        }
        let duck_db = 10.0 * (heard / ducked.max(1e-20)).log10();
        assert!(duck_db > 8.0, "the tail is only {duck_db:.1} dB down");
        // Your voice, starting right after: a 200 Hz harmonic stack at -30 dBFS.
        let voice = |offset: usize| -> Frame {
            std::array::from_fn(|i| {
                let phase = std::f32::consts::TAU * 200.0 * (offset + i) as f32 / 48_000.0;
                0.03 * (phase.sin() + 0.6 * (2.0 * phase).sin() + 0.4 * (3.0 * phase).sin())
            })
        };
        let (mut spoken, mut kept) = (0.0f64, 0.0f64);
        for k in 0..25 {
            canceller.played(&[0.0; 960]);
            let mut mic = voice(k * 960);
            let input = mic;
            canceller.capture(&mut mic);
            canceller.apply_duck(&mut mic);
            if k >= 5 {
                spoken += input.iter().map(|s| f64::from(*s).powi(2)).sum::<f64>();
                kept += mic.iter().map(|s| f64::from(*s).powi(2)).sum::<f64>();
            }
        }
        let kept_db = 10.0 * (kept / spoken).log10();
        assert!(kept_db.abs() < 1.0, "your voice changed by {kept_db:.1} dB");
    }

    #[test]
    fn a_loud_ending_is_not_cut_and_the_wind_after_it_is_ducked() {
        // A loud voiced ending, then its unvoiced decay (the last consonant and
        // breath, low noise at about -39 dBFS) for 100 ms, then only room wind.
        // The decay is still the word: it must go out whole. The wind after it
        // must be ducked, and must not swell back when the tail window ends.
        let mut canceller = Canceller::default();
        let mut seed = 7u32;
        let mut last = 0.0f32;
        let mut wind = move || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let white = seed as i32 as f32 / i32::MAX as f32;
            last += 0.08 * (white - last);
            last * 0.045
        };
        let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
        for k in 0..90usize {
            let mut frame = [0.0f32; 960];
            for (i, sample) in frame.iter_mut().enumerate() {
                let t = (k * 960 + i) as f32 / 48_000.0;
                let amp = if k < 50 {
                    0.20
                } else if k < 55 {
                    0.20 * 0.72f32.powi((k - 50) as i32)
                } else {
                    0.0
                };
                let phase = std::f32::consts::TAU * 180.0 * t;
                *sample = amp * (phase.sin() + 0.6 * (2.0 * phase).sin() + 0.4 * (3.0 * phase).sin()) / 1.4
                    + if k >= 50 { wind() * if k < 60 { 2.2 } else { 1.0 } } else { 0.0 };
            }
            inputs.extend_from_slice(&frame);
            canceller.played(&[0.0; 960]);
            canceller.capture(&mut frame);
            canceller.apply_duck(&mut frame);
            outputs.extend_from_slice(&frame);
        }
        let delta = |a: usize, b: usize| {
            energy_db(&outputs[a * 960..b * 960]) - energy_db(&inputs[a * 960..b * 960])
        };
        // The unvoiced ending, 100-200 ms after the loud part: whole, not cut.
        assert!(delta(55, 60) > -3.0, "the ending was cut by {:.1} dB", delta(55, 60));
        // The wind 300-500 ms after: ducked hard.
        assert!(delta(65, 75) < -8.0, "the wind is only {:.1} dB down", delta(65, 75));
        // And no swell back as the window ends.
        assert!(delta(75, 90) < -6.0, "the wind swelled back to {:.1} dB", delta(75, 90));
    }
}
