//! Where the heavy voice tests run: `VTS_TEST_DEVICE` (`auto`, the
//! default: a GPU when the crate is built with one and the machine has it;
//! `cpu`; `cuda`, `cuda:N`, `metal`) and `VTS_TEST_DTYPE` (`f32`, the
//! default; `bf16`; the talker refuses `f16`). The tests in a binary take turns with their
//! models ([`model_turn`]), so one model is in memory (or on the GPU) at a
//! time.
//!
//! The parity thresholds hold in f32 on any device. In bf16 the
//! errors are printed and only checked against [`loose`] bounds, and the
//! greedy codes are reported rather than required to match: a reduced
//! precision picks other tokens once two logits are close.

#![allow(dead_code, reason = "each test file uses part of it")]

use std::sync::{Mutex, MutexGuard, OnceLock};

use candle_core::{DType, Device};
use vts_voice::LoadOptions;
use vts_voice::device::{DeviceChoice, describe, parse_dtype};

/// The device and precision the tests load models with.
pub fn load_options() -> LoadOptions {
    static OPTIONS: OnceLock<LoadOptions> = OnceLock::new();
    OPTIONS
        .get_or_init(|| {
            let choice = std::env::var("VTS_TEST_DEVICE")
                .ok()
                .map(|v| DeviceChoice::parse(&v).unwrap_or_else(|| panic!("VTS_TEST_DEVICE={v:?}")))
                .unwrap_or_default();
            let device = choice.device().expect("the test device");
            let dtype = std::env::var("VTS_TEST_DTYPE")
                .ok()
                .map(|v| parse_dtype(&v).unwrap_or_else(|| panic!("VTS_TEST_DTYPE={v:?}")))
                .unwrap_or(DType::F32);
            eprintln!("voice tests run on the {} in {dtype:?}", describe(&device));
            LoadOptions { device, dtype, compact_weights: true }
        })
        .clone()
}

pub fn device() -> Device {
    load_options().device
}

/// Whether the tests run in less than f32.
pub fn reduced() -> bool {
    load_options().dtype != DType::F32
}

/// `strict` in f32; in bf16 a bound that only catches a broken
/// port, not rounding.
pub fn loose(strict: f32) -> f32 {
    if reduced() { strict.max(0.1) } else { strict }
}

/// Held while a test has a model loaded, so the tests in one binary take
/// turns instead of filling the memory or the GPU (each model already uses
/// every core).
pub fn model_turn() -> MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}
