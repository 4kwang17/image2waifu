//! Where the models run: a GPU when this build has a GPU backend (the
//! `cuda` or `metal` feature) and the machine has one, else the CPU; or
//! the device a caller names (`docs/design/voice.md`, "GPU").

use std::fmt;
use std::path::Path;
use std::str::FromStr;

use candle_core::{DType, Device};

use crate::Error;

/// Which device to run on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeviceChoice {
    /// A GPU when this build has a GPU backend and one is present, else
    /// the CPU.
    #[default]
    Auto,
    Cpu,
    /// The NVIDIA GPU with this ordinal (needs the `cuda` feature).
    Cuda(usize),
    /// The Apple GPU with this ordinal (needs the `metal` feature).
    Metal(usize),
}

impl DeviceChoice {
    /// `auto`, `cpu`, `cuda`, `cuda:N`, `metal`, `metal:N`, or `gpu` (the
    /// GPU backend this build has).
    pub fn parse(s: &str) -> Option<Self> {
        let s = s.trim().to_ascii_lowercase();
        let (kind, ordinal) = match s.split_once(':') {
            Some((kind, n)) => (kind, Some(n.trim().parse().ok()?)),
            None => (s.as_str(), None),
        };
        Some(match (kind, ordinal) {
            ("auto", None) => Self::Auto,
            ("cpu", None) => Self::Cpu,
            ("cuda", n) => Self::Cuda(n.unwrap_or(0)),
            ("metal", n) => Self::Metal(n.unwrap_or(0)),
            ("gpu", n) if cfg!(feature = "metal") && !cfg!(feature = "cuda") => Self::Metal(n.unwrap_or(0)),
            ("gpu", n) => Self::Cuda(n.unwrap_or(0)),
            _ => return None,
        })
    }

    /// The device. [`Auto`](Self::Auto) never fails: without a usable GPU
    /// it is the CPU, and so it is when the GPU has less than
    /// [`AUTO_MIN_FREE`] of its memory free (another program holds it). A
    /// named GPU that this build cannot use or the machine does not have
    /// is an error saying which.
    pub fn device(self) -> Result<Device, Error> {
        self.device_for(AUTO_MIN_FREE)
    }

    /// [`device`](Self::device), with [`Auto`](Self::Auto) taking the GPU
    /// only when `need` bytes of its memory are free (see [`load_bytes`]).
    pub fn device_for(self, need: u64) -> Result<Device, Error> {
        match self {
            Self::Auto => Ok(Self::gpu()
                .filter(|gpu| gpu_memory(gpu).is_none_or(|(free, _)| free >= need))
                .unwrap_or(Device::Cpu)),
            Self::Cpu => Ok(Device::Cpu),
            Self::Cuda(ordinal) => {
                if !cfg!(feature = "cuda") {
                    return Err(Error::Unsupported(
                        "this build has no CUDA support: build it with `--features cuda` (docs/design/voice.md, GPU)"
                            .into(),
                    ));
                }
                Device::new_cuda(ordinal).map_err(|e| Error::Unsupported(format!("cannot use CUDA GPU {ordinal}: {e}")))
            }
            Self::Metal(ordinal) => {
                if !cfg!(feature = "metal") {
                    return Err(Error::Unsupported(
                        "this build has no Metal support: build it with `--features metal`".into(),
                    ));
                }
                Device::new_metal(ordinal)
                    .map_err(|e| Error::Unsupported(format!("cannot use Metal GPU {ordinal}: {e}")))
            }
        }
    }

    /// The first GPU this build can use, if the machine has one.
    fn gpu() -> Option<Device> {
        if cfg!(feature = "cuda")
            && let Ok(device) = Device::new_cuda(0)
        {
            return Some(device);
        }
        if cfg!(feature = "metal")
            && let Ok(device) = Device::new_metal(0)
        {
            return Some(device);
        }
        None
    }
}

impl FromStr for DeviceChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| format!("unknown device {s:?}: use auto, cpu, cuda, cuda:N, metal or gpu"))
    }
}

impl fmt::Display for DeviceChoice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => f.write_str("auto"),
            Self::Cpu => f.write_str("cpu"),
            Self::Cuda(n) => write!(f, "cuda:{n}"),
            Self::Metal(n) => write!(f, "metal:{n}"),
        }
    }
}

/// The GPU backends this build has: `"cuda"`, `"metal"`, or none.
pub fn gpu_backends() -> &'static [&'static str] {
    match (cfg!(feature = "cuda"), cfg!(feature = "metal")) {
        (true, true) => &["cuda", "metal"],
        (true, false) => &["cuda"],
        (false, true) => &["metal"],
        (false, false) => &[],
    }
}

/// `device` in a few words: `CPU`, `CUDA GPU 0`, `Metal GPU 0`.
pub fn describe(device: &Device) -> String {
    match device.location() {
        candle_core::DeviceLocation::Cpu => "CPU".into(),
        candle_core::DeviceLocation::Cuda { gpu_id } => format!("CUDA GPU {gpu_id}"),
        candle_core::DeviceLocation::Metal { gpu_id } => format!("Metal GPU {gpu_id}"),
    }
}

/// The precision the talker runs in on `device` when the caller does not
/// choose: f32 on the CPU (the checkpoint's bf16 matrices kept compact and
/// widened inside the products, see [`crate::talker::linear`]), the
/// checkpoint's own bf16 on a GPU that computes in it ([`bf16_works`]),
/// where the 1.7B models would not fit an 8 GB card in f32 and the speed
/// is the same; f32 (still compact) on a GPU that does not.
pub fn default_dtype(device: &Device) -> DType {
    if device.is_cpu() || !bf16_works(device) { DType::F32 } else { DType::BF16 }
}

/// Whether the talker can run in bf16 on `device`. candle's CUDA kernels
/// have bf16 from compute capability 8.0 (Ampere) on; on other GPUs a few
/// bf16 operations are tried.
pub fn bf16_works(device: &Device) -> bool {
    if device.is_cpu() {
        return true;
    }
    #[cfg(feature = "cuda")]
    if let Ok(cuda) = device.as_cuda_device() {
        return cuda.cuda_stream().context().compute_capability().is_ok_and(|(major, _)| major >= 8);
    }
    let probe = || -> candle_core::Result<f32> {
        let x = candle_core::Tensor::arange(0f32, 8.0, device)?.reshape((2, 4))?.to_dtype(DType::BF16)?;
        let y = candle_nn::ops::softmax_last_dim(&x.matmul(&x.t()?)?.exp()?)?;
        y.to_dtype(DType::F32)?.sum_all()?.to_scalar::<f32>()
    };
    probe().is_ok_and(|v| (v - 2.0).abs() < 0.05)
}

/// The precisions the talker runs in: f32 and bf16. f16's range is too
/// small for these models (the 0.6B Base model never ends a sentence in
/// it), and nothing else is a float the checkpoints can be used in.
pub fn check_dtype(dtype: DType) -> Result<(), Error> {
    match dtype {
        DType::F32 | DType::BF16 => Ok(()),
        DType::F16 => Err(Error::Unsupported("f16 overflows in these models (speech never ends); use bf16".into())),
        other => Err(Error::Unsupported(format!("the talker runs in f32 or bf16, not {other:?}"))),
    }
}

/// Free and total bytes of a GPU's memory, when the backend says (CUDA).
pub fn gpu_memory(device: &Device) -> Option<(u64, u64)> {
    #[cfg(feature = "cuda")]
    if let Ok(cuda) = device.as_cuda_device() {
        let (free, total) = cuda.cuda_stream().context().mem_get_info().ok()?;
        return Some((free as u64, total as u64));
    }
    let _ = device;
    None
}

/// What [`DeviceChoice::Auto`] needs free on a GPU to take it: what the
/// smallest model (0.6B Base, with the codec) needs to load and speak.
pub const AUTO_MIN_FREE: u64 = 2_600 << 20;

/// Codec decoder weights plus room for activations and the libraries'
/// workspaces, beyond the talker's own weights.
const WORKING_BYTES: u64 = 700 << 20;

/// About how much device memory loading and running the checkpoint in
/// `dir` takes with `opts` (its weights as they will be held, the codec
/// decoder and working room): 2.5 GB for the 0.6B Base model and 4.5 GB
/// for the 1.7B ones in bf16 or compact f32.
pub fn load_bytes(dir: &Path, opts: &crate::LoadOptions) -> u64 {
    let stored = std::fs::metadata(dir.join("model.safetensors")).map(|m| m.len()).unwrap_or(0);
    // The checkpoints are bf16: held so unless f32 weights are widened.
    let weights = if opts.dtype == DType::F32 && !opts.compact_weights { 2 * stored } else { stored };
    weights + WORKING_BYTES
}

/// An error unless a GPU `device` has `need` bytes free (on the CPU, or
/// when the backend cannot say, there is nothing to check).
pub fn check_room(device: &Device, need: u64) -> Result<(), Error> {
    match gpu_memory(device) {
        Some((free, total)) if free < need => Err(Error::Unsupported(format!(
            "the {} has {} free of {} and this model needs about {}: close what holds it, or run on the CPU \
             (--device cpu)",
            describe(device),
            gigabytes(free),
            gigabytes(total),
            gigabytes(need)
        ))),
        _ => Ok(()),
    }
}

/// A GPU's out-of-memory error, said with what to do about it; other
/// errors as they are.
pub fn explain_out_of_memory(error: Error, device: &Device) -> Error {
    let text = error.to_string();
    if device.is_cpu() || !(text.contains("OUT_OF_MEMORY") || text.to_ascii_lowercase().contains("out of memory")) {
        return error;
    }
    Error::Unsupported(format!(
        "the {} ran out of memory ({text}): close what holds it, or run on the CPU (--device cpu)",
        describe(device)
    ))
}

fn gigabytes(bytes: u64) -> String {
    format!("{:.1} GB", bytes as f64 / f64::from(1u32 << 30))
}

/// `f32`, `bf16` or `f16` (which [`check_dtype`] then refuses for the
/// talker, with the reason).
pub fn parse_dtype(s: &str) -> Option<DType> {
    match s.trim().to_ascii_lowercase().as_str() {
        "f32" | "float32" => Some(DType::F32),
        "bf16" | "bfloat16" => Some(DType::BF16),
        "f16" | "float16" | "half" => Some(DType::F16),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn choices_parse_and_print() {
        for (text, choice) in [
            ("auto", DeviceChoice::Auto),
            ("CPU", DeviceChoice::Cpu),
            ("cuda", DeviceChoice::Cuda(0)),
            ("cuda:1", DeviceChoice::Cuda(1)),
            ("metal", DeviceChoice::Metal(0)),
        ] {
            assert_eq!(DeviceChoice::parse(text), Some(choice), "{text}");
            assert_eq!(DeviceChoice::parse(&choice.to_string()), Some(choice));
        }
        assert!(matches!(DeviceChoice::parse("gpu"), Some(DeviceChoice::Cuda(0) | DeviceChoice::Metal(0))));
        for bad in ["", "tpu", "cuda:x", "cpu:1", "auto:0"] {
            assert_eq!(DeviceChoice::parse(bad), None, "{bad}");
        }
        assert!("tpu".parse::<DeviceChoice>().unwrap_err().contains("use auto, cpu"));
    }

    #[test]
    fn auto_always_gives_a_device_and_cpu_is_the_cpu() {
        let auto = DeviceChoice::Auto.device().unwrap();
        assert_eq!(auto.is_cpu(), gpu_backends().is_empty() || DeviceChoice::gpu().is_none());
        assert!(DeviceChoice::Cpu.device().unwrap().is_cpu());
        assert_eq!(describe(&Device::Cpu), "CPU");
        assert_eq!(default_dtype(&Device::Cpu), DType::F32);
    }

    #[test]
    fn a_gpu_this_build_lacks_is_a_clear_error() {
        if !cfg!(feature = "cuda") {
            let error = DeviceChoice::Cuda(0).device().unwrap_err().to_string();
            assert!(error.contains("--features cuda"), "{error}");
        }
        if !cfg!(feature = "metal") {
            assert!(DeviceChoice::Metal(0).device().unwrap_err().to_string().contains("--features metal"));
        }
    }

    #[test]
    fn precisions_parse() {
        assert_eq!(parse_dtype("bf16"), Some(DType::BF16));
        assert_eq!(parse_dtype("F32"), Some(DType::F32));
        assert_eq!(parse_dtype("f16"), Some(DType::F16));
        assert_eq!(parse_dtype("f64"), None);
        assert!(check_dtype(DType::F32).is_ok() && check_dtype(DType::BF16).is_ok());
        assert!(check_dtype(DType::F16).unwrap_err().to_string().contains("use bf16"));
        assert!(check_dtype(DType::U8).is_err() && check_dtype(DType::F64).is_err());
    }

    #[test]
    fn room_on_the_device() {
        // The CPU has no memory to check.
        assert_eq!(gpu_memory(&Device::Cpu), None);
        assert!(check_room(&Device::Cpu, u64::MAX).is_ok());
        assert!(bf16_works(&Device::Cpu));
        // A GPU this machine has: its memory is known, and nobody has
        // u64::MAX bytes free.
        if let Ok(gpu) = DeviceChoice::Cuda(0).device() {
            let (free, total) = gpu_memory(&gpu).expect("CUDA reports its memory");
            assert!(free <= total && total > 0);
            let error = check_room(&gpu, u64::MAX).unwrap_err().to_string();
            assert!(error.contains("--device cpu"), "{error}");
            assert!(DeviceChoice::Auto.device_for(u64::MAX).unwrap().is_cpu(), "Auto leaves a full GPU");
            assert!(!DeviceChoice::Auto.device_for(0).unwrap().is_cpu());
        }
        let oom =
            Error::Candle(candle_core::Error::Msg("DriverError(CUDA_ERROR_OUT_OF_MEMORY, \"out of memory\")".into()));
        assert!(explain_out_of_memory(oom, &Device::Cpu).to_string().contains("CUDA_ERROR"), "untouched on the CPU");
    }
}
