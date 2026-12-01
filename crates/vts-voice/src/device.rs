//! Where the models run: a GPU when this build has a GPU backend (the
//! `cuda` or `metal` feature) and the machine has one, else the CPU; or
//! the device a caller names (`docs/design/voice.md`, "GPU").

use std::fmt;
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
    /// it is the CPU. A named GPU that this build cannot use or the machine
    /// does not have is an error saying which.
    pub fn device(self) -> Result<Device, Error> {
        match self {
            Self::Auto => Ok(Self::gpu().unwrap_or(Device::Cpu)),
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
/// checkpoint's own bf16 on a GPU, where the 1.7B models would not fit an
/// 8 GB card in f32 and the speed is the same.
pub fn default_dtype(device: &Device) -> DType {
    if device.is_cpu() { DType::F32 } else { DType::BF16 }
}

/// `f32`, `bf16` or `f16`.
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
    }
}
