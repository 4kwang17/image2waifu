//! Where the recogniser runs: the CPU by default, a GPU when this build has
//! a GPU backend (the `cuda` or `metal` feature) and the caller asks for it
//! (`docs/design/stt.md`, "Devices and precision").

use std::fmt;
use std::str::FromStr;

use candle_core::{DType, Device};

use crate::Error;

/// Which device to run on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DeviceChoice {
    /// The CPU. The default: a companion shares the GPU with the chat LLM
    /// and the voice, and the CPU keeps up with conversation (stt.md).
    #[default]
    Cpu,
    /// A GPU when this build has a GPU backend, one is present and it has
    /// [`AUTO_MIN_FREE`] free; else the CPU.
    Auto,
    /// The NVIDIA GPU with this ordinal (needs the `cuda` feature).
    Cuda(usize),
    /// The Apple GPU with this ordinal (needs the `metal` feature).
    Metal(usize),
}

/// What [`DeviceChoice::Auto`] needs free on a GPU to take it: large-v3-turbo
/// in f16 with room for its activations.
pub const AUTO_MIN_FREE: u64 = 2_500 << 20;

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

    /// The device. A named GPU that this build cannot use or the machine
    /// does not have is an error saying which.
    pub fn device(self) -> Result<Device, Error> {
        match self {
            Self::Cpu => Ok(Device::Cpu),
            Self::Auto => {
                Ok(gpu().filter(|g| gpu_memory(g).is_none_or(|(free, _)| free >= AUTO_MIN_FREE)).unwrap_or(Device::Cpu))
            }
            Self::Cuda(ordinal) => {
                if !cfg!(feature = "cuda") {
                    return Err(Error::Unsupported(
                        "this build has no CUDA support: build it with `--features cuda` (docs/design/stt.md)".into(),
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

impl FromStr for DeviceChoice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s).ok_or_else(|| format!("unknown device {s:?}: use cpu, auto, cuda, cuda:N, metal or gpu"))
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

/// `device` in a few words: `CPU`, `CUDA GPU 0`, `Metal GPU 0`.
pub fn describe(device: &Device) -> String {
    match device.location() {
        candle_core::DeviceLocation::Cpu => "CPU".into(),
        candle_core::DeviceLocation::Cuda { gpu_id } => format!("CUDA GPU {gpu_id}"),
        candle_core::DeviceLocation::Metal { gpu_id } => format!("Metal GPU {gpu_id}"),
    }
}

/// The precision a model runs in on `device` when the caller does not
/// choose: f32 on the CPU; f16 on a GPU, the precision Whisper's own
/// checkpoints are published in (large-v3-turbo is stored in f16), at half
/// the memory. On the RTX 5070 Laptop f16 gave the CPU's CERs and turbo's
/// f32 tokens on every clip (stt.md, "Devices and precision"); kotoba
/// (stored in bf16) was not measured there.
pub fn default_dtype(device: &Device) -> DType {
    if device.is_cpu() { DType::F32 } else { DType::F16 }
}

/// `f32`, `f16` or `bf16`.
pub fn parse_dtype(s: &str) -> Option<DType> {
    match s.trim().to_ascii_lowercase().as_str() {
        "f32" | "float32" => Some(DType::F32),
        "f16" | "float16" | "half" => Some(DType::F16),
        "bf16" | "bfloat16" => Some(DType::BF16),
        _ => None,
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
        for bad in ["", "tpu", "cuda:x", "cpu:1"] {
            assert_eq!(DeviceChoice::parse(bad), None, "{bad}");
        }
        assert_eq!(DeviceChoice::default(), DeviceChoice::Cpu);
        assert!(DeviceChoice::Cpu.device().unwrap().is_cpu());
        assert_eq!(default_dtype(&Device::Cpu), DType::F32);
        assert_eq!(parse_dtype("BF16"), Some(DType::BF16));
        if !cfg!(feature = "cuda") {
            assert!(DeviceChoice::Cuda(0).device().unwrap_err().to_string().contains("--features cuda"));
        }
    }
}
