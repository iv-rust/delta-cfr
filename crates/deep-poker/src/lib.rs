pub mod cfr;
pub mod deep;
pub mod exploit;
pub mod kuhn;
pub mod leduc;
pub mod shared;

pub use game_core as core;

#[cfg(feature = "cpu")]
pub use backend_cpu::Cpu;
#[cfg(feature = "gpu")]
pub use backend_gpu::{Gpu, GpuDevice, GpuError};
