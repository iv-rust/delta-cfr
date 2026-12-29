pub mod cfr;
pub mod connect4;
pub mod deep;
pub mod evaluate;
pub mod exploit;
pub mod kuhn;
pub mod leduc;
pub mod shared;
pub mod subgame;

pub use game_core as core;

#[cfg(feature = "cpu")]
pub use backend_cpu::Cpu;
#[cfg(feature = "gpu")]
pub use backend_gpu::{Gpu, GpuDevice, GpuError};
