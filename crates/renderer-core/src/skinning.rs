//! 骨骼蒙皮：姿态与矩阵计算已下沉到 `cross-types`，这里 re-export 保持路径稳定。

pub use cross_types::skinning::*;
