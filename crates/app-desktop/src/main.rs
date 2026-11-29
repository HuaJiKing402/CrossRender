//! 桌面入口：只做三件事——起日志、读配置、把事件循环交给 `app`。
//!
//! 代码分布：`boot.rs` 管环境与装载，`app.rs` 管窗口与一帧，`ui/` 管诊断面板。

mod app;
mod boot;
mod ui;

use anyhow::Result;

fn main() -> Result<()> {
    env_logger::init();
    app::run(boot::AppConfig::from_env())
}
