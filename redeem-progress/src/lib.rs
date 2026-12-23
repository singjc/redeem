use indicatif::{MultiProgress, ProgressStyle};
use indicatif_log_bridge::LogWrapper;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::LazyLock;

pub use indicatif::ProgressBar;

static ENABLED: AtomicBool = AtomicBool::new(true);
static MULTI: LazyLock<MultiProgress> = LazyLock::new(MultiProgress::new);

pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
}

pub fn install_logger<L>(logger: L, max_level: log::LevelFilter) -> Result<(), log::SetLoggerError>
where
    L: log::Log + 'static,
{
    LogWrapper::new(MULTI.clone(), logger).try_init()?;
    log::set_max_level(max_level);
    Ok(())
}

fn style() -> ProgressStyle {
    ProgressStyle::with_template("{prefix:.bold} {bar:40.cyan/blue} {pos}/{len} {msg}")
        .expect("progress bar template is valid")
}

pub fn bar(len: u64, prefix: &str) -> ProgressBar {
    if !ENABLED.load(Ordering::Relaxed) {
        return ProgressBar::hidden();
    }
    let progress = ProgressBar::new(len);
    progress.set_style(style());
    progress.set_prefix(prefix.to_owned());
    MULTI.add(progress)
}

pub fn spinner(msg: &str) -> ProgressBar {
    if !ENABLED.load(Ordering::Relaxed) {
        return ProgressBar::hidden();
    }
    let progress = ProgressBar::new_spinner();
    progress.set_style(style());
    progress.set_message(msg.to_owned());
    progress.enable_steady_tick(std::time::Duration::from_millis(100));
    MULTI.add(progress)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_bars_are_hidden() {
        set_enabled(false);
        assert!(bar(1, "test").is_hidden());
        assert!(spinner("test").is_hidden());
        set_enabled(true);
    }
}
