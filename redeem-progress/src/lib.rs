use indicatif::ProgressStyle;
use std::sync::atomic::{AtomicBool, Ordering};

pub use indicatif::ProgressBar;

static ENABLED: AtomicBool = AtomicBool::new(true);

pub fn set_enabled(enabled: bool) {
    ENABLED.store(enabled, Ordering::Relaxed);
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
    progress
}

pub fn spinner(msg: &str) -> ProgressBar {
    if !ENABLED.load(Ordering::Relaxed) {
        return ProgressBar::hidden();
    }
    let progress = ProgressBar::new_spinner();
    progress.set_style(style());
    progress.set_message(msg.to_owned());
    progress.enable_steady_tick(std::time::Duration::from_millis(100));
    progress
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
