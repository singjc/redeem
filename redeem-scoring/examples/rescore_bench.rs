use redeem_scoring::*;
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let dir = std::env::temp_dir().join("rescore-bench");
    std::fs::create_dir_all(&dir).unwrap();
    let pin = read_pin(
        std::path::Path::new(&a[1]),
        MemLimit {
            bytes: 4 << 30,
            spill_dir: dir,
            sizing: Sizing::Fixed,
        },
    )
    .unwrap();
    let reset = std::env::var("RESET").is_ok();
    let cfg = RescoreConfig {
        selection_fdr: 0.01,
        iterations: a.get(3).map_or(10, |x| x.parse().unwrap()),
        seed: a.get(4).map_or(42, |x| x.parse().unwrap()),
        reset,
    };
    let e = |k: &str, d: f64| std::env::var(k).ok().map_or(d, |v| v.parse().unwrap());
    let t = std::time::Instant::now();
    let s = match a[2].as_str() {
        "lda" => rescore(&pin, &Lda, &cfg),
        "svm" => rescore(
            &pin,
            &Svm {
                opts: MfnOpts::default(),
                cpos: e("CPOS", 1.0),
                cneg: e("CNEG", 1.0),
            },
            &cfg,
        ),
        _ => {
            let d = Gbdt::default();
            let g = Gbdt {
                trees: e("TREES", d.trees as f64) as usize,
                max_leaves: e("LEAVES", d.max_leaves as f64) as usize,
                min_leaf: e("MINLEAF", d.min_leaf as f64) as usize,
                learning_rate: e("LR", d.learning_rate),
                max_depth: e("DEPTH", d.max_depth as f64) as usize,
                ..d
            };
            rescore(&pin, &g, &cfg)
        }
    }
    .unwrap();
    let n = pin
        .meta
        .iter()
        .zip(&s.q)
        .filter(|(m, q)| m.label == 1 && **q <= 0.01)
        .count();
    println!(
        "{} reset={} {:.1}s targets@1%={}",
        a[2],
        reset,
        t.elapsed().as_secs_f64(),
        n
    );
}
