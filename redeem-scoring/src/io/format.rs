//! Number formatting as Percolator writes its result files: C's `%g` and fixed precision, with
//! `nan` and `inf` spelled as the C library spells them.

fn non_finite(v: f64) -> Option<String> {
    if v.is_nan() {
        Some(if v.is_sign_negative() { "-nan" } else { "nan" }.to_string())
    } else if v.is_infinite() {
        Some(if v < 0.0 { "-inf" } else { "inf" }.to_string())
    } else {
        None
    }
}

fn strip_zeros(s: &str) -> &str {
    if s.contains('.') {
        s.trim_end_matches('0').trim_end_matches('.')
    } else {
        s
    }
}

pub fn fmt_g(v: f64, precision: usize) -> String {
    if let Some(s) = non_finite(v) {
        return s;
    }
    let p = precision.max(1);
    if v == 0.0 {
        return if v.is_sign_negative() { "-0" } else { "0" }.to_string();
    }
    let e = format!("{:.*e}", p - 1, v);
    let (mantissa, exp) = e.split_once('e').unwrap_or((e.as_str(), "0"));
    let x: i32 = exp.parse().unwrap_or(0);
    if x < -4 || x >= p as i32 {
        let sign = if x < 0 { '-' } else { '+' };
        format!("{}e{}{:02}", strip_zeros(mantissa), sign, x.unsigned_abs())
    } else {
        let fixed = format!("{:.*}", (p as i32 - 1 - x) as usize, v);
        strip_zeros(&fixed).to_string()
    }
}

pub fn fmt_fixed(v: f64, precision: usize) -> String {
    match non_finite(v) {
        Some(s) => s,
        None => format!("{v:.precision$}"),
    }
}
