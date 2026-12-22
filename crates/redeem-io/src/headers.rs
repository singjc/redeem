use csv::StringRecord;

pub fn find_header(headers: &StringRecord, aliases: &[&str]) -> Option<usize> {
    let normalized: Vec<String> = aliases
        .iter()
        .map(|alias| normalize_header_name(alias))
        .collect();
    headers
        .iter()
        .position(|header| {
            let actual = normalize_header_name(header);
            normalized.iter().any(|alias| actual == *alias)
        })
        .or_else(|| {
            normalized.iter().find_map(|alias| {
                headers
                    .iter()
                    .position(|header| normalize_header_name(header).contains(alias))
            })
        })
}

pub fn normalize_header_name(value: &str) -> String {
    value
        .trim()
        .to_ascii_lowercase()
        .replace(['_', '-', ' '], "")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_matches_win_over_substrings() {
        let headers = StringRecord::from(vec![
            "SpecId", "Label", "ScanNr", "lnrSp", "deltLCn", "FileName",
        ]);
        assert_eq!(find_header(&headers, &["spec_id"]), Some(0));
        assert_eq!(find_header(&headers, &["label"]), Some(1));
        assert_eq!(find_header(&headers, &["scan"]), Some(2));
        assert_eq!(find_header(&headers, &["file"]), Some(5));
        assert_eq!(find_header(&headers, &["lnrsp"]), Some(3));
        assert_eq!(find_header(&headers, &["deltLCn"]), Some(4));
    }
}
