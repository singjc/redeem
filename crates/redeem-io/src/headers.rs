use csv::StringRecord;

pub fn find_header(headers: &StringRecord, aliases: &[&str]) -> Option<usize> {
    aliases.iter().find_map(|alias| {
        let wanted = normalize_header_name(alias);
        headers.iter().position(|h| normalize_header_name(h) == wanted)
    })
}

pub fn normalize_header_name(value: &str) -> String {
    value.trim().to_ascii_lowercase().replace(['_', '-', ' '], "")
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn aliases_match() {
        let h = StringRecord::from(vec!["SpecId", "scan_nr"]);
        assert_eq!(find_header_idx(&h, "spec_id"), Some(0));
        assert_eq!(find_header_idx(&h, "ScanNr"), Some(1));
    }
}
