use anyhow::Result;
use csv::{Reader, StringRecord};
use std::collections::HashMap;
use std::io::Read;

use crate::headers::find_header;

pub fn parse_ms2_matrix(raw: &str) -> Option<Vec<Vec<f32>>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.starts_with('[') {
        if let Ok(matrix) = serde_json::from_str::<Vec<Vec<f32>>>(trimmed) {
            return Some(matrix);
        }
    }
    let row_sep = if trimmed.contains('|') {
        '|'
    } else if trimmed.contains(';') {
        ';'
    } else {
        '|'
    };
    let matrix: Vec<Vec<f32>> = trimmed
        .split(row_sep)
        .filter_map(|row| {
            let values: Vec<f32> = row
                .split([',', ' ', '\t'])
                .filter(|s| !s.trim().is_empty())
                .filter_map(|s| s.trim().parse().ok())
                .collect();
            (!values.is_empty()).then_some(values)
        })
        .collect();
    (!matrix.is_empty()).then_some(matrix)
}

#[derive(Debug, Clone, PartialEq)]
pub struct TransitionPrecursor {
    pub modified_sequence: String,
    pub charge: i32,
    pub precursor_mass: Option<f32>,
    pub nce: Option<i32>,
    pub instrument: Option<String>,
    pub retention_time: Option<f32>,
    pub ion_mobility: Option<f32>,
    pub ccs: Option<f32>,
    pub ms2: Vec<Vec<f32>>,
}

fn field<'a>(
    record: &'a StringRecord,
    headers: &StringRecord,
    aliases: &[&str],
) -> Option<&'a str> {
    find_header(headers, aliases).and_then(|i| record.get(i))
}

pub fn has_ms2_transition_columns(headers: &StringRecord) -> bool {
    find_header(
        headers,
        &[
            "modifiedpeptide",
            "fullpeptidename",
            "modified_sequence",
            "sequence",
            "peptide_sequence",
            "peptide",
        ],
    )
    .is_some()
        && find_header(headers, &["precursorcharge", "precursor_charge", "charge"]).is_some()
        && find_header(headers, &["fragmenttype", "fragment_type"]).is_some()
        && find_header(
            headers,
            &[
                "fragmentseriesnumber",
                "fragment_series_number",
                "series_number",
            ],
        )
        .is_some()
        && find_header(headers, &["libraryintensity", "intensity"]).is_some()
}

pub fn read_ms2_transition_records<R: Read>(
    rdr: &mut Reader<R>,
    headers: &StringRecord,
    nce: Option<i32>,
    instrument: Option<String>,
) -> Result<Vec<TransitionPrecursor>> {
    let mut map: HashMap<(String, i32), TransitionPrecursor> = HashMap::new();
    for result in rdr.records() {
        let record = result?;
        let sequence = field(
            &record,
            headers,
            &[
                "modifiedpeptide",
                "fullpeptidename",
                "modified_sequence",
                "sequence",
                "peptide_sequence",
                "peptide",
            ],
        )
        .unwrap_or("")
        .to_string();
        if sequence.is_empty() {
            continue;
        }
        let charge = field(
            &record,
            headers,
            &[
                "precursorcharge",
                "precursor_charge",
                "precursor charge",
                "charge",
            ],
        )
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
        if charge == 0 {
            continue;
        }
        let fragment_type = field(&record, headers, &["fragmenttype", "fragment_type"])
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let series = field(
            &record,
            headers,
            &[
                "fragmentseriesnumber",
                "fragment_series_number",
                "series_number",
            ],
        )
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(0);
        if series <= 0 {
            continue;
        }
        let product_charge = field(
            &record,
            headers,
            &["productcharge", "product_charge", "fragment_charge"],
        )
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
        let intensity = field(&record, headers, &["libraryintensity", "intensity"])
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.0);
        let precursor_mass = field(
            &record,
            headers,
            &[
                "precursor_mass",
                "precursor mass",
                "precursormz",
                "precursor_mz",
                "precursor mz",
            ],
        )
        .and_then(|s| s.parse().ok());
        let retention_time = field(
            &record,
            headers,
            &[
                "normalizedretentiontime",
                "retention_time",
                "retention time",
                "irt",
                "rt",
            ],
        )
        .and_then(|s| s.parse().ok());
        let ion_mobility = field(
            &record,
            headers,
            &["precursorionmobility", "ion_mobility", "ion mobility", "im"],
        )
        .and_then(|s| s.parse().ok());
        let ccs = field(&record, headers, &["ccs"]).and_then(|s| s.parse().ok());
        let row_n = sequence
            .chars()
            .filter(|c| c.is_ascii_alphabetic())
            .count()
            .saturating_sub(1);
        let entry = map
            .entry((sequence.clone(), charge))
            .or_insert_with(|| TransitionPrecursor {
                modified_sequence: sequence.clone(),
                charge,
                precursor_mass,
                nce: nce.or_else(|| {
                    field(&record, headers, &["collisionenergy", "nce"])
                        .and_then(|s| s.parse().ok())
                }),
                instrument: instrument
                    .clone()
                    .or_else(|| field(&record, headers, &["instrument"]).map(str::to_owned)),
                retention_time,
                ion_mobility,
                ccs,
                ms2: vec![vec![0.0; 8]; row_n],
            });
        let col = match (fragment_type.as_str(), product_charge) {
            ("b", 1) => 0,
            ("b", 2) => 1,
            ("y", 1) => 2,
            ("y", 2) => 3,
            _ => continue,
        };
        let row = (series - 1) as usize;
        if row < entry.ms2.len() {
            entry.ms2[row][col] = intensity;
        }
    }
    Ok(map.into_values().collect())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reads_transition_table() {
        let text = "ModifiedPeptide\tPrecursorCharge\tFragmentType\tFragmentSeriesNumber\tProductCharge\tLibraryIntensity\nPEP[+1]TIDE\t2\tb\t1\t1\t0.5\nPEP[+1]TIDE\t2\ty\t2\t1\t0.8\n";
        let mut rdr = csv::ReaderBuilder::new()
            .delimiter(b'\t')
            .from_reader(text.as_bytes());
        let headers = rdr.headers().unwrap().clone();
        let rows = read_ms2_transition_records(&mut rdr, &headers, None, None).unwrap();
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].ms2[0][0], 0.5);
        assert_eq!(rows[0].ms2[1][2], 0.8);
    }
}
