use crate::headers::find_header;
use anyhow::{anyhow, Context, Result};
use csv::StringRecord;
use std::collections::{HashMap, HashSet};
use std::path::Path;

#[derive(Debug)]
pub struct PinData {
    pub feature_names: Vec<String>,
    pub features: Vec<f32>,
    pub n_features: usize,
    pub labels: Vec<i32>,
    pub spec_ids: Vec<String>,
    pub scan_nrs: Vec<Option<i32>>,
    pub file_ids: Vec<usize>,
    pub exp_masses: Vec<Option<f32>>,
}
#[derive(Debug, Clone)]
pub struct PinReaderConfig {
    pub label_column: String,
    pub spec_id_column: String,
    pub scan_number_column: Option<String>,
    pub file_id_column: Option<String>,
    pub feature_columns: Option<Vec<String>>,
    pub ignore_columns: Vec<String>,
}
impl Default for PinReaderConfig {
    fn default() -> Self {
        Self {
            label_column: "Label".into(),
            spec_id_column: "SpecId".into(),
            scan_number_column: None,
            file_id_column: None,
            feature_columns: None,
            ignore_columns: [
                "SpecId",
                "Label",
                "ScanNr",
                "Scan",
                "ExpMass",
                "Peptide",
                "Proteins",
                "ProteinId",
                "SpecFile",
                "File",
                "FileName",
                "FileId",
                "FileIdx",
                "d_score",
                "spectrum_q",
            ]
            .into_iter()
            .map(String::from)
            .collect(),
        }
    }
}
pub fn read_pin_tsv<P: AsRef<Path>>(path: P) -> Result<PinData> {
    read_pin_tsv_with_config(path, &PinReaderConfig::default())
}
pub fn read_pin_tsv_with_config<P: AsRef<Path>>(
    path: P,
    config: &PinReaderConfig,
) -> Result<PinData> {
    let mut reader = csv::ReaderBuilder::new()
        .delimiter(b'\t')
        .has_headers(true)
        .flexible(true)
        .from_path(&path)
        .with_context(|| format!("Failed to open PIN file: {}", path.as_ref().display()))?;
    let headers = reader
        .headers()
        .context("Failed to read PIN header row")?
        .clone();
    let label_idx = find_header(&headers, &[&config.label_column])
        .ok_or_else(|| anyhow!("Missing label column"))?;
    let spec_idx = find_header(&headers, &[&config.spec_id_column]);
    let scan_idx = match &config.scan_number_column {
        Some(n) => find_header(&headers, &[n]),
        None => find_header(&headers, &["ScanNr", "ScanNum", "Scan"]),
    };
    let file_idx = match &config.file_id_column {
        Some(n) => find_header(&headers, &[n]),
        None => find_header(
            &headers,
            &[
                "FileId", "FileIdx", "FileName", "File", "SpecFile", "RawFile",
            ],
        ),
    };
    let mass_idx = find_header(&headers, &["ExpMass"]);
    let feature_indices =
        resolve_feature_indices(&headers, config, label_idx, spec_idx, scan_idx, file_idx)?;
    if feature_indices.is_empty() {
        return Err(anyhow!("No feature columns detected in PIN header"));
    }
    let mut features = Vec::new();
    let mut labels = Vec::new();
    let mut spec_ids = Vec::new();
    let mut file_ids = Vec::new();
    let mut scan_nrs = Vec::new();
    let mut exp_masses = Vec::new();
    let mut fmap = HashMap::new();
    for (row_idx, result) in reader.records().enumerate() {
        let record = result?;
        if record
            .get(0)
            .is_some_and(|v| v.eq_ignore_ascii_case("DefaultDirection"))
        {
            continue;
        }
        let Ok(label) = record.get(label_idx).unwrap_or("").trim().parse::<i32>() else {
            continue;
        };
        labels.push(label);
        let (sid, key) = extract_spec_and_file(
            record.get(spec_idx.unwrap_or(usize::MAX)),
            record.get(scan_idx.unwrap_or(usize::MAX)),
            row_idx,
        );
        spec_ids.push(sid);
        let fid = if let Some(i) = file_idx {
            map_file_id(record.get(i).unwrap_or_default().trim(), &mut fmap)
        } else if let Some(k) = key {
            map_file_id(&k, &mut fmap)
        } else {
            0
        };
        file_ids.push(fid);
        scan_nrs.push(
            scan_idx
                .and_then(|i| record.get(i))
                .and_then(|v| v.trim().parse().ok()),
        );
        exp_masses.push(
            mass_idx
                .and_then(|i| record.get(i))
                .and_then(|v| v.trim().parse().ok()),
        );
        for &i in &feature_indices {
            features.push(record.get(i).unwrap_or("").trim().parse().unwrap_or(0.0));
        }
    }
    let feature_names = feature_indices
        .iter()
        .map(|&i| headers[i].to_string())
        .collect();
    Ok(PinData {
        feature_names,
        features,
        n_features: feature_indices.len(),
        labels,
        spec_ids,
        scan_nrs,
        file_ids,
        exp_masses,
    })
}
fn resolve_feature_indices(
    headers: &StringRecord,
    c: &PinReaderConfig,
    label: usize,
    spec: Option<usize>,
    scan: Option<usize>,
    file: Option<usize>,
) -> Result<Vec<usize>> {
    if let Some(names) = &c.feature_columns {
        return names
            .iter()
            .map(|n| {
                find_header(headers, &[n]).ok_or_else(|| anyhow!("Missing feature column {n}"))
            })
            .collect();
    }
    let ignore: HashSet<String> = c
        .ignore_columns
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    Ok(headers
        .iter()
        .enumerate()
        .filter_map(|(i, h)| {
            if i == label
                || Some(i) == spec
                || Some(i) == scan
                || Some(i) == file
                || ignore.contains(&h.to_ascii_lowercase())
            {
                None
            } else {
                Some(i)
            }
        })
        .collect())
}
fn map_file_id(v: &str, map: &mut HashMap<String, usize>) -> usize {
    if v.is_empty() {
        return 0;
    }
    let next = map.len();
    *map.entry(v.to_string()).or_insert(next)
}
fn extract_spec_and_file(
    spec: Option<&str>,
    scan: Option<&str>,
    row: usize,
) -> (String, Option<String>) {
    if let Some(s) = spec {
        let parts: Vec<_> = s.split('_').collect();
        return (s.to_string(), parts.first().map(|x| x.to_string()));
    }
    (format!("row_{row}"), scan.map(str::to_string))
}
