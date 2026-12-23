//! Pseudo-spectrum export for search engines (Sage, andes): MGF and mzML, one MS2 spectrum per
//! deconvoluted precursor, centroided, with the query m/z, charge and RT as the precursor.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::Result;
use base64::{engine::general_purpose::STANDARD, Engine};

/// One deconvoluted precursor: id, m/z, charge, RT (seconds) and its peaks.
pub struct Pseudo<'a> {
    pub id: &'a str,
    pub mz: f64,
    pub charge: i32,
    pub rt: f64,
    pub peaks: Vec<(f32, f32)>,
}

pub fn write_mgf(path: &Path, spectra: &[Pseudo]) -> Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    for (i, s) in spectra.iter().enumerate() {
        writeln!(w, "BEGIN IONS\nTITLE={}\nSCANS={}\nRTINSECONDS={:.3}", s.id, i + 1, s.rt)?;
        writeln!(w, "PEPMASS={:.6}\nCHARGE={}+", s.mz, s.charge)?;
        for (mz, int) in &s.peaks {
            writeln!(w, "{mz:.5} {int:.2}")?;
        }
        writeln!(w, "END IONS")?;
    }
    Ok(w.flush()?)
}

fn cv(w: &mut impl Write, acc: &str, name: &str, value: &str) -> std::io::Result<()> {
    writeln!(w, r#"<cvParam cvRef="MS" accession="{acc}" name="{name}" value="{value}"/>"#)
}

fn xml_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

/// Minimal mzML 1.1 (not indexed): MS2 spectra, 64-bit uncompressed arrays, RT in seconds.
pub fn write_mzml(path: &Path, spectra: &[Pseudo]) -> Result<()> {
    let mut w = BufWriter::new(File::create(path)?);
    writeln!(w, r#"<?xml version="1.0" encoding="utf-8"?>"#)?;
    writeln!(w, r#"<mzML xmlns="http://psi.hupo.org/ms/mzml" version="1.1.0">"#)?;
    writeln!(
        w,
        r#"<cvList count="2"><cv id="MS" fullName="Proteomics Standards Initiative Mass Spectrometry Ontology" URI="https://raw.githubusercontent.com/HUPO-PSI/psi-ms-CV/master/psi-ms.obo"/><cv id="UO" fullName="Unit Ontology" URI="http://ontologies.berkeleybop.org/uo.obo"/></cvList>"#
    )?;
    writeln!(w, r#"<fileDescription><fileContent>"#)?;
    cv(&mut w, "MS:1000580", "MSn spectrum", "")?;
    cv(&mut w, "MS:1000127", "centroid spectrum", "")?;
    writeln!(w, r#"</fileContent></fileDescription>"#)?;
    writeln!(w, r#"<softwareList count="1"><software id="dquartic" version="{}"/></softwareList>"#, env!("CARGO_PKG_VERSION"))?;
    writeln!(w, r#"<instrumentConfigurationList count="1"><instrumentConfiguration id="IC"/></instrumentConfigurationList>"#)?;
    writeln!(
        w,
        r#"<dataProcessingList count="1"><dataProcessing id="dquartic_deconvolution"><processingMethod order="0" softwareRef="dquartic"/></dataProcessing></dataProcessingList>"#
    )?;
    writeln!(w, r#"<run id="dquartic" defaultInstrumentConfigurationRef="IC">"#)?;
    writeln!(w, r#"<spectrumList count="{}" defaultDataProcessingRef="dquartic_deconvolution">"#, spectra.len())?;
    for (i, s) in spectra.iter().enumerate() {
        let n = s.peaks.len();
        writeln!(w, r#"<spectrum index="{i}" id="scan={}" defaultArrayLength="{n}">"#, i + 1)?;
        cv(&mut w, "MS:1000511", "ms level", "2")?;
        cv(&mut w, "MS:1000580", "MSn spectrum", "")?;
        cv(&mut w, "MS:1000127", "centroid spectrum", "")?;
        cv(&mut w, "MS:1000796", "spectrum title", &xml_escape(s.id))?;
        writeln!(w, r#"<scanList count="1"><scan>"#)?;
        writeln!(
            w,
            r#"<cvParam cvRef="MS" accession="MS:1000016" name="scan start time" value="{:.3}" unitCvRef="UO" unitAccession="UO:0000010" unitName="second"/>"#,
            s.rt
        )?;
        writeln!(w, r#"</scan></scanList>"#)?;
        writeln!(w, r#"<precursorList count="1"><precursor><isolationWindow>"#)?;
        cv(&mut w, "MS:1000827", "isolation window target m/z", &format!("{:.6}", s.mz))?;
        writeln!(w, r#"</isolationWindow><selectedIonList count="1"><selectedIon>"#)?;
        cv(&mut w, "MS:1000744", "selected ion m/z", &format!("{:.6}", s.mz))?;
        cv(&mut w, "MS:1000041", "charge state", &s.charge.to_string())?;
        writeln!(w, r#"</selectedIon></selectedIonList><activation>"#)?;
        cv(&mut w, "MS:1000422", "beam-type collision-induced dissociation", "")?;
        writeln!(w, r#"</activation></precursor></precursorList>"#)?;
        writeln!(w, r#"<binaryDataArrayList count="2">"#)?;
        for (acc, name, values) in [
            ("MS:1000514", "m/z array", s.peaks.iter().map(|p| p.0 as f64).collect::<Vec<f64>>()),
            ("MS:1000515", "intensity array", s.peaks.iter().map(|p| p.1 as f64).collect()),
        ] {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
            let data = STANDARD.encode(&bytes);
            writeln!(w, r#"<binaryDataArray encodedLength="{}">"#, data.len())?;
            cv(&mut w, "MS:1000523", "64-bit float", "")?;
            cv(&mut w, "MS:1000576", "no compression", "")?;
            cv(&mut w, acc, name, "")?;
            writeln!(w, "<binary>{data}</binary></binaryDataArray>")?;
        }
        writeln!(w, r#"</binaryDataArrayList></spectrum>"#)?;
    }
    writeln!(w, "</spectrumList></run></mzML>")?;
    Ok(w.flush()?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn writes_mgf_and_mzml() {
        let dir = std::env::temp_dir();
        let spectra = [Pseudo { id: "PEPTIDE/2", mz: 400.5, charge: 2, rt: 61.0, peaks: vec![(175.119, 10.0), (300.2, 5.0)] }];
        write_mgf(&dir.join("dq_test.mgf"), &spectra).unwrap();
        let mgf = std::fs::read_to_string(dir.join("dq_test.mgf")).unwrap();
        assert!(mgf.contains("PEPMASS=400.500000\nCHARGE=2+") && mgf.contains("175.11900 10.00"));
        write_mzml(&dir.join("dq_test.mzML"), &spectra).unwrap();
        let mzml = std::fs::read_to_string(dir.join("dq_test.mzML")).unwrap();
        // 2 peaks x 8 bytes = 16 bytes -> 24 base64 characters per array.
        assert_eq!(mzml.matches(r#"encodedLength="24""#).count(), 2);
        assert!(mzml.contains(r#"value="PEPTIDE/2""#));
    }
}
