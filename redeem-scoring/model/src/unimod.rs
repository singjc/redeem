use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::OnceLock;

#[derive(Debug, Clone, PartialEq)]
pub struct UnimodMod {
    pub accession: String,
    pub name: String,
    pub mono_mass: f64,
    pub sites: Vec<String>,
    pub specificities: Vec<Specificity>,
    pub isotopic_label: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum SitePosition {
    Anywhere,
    AnyNTerm,
    AnyCTerm,
    ProteinNTerm,
    ProteinCTerm,
}

impl SitePosition {
    fn parse(text: &str) -> Self {
        match text {
            "Any N-term" => SitePosition::AnyNTerm,
            "Any C-term" => SitePosition::AnyCTerm,
            "Protein N-term" => SitePosition::ProteinNTerm,
            "Protein C-term" => SitePosition::ProteinCTerm,
            _ => SitePosition::Anywhere,
        }
    }

    pub fn needs_n_terminus(self) -> bool {
        matches!(self, SitePosition::AnyNTerm | SitePosition::ProteinNTerm)
    }

    pub fn needs_c_terminus(self) -> bool {
        matches!(self, SitePosition::AnyCTerm | SitePosition::ProteinCTerm)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Specificity {
    pub site: String,
    pub position: SitePosition,
    pub hidden: bool,
}

#[derive(thiserror::Error, Debug, PartialEq)]
pub enum UnimodResolveError {
    #[error("unknown Unimod accession {token:?}")]
    UnknownUnimodAccession { token: String },
    #[error("ambiguous modification name {token:?} (matches {accessions:?})")]
    AmbiguousModName {
        token: String,
        accessions: Vec<String>,
    },
}

/// Composition units that Unimod's `delta_composition` uses besides chemical elements (monosaccharides,
/// a methyl, an acetyl, a sulfate), with the elements each stands for. They are Unimod's own definitions;
/// the test `every_bundled_composition_reproduces_its_mass` fails for a wrong one, because the units
/// appear in hundreds of terms.
const COMPOSITION_UNITS: [(&str, &[(&str, i32)]); 13] = [
    ("Hex", &[("C", 6), ("H", 10), ("O", 5)]),
    ("HexNAc", &[("C", 8), ("H", 13), ("N", 1), ("O", 5)]),
    ("dHex", &[("C", 6), ("H", 10), ("O", 4)]),
    ("NeuAc", &[("C", 11), ("H", 17), ("N", 1), ("O", 8)]),
    ("NeuGc", &[("C", 11), ("H", 17), ("N", 1), ("O", 9)]),
    ("Pent", &[("C", 5), ("H", 8), ("O", 4)]),
    ("HexA", &[("C", 6), ("H", 8), ("O", 6)]),
    ("HexN", &[("C", 6), ("H", 11), ("N", 1), ("O", 4)]),
    ("Hep", &[("C", 7), ("H", 12), ("O", 6)]),
    ("Kdn", &[("C", 9), ("H", 14), ("O", 8)]),
    ("Me", &[("C", 1), ("H", 2)]),
    ("Ac", &[("C", 2), ("H", 2), ("O", 1)]),
    ("Sulf", &[("S", 1), ("O", 3)]),
];

/// Atom symbols of `delta_composition`: the elements and the labelled isotopes (`13C`, `15N`, `2H`,
/// `18O`) that Unimod writes as separate symbols.
const COMPOSITION_ATOMS: [&str; 34] = [
    "H", "C", "N", "O", "S", "P", "13C", "15N", "2H", "18O", "Na", "K", "Se", "Br", "Cl", "I", "F",
    "Fe", "Mo", "Cu", "B", "Hg", "As", "Li", "Ca", "Ni", "Zn", "Ag", "Mg", "Al", "Au", "Pt", "Co",
    "Mn",
];

#[derive(thiserror::Error, Debug, PartialEq, Eq)]
pub enum CompositionError {
    #[error("unknown atom or composition unit {symbol:?} in {text:?}")]
    UnknownSymbol { symbol: String, text: String },
    #[error("bad count in composition token {token:?}")]
    BadCount { token: String },
}

/// The atoms a modification adds (positive counts) or removes (negative), as Unimod's
/// `delta_composition` gives them with the composition units expanded. Symbols are sorted and zero
/// counts are absent.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Composition {
    counts: BTreeMap<String, i32>,
}

impl Composition {
    /// Parse a `delta_composition` value such as `H(-1) 2H(3) C(2) O` or `Hex HexNAc(2)`.
    pub fn parse(text: &str) -> Result<Self, CompositionError> {
        let mut counts: BTreeMap<String, i32> = BTreeMap::new();
        for token in text.split_whitespace() {
            let (symbol, count) = match token.split_once('(') {
                Some((symbol, rest)) => {
                    let count = rest
                        .strip_suffix(')')
                        .and_then(|n| n.parse::<i32>().ok())
                        .ok_or_else(|| CompositionError::BadCount {
                            token: token.to_string(),
                        })?;
                    (symbol, count)
                }
                None => (token, 1),
            };
            if let Some((_, atoms)) = COMPOSITION_UNITS.iter().find(|(unit, _)| *unit == symbol) {
                for (atom, n) in *atoms {
                    *counts.entry((*atom).to_string()).or_insert(0) += n * count;
                }
            } else if COMPOSITION_ATOMS.contains(&symbol) {
                *counts.entry(symbol.to_string()).or_insert(0) += count;
            } else {
                return Err(CompositionError::UnknownSymbol {
                    symbol: symbol.to_string(),
                    text: text.to_string(),
                });
            }
        }
        counts.retain(|_, n| *n != 0);
        Ok(Composition { counts })
    }

    /// The count of one atom symbol (`C`, `13C`, `2H`, ...); 0 when the modification has none.
    pub fn count(&self, symbol: &str) -> i32 {
        self.counts.get(symbol).copied().unwrap_or(0)
    }

    /// The atoms with their counts, sorted by symbol.
    pub fn iter(&self) -> impl Iterator<Item = (&str, i32)> {
        self.counts.iter().map(|(s, n)| (s.as_str(), *n))
    }

    /// Monoisotopic mass of the composition, or `None` when it has an atom without a constant in
    /// [`crate::mass`] (the metals and halogens of a few dozen terms).
    pub fn mono_mass(&self) -> Option<f64> {
        use crate::mass;
        let mut total = 0.0;
        for (symbol, n) in self.iter() {
            let atom = match symbol {
                "H" => mass::H,
                "2H" => mass::H2,
                "C" => mass::C,
                "13C" => mass::C13,
                "N" => mass::N,
                "15N" => mass::N15,
                "O" => mass::O,
                "18O" => mass::O18,
                "S" => mass::S,
                "P" => mass::P,
                _ => return None,
            };
            total += atom * f64::from(n);
        }
        Some(total)
    }
}

#[derive(Debug, Default)]
pub struct UnimodDb {
    by_accession: HashMap<String, UnimodMod>,
    by_name: HashMap<String, Vec<String>>,
    aliases: Vec<(String, String)>,
    compositions: HashMap<String, Composition>,
}

impl UnimodDb {
    pub fn parse_obo(text: &str) -> Self {
        let mut db = UnimodDb::default();

        let mut in_term = false;
        let mut cur_id: Option<String> = None;
        let mut cur_name: Option<String> = None;
        let mut cur_mass: Option<f64> = None;
        let mut cur_sites: Vec<String> = Vec::new();
        let mut cur_specs: HashMap<String, SpecFields> = HashMap::new();
        let mut cur_comp: Option<Composition> = None;

        let commit = |db: &mut UnimodDb,
                      id: &mut Option<String>,
                      name: &mut Option<String>,
                      mass: &mut Option<f64>,
                      sites: &mut Vec<String>,
                      specs: &mut HashMap<String, SpecFields>,
                      comp: &mut Option<Composition>| {
            let isotopic_label = !specs.is_empty()
                && specs
                    .values()
                    .all(|f| f.classification.as_deref() == Some("Isotopic label"));
            let mut specificities: Vec<Specificity> = specs
                .drain()
                .filter_map(|(_, f)| {
                    Some(Specificity {
                        site: f.site?,
                        position: f
                            .position
                            .as_deref()
                            .map_or(SitePosition::Anywhere, SitePosition::parse),
                        hidden: f.hidden.unwrap_or(true),
                    })
                })
                .collect();
            specificities.sort();
            specificities.dedup();
            if let (Some(id_v), Some(name_v), Some(mass_v)) = (id.take(), name.take(), mass.take())
            {
                let entry = UnimodMod {
                    accession: id_v.clone(),
                    name: name_v.clone(),
                    mono_mass: mass_v,
                    sites: std::mem::take(sites),
                    specificities,
                    isotopic_label,
                };
                db.by_name
                    .entry(name_v.to_ascii_lowercase())
                    .or_default()
                    .push(id_v.clone());
                if let Some(c) = comp.take() {
                    db.compositions.insert(id_v.clone(), c);
                }
                db.by_accession.insert(id_v, entry);
            } else {
                sites.clear();
                *comp = None;
            }
        };

        for raw in text.lines() {
            let line = raw.trim();
            if line == "[Term]" {
                commit(
                    &mut db,
                    &mut cur_id,
                    &mut cur_name,
                    &mut cur_mass,
                    &mut cur_sites,
                    &mut cur_specs,
                    &mut cur_comp,
                );
                in_term = true;
                continue;
            }
            if line.starts_with('[') && line.ends_with(']') {
                commit(
                    &mut db,
                    &mut cur_id,
                    &mut cur_name,
                    &mut cur_mass,
                    &mut cur_sites,
                    &mut cur_specs,
                    &mut cur_comp,
                );
                in_term = false;
                continue;
            }
            if !in_term {
                continue;
            }

            if let Some(rest) = line.strip_prefix("id:") {
                let id = rest.trim();
                if id.starts_with("UNIMOD:") {
                    cur_id = Some(id.to_string());
                }
            } else if let Some(rest) = line.strip_prefix("name:") {
                cur_name = Some(rest.trim().to_string());
            } else if let Some(rest) = line.strip_prefix("xref:") {
                let rest = rest.trim();
                if let Some(val) = rest.strip_prefix("delta_mono_mass") {
                    if let Some(v) = parse_quoted_f64(val) {
                        cur_mass = Some(v);
                    }
                } else if let Some(val) = rest.strip_prefix("delta_composition") {
                    cur_comp = parse_quoted_str(val).and_then(|t| Composition::parse(t).ok());
                } else if let Some(site) = parse_spec_site(rest) {
                    if let Some(idx) = spec_index(rest) {
                        cur_specs.entry(idx).or_default().site = Some(site.clone());
                    }
                    if !cur_sites.contains(&site) {
                        cur_sites.push(site);
                    }
                } else if let Some((idx, hidden)) = parse_spec_hidden(rest) {
                    cur_specs.entry(idx).or_default().hidden = Some(hidden);
                } else if let Some((idx, class)) = parse_spec_value(rest, "_classification") {
                    cur_specs.entry(idx).or_default().classification = Some(class);
                } else if let Some((idx, position)) = parse_spec_value(rest, "_position") {
                    cur_specs.entry(idx).or_default().position = Some(position);
                }
            }
        }
        commit(
            &mut db,
            &mut cur_id,
            &mut cur_name,
            &mut cur_mass,
            &mut cur_sites,
            &mut cur_specs,
            &mut cur_comp,
        );

        db
    }

    pub fn resolve(&self, token: &str) -> Result<Option<&UnimodMod>, UnimodResolveError> {
        let t = token.trim();
        if let Some(num) = t
            .get(..7)
            .filter(|p| p.eq_ignore_ascii_case("UNIMOD:"))
            .map(|_| &t[7..])
        {
            let key = format!("UNIMOD:{}", num.trim());
            return match self.by_accession.get(&key) {
                Some(m) => Ok(Some(m)),
                None => Err(UnimodResolveError::UnknownUnimodAccession {
                    token: token.to_string(),
                }),
            };
        }

        match self.by_name.get(&t.to_ascii_lowercase()) {
            None => Ok(None),
            Some(accs) if accs.len() == 1 => Ok(self.by_accession.get(&accs[0])),
            Some(accs) => Err(UnimodResolveError::AmbiguousModName {
                token: token.to_string(),
                accessions: accs.clone(),
            }),
        }
    }

    pub fn with_aliases(mut self, text: &str) -> Self {
        for line in text.lines() {
            let line = line.split('#').next().unwrap_or("").trim();
            let Some((alias, accession)) = line.split_once('\t') else {
                continue;
            };
            let (alias, accession) = (alias.trim(), accession.trim());
            if !alias.is_empty() && self.by_accession.contains_key(accession) {
                self.aliases.push((alias.to_string(), accession.to_string()));
            }
        }
        self
    }

    pub fn resolve_alias(&self, token: &str) -> Option<&UnimodMod> {
        let t = token.trim();
        self.aliases
            .iter()
            .find(|(alias, _)| alias.eq_ignore_ascii_case(t))
            .and_then(|(_, accession)| self.by_accession.get(accession))
    }

    pub fn mods(&self) -> impl Iterator<Item = &UnimodMod> {
        self.by_accession.values()
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.by_accession
            .values()
            .map(|m| m.name.as_str())
            .chain(self.aliases.iter().map(|(a, _)| a.as_str()))
    }

    pub fn by_accession(&self, accession: &str) -> Option<&UnimodMod> {
        self.by_accession.get(accession.trim())
    }

    /// The composition of a term, from Unimod's `delta_composition`; `None` for a term without one or
    /// with a symbol this parser does not know.
    pub fn composition(&self, accession: &str) -> Option<&Composition> {
        self.compositions.get(accession)
    }

    pub fn len(&self) -> usize {
        self.by_accession.len()
    }

    pub fn is_empty(&self) -> bool {
        self.by_accession.is_empty()
    }
}

fn parse_quoted_str(s: &str) -> Option<&str> {
    let start = s.find('"')? + 1;
    let end = s[start..].find('"')? + start;
    Some(s[start..end].trim())
}

fn parse_quoted_f64(s: &str) -> Option<f64> {
    parse_quoted_str(s)?.parse().ok()
}

#[derive(Default)]
struct SpecFields {
    site: Option<String>,
    hidden: Option<bool>,
    classification: Option<String>,
    position: Option<String>,
}

fn parse_spec_value(s: &str, field: &str) -> Option<(String, String)> {
    let idx = spec_index(s)?;
    let rest = s.strip_prefix("spec_")?;
    let val = rest[idx.len()..].strip_prefix(field)?;
    let start = val.find('"')? + 1;
    let end = val[start..].find('"')? + start;
    Some((idx, val[start..end].trim().to_string()))
}

fn spec_index(s: &str) -> Option<String> {
    let rest = s.strip_prefix("spec_")?;
    let underscore = rest.find('_')?;
    Some(rest[..underscore].to_string())
}

fn parse_spec_hidden(s: &str) -> Option<(String, bool)> {
    parse_spec_value(s, "_hidden").map(|(idx, v)| (idx, v == "1"))
}

fn parse_spec_site(s: &str) -> Option<String> {
    let rest = s.strip_prefix("spec_")?;
    let underscore = rest.find('_')?;
    let tail = &rest[underscore..];
    let val = tail.strip_prefix("_site")?;
    let start = val.find('"')? + 1;
    let end = val[start..].find('"')? + start;
    let site = val[start..end].trim();
    if site.is_empty() {
        None
    } else {
        Some(site.to_string())
    }
}

pub(crate) fn bundled_path(file: &str) -> PathBuf {
    let mut roots: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            roots.push(dir.join("resources"));
        }
    }
    roots.push(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../resources"));

    for root in &roots {
        let p = root.join(file);
        if p.exists() {
            return p;
        }
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../resources")
        .join(file)
}

pub fn bundled() -> &'static UnimodDb {
    static DB: OnceLock<UnimodDb> = OnceLock::new();
    DB.get_or_init(|| {
        let db = match std::fs::read_to_string(bundled_path("unimod.obo")) {
            Ok(text) => UnimodDb::parse_obo(&text),
            Err(_) => UnimodDb::default(),
        };
        match std::fs::read_to_string(bundled_path("unimod_aliases.tsv")) {
            Ok(text) => db.with_aliases(&text),
            Err(_) => db,
        }
    })
}

pub fn resolve(token: &str) -> Result<Option<&'static UnimodMod>, UnimodResolveError> {
    bundled().resolve(token)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = r#"
format-version: 1.2

[Term]
id: UNIMOD:35
name: Oxidation
xref: delta_mono_mass "15.994915"
xref: delta_composition "O"
xref: spec_1_site "M"
xref: spec_1_position "Anywhere"
xref: spec_2_site "C"

[Term]
id: UNIMOD:4
name: Carbamidomethyl
xref: delta_mono_mass "57.021464"
xref: spec_1_site "C"

[Term]
id: UNIMOD:9999
name: NoMass
xref: delta_composition "X"
"#;

    fn db() -> UnimodDb {
        UnimodDb::parse_obo(SAMPLE)
    }

    #[test]
    fn parses_accession_and_name() {
        let db = db();
        let ox = db.resolve("UNIMOD:35").unwrap().unwrap();
        assert_eq!(ox.name, "Oxidation");
        assert!((ox.mono_mass - 15.994915).abs() < 1e-9);
        assert_eq!(ox.sites, vec!["M".to_string(), "C".to_string()]);
    }

    #[test]
    fn resolves_bare_name_case_insensitive() {
        let db = db();
        let m = db.resolve("oxidation").unwrap().unwrap();
        assert_eq!(m.accession, "UNIMOD:35");
        let m2 = db.resolve("CARBAMIDOMETHYL").unwrap().unwrap();
        assert_eq!(m2.accession, "UNIMOD:4");
    }

    #[test]
    fn unknown_accession_is_error() {
        let db = db();
        assert_eq!(
            db.resolve("UNIMOD:123456"),
            Err(UnimodResolveError::UnknownUnimodAccession {
                token: "UNIMOD:123456".to_string()
            })
        );
    }

    #[test]
    fn unknown_name_is_none() {
        let db = db();
        assert_eq!(db.resolve("Frobnicate"), Ok(None));
    }

    #[test]
    fn term_without_mass_is_skipped() {
        let db = db();
        assert!(db.resolve("UNIMOD:9999").is_err());
        assert_eq!(db.resolve("NoMass"), Ok(None));
    }

    #[test]
    fn ambiguous_name_errors() {
        let dup = r#"
[Term]
id: UNIMOD:1
name: Dup
xref: delta_mono_mass "1.0"

[Term]
id: UNIMOD:2
name: dup
xref: delta_mono_mass "2.0"
"#;
        let db = UnimodDb::parse_obo(dup);
        match db.resolve("Dup") {
            Err(UnimodResolveError::AmbiguousModName { accessions, .. }) => {
                assert_eq!(accessions.len(), 2);
            }
            other => panic!("expected ambiguous, got {other:?}"),
        }
    }

    #[test]
    fn bundled_obo_resolves_curated_set() {
        let curated: &[(&str, &str, f64)] = &[
            ("UNIMOD:4", "Carbamidomethyl", 57.021464),
            ("UNIMOD:35", "Oxidation", 15.994915),
            ("UNIMOD:21", "Phospho", 79.966331),
            ("UNIMOD:1", "Acetyl", 42.010565),
            ("UNIMOD:737", "TMT6plex", 229.162932),
            ("UNIMOD:214", "iTRAQ4plex", 144.102063),
            ("UNIMOD:730", "iTRAQ8plex", 304.205360),
            ("UNIMOD:7", "Deamidated", 0.984016),
            ("UNIMOD:121", "GG", 114.042927),
        ];
        let db = bundled();
        assert!(!db.is_empty(), "bundled OBO did not parse");
        for (acc, name, mass) in curated {
            let by_acc = db.resolve(acc).unwrap().unwrap_or_else(|| {
                panic!("accession {acc} did not resolve");
            });
            assert_eq!(&by_acc.name, name, "name mismatch for {acc}");
            assert!(
                (by_acc.mono_mass - mass).abs() < 1e-5,
                "mass mismatch for {acc}: obo={}, ref={}",
                by_acc.mono_mass,
                mass
            );
            let by_name = db.resolve(name).unwrap().unwrap();
            assert_eq!(by_name.accession, *acc, "name {name} resolved elsewhere");
        }
    }
    #[test]
    fn composition_expands_units_and_keeps_isotopes() {
        let c = Composition::parse("H(-1) 2H(3) C(2) O").unwrap();
        assert_eq!(c.count("H"), -1);
        assert_eq!(c.count("2H"), 3);
        assert_eq!(c.count("C"), 2);
        assert_eq!(c.count("O"), 1);
        assert_eq!(c.count("N"), 0);
        // Hex = C6 H10 O5 and HexNAc = C8 H13 N O5, so Hex HexNAc(2) = C22 H36 N2 O15
        let g = Composition::parse("Hex HexNAc(2)").unwrap();
        let atoms: Vec<_> = g.iter().collect();
        assert_eq!(atoms, vec![("C", 22), ("H", 36), ("N", 2), ("O", 15)]);
        // a count that cancels leaves no entry
        assert_eq!(Composition::parse("H(2) H(-2) O").unwrap().iter().count(), 1);
        assert_eq!(Composition::parse("").unwrap(), Composition::default());
    }

    #[test]
    fn composition_mass_uses_the_central_constants() {
        let oxidation = Composition::parse("O").unwrap();
        assert_eq!(oxidation.mono_mass(), Some(crate::mass::O));
        let gg = Composition::parse("H(6) C(4) N(2) O(2)").unwrap();
        assert!((gg.mono_mass().unwrap() - 114.042927).abs() < 1e-5);
        // an atom without a constant in `mass` gives no mass
        assert_eq!(Composition::parse("H(-1) Na").unwrap().mono_mass(), None);
    }

    #[test]
    fn composition_errors_name_the_token() {
        assert!(matches!(
            Composition::parse("C(2) Xx"),
            Err(CompositionError::UnknownSymbol { symbol, .. }) if symbol == "Xx"
        ));
        assert!(matches!(
            Composition::parse("C(two)"),
            Err(CompositionError::BadCount { .. })
        ));
        assert!(matches!(
            Composition::parse("C(2"),
            Err(CompositionError::BadCount { .. })
        ));
    }

    #[test]
    fn composition_is_read_from_the_obo() {
        let db = UnimodDb::parse_obo(SAMPLE);
        let ox = db.composition("UNIMOD:35").unwrap();
        assert_eq!(ox.iter().collect::<Vec<_>>(), vec![("O", 1)]);
        assert!(db.composition("UNIMOD:9999999").is_none());
    }

    /// Every term of the bundled Unimod has a composition that this parser reads, and wherever the
    /// atoms have a constant in `mass` the composition reproduces `delta_mono_mass`. The composition units
    /// appear in hundreds of terms, so a wrong unit definition fails here on many terms at once.
    #[test]
    fn every_bundled_composition_reproduces_its_mass() {
        let db = bundled();
        assert!(!db.is_empty(), "bundled OBO did not parse");
        let (mut checked, mut no_constant) = (0usize, 0usize);
        for m in db.mods() {
            let c = db
                .composition(&m.accession)
                .unwrap_or_else(|| panic!("{} {} has no composition", m.accession, m.name));
            match c.mono_mass() {
                Some(mass) => {
                    checked += 1;
                    assert!(
                        (mass - m.mono_mass).abs() < 1e-5,
                        "{} {}: composition {mass} vs delta_mono_mass {}",
                        m.accession,
                        m.name,
                        m.mono_mass
                    );
                }
                None => no_constant += 1,
            }
        }
        assert!(checked > 1400, "only {checked} terms checked");
        assert!(no_constant < 100, "{no_constant} terms have an atom without a constant");
    }
}
