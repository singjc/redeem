//! Lightweight molecular-graph chemistry used by the peptide foundation model.
//!
//! The foundation chemistry layer models residue-local heavy-atom graphs.
//! High-frequency canonical PTMs can apply explicit local graph transformations,
//! while unknown or unsupported modification/site combinations of the legacy
//! registry retain a pseudo-mass node fallback. Accessions listed by
//! [`unimod_requires_exact_graph`] never fall back: they are represented exactly
//! or rejected. Hydrogens remain implicit to keep graph sizes compact for message
//! passing.

/// Number of raw features emitted for each atom.
pub const ATOM_FEATURE_DIM: usize = 12;

/// Signed elemental-composition delta for a canonical modification.
///
/// Negative counts are required for transformations such as deamidation.  The
/// isotope-specific fields preserve the chemistry of isobaric labels rather
/// than collapsing them into an unexplained mass shift.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ElementalComposition {
    /// Carbon-12 atoms.
    pub carbon: i16,
    /// Carbon-13 atoms.
    pub carbon_13: i16,
    /// Hydrogen-1 atoms.
    pub hydrogen: i16,
    /// Nitrogen-14 atoms.
    pub nitrogen: i16,
    /// Nitrogen-15 atoms.
    pub nitrogen_15: i16,
    /// Oxygen-16 atoms.
    pub oxygen: i16,
    /// Sulfur atoms.
    pub sulfur: i16,
    /// Phosphorus atoms.
    pub phosphorus: i16,
}

/// Monoisotopic masses (Da) used to cross-check registry compositions.
const MONO_C12: f64 = 12.0;
const MONO_C13: f64 = 13.003_354_835_5;
const MONO_H1: f64 = 1.007_825_032_07;
const MONO_N14: f64 = 14.003_074_004_8;
const MONO_N15: f64 = 15.000_108_898_9;
const MONO_O16: f64 = 15.994_914_619_6;
const MONO_S32: f64 = 31.972_071_00;
const MONO_P31: f64 = 30.973_761_63;

impl ElementalComposition {
    /// Monoisotopic mass implied by this signed composition delta.
    pub fn monoisotopic_mass(&self) -> f64 {
        f64::from(self.carbon) * MONO_C12
            + f64::from(self.carbon_13) * MONO_C13
            + f64::from(self.hydrogen) * MONO_H1
            + f64::from(self.nitrogen) * MONO_N14
            + f64::from(self.nitrogen_15) * MONO_N15
            + f64::from(self.oxygen) * MONO_O16
            + f64::from(self.sulfur) * MONO_S32
            + f64::from(self.phosphorus) * MONO_P31
    }
}

/// Coarse attachment scope used when deciding whether a canonical PTM can be
/// represented by an exact local heavy-atom graph transformation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModificationAttachmentSite {
    /// Modification is attached to the residue side chain/backbone atom.
    Residue,
    /// Modification is attached to the peptide N terminus.
    NTerm,
    /// Modification is attached to the peptide C terminus.
    CTerm,
}

/// Canonical PTM transformations for which the current residue-local graph has
/// an explicit heavy-atom topology.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExactGraphModification {
    /// Cysteine S-carbamidomethylation: `S-CH2-C(=O)-NH2`.
    CarbamidomethylCysteine,
    /// Methionine sulfoxide represented by an oxygen attached to sulfur.
    MethionineOxidation,
    /// Asparagine/glutamine deamidation represented by amide N -> O.
    AsparagineGlutamineDeamidation,
    /// Peptide N-terminal acetylation: `N-C(=O)-CH3`.
    NTerminalAcetylation,
    /// Lysine epsilon-amino acetylation: `N-C(=O)-CH3`.
    LysineAcetylation,
    /// UniMod:28 Gln->pyro-Glu on an N-terminal glutamine: the side-chain amide
    /// nitrogen is lost and the side-chain carbonyl carbon closes a five-membered
    /// lactam ring onto the backbone nitrogen.
    PyroGluFromGlutamine,
    /// UniMod:34 on lysine: N6-methyllysine, `NH-CH3`.
    LysineMethylation,
    /// UniMod:36 on lysine: N6,N6-dimethyllysine, `N(CH3)2`.
    LysineDimethylation,
    /// UniMod:37 on lysine: N6,N6,N6-trimethyllysine, quaternary `N+(CH3)3`.
    LysineTrimethylation,
    /// UniMod:34 on aspartate/glutamate: side-chain carboxyl methyl ester,
    /// `C(=O)-O-CH3`.
    CarboxylMethylEster,
    /// UniMod:121 on lysine: ubiquitin Gly-Gly remnant on the epsilon amine,
    /// `N-C(=O)-CH2-NH-C(=O)-CH2-NH2` (isopeptide bond).
    LysineGlyGly,
    /// UniMod:188 Label:13C(6) on K or R: every residue carbon is carbon-13.
    LabelCarbon13Six,
    /// UniMod:259 Label:13C(6)15N(2) on K: every carbon 13C, both nitrogens 15N.
    LabelLysine13C6N15Two,
    /// UniMod:267 Label:13C(6)15N(4) on R: every carbon 13C, all four nitrogens 15N.
    LabelArginine13C6N15Four,
}

/// Accessions that must be represented exactly by a local graph transformation.
///
/// For these ids the featurizer never applies the pseudo-mass fallback:
/// unsupported or chemically ambiguous residue/site combinations are rejected
/// with an error instead. Legacy registry ids (1, 4, 7, 21, 35, 737, 2016) keep
/// their historical exact-or-pseudo behavior byte for byte.
pub fn unimod_requires_exact_graph(unimod_id: u32) -> bool {
    matches!(unimod_id, 28 | 34 | 36 | 37 | 121 | 188 | 259 | 267)
}

/// Whether an exact transformation only relabels isotopes of residue atoms.
fn is_isotope_label(modification: ExactGraphModification) -> bool {
    matches!(
        modification,
        ExactGraphModification::LabelCarbon13Six
            | ExactGraphModification::LabelLysine13C6N15Two
            | ExactGraphModification::LabelArginine13C6N15Four
    )
}

/// Resolve whether a canonical UniMod annotation can be represented exactly by
/// the current local heavy-atom graph.
///
/// Unsupported sites deliberately return `None` so callers retain the generic
/// pseudo-mass fallback rather than inventing chemistry.
pub fn exact_graph_modification(
    unimod_id: u32,
    residue: char,
    site: ModificationAttachmentSite,
) -> Option<ExactGraphModification> {
    match (unimod_id, residue, site) {
        (4, 'C', ModificationAttachmentSite::Residue) => {
            Some(ExactGraphModification::CarbamidomethylCysteine)
        }
        (35, 'M', ModificationAttachmentSite::Residue) => {
            Some(ExactGraphModification::MethionineOxidation)
        }
        (7, 'N' | 'Q', ModificationAttachmentSite::Residue) => {
            Some(ExactGraphModification::AsparagineGlutamineDeamidation)
        }
        (1, _, ModificationAttachmentSite::NTerm) => {
            Some(ExactGraphModification::NTerminalAcetylation)
        }
        (1, 'K', ModificationAttachmentSite::Residue) => {
            Some(ExactGraphModification::LysineAcetylation)
        }
        // Exact corpus chemistry. Only chemically unambiguous sites are listed;
        // e.g. methyl/dimethyl-arginine (omega vs delta, ADMA vs SDMA) and
        // methyl-histidine (tau vs pi) are deliberately absent and rejected.
        (28, 'Q', ModificationAttachmentSite::NTerm) => {
            Some(ExactGraphModification::PyroGluFromGlutamine)
        }
        (34, 'K', ModificationAttachmentSite::Residue) => {
            Some(ExactGraphModification::LysineMethylation)
        }
        (34, 'D' | 'E', ModificationAttachmentSite::Residue) => {
            Some(ExactGraphModification::CarboxylMethylEster)
        }
        (36, 'K', ModificationAttachmentSite::Residue) => {
            Some(ExactGraphModification::LysineDimethylation)
        }
        (37, 'K', ModificationAttachmentSite::Residue) => {
            Some(ExactGraphModification::LysineTrimethylation)
        }
        (121, 'K', ModificationAttachmentSite::Residue) => {
            Some(ExactGraphModification::LysineGlyGly)
        }
        (188, 'K' | 'R', ModificationAttachmentSite::Residue) => {
            Some(ExactGraphModification::LabelCarbon13Six)
        }
        (259, 'K', ModificationAttachmentSite::Residue) => {
            Some(ExactGraphModification::LabelLysine13C6N15Two)
        }
        (267, 'R', ModificationAttachmentSite::Residue) => {
            Some(ExactGraphModification::LabelArginine13C6N15Four)
        }
        _ => None,
    }
}

/// Resolve an exact transformation for a modification at a known zero-based
/// residue index.
///
/// Identical to [`exact_graph_modification`] except that UniMod:28
/// (Gln->pyro-Glu, UniMod position "Any N-term") is accepted only on residue 0,
/// whether annotated as an N-terminal modification or on the N-terminal Q itself.
pub fn exact_graph_modification_at(
    unimod_id: u32,
    residue: char,
    site: ModificationAttachmentSite,
    residue_index: usize,
) -> Option<ExactGraphModification> {
    if unimod_id == 28 {
        return (residue_index == 0 && site != ModificationAttachmentSite::CTerm)
            .then(|| {
                exact_graph_modification(unimod_id, residue, ModificationAttachmentSite::NTerm)
            })
            .flatten();
    }
    exact_graph_modification(unimod_id, residue, site)
}

/// One modification applied to a residue graph by
/// [`ResidueChemicalGraph::apply_modifications`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResidueModificationRequest {
    /// Canonical UniMod accession when known.
    pub unimod_id: Option<u32>,
    /// Attachment scope.
    pub site: ModificationAttachmentSite,
    /// Zero-based residue index of the modified residue in the peptide.
    pub residue_index: usize,
    /// Monoisotopic mass delta supplied with the modification.
    pub mass_delta: f32,
}

/// Maximum tolerated disagreement between a supplied mass delta and the
/// registry mass of an exact-only accession.
const EXACT_MASS_TOLERANCE_DA: f32 = 1.0e-3;

/// Canonical metadata retained for a supported UniMod modification.
///
/// This registry is intentionally small and explicit. It provides stable
/// modification identity and elemental composition alongside graph templates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FoundationModificationDefinition {
    /// UniMod accession.
    pub unimod_id: u32,
    /// Canonical short name.
    pub name: &'static str,
    /// Monoisotopic mass delta.
    pub mass_delta: f32,
    /// Signed elemental-composition delta.
    pub composition: ElementalComposition,
}

/// Return canonical metadata for UniMod accessions supported by the foundation
/// loader.
///
/// The compositions mirror UniMod definitions for the currently accepted
/// accessions.  TMT entries retain explicit heavy-isotope atom counts.
// Literals are UniMod's published mono masses, kept verbatim for auditability.
#[allow(clippy::excessive_precision)]
pub fn common_unimod_definition(id: u32) -> Option<FoundationModificationDefinition> {
    let (name, mass_delta, composition) = match id {
        1 => (
            "Acetyl",
            42.010_565,
            ElementalComposition {
                carbon: 2,
                hydrogen: 2,
                oxygen: 1,
                ..ElementalComposition::default()
            },
        ),
        4 => (
            "Carbamidomethyl",
            57.021_465,
            ElementalComposition {
                carbon: 2,
                hydrogen: 3,
                nitrogen: 1,
                oxygen: 1,
                ..ElementalComposition::default()
            },
        ),
        7 => (
            "Deamidated",
            0.984_016,
            ElementalComposition {
                hydrogen: -1,
                nitrogen: -1,
                oxygen: 1,
                ..ElementalComposition::default()
            },
        ),
        21 => (
            "Phospho",
            79.966_33,
            ElementalComposition {
                hydrogen: 1,
                oxygen: 3,
                phosphorus: 1,
                ..ElementalComposition::default()
            },
        ),
        35 => (
            "Oxidation",
            15.994_915,
            ElementalComposition {
                oxygen: 1,
                ..ElementalComposition::default()
            },
        ),
        737 => (
            "TMT6plex",
            229.162_93,
            ElementalComposition {
                carbon: 8,
                carbon_13: 4,
                hydrogen: 20,
                nitrogen: 1,
                nitrogen_15: 1,
                oxygen: 2,
                ..ElementalComposition::default()
            },
        ),
        2016 => (
            "TMTpro",
            304.207_15,
            ElementalComposition {
                carbon: 8,
                carbon_13: 7,
                hydrogen: 25,
                nitrogen: 1,
                nitrogen_15: 2,
                oxygen: 3,
                ..ElementalComposition::default()
            },
        ),
        // Exact corpus accessions; title, mono mass and composition from the
        // UniMod XML (unimod.org/xml/unimod.xml).
        28 => (
            "Gln->pyro-Glu",
            -17.026_549,
            ElementalComposition {
                hydrogen: -3,
                nitrogen: -1,
                ..ElementalComposition::default()
            },
        ),
        34 => (
            "Methyl",
            14.015_65,
            ElementalComposition {
                carbon: 1,
                hydrogen: 2,
                ..ElementalComposition::default()
            },
        ),
        36 => (
            "Dimethyl",
            28.031_3,
            ElementalComposition {
                carbon: 2,
                hydrogen: 4,
                ..ElementalComposition::default()
            },
        ),
        37 => (
            "Trimethyl",
            42.046_95,
            ElementalComposition {
                carbon: 3,
                hydrogen: 6,
                ..ElementalComposition::default()
            },
        ),
        121 => (
            "GG",
            114.042_927,
            ElementalComposition {
                carbon: 4,
                hydrogen: 6,
                nitrogen: 2,
                oxygen: 2,
                ..ElementalComposition::default()
            },
        ),
        188 => (
            "Label:13C(6)",
            6.020_129,
            ElementalComposition {
                carbon: -6,
                carbon_13: 6,
                ..ElementalComposition::default()
            },
        ),
        259 => (
            "Label:13C(6)15N(2)",
            8.014_199,
            ElementalComposition {
                carbon: -6,
                carbon_13: 6,
                nitrogen: -2,
                nitrogen_15: 2,
                ..ElementalComposition::default()
            },
        ),
        267 => (
            "Label:13C(6)15N(4)",
            10.008_269,
            ElementalComposition {
                carbon: -6,
                carbon_13: 6,
                nitrogen: -4,
                nitrogen_15: 4,
                ..ElementalComposition::default()
            },
        ),
        _ => return None,
    };
    Some(FoundationModificationDefinition {
        unimod_id: id,
        name,
        mass_delta,
        composition,
    })
}

/// Chemical element represented in a residue graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Element {
    C,
    N,
    O,
    S,
    Se,
    P,
    /// Generic pseudo atom used when only a modification mass delta is known.
    Pseudo,
}

impl Element {
    fn atomic_number(self) -> f32 {
        match self {
            Self::C => 6.0,
            Self::N => 7.0,
            Self::O => 8.0,
            Self::S => 16.0,
            Self::Se => 34.0,
            Self::P => 15.0,
            Self::Pseudo => 0.0,
        }
    }

    fn atomic_mass(self) -> f32 {
        match self {
            Self::C => 12.011,
            Self::N => 14.007,
            Self::O => 15.999,
            Self::S => 32.06,
            Self::Se => 78.971,
            Self::P => 30.974,
            Self::Pseudo => 0.0,
        }
    }

    fn electronegativity(self) -> f32 {
        match self {
            Self::C => 2.55,
            Self::N => 3.04,
            Self::O => 3.44,
            Self::S => 2.58,
            Self::Se => 2.55,
            Self::P => 2.19,
            Self::Pseudo => 0.0,
        }
    }

    fn typical_valence(self) -> f32 {
        match self {
            Self::C => 4.0,
            Self::N => 3.0,
            Self::O => 2.0,
            Self::S => 2.0,
            Self::Se => 2.0,
            Self::P => 5.0,
            Self::Pseudo => 1.0,
        }
    }
}

/// Isotopic state of a graph atom.
///
/// `Natural` atoms use the standard atomic weight, exactly as all Foundation v3
/// models were trained. Heavy-isotope atoms (SILAC labels) add the exact
/// monoisotopic isotope shift to that weight, so the per-atom mass-feature deltas
/// of a labelled residue sum to the UniMod label mass delta.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum AtomIsotope {
    /// Natural isotopic abundance (legacy behavior).
    #[default]
    Natural,
    /// Carbon-13.
    Carbon13,
    /// Nitrogen-15.
    Nitrogen15,
}

impl AtomIsotope {
    /// Monoisotopic mass shift of this isotope relative to the lightest stable
    /// isotope of its element.
    pub fn mass_shift(self) -> f32 {
        match self {
            Self::Natural => 0.0,
            Self::Carbon13 => (MONO_C13 - MONO_C12) as f32,
            Self::Nitrogen15 => (MONO_N15 - MONO_N14) as f32,
        }
    }
}

/// One atom in a residue-level molecular graph.
#[derive(Debug, Clone, PartialEq)]
pub struct AtomNode {
    /// Chemical element.
    pub element: Element,
    /// Whether the atom belongs to the peptide backbone.
    pub is_backbone: bool,
    /// Whether the atom is aromatic in the residue template.
    pub is_aromatic: bool,
    /// Whether the atom can act as a coarse hydrogen-bond donor.
    pub is_donor: bool,
    /// Whether the atom can act as a coarse hydrogen-bond acceptor.
    pub is_acceptor: bool,
    /// Formal charge used by the canonical graph template.
    pub formal_charge: i8,
    /// Optional mass delta for a pseudo atom representing an unresolved PTM.
    pub pseudo_mass_delta: f32,
    /// Isotopic state; only SILAC labels set a heavy isotope.
    pub isotope: AtomIsotope,
}

impl AtomNode {
    /// Isotope-aware atomic mass. Natural atoms return the standard atomic
    /// weight bit for bit, keeping legacy tensors byte-identical.
    pub fn atomic_mass(&self) -> f32 {
        match self.isotope {
            AtomIsotope::Natural => self.element.atomic_mass(),
            heavy => self.element.atomic_mass() + heavy.mass_shift(),
        }
    }

    /// Convert this atom into the normalized feature vector consumed by Candle.
    pub fn features(&self, is_n_terminal: bool, is_c_terminal: bool) -> [f32; ATOM_FEATURE_DIM] {
        [
            self.element.atomic_number() / 34.0,
            self.atomic_mass() / 80.0,
            self.element.electronegativity() / 4.0,
            self.element.typical_valence() / 5.0,
            self.formal_charge as f32 / 2.0,
            if self.is_aromatic { 1.0 } else { 0.0 },
            if self.is_donor { 1.0 } else { 0.0 },
            if self.is_acceptor { 1.0 } else { 0.0 },
            if self.is_backbone { 1.0 } else { 0.0 },
            if self.is_backbone { 0.0 } else { 1.0 },
            if self.element == Element::Pseudo {
                (self.pseudo_mass_delta / 200.0).clamp(-2.0, 2.0)
            } else {
                0.0
            },
            if is_n_terminal {
                1.0
            } else if is_c_terminal {
                -1.0
            } else {
                0.0
            },
        ]
    }
}

/// One undirected bond in a residue-level molecular graph.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondEdge {
    /// Index of the first atom.
    pub source: usize,
    /// Index of the second atom.
    pub target: usize,
    /// Continuous bond order (1, 1.5, 2, ...).
    pub order: f32,
}

/// Canonical heavy-atom graph for one amino-acid residue.
#[derive(Debug, Clone, PartialEq)]
pub struct ResidueChemicalGraph {
    /// Amino-acid one-letter code.
    pub residue: char,
    /// Atoms retained for the residue.
    pub atoms: Vec<AtomNode>,
    /// Undirected bonds between atoms.
    pub bonds: Vec<BondEdge>,
}

impl ResidueChemicalGraph {
    fn base(residue: char) -> Self {
        let atoms = vec![
            atom(Element::N, true, false, true, true),
            atom(Element::C, true, false, false, false),
            atom(Element::C, true, false, false, false),
            atom(Element::O, true, false, false, true),
        ];
        let bonds = vec![bond(0, 1, 1.0), bond(1, 2, 1.0), bond(2, 3, 2.0)];
        Self {
            residue,
            atoms,
            bonds,
        }
    }

    fn add_atom(&mut self, element: Element, aromatic: bool, donor: bool, acceptor: bool) -> usize {
        let idx = self.atoms.len();
        self.atoms
            .push(atom(element, false, aromatic, donor, acceptor));
        idx
    }

    fn connect(&mut self, source: usize, target: usize, order: f32) {
        self.bonds.push(bond(source, target, order));
    }

    /// Apply one exact canonical PTM heavy-atom transformation.
    ///
    /// Returns `false` if the current residue graph does not contain the anchor
    /// atom expected by the transformation. Callers should then use the generic
    /// pseudo-mass fallback rather than silently dropping the PTM.
    pub fn apply_exact_modification(&mut self, modification: ExactGraphModification) -> bool {
        match modification {
            ExactGraphModification::CarbamidomethylCysteine => {
                let Some(sulfur) = self
                    .atoms
                    .iter()
                    .position(|atom| atom.element == Element::S && !atom.is_backbone)
                else {
                    return false;
                };
                let methylene = self.add_atom(Element::C, false, false, false);
                let carbonyl = self.add_atom(Element::C, false, false, false);
                let oxygen = self.add_atom(Element::O, false, false, true);
                let amide_n = self.add_atom(Element::N, false, true, false);
                self.connect(sulfur, methylene, 1.0);
                self.connect(methylene, carbonyl, 1.0);
                self.connect(carbonyl, oxygen, 2.0);
                self.connect(carbonyl, amide_n, 1.0);
                true
            }
            ExactGraphModification::MethionineOxidation => {
                let Some(sulfur) = self
                    .atoms
                    .iter()
                    .position(|atom| atom.element == Element::S && !atom.is_backbone)
                else {
                    return false;
                };
                let oxygen = self.add_atom(Element::O, false, false, true);
                self.connect(sulfur, oxygen, 1.0);
                true
            }
            ExactGraphModification::AsparagineGlutamineDeamidation => {
                let Some(amide_n) = self
                    .atoms
                    .iter()
                    .position(|atom| atom.element == Element::N && !atom.is_backbone)
                else {
                    return false;
                };
                let atom = &mut self.atoms[amide_n];
                atom.element = Element::O;
                atom.is_aromatic = false;
                atom.is_donor = false;
                atom.is_acceptor = true;
                atom.formal_charge = 0;
                atom.pseudo_mass_delta = 0.0;
                true
            }
            ExactGraphModification::NTerminalAcetylation => {
                if self.atoms.is_empty() || self.atoms[0].element != Element::N {
                    return false;
                }
                self.add_acetyl_to_nitrogen(0);
                true
            }
            ExactGraphModification::LysineAcetylation => {
                let Some(side_chain_n) =
                    self.atoms
                        .iter()
                        .enumerate()
                        .rev()
                        .find_map(|(index, atom)| {
                            (atom.element == Element::N && !atom.is_backbone).then_some(index)
                        })
                else {
                    return false;
                };
                self.add_acetyl_to_nitrogen(side_chain_n);
                true
            }
            ExactGraphModification::PyroGluFromGlutamine => self.apply_pyro_glu(),
            ExactGraphModification::LysineMethylation => self.methylate_lysine(1),
            ExactGraphModification::LysineDimethylation => self.methylate_lysine(2),
            ExactGraphModification::LysineTrimethylation => self.methylate_lysine(3),
            ExactGraphModification::CarboxylMethylEster => self.apply_carboxyl_methyl_ester(),
            ExactGraphModification::LysineGlyGly => self.apply_lysine_glygly(),
            ExactGraphModification::LabelCarbon13Six => self.apply_uniform_label(6, 0),
            ExactGraphModification::LabelLysine13C6N15Two => self.apply_uniform_label(6, 2),
            ExactGraphModification::LabelArginine13C6N15Four => self.apply_uniform_label(6, 4),
        }
    }

    /// Number of bonds incident to `atom`.
    fn degree(&self, atom: usize) -> usize {
        self.bonds
            .iter()
            .filter(|bond| bond.source == atom || bond.target == atom)
            .count()
    }

    /// Lysine epsilon nitrogen, only while it is an unmodified primary amine.
    fn free_lysine_epsilon_nitrogen(&self) -> Option<usize> {
        if self.residue != 'K' {
            return None;
        }
        let template = residue_graph('K')?;
        let index = template.atoms.len() - 1;
        let atom = self.atoms.get(index)?;
        (atom.element == Element::N
            && !atom.is_backbone
            && atom.formal_charge == 0
            && atom.is_donor
            && atom.is_acceptor
            && self.degree(index) == 1)
            .then_some(index)
    }

    fn methylate_lysine(&mut self, methyl_groups: usize) -> bool {
        let Some(nitrogen) = self.free_lysine_epsilon_nitrogen() else {
            return false;
        };
        for _ in 0..methyl_groups {
            let methyl = self.add_atom(Element::C, false, false, false);
            self.connect(nitrogen, methyl, 1.0);
        }
        let atom = &mut self.atoms[nitrogen];
        match methyl_groups {
            // Secondary amine: one N-H donor, lone-pair acceptor.
            1 => {}
            // Tertiary amine: no N-H, lone-pair acceptor.
            2 => atom.is_donor = false,
            // Quaternary ammonium: permanent positive charge, no N-H, no lone pair.
            _ => {
                atom.is_donor = false;
                atom.is_acceptor = false;
                atom.formal_charge = 1;
            }
        }
        true
    }

    fn apply_lysine_glygly(&mut self) -> bool {
        let Some(epsilon) = self.free_lysine_epsilon_nitrogen() else {
            return false;
        };
        // The epsilon amine becomes an isopeptide amide nitrogen (N-H donor only).
        self.atoms[epsilon].is_acceptor = false;
        let carbonyl_1 = self.add_atom(Element::C, false, false, false);
        let oxygen_1 = self.add_atom(Element::O, false, false, true);
        let alpha_1 = self.add_atom(Element::C, false, false, false);
        let amide_n = self.add_atom(Element::N, false, true, false);
        let carbonyl_2 = self.add_atom(Element::C, false, false, false);
        let oxygen_2 = self.add_atom(Element::O, false, false, true);
        let alpha_2 = self.add_atom(Element::C, false, false, false);
        let amine_n = self.add_atom(Element::N, false, true, true);
        self.connect(epsilon, carbonyl_1, 1.0);
        self.connect(carbonyl_1, oxygen_1, 2.0);
        self.connect(carbonyl_1, alpha_1, 1.0);
        self.connect(alpha_1, amide_n, 1.0);
        self.connect(amide_n, carbonyl_2, 1.0);
        self.connect(carbonyl_2, oxygen_2, 2.0);
        self.connect(carbonyl_2, alpha_2, 1.0);
        self.connect(alpha_2, amine_n, 1.0);
        true
    }

    fn apply_carboxyl_methyl_ester(&mut self) -> bool {
        if !matches!(self.residue, 'D' | 'E') {
            return false;
        }
        // The side-chain carboxyl hydroxyl oxygen: single-bonded and terminal
        // (an already esterified oxygen has degree 2).
        let Some(hydroxyl) = (0..self.atoms.len()).find(|&index| {
            let atom = &self.atoms[index];
            atom.element == Element::O
                && !atom.is_backbone
                && self.degree(index) == 1
                && self
                    .bonds
                    .iter()
                    .any(|bond| (bond.source == index || bond.target == index) && bond.order == 1.0)
        }) else {
            return false;
        };
        let carbon = self.add_atom(Element::C, false, false, false);
        self.connect(hydroxyl, carbon, 1.0);
        true
    }

    fn apply_pyro_glu(&mut self) -> bool {
        if self.residue != 'Q' {
            return false;
        }
        let Some(template) = residue_graph('Q') else {
            return false;
        };
        // Require the untouched glutamine side chain and a free backbone amine.
        if self.atoms.len() != template.atoms.len()
            || self.atoms != template.atoms
            || self.bonds != template.bonds
        {
            return false;
        }
        let amide_n = template.atoms.len() - 1;
        let carbonyl = amide_n - 2;
        debug_assert_eq!(self.atoms[amide_n].element, Element::N);
        debug_assert_eq!(self.atoms[carbonyl].element, Element::C);
        // Remove the side-chain amide nitrogen (last template atom) and its bond.
        self.atoms.pop();
        self.bonds
            .retain(|bond| bond.source != amide_n && bond.target != amide_n);
        // Close the lactam ring onto the backbone nitrogen, which becomes an
        // amide (N-H donor, no basic lone pair).
        self.connect(carbonyl, 0, 1.0);
        self.atoms[0].is_acceptor = false;
        true
    }

    /// Relabel every template carbon/nitrogen of the residue with a heavy isotope.
    ///
    /// Atoms added by other modifications are never relabelled, and the label is
    /// applied only when the residue holds exactly `carbons` C and `nitrogens` N.
    fn apply_uniform_label(&mut self, carbons: usize, nitrogens: usize) -> bool {
        let Some(template) = residue_graph(self.residue) else {
            return false;
        };
        let count = |element| {
            template
                .atoms
                .iter()
                .filter(|atom| atom.element == element)
                .count()
        };
        if count(Element::C) != carbons
            || (nitrogens > 0 && count(Element::N) != nitrogens)
            || self.atoms.len() < template.atoms.len()
        {
            return false;
        }
        let residue_atoms = &mut self.atoms[..template.atoms.len()];
        if residue_atoms
            .iter()
            .zip(&template.atoms)
            .any(|(atom, original)| {
                atom.element != original.element || atom.isotope != AtomIsotope::Natural
            })
        {
            return false;
        }
        for atom in residue_atoms {
            match atom.element {
                Element::C => atom.isotope = AtomIsotope::Carbon13,
                Element::N if nitrogens > 0 => atom.isotope = AtomIsotope::Nitrogen15,
                _ => {}
            }
        }
        true
    }

    /// Apply all modifications of one residue in order.
    ///
    /// Legacy accessions and open mass shifts keep their historical behavior: an
    /// exact transformation when available, otherwise a pseudo-mass node.
    /// Accessions for which [`unimod_requires_exact_graph`] holds are applied
    /// exactly or the whole residue is rejected: unsupported or ambiguous sites,
    /// mass deltas that disagree with the registry, and conflicting modifications
    /// on the same chemical anchor return an error. Nothing is approximated.
    /// A failed batch leaves this graph unchanged, including for callers that
    /// retain and retry an already modified graph.
    pub fn apply_modifications(
        &mut self,
        modifications: &[ResidueModificationRequest],
    ) -> Result<(), String> {
        if modifications.is_empty() {
            return Ok(());
        }
        let mut candidate = self.clone();
        candidate.apply_modifications_in_place(modifications)?;
        *self = candidate;
        Ok(())
    }

    fn apply_modifications_in_place(
        &mut self,
        modifications: &[ResidueModificationRequest],
    ) -> Result<(), String> {
        let residue = self.residue;
        let mut exact_only = Vec::new();
        for modification in modifications {
            let Some(id) = modification
                .unimod_id
                .filter(|id| unimod_requires_exact_graph(*id))
            else {
                continue;
            };
            let definition = common_unimod_definition(id)
                .ok_or_else(|| format!("UniMod:{id} is missing from the registry"))?;
            let kind = exact_graph_modification_at(
                id,
                residue,
                modification.site,
                modification.residue_index,
            )
            .ok_or_else(|| {
                format!(
                    "UniMod:{id} ({}) is not supported at {:?} on residue {residue} (index {});                      exact chemistry is required for this accession and no approximation is applied",
                    definition.name, modification.site, modification.residue_index
                )
            })?;
            if !modification.mass_delta.is_finite()
                || (modification.mass_delta - definition.mass_delta).abs() > EXACT_MASS_TOLERANCE_DA
            {
                return Err(format!(
                    "UniMod:{id} ({}) mass delta {} disagrees with registry mass {}",
                    definition.name, modification.mass_delta, definition.mass_delta
                ));
            }
            exact_only.push(kind);
        }
        if !exact_only.is_empty() {
            Self::validate_exact_combination(residue, modifications, &exact_only)?;
        }

        // Pyro-Glu consumes the unmodified glutamine template. Apply it before
        // independent C-terminal pseudo nodes, regardless of annotation order.
        let ordered = modifications
            .iter()
            .filter(|m| m.unimod_id == Some(28))
            .chain(modifications.iter().filter(|m| m.unimod_id != Some(28)));
        for modification in ordered {
            let kind = modification.unimod_id.and_then(|id| {
                exact_graph_modification_at(
                    id,
                    residue,
                    modification.site,
                    modification.residue_index,
                )
            });
            let applied_exactly = kind.is_some_and(|kind| self.apply_exact_modification(kind));
            if applied_exactly {
                continue;
            }
            if modification
                .unimod_id
                .is_some_and(unimod_requires_exact_graph)
            {
                return Err(format!(
                    "UniMod:{} could not be applied exactly to residue {residue} (index {})",
                    modification.unimod_id.unwrap_or_default(),
                    modification.residue_index
                ));
            }
            self.add_mass_delta_modification(modification.mass_delta);
        }
        Ok(())
    }

    /// Reject chemically conflicting combinations that involve an exact-only
    /// accession. Combinations made only of legacy modifications are untouched.
    fn validate_exact_combination(
        residue: char,
        modifications: &[ResidueModificationRequest],
        exact_only: &[ExactGraphModification],
    ) -> Result<(), String> {
        let conflict = |what: &str| {
            Err(format!(
                "conflicting modifications on residue {residue}: {what};                  exact chemistry cannot represent this combination"
            ))
        };
        let labels = exact_only
            .iter()
            .filter(|kind| is_isotope_label(**kind))
            .count();
        if labels > 1 {
            return conflict("more than one isotope label");
        }
        if exact_only.contains(&ExactGraphModification::PyroGluFromGlutamine)
            && modifications.iter().any(|modification| {
                modification.unimod_id != Some(28)
                    && modification.site != ModificationAttachmentSite::CTerm
            })
        {
            return conflict(
                "pyro-Glu formation consumes the N-terminal amine and glutamine side chain",
            );
        }
        if exact_only
            .iter()
            .filter(|kind| **kind == ExactGraphModification::PyroGluFromGlutamine)
            .count()
            > 1
        {
            return conflict("more than one pyro-Glu modification");
        }
        let epsilon_occupants = modifications
            .iter()
            .filter(|modification| {
                modification.site == ModificationAttachmentSite::Residue
                    && matches!(
                        modification.unimod_id,
                        Some(1 | 34 | 36 | 37 | 121 | 737 | 2016)
                    )
            })
            .count();
        if residue == 'K' && epsilon_occupants > 1 {
            return conflict("more than one substituent on the lysine epsilon amine");
        }
        let carboxyl_occupants = exact_only
            .iter()
            .filter(|kind| **kind == ExactGraphModification::CarboxylMethylEster)
            .count();
        if carboxyl_occupants > 1 {
            return conflict("more than one methyl ester on one carboxyl");
        }
        Ok(())
    }

    fn add_acetyl_to_nitrogen(&mut self, nitrogen: usize) {
        // Acetylation converts an amine into an amide-like nitrogen.
        self.atoms[nitrogen].is_acceptor = false;
        let carbonyl = self.add_atom(Element::C, false, false, false);
        let oxygen = self.add_atom(Element::O, false, false, true);
        let methyl = self.add_atom(Element::C, false, false, false);
        self.connect(nitrogen, carbonyl, 1.0);
        self.connect(carbonyl, oxygen, 2.0);
        self.connect(carbonyl, methyl, 1.0);
    }

    /// Attach a pseudo atom to C-alpha for a modification whose detailed
    /// elemental structure is unavailable but whose mass delta is known.
    pub fn add_mass_delta_modification(&mut self, mass_delta: f32) {
        let idx = self.atoms.len();
        self.atoms.push(AtomNode {
            element: Element::Pseudo,
            is_backbone: false,
            is_aromatic: false,
            is_donor: false,
            is_acceptor: false,
            formal_charge: 0,
            pseudo_mass_delta: mass_delta,
            isotope: AtomIsotope::Natural,
        });
        self.connect(1, idx, 1.0);
    }
}

fn atom(
    element: Element,
    is_backbone: bool,
    is_aromatic: bool,
    is_donor: bool,
    is_acceptor: bool,
) -> AtomNode {
    AtomNode {
        element,
        is_backbone,
        is_aromatic,
        is_donor,
        is_acceptor,
        formal_charge: 0,
        pseudo_mass_delta: 0.0,
        isotope: AtomIsotope::Natural,
    }
}

fn bond(source: usize, target: usize, order: f32) -> BondEdge {
    BondEdge {
        source,
        target,
        order,
    }
}

/// Build the canonical heavy-atom graph for a standard amino acid.
///
/// The graph contains a common `N-CA-C(=O)` backbone and a side-chain
/// topology.  Peptide bonds are represented later by the sequence Transformer;
/// atom message passing is intentionally local to each residue in this first
/// hierarchical implementation.
pub fn residue_graph(residue: char) -> Option<ResidueChemicalGraph> {
    let mut g = ResidueChemicalGraph::base(residue);
    match residue {
        'G' => {}
        'A' => {
            let b = g.add_atom(Element::C, false, false, false);
            g.connect(1, b, 1.0);
        }
        'V' => {
            let b = g.add_atom(Element::C, false, false, false);
            let c1 = g.add_atom(Element::C, false, false, false);
            let c2 = g.add_atom(Element::C, false, false, false);
            g.connect(1, b, 1.0);
            g.connect(b, c1, 1.0);
            g.connect(b, c2, 1.0);
        }
        'L' => {
            let b = g.add_atom(Element::C, false, false, false);
            let c = g.add_atom(Element::C, false, false, false);
            let d1 = g.add_atom(Element::C, false, false, false);
            let d2 = g.add_atom(Element::C, false, false, false);
            g.connect(1, b, 1.0);
            g.connect(b, c, 1.0);
            g.connect(c, d1, 1.0);
            g.connect(c, d2, 1.0);
        }
        'I' => {
            let b = g.add_atom(Element::C, false, false, false);
            let c1 = g.add_atom(Element::C, false, false, false);
            let c2 = g.add_atom(Element::C, false, false, false);
            let d = g.add_atom(Element::C, false, false, false);
            g.connect(1, b, 1.0);
            g.connect(b, c1, 1.0);
            g.connect(b, c2, 1.0);
            g.connect(c1, d, 1.0);
        }
        'S' => {
            let b = g.add_atom(Element::C, false, false, false);
            let o = g.add_atom(Element::O, false, true, true);
            g.connect(1, b, 1.0);
            g.connect(b, o, 1.0);
        }
        'T' => {
            let b = g.add_atom(Element::C, false, false, false);
            let o = g.add_atom(Element::O, false, true, true);
            let c = g.add_atom(Element::C, false, false, false);
            g.connect(1, b, 1.0);
            g.connect(b, o, 1.0);
            g.connect(b, c, 1.0);
        }
        'C' => {
            let b = g.add_atom(Element::C, false, false, false);
            let s = g.add_atom(Element::S, false, true, true);
            g.connect(1, b, 1.0);
            g.connect(b, s, 1.0);
        }
        'M' => {
            let b = g.add_atom(Element::C, false, false, false);
            let c = g.add_atom(Element::C, false, false, false);
            let s = g.add_atom(Element::S, false, false, true);
            let e = g.add_atom(Element::C, false, false, false);
            g.connect(1, b, 1.0);
            g.connect(b, c, 1.0);
            g.connect(c, s, 1.0);
            g.connect(s, e, 1.0);
        }
        'D' => {
            let b = g.add_atom(Element::C, false, false, false);
            let c = g.add_atom(Element::C, false, false, false);
            let o1 = g.add_atom(Element::O, false, false, true);
            let o2 = g.add_atom(Element::O, false, false, true);
            g.connect(1, b, 1.0);
            g.connect(b, c, 1.0);
            g.connect(c, o1, 2.0);
            g.connect(c, o2, 1.0);
        }
        'E' => {
            let b = g.add_atom(Element::C, false, false, false);
            let c = g.add_atom(Element::C, false, false, false);
            let d = g.add_atom(Element::C, false, false, false);
            let o1 = g.add_atom(Element::O, false, false, true);
            let o2 = g.add_atom(Element::O, false, false, true);
            g.connect(1, b, 1.0);
            g.connect(b, c, 1.0);
            g.connect(c, d, 1.0);
            g.connect(d, o1, 2.0);
            g.connect(d, o2, 1.0);
        }
        'N' => {
            let b = g.add_atom(Element::C, false, false, false);
            let c = g.add_atom(Element::C, false, false, false);
            let o = g.add_atom(Element::O, false, false, true);
            let n = g.add_atom(Element::N, false, true, true);
            g.connect(1, b, 1.0);
            g.connect(b, c, 1.0);
            g.connect(c, o, 2.0);
            g.connect(c, n, 1.0);
        }
        'Q' => {
            let b = g.add_atom(Element::C, false, false, false);
            let c = g.add_atom(Element::C, false, false, false);
            let d = g.add_atom(Element::C, false, false, false);
            let o = g.add_atom(Element::O, false, false, true);
            let n = g.add_atom(Element::N, false, true, true);
            g.connect(1, b, 1.0);
            g.connect(b, c, 1.0);
            g.connect(c, d, 1.0);
            g.connect(d, o, 2.0);
            g.connect(d, n, 1.0);
        }
        'K' => {
            let mut prev = 1;
            for _ in 0..4 {
                let c = g.add_atom(Element::C, false, false, false);
                g.connect(prev, c, 1.0);
                prev = c;
            }
            let n = g.add_atom(Element::N, false, true, true);
            g.connect(prev, n, 1.0);
        }
        'R' => {
            let b = g.add_atom(Element::C, false, false, false);
            let c = g.add_atom(Element::C, false, false, false);
            let d = g.add_atom(Element::C, false, false, false);
            let n1 = g.add_atom(Element::N, false, true, true);
            let cz = g.add_atom(Element::C, false, false, false);
            let n2 = g.add_atom(Element::N, false, true, true);
            let n3 = g.add_atom(Element::N, false, true, true);
            for (a, bx) in [(1, b), (b, c), (c, d), (d, n1), (n1, cz)] {
                g.connect(a, bx, 1.0);
            }
            g.connect(cz, n2, 1.5);
            g.connect(cz, n3, 1.5);
        }
        'H' => {
            let b = g.add_atom(Element::C, false, false, false);
            let c = g.add_atom(Element::C, true, false, false);
            let n1 = g.add_atom(Element::N, true, true, true);
            let c2 = g.add_atom(Element::C, true, false, false);
            let n2 = g.add_atom(Element::N, true, true, true);
            let c3 = g.add_atom(Element::C, true, false, false);
            g.connect(1, b, 1.0);
            g.connect(b, c, 1.0);
            g.connect(c, n1, 1.5);
            g.connect(n1, c2, 1.5);
            g.connect(c2, n2, 1.5);
            g.connect(n2, c3, 1.5);
            g.connect(c3, c, 1.5);
        }
        'F' | 'Y' => {
            let b = g.add_atom(Element::C, false, false, false);
            let c1 = g.add_atom(Element::C, true, false, false);
            let c2 = g.add_atom(Element::C, true, false, false);
            let c3 = g.add_atom(Element::C, true, false, false);
            let c4 = g.add_atom(Element::C, true, false, false);
            let c5 = g.add_atom(Element::C, true, false, false);
            let c6 = g.add_atom(Element::C, true, false, false);
            g.connect(1, b, 1.0);
            g.connect(b, c1, 1.0);
            for (a, bx) in [(c1, c2), (c2, c3), (c3, c4), (c4, c5), (c5, c6), (c6, c1)] {
                g.connect(a, bx, 1.5);
            }
            if residue == 'Y' {
                let o = g.add_atom(Element::O, false, true, true);
                g.connect(c4, o, 1.0);
            }
        }
        'W' => {
            let b = g.add_atom(Element::C, false, false, false);
            let c1 = g.add_atom(Element::C, true, false, false);
            let c2 = g.add_atom(Element::C, true, false, false);
            let n = g.add_atom(Element::N, true, true, true);
            let c3 = g.add_atom(Element::C, true, false, false);
            let c4 = g.add_atom(Element::C, true, false, false);
            let c5 = g.add_atom(Element::C, true, false, false);
            let c6 = g.add_atom(Element::C, true, false, false);
            let c7 = g.add_atom(Element::C, true, false, false);
            g.connect(1, b, 1.0);
            g.connect(b, c1, 1.0);
            for (a, bx) in [
                (c1, c2),
                (c2, n),
                (n, c3),
                (c3, c4),
                (c4, c1),
                (c4, c5),
                (c5, c6),
                (c6, c7),
                (c7, c3),
            ] {
                g.connect(a, bx, 1.5);
            }
        }
        'P' => {
            let b = g.add_atom(Element::C, false, false, false);
            let c = g.add_atom(Element::C, false, false, false);
            let d = g.add_atom(Element::C, false, false, false);
            g.connect(1, b, 1.0);
            g.connect(b, c, 1.0);
            g.connect(c, d, 1.0);
            g.connect(d, 0, 1.0);
        }
        _ => return None,
    }
    Some(g)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Foundation v3 models were trained on this exact tryptophan graph: the indole's
    /// benzene ring is closed with five carbons, so W has 13 atoms instead of 14.
    /// It is a known simplification, kept for parity with trained artifacts. Changing
    /// it changes W tensors and needs a new layout version and retrained models.
    #[test]
    fn tryptophan_graph_is_frozen_for_v3_parity() {
        let w = residue_graph('W').unwrap();
        assert_eq!(w.atoms.len(), 13);
        assert_eq!(w.bonds.len(), 14);
    }

    #[test]
    fn all_standard_residues_have_graphs() {
        for aa in "ACDEFGHIKLMNPQRSTVWY".chars() {
            let graph = residue_graph(aa).expect("standard residue graph");
            assert!(graph.atoms.len() >= 4);
            assert!(graph.bonds.len() >= 3);
        }
    }

    #[test]
    fn unresolved_modification_adds_pseudo_atom() {
        let mut graph = residue_graph('M').unwrap();
        let before = graph.atoms.len();
        graph.add_mass_delta_modification(15.9949);
        assert_eq!(graph.atoms.len(), before + 1);
        assert_eq!(graph.atoms.last().unwrap().element, Element::Pseudo);
    }

    #[test]
    fn canonical_unimod_registry_preserves_identity_and_composition() {
        let phospho = common_unimod_definition(21).unwrap();
        assert_eq!(phospho.name, "Phospho");
        assert_eq!(phospho.composition.phosphorus, 1);
        assert_eq!(phospho.composition.oxygen, 3);

        let tmtpro = common_unimod_definition(2016).unwrap();
        assert_eq!(tmtpro.composition.carbon_13, 7);
        assert_eq!(tmtpro.composition.nitrogen_15, 2);
    }
    #[test]
    fn exact_ptm_graphs_use_real_atoms_not_pseudo_nodes() {
        let mut cysteine = residue_graph('C').unwrap();
        let before_c = cysteine.atoms.len();
        assert!(cysteine.apply_exact_modification(ExactGraphModification::CarbamidomethylCysteine));
        assert_eq!(cysteine.atoms.len(), before_c + 4);
        assert!(cysteine
            .atoms
            .iter()
            .all(|atom| atom.element != Element::Pseudo));

        let mut methionine = residue_graph('M').unwrap();
        let before_m = methionine.atoms.len();
        assert!(methionine.apply_exact_modification(ExactGraphModification::MethionineOxidation));
        assert_eq!(methionine.atoms.len(), before_m + 1);
        assert_eq!(methionine.atoms.last().unwrap().element, Element::O);
    }

    #[test]
    fn deamidation_replaces_side_chain_nitrogen_with_oxygen() {
        let mut asparagine = residue_graph('N').unwrap();
        let before_n = asparagine
            .atoms
            .iter()
            .filter(|atom| atom.element == Element::N)
            .count();
        let before_o = asparagine
            .atoms
            .iter()
            .filter(|atom| atom.element == Element::O)
            .count();
        assert!(asparagine
            .apply_exact_modification(ExactGraphModification::AsparagineGlutamineDeamidation));
        assert_eq!(
            asparagine
                .atoms
                .iter()
                .filter(|atom| atom.element == Element::N)
                .count(),
            before_n - 1
        );
        assert_eq!(
            asparagine
                .atoms
                .iter()
                .filter(|atom| atom.element == Element::O)
                .count(),
            before_o + 1
        );
    }

    use ModificationAttachmentSite::{CTerm, NTerm, Residue};

    fn request(
        id: u32,
        site: ModificationAttachmentSite,
        index: usize,
    ) -> ResidueModificationRequest {
        ResidueModificationRequest {
            unimod_id: Some(id),
            site,
            residue_index: index,
            mass_delta: common_unimod_definition(id).unwrap().mass_delta,
        }
    }

    fn modified(
        residue: char,
        requests: &[ResidueModificationRequest],
    ) -> Result<ResidueChemicalGraph, String> {
        let mut graph = residue_graph(residue).unwrap();
        graph.apply_modifications(requests)?;
        Ok(graph)
    }

    /// Heavy-atom counts (C, 13C, N, 15N, O, S, P) of a graph.
    fn heavy_atoms(graph: &ResidueChemicalGraph) -> [i16; 7] {
        let mut counts = [0i16; 7];
        for atom in &graph.atoms {
            let slot = match (atom.element, atom.isotope) {
                (Element::C, AtomIsotope::Natural) => 0,
                (Element::C, AtomIsotope::Carbon13) => 1,
                (Element::N, AtomIsotope::Natural) => 2,
                (Element::N, AtomIsotope::Nitrogen15) => 3,
                (Element::O, _) => 4,
                (Element::S, _) => 5,
                (Element::P, _) => 6,
                other => panic!("unexpected atom {other:?}"),
            };
            counts[slot] += 1;
        }
        counts
    }

    /// Values verified against the UniMod XML (unimod.org/xml/unimod.xml,
    /// sha256 aa50802955726f15312773575c36324fd13ef82a1b0f9aa0e47015a4005c4e8d):
    /// record title, delta mono_mass, and delta composition.
    #[test]
    #[allow(clippy::excessive_precision)]
    fn exact_corpus_registry_matches_unimod() {
        let expected: [(u32, &str, f32, ElementalComposition); 8] = [
            (
                28,
                "Gln->pyro-Glu",
                -17.026_549,
                ElementalComposition {
                    hydrogen: -3,
                    nitrogen: -1,
                    ..Default::default()
                },
            ),
            (
                34,
                "Methyl",
                14.015_65,
                ElementalComposition {
                    carbon: 1,
                    hydrogen: 2,
                    ..Default::default()
                },
            ),
            (
                36,
                "Dimethyl",
                28.031_3,
                ElementalComposition {
                    carbon: 2,
                    hydrogen: 4,
                    ..Default::default()
                },
            ),
            (
                37,
                "Trimethyl",
                42.046_95,
                ElementalComposition {
                    carbon: 3,
                    hydrogen: 6,
                    ..Default::default()
                },
            ),
            (
                121,
                "GG",
                114.042_927,
                ElementalComposition {
                    carbon: 4,
                    hydrogen: 6,
                    nitrogen: 2,
                    oxygen: 2,
                    ..Default::default()
                },
            ),
            (
                188,
                "Label:13C(6)",
                6.020_129,
                ElementalComposition {
                    carbon: -6,
                    carbon_13: 6,
                    ..Default::default()
                },
            ),
            (
                259,
                "Label:13C(6)15N(2)",
                8.014_199,
                ElementalComposition {
                    carbon: -6,
                    carbon_13: 6,
                    nitrogen: -2,
                    nitrogen_15: 2,
                    ..Default::default()
                },
            ),
            (
                267,
                "Label:13C(6)15N(4)",
                10.008_269,
                ElementalComposition {
                    carbon: -6,
                    carbon_13: 6,
                    nitrogen: -4,
                    nitrogen_15: 4,
                    ..Default::default()
                },
            ),
        ];
        for (id, name, mass, composition) in expected {
            let definition = common_unimod_definition(id).unwrap();
            assert_eq!(definition.unimod_id, id);
            assert_eq!(definition.name, name);
            assert_eq!(definition.mass_delta, mass);
            assert_eq!(definition.composition, composition);
            assert!(unimod_requires_exact_graph(id));
        }
        for id in [1, 4, 7, 21, 35, 737, 2016] {
            assert!(
                !unimod_requires_exact_graph(id),
                "legacy UniMod:{id} keeps fallback"
            );
        }
    }

    #[test]
    fn registry_masses_equal_their_isotope_aware_compositions() {
        for id in [
            1, 4, 7, 21, 28, 34, 35, 36, 37, 121, 188, 259, 267, 737, 2016,
        ] {
            let definition = common_unimod_definition(id).unwrap();
            let from_composition = definition.composition.monoisotopic_mass();
            assert!(
                (from_composition - f64::from(definition.mass_delta)).abs() < 1.0e-4,
                "UniMod:{id}: composition {from_composition} vs mass {}",
                definition.mass_delta
            );
        }
    }

    /// Every exact transformation adds/removes exactly the heavy atoms (and
    /// isotopes) of its UniMod composition; hydrogens are implicit.
    #[test]
    fn exact_graphs_match_unimod_heavy_atom_composition() {
        let cases: &[(u32, char, ModificationAttachmentSite, usize)] = &[
            (1, 'A', NTerm, 0),
            (1, 'K', Residue, 1),
            (4, 'C', Residue, 1),
            (7, 'N', Residue, 1),
            (7, 'Q', Residue, 1),
            (35, 'M', Residue, 1),
            (28, 'Q', NTerm, 0),
            (28, 'Q', Residue, 0),
            (34, 'K', Residue, 1),
            (34, 'D', Residue, 1),
            (34, 'E', Residue, 1),
            (36, 'K', Residue, 1),
            (37, 'K', Residue, 1),
            (121, 'K', Residue, 1),
            (188, 'K', Residue, 1),
            (188, 'R', Residue, 1),
            (259, 'K', Residue, 1),
            (267, 'R', Residue, 1),
        ];
        for &(id, residue, site, index) in cases {
            let before = heavy_atoms(&residue_graph(residue).unwrap());
            let graph = modified(residue, &[request(id, site, index)])
                .unwrap_or_else(|error| panic!("UniMod:{id} on {residue}: {error}"));
            assert!(graph
                .atoms
                .iter()
                .all(|atom| atom.element != Element::Pseudo));
            let after = heavy_atoms(&graph);
            let c = common_unimod_definition(id).unwrap().composition;
            let expected = [
                c.carbon,
                c.carbon_13,
                c.nitrogen,
                c.nitrogen_15,
                c.oxygen,
                c.sulfur,
                c.phosphorus,
            ];
            let delta: Vec<i16> = after.iter().zip(before).map(|(a, b)| a - b).collect();
            assert_eq!(delta, expected, "UniMod:{id} on {residue} ({site:?})");
            for bond in &graph.bonds {
                assert!(bond.source < graph.atoms.len() && bond.target < graph.atoms.len());
            }
        }
    }

    #[test]
    fn silac_labels_shift_only_the_mass_feature_by_the_label_mass() {
        for (id, residue) in [(188, 'K'), (188, 'R'), (259, 'K'), (267, 'R')] {
            let light = residue_graph(residue).unwrap();
            let heavy = modified(residue, &[request(id, Residue, 2)]).unwrap();
            assert_eq!(light.atoms.len(), heavy.atoms.len());
            assert_eq!(light.bonds, heavy.bonds);
            let mut shift = 0.0f64;
            for (l, h) in light.atoms.iter().zip(&heavy.atoms) {
                let (fl, fh) = (l.features(false, false), h.features(false, false));
                for feature in (0..ATOM_FEATURE_DIM).filter(|&f| f != 1) {
                    assert_eq!(fl[feature].to_bits(), fh[feature].to_bits());
                }
                shift += f64::from(h.atomic_mass()) - f64::from(l.atomic_mass());
                if h.isotope == AtomIsotope::Natural {
                    assert_eq!(fl[1].to_bits(), fh[1].to_bits());
                } else {
                    assert!(fh[1] > fl[1]);
                }
            }
            let label = f64::from(common_unimod_definition(id).unwrap().mass_delta);
            assert!(
                (shift - label).abs() < 1.0e-4,
                "UniMod:{id} on {residue}: {shift} vs {label}"
            );
        }
    }

    #[test]
    fn exact_corpus_structures_are_chemically_specific() {
        let trimethyl = modified('K', &[request(37, Residue, 0)]).unwrap();
        let epsilon = &trimethyl.atoms[8];
        assert_eq!(
            (epsilon.formal_charge, epsilon.is_donor, epsilon.is_acceptor),
            (1, false, false)
        );
        let dimethyl = modified('K', &[request(36, Residue, 0)]).unwrap();
        assert_eq!(
            (dimethyl.atoms[8].is_donor, dimethyl.atoms[8].is_acceptor),
            (false, true)
        );
        let methyl = modified('K', &[request(34, Residue, 0)]).unwrap();
        assert_eq!(
            (methyl.atoms[8].is_donor, methyl.atoms[8].is_acceptor),
            (true, true)
        );

        let pyro = modified('Q', &[request(28, NTerm, 0)]).unwrap();
        assert_eq!(pyro, modified('Q', &[request(28, Residue, 0)]).unwrap());
        assert_eq!(pyro.atoms.len(), 8);
        assert!(
            pyro.bonds.contains(&bond(6, 0, 1.0)),
            "lactam ring closes onto backbone N"
        );
        assert!(!pyro.atoms[0].is_acceptor && pyro.atoms[0].is_donor);

        let glygly = modified('K', &[request(121, Residue, 0)]).unwrap();
        assert_eq!(glygly.atoms.len(), 17);
        assert!(!glygly.atoms[8].is_acceptor, "isopeptide amide nitrogen");

        let ester = modified('E', &[request(34, Residue, 0)]).unwrap();
        let methyl_carbon = ester.atoms.len() - 1;
        let ester_oxygen = ester.bonds.last().unwrap().source;
        assert_eq!(ester.atoms[ester_oxygen].element, Element::O);
        assert_eq!(ester.bonds.last().unwrap().target, methyl_carbon);
    }

    #[test]
    fn heavy_lysine_with_glygly_labels_only_residue_atoms() {
        for order in [[259u32, 121], [121, 259]] {
            let requests: Vec<_> = order.iter().map(|id| request(*id, Residue, 1)).collect();
            let graph = modified('K', &requests).unwrap();
            assert!(graph.atoms[..9]
                .iter()
                .all(|atom| atom.element == Element::O || atom.isotope != AtomIsotope::Natural));
            assert!(graph.atoms[9..]
                .iter()
                .all(|atom| atom.isotope == AtomIsotope::Natural));
        }
    }

    #[test]
    fn unsupported_or_ambiguous_exact_sites_are_rejected_not_approximated() {
        let rejected: &[(u32, char, ModificationAttachmentSite, usize)] = &[
            (34, 'R', Residue, 1), // omega- vs delta-N-methylarginine
            (36, 'R', Residue, 1), // asymmetric vs symmetric dimethylarginine
            (37, 'R', Residue, 1),
            (34, 'H', Residue, 1), // tau vs pi methylhistidine
            (34, 'C', Residue, 1),
            (34, 'A', NTerm, 0),
            (36, 'A', NTerm, 0),
            (36, 'N', Residue, 1),
            (37, 'A', NTerm, 0),
            (34, 'K', CTerm, 1),
            (121, 'T', Residue, 1),
            (121, 'S', Residue, 1),
            (121, 'C', Residue, 1),
            (121, 'A', NTerm, 0),
            (28, 'Q', Residue, 3),
            (28, 'Q', NTerm, 3),
            (28, 'E', NTerm, 0),
            (28, 'Q', CTerm, 0),
            (188, 'L', Residue, 1),
            (188, 'K', NTerm, 0),
            (259, 'R', Residue, 1),
            (267, 'K', Residue, 1),
        ];
        for &(id, residue, site, index) in rejected {
            let error = modified(residue, &[request(id, site, index)]).unwrap_err();
            assert!(
                error.contains("not supported"),
                "UniMod:{id} on {residue}: {error}"
            );
        }
    }

    #[test]
    fn failed_modification_batch_is_atomic_and_retry_does_not_duplicate_shift() {
        let mut graph = modified('K', &[request(1, Residue, 0)]).unwrap();
        let before = graph.clone();
        let shift = ResidueModificationRequest {
            unimod_id: None,
            site: CTerm,
            residue_index: 0,
            mass_delta: 12.345,
        };
        assert!(graph
            .apply_modifications(&[shift, request(121, Residue, 0)])
            .is_err());
        assert_eq!(graph, before);
        graph.apply_modifications(&[shift]).unwrap();
        let mut expected = before;
        expected.add_mass_delta_modification(shift.mass_delta);
        assert_eq!(graph, expected);
    }

    #[test]
    fn pyro_glu_accepts_independent_cterm_shift_in_either_order() {
        let pyro = request(28, NTerm, 0);
        let shift = ResidueModificationRequest {
            unimod_id: None,
            site: CTerm,
            residue_index: 0,
            mass_delta: 12.345,
        };
        let forward = modified('Q', &[pyro, shift]).unwrap();
        assert_eq!(forward, modified('Q', &[shift, pyro]).unwrap());
        let mut expected = modified('Q', &[pyro]).unwrap();
        expected.add_mass_delta_modification(shift.mass_delta);
        assert_eq!(forward, expected);
        assert!(modified('Q', &[pyro, pyro]).is_err());
        assert!(modified('Q', &[pyro, request(1, NTerm, 0)]).is_err());
    }

    #[test]
    fn tmt_side_chain_conflicts_but_nterm_label_is_independent() {
        for label in [737, 2016] {
            for ids in [[label, 121], [121, label]] {
                let requests = ids.map(|id| request(id, Residue, 0));
                assert!(modified('K', &requests)
                    .unwrap_err()
                    .contains("conflicting"));
            }
            for requests in [
                [request(label, NTerm, 0), request(121, Residue, 0)],
                [request(121, Residue, 0), request(label, NTerm, 0)],
            ] {
                assert!(modified('K', &requests).is_ok());
            }
        }
    }

    #[test]
    fn conflicting_or_mismatched_exact_modifications_are_rejected() {
        let conflicts: &[(char, &[(u32, ModificationAttachmentSite)])] = &[
            ('K', &[(34, Residue), (36, Residue)]),
            ('K', &[(1, Residue), (121, Residue)]),
            ('K', &[(121, Residue), (37, Residue)]),
            ('K', &[(259, Residue), (188, Residue)]),
            ('E', &[(34, Residue), (34, Residue)]),
            ('Q', &[(28, NTerm), (1, NTerm)]),
            ('Q', &[(1, NTerm), (28, NTerm)]),
            ('Q', &[(28, NTerm), (7, Residue)]),
        ];
        for (residue, mods) in conflicts {
            let requests: Vec<_> = mods
                .iter()
                .map(|(id, site)| request(*id, *site, 0))
                .collect();
            let error = modified(*residue, &requests).unwrap_err();
            assert!(error.contains("conflicting"), "{residue} {mods:?}: {error}");
        }
        let mut wrong_mass = request(121, Residue, 0);
        wrong_mass.mass_delta = 114.1;
        assert!(modified('K', &[wrong_mass])
            .unwrap_err()
            .contains("disagrees"));
        // Legacy combinations are untouched: two legacy mods on one K still featurize.
        assert!(modified('K', &[request(1, Residue, 0), request(737, Residue, 0)]).is_ok());
    }

    #[test]
    fn exact_modification_support_is_site_specific() {
        assert_eq!(
            exact_graph_modification(4, 'C', ModificationAttachmentSite::Residue),
            Some(ExactGraphModification::CarbamidomethylCysteine)
        );
        assert_eq!(
            exact_graph_modification(35, 'M', ModificationAttachmentSite::Residue),
            Some(ExactGraphModification::MethionineOxidation)
        );
        assert_eq!(
            exact_graph_modification(7, 'Q', ModificationAttachmentSite::Residue),
            Some(ExactGraphModification::AsparagineGlutamineDeamidation)
        );
        assert_eq!(
            exact_graph_modification(1, 'A', ModificationAttachmentSite::NTerm),
            Some(ExactGraphModification::NTerminalAcetylation)
        );
        assert_eq!(
            exact_graph_modification(1, 'K', ModificationAttachmentSite::Residue),
            Some(ExactGraphModification::LysineAcetylation)
        );
        assert_eq!(
            exact_graph_modification(35, 'W', ModificationAttachmentSite::Residue),
            None
        );
    }
}
