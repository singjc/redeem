#pragma once

#include <cstddef>
#include <cstdint>

// Canonical slim Foundation v3 tensor contract shared with
// crates/redeem-foundation-featurizer. All flat buffers are row-major.
namespace RedeemFoundationV3 {

constexpr std::size_t MaxSequenceLength = 64;
constexpr std::size_t MaxAtomsPerResidue = 24;
constexpr std::size_t AtomFeatureDimension = 12;

struct Shape {
  std::size_t batch_size;
  std::size_t sequence_length = MaxSequenceLength;
  std::size_t atoms_per_residue = MaxAtomsPerResidue;
  std::size_t atom_feature_dimension = AtomFeatureDimension;
};

// Scalar context fields occur in this order in the ONNX adapter contract.
enum class ContextField : std::size_t {
  InstrumentIds = 0,
  Charge = 1,
  ChargePresent = 2,
  PrecursorMz = 3,
  PrecursorMzPresent = 4,
  Nce = 5,
  NcePresent = 6,
  InstrumentPresent = 7,
};

inline constexpr std::size_t atom_features_size(const Shape& s) {
  return s.batch_size * s.sequence_length * s.atoms_per_residue *
         s.atom_feature_dimension;
}

inline constexpr std::size_t adjacency_size(const Shape& s) {
  return s.batch_size * s.sequence_length * s.atoms_per_residue *
         s.atoms_per_residue;
}

inline constexpr std::size_t atom_mask_size(const Shape& s) {
  return s.batch_size * s.sequence_length * s.atoms_per_residue;
}

inline constexpr std::size_t residue_tensor_size(const Shape& s) {
  return s.batch_size * s.sequence_length;
}

inline constexpr std::size_t atom_features_offset(const Shape& s,
                                                   std::size_t batch,
                                                   std::size_t residue,
                                                   std::size_t atom,
                                                   std::size_t feature) {
  return (((batch * s.sequence_length + residue) * s.atoms_per_residue + atom) *
          s.atom_feature_dimension) + feature;
}

inline constexpr std::size_t adjacency_offset(const Shape& s,
                                               std::size_t batch,
                                               std::size_t residue,
                                               std::size_t source_atom,
                                               std::size_t target_atom) {
  return (((batch * s.sequence_length + residue) * s.atoms_per_residue +
           source_atom) * s.atoms_per_residue) + target_atom;
}

inline constexpr std::size_t atom_mask_offset(const Shape& s,
                                               std::size_t batch,
                                               std::size_t residue,
                                               std::size_t atom) {
  return ((batch * s.sequence_length + residue) * s.atoms_per_residue) + atom;
}

inline constexpr std::size_t residue_offset(const Shape& s,
                                             std::size_t batch,
                                             std::size_t residue) {
  return batch * s.sequence_length + residue;
}

// FoundationModification.residue_index is zero-based. N-terminal
// modifications attach to residue zero and C-terminal modifications attach to
// the final residue until explicit terminal graph nodes are introduced.
struct ModificationSite {
  enum class Kind : std::uint8_t { Residue, NTerm, CTerm };
  Kind kind;
  std::size_t residue_index;
};

}  // namespace RedeemFoundationV3
