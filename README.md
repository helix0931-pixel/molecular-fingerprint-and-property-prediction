# D2 — Molecular Fingerprints & Property Prediction

## Overview

This module builds, from first principles, the **Extended-Connectivity Fingerprint (ECFP)** algorithm used to turn a molecule into a fixed-length numeric vector — then uses that vector to predict a real molecular property (water solubility) with a k-Nearest Neighbors classifier.

The goal wasn't to call `rdkit.GetMorganFingerprintAsBitVect()` and move on — it was to understand what that function does internally, by hand-tracing the algorithm on a real molecule before writing any code, then verifying the hand-trace against RDKit's actual output.

## What This Covers

- How a molecule (irregular size, no fixed structure) gets converted into a fixed-length feature vector an ML model can consume
- Atom-level identity at radius 0: element, degree (heavy-atom neighbor count), attached hydrogen count
- How radius-1, radius-2, ... identities are built by folding in neighbors' *previous-radius* identities (not re-deriving from raw atom properties each time) — the actual mechanism behind "extended connectivity"
- Hashing: deterministic, scattering function that turns a variable-shape atom/neighborhood bundle into a single number
- Folding: squashing arbitrarily many hash values into a fixed-length bit vector (and the collision tradeoff that comes with it)
- Tanimoto / Jaccard similarity as the correct way to compare two fingerprints (bit-overlap, not raw hash-value closeness)
- Using a fingerprint as a feature vector for a standard ML classifier (k-NN), including why structural similarity and property similarity can disagree

## Hand-Trace Molecule

1-propanol (`CCCO`) — small enough to trace completely by hand (4 heavy atoms), but with an oxygen that breaks perfect symmetry, so radius matters.

| Atom | Element | Degree | H-count |
|------|---------|--------|---------|
| C1   | C       | 1      | 3       |
| C2   | C       | 2      | 2       |
| C3   | C       | 2      | 2       |
| O4   | O       | 1      | 1       |

Verified against RDKit's `GetDegree()` / `GetTotalNumHs()` — exact match.

## Property-Prediction Experiment

**Task:** predict whether pentanol (`CCCCCO`) is water-soluble, using only 6 labeled molecules and a k-NN classifier built on ECFP fingerprints (radius 2, 1024 bits).

**Training set:**

| Molecule | SMILES | Label |
|---|---|---|
| Methanol | `CO` | Soluble |
| Ethanol | `CCO` | Soluble |
| Propanol | `CCCO` | Soluble |
| Butane | `CCCC` | Insoluble |
| Hexane | `CCCCCC` | Insoluble |
| Benzene | `c1ccccc1` | Insoluble |

**Pipeline:**
1. SMILES → RDKit `Mol` object
2. `Mol` → ECFP fingerprint (radius=2, nBits=1024)
3. Fingerprint → plain Python list → stacked into a NumPy feature table (`X`)
4. Labels → NumPy array (`y`)
5. `KNeighborsClassifier(n_neighbors=3, metric="jaccard")` trained on `(X, y)`
6. Pentanol fingerprinted the same way, predicted with `model.predict(...)`

**Result:** predicted **soluble**, despite pentanol's single nearest neighbor by raw similarity being hexane (an insoluble hydrocarbon) — the 3-neighbor majority vote pulled the other way. This is a genuine, non-cosmetic demonstration of why the choice of `k` changes outcomes in k-NN, not just confidence.

## Key Takeaways

- A fingerprint encodes **structural** similarity (local atom neighborhoods), not **property** similarity directly — the two can disagree, and did here (pentanol structurally resembles hexane more than propanol, since most of its atoms sit in a long plain carbon chain).
- This is exactly the motivation for later modules (M1, M3) that use learned representations instead of a fixed hand-designed fingerprint.
- `k` in k-NN is not a free parameter to ignore — it can flip the prediction.

## Tools

- RDKit (`Chem`, `AllChem`, `DataStructs`)
- scikit-learn (`KNeighborsClassifier`)
- NumPy
- Google Colab

## References

- Rogers & Hahn, "Extended-Connectivity Fingerprints," *J. Chem. Inf. Model.*, 2010
- RDKit documentation — Morgan fingerprint implementation

## Status

✅ Complete — hand-traced, implemented, and verified against RDKit's real output.
done by
SHASHANK R
