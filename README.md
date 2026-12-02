# Geometric criteria for hard neural routing — data and code
Replication materials for *Sharp Geometric Criteria for Stability and Finite Correction in Hard Neural Routing*, Wenbin Hao (Independent Researcher). This is a fixed-feature, single-query affine study, not a full neural memory training run. All query patches are generated deterministically; no dataset download, GPU, training checkpoint or external service is needed to run the numerical code.

## Reproduce
Use Python 3.9 with NumPy 1.26.3, PyTorch 2.8.0 (CPU computation), Matplotlib 3.9.4 and Tectonic 0.17.0 with its standard LaTeX/TikZ bundle. The bundle and Python dependencies must already be installed for an offline run. If using another Python or BLAS, compare numerical values rather than binary file hashes. The verification scripts contain assertions. On a fresh machine install CPU-compatible builds of the packages in `requirements.txt`, and make `tectonic` available on PATH. The following commands run from the root, one at a time:
```sh
python scripts/main_examples.py
python scripts/s12.py
python scripts/s34.py
tectonic --outdir figures figures/Figure_1.tex
```
The Python scripts regenerate the result files; work in a fresh checkout to keep the deposited values available for comparison. Single-thread CPU execution is selected by the scripts. TeX draws the main figure from its geometry and stored coordinates: compare with the separately computed `Figure_1A`, `Figure_1B` and `Figure_1C` in the main results. For data-only use, read the supplied JSON without running Python. The manifest hashes are for the deposited files, not a guarantee of byte-identical PDFs on a different TeX distribution.

## What to open
| Paper item | Script → JSON | Contents |
|---|---|---|
| Tables 1–2 and Figure 1 | `scripts/main_examples.py` → `results/main_examples.json` | Same-spectrum comparison, sharp four-slot and hexagon examples, cone geometry, rival scores, envelope and three-slot threshold. Historical inputs in `inputs/archived_*.json` are never overwritten. |
| S1; Table S1 | `scripts/s12.py` → `results/s12.json` | `S1_symmetry`, `S1_exposure`, `S1_slices`: centered lift, strict exposing margins, two restricted subspaces. PCG64 seed 761903. |
| S2; Figure S1 | Same script/file | `S2_sharpness` and `S2_threshold`: exposing rays and 1,001 near-tie tests. Generates `figures/sharpness_threshold.tex` and the vector PDF. |
| S3; Table S2 | `scripts/s34.py` → `results/s34.json` | `S3` holds patches, score-row/Gram matrices, target, starts, bounds and per-step margins; `S3_summary` gives the aggregate. Generates `tables/s3_table_rows.tex`. |
| S4; Figure S2 | Same script/file | `S4` contains the invariant-region coefficients and the 4,097 states, including the initial state. Generates `figures/invariant_region.pdf`. |

For $T=1$ and a step of 0.1, the three-slot transition occurs at $B/T\approx0.400678555553$. In S3, 18 initially wrong reads reached their target in 1–9 steps; six reads were already correct. In S4, 4,096 updates remained wrong: the all-time result follows from the invariant-region proof, not from extrapolating the trace. Observed maxima are not suprema.

## Provenance and reuse
`inputs/counterfactual_credit.py` is the unmodified frozen hard-READ module; the container, member and extracted-module SHA-256 digests are recorded in `inputs/frozen_read_provenance.json`. No full source release is included. The two archived inputs retain their original environment metadata. The paper and the supplement identify the role of AI-assisted programming and editing. Cite this collection using `CITATION.cff`. No journal acceptance, repository URL, DOI or intellectual-property licence is asserted here. No new licence is granted for the frozen module by this packaging step.
