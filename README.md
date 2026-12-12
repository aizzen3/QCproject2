# Quantum state preparation for optical profiles

How many circuit layers does it take to prepare a sampled optical signal? This project simulates **Gaussian, grating, top-hat and sinc** profiles with Qiskit and investigates how matrix product states (MPS) represent them. The sinc experiments follow the singular values across qubit partitions as the circuit grows, then compare two limits on MPS bond dimension.

## Explore the simulations

Start with a notebook to see how each profile is sampled and encoded. The scripts run larger sweeps. Saved figures and tables can be viewed without installing Python.

| Profile | Notebook | Script | Saved results |
| --- | --- | --- | --- |
| Gaussian | [Gaussian](notebooks/gaussian.ipynb) | [Gaussian sweep](simulations/gaussian.py) | [Centered](results/profiles/gaussian_centered/) · [Earlier run](results/profiles/gaussian/) |
| Periodic grating | [Sharp](notebooks/grating.ipynb) · [Smooth](notebooks/smooth_grating.ipynb) | [Sharp](simulations/grating.py) · [Smooth](simulations/smooth_grating.py) | [Sharp](results/profiles/grating/) · [Smooth](results/profiles/smooth_grating/) |
| Top-hat | [Single rectangular profile and simulation](notebooks/top_hat.ipynb) | Notebook only | Embedded in notebook |
| Positive sinc | [Sinc simulation](notebooks/sinc.ipynb) | [Layer sweep](analysis/sinc_schmidt.py) | [Plots and CSVs](results/schmidt/sinc/) |

For $n$ qubits, the grid has $2^n$ samples. Given a nonnegative signal $f$, the amplitude at index $j$ is $\sqrt{f_j / \sum_k f_k}$. The measurement probabilities therefore reproduce the normalized signal. For sinc, the code samples $\sin(z)/z$, subtracts the sampled minimum and rescales the peak to one. This shift changes the profile and makes the square root well defined.

## Sinc study

### 1. How does the spectrum change with circuit depth?

The [nine-qubit experiment](analysis/sinc_schmidt.py) uses 512 samples over a 16 µm window. For each layer count $L$ from 1 to 20, it builds a preparation circuit $U_L$ and applies its inverse to the target $|\psi\rangle$. Layer zero is the untouched target.

$$
|\chi_L\rangle = U_L^\dagger |\psi\rangle, \qquad
F_L = |\langle 0^{\otimes 9}|\chi_L\rangle|^2
$$

If preparation is exact, the inverse returns the all-zero state. In the [recorded sweep](results/schmidt/sinc/summary_layers.csv), fidelity reached **0.9760 at layer 3** and fell to **0.9327 at layer 20**. Adding layers did not consistently improve this run.

![Fidelity with the all-zero state over 21 layer counts](results/schmidt/sinc/chi_fidelity_zero_vs_layers_9_qubits.png)

At each of the eight cuts, the state is split into left and right groups of qubits. For example, [cut 4](results/schmidt/sinc/quimb_schmidt_cut_4_9_qubits.csv) splits four qubits from five. The CSV columns `chi_s*` track the residual state and `target_s*` give the reference spectrum. Quimb's `schmidt_values` returns **squared singular values**. Take their square roots to compare with the singular values plotted in the [eight-qubit notebook](notebooks/sinc_singular_values.ipynb).

For comparison, see the [Gaussian](results/schmidt/gaussian/) and [grating](results/schmidt/grating/) spectra, or explore [Gaussian bond dimensions](notebooks/gaussian_bonds.ipynb) and [earlier runs](results/gaussian_bonds/).

### 2. What changes at bond dimensions 2 and 3?

The [comparison script](analysis/sinc_bonds.py) reproduces the eight-qubit notebook method with both caps and all seven cuts. It compresses the original target, normalizes it, then builds a circuit for that compressed state. The cap limits the MPS representation used for the target and the residual spectra. It does not directly set a circuit parameter.

| Maximum bond dimension | Squared overlap with original target | Best zero-state fidelity | First layer attaining the maximum |
| ---: | ---: | ---: | ---: |
| 2 | 94.28% | 100.00% | 1 |
| 3 | 99.64% | 98.40% | 7 |

Cap 3 retained more of the original signal. Cap 2 made the compressed state easier to prepare. The 100% entry measures preparation of that compressed state, so it remains compatible with a 94.28% overlap with the original.

The [comparison CSV](results/sinc_bonds.csv) contains one row per cap, layer, cut and singular-value index. Zero-state fidelity is measured before recompressing the residual for spectral analysis. The [exploratory bond notebook](notebooks/sinc_bonds.ipynb) also shows how a numerical cutoff affects retained ranks.

## Run locally

Install [uv](https://docs.astral.sh/uv/) and use Python 3.13. From the repository root, run the following in a POSIX shell. The lockfile includes a GitHub dependency, so the first installation needs network access.

```bash
uv sync --frozen
source .venv/bin/activate
mkdir -p runs
cd runs
export MPLBACKEND=Agg
python ../analysis/sinc_bonds.py
python ../analysis/sinc_schmidt.py
```

Open `runs/sinc_bonds.csv` and `runs/sinc_quimb_schmidt_target_chi_9q/summary_layers.csv` to inspect the two sweeps. Run other scripts from the same directory, for example `python ../simulations/gaussian.py`. Scripts write relative to the working directory. Repeated runs can replace earlier files in `runs/`, while the checked-in [results](results/) stay separate.

For interactive work, open [notebooks](notebooks/) in a Jupyter-compatible editor and select the repository's `.venv/bin/python` kernel. The [split-step exercise](notebooks/exploratory/split_step.ipynb) is separate from the MPS analysis.

[Archive](archive/) preserves an older sinc plot with an incorrect Gaussian title and a historical Slurm launcher. The launcher references a missing `bond_many.py` and is retained for context only.
