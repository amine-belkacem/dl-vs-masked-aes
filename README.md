# dl-vs-masked-aes

How many power traces does a neural network need to break a masked AES, and
which countermeasure slows it down the most? I put classical higher-order
attacks and neural networks under the same protocol, on the public ASCAD
traces, then add countermeasures one at a time and measure what each one
costs the attacker.

> **Status: milestone 1.** Classical attacks run on the real ASCAD traces.
> No neural network yet. The plan and the success criteria are in
> [docs/spec.md](docs/spec.md).

## Milestone 1: classical attacks on real traces

ASCADv1, fixed key, no desynchronisation: an ATMega8515 running a
first-order masked AES, 50,000 profiling and 10,000 attack traces of 700
samples. Target: z = Sbox(p[2] XOR k[2]), whose true key byte is 0xE0.

**Which mask?** The file stores 16 mask bytes per trace but does not say
which one protects z. I computed the SNR of every sample for z XOR masks[j]
and masks[j], j = 0..15. Only j = 0 and j = 15 stand out, so masks[0] is
r[2] and the stored masks start at byte 2. z alone stays at the estimation
floor (0.006 against 255 / 50,000 = 0.005): first-order masking holds.

![SNR of each share](figures/j1_snr.png)

**Protocol.** Every hyperparameter (number of points of interest per share)
was picked on a validation split of the *profiling* set (fit on 45,000,
validate on 5,000), never on the attack set. The winners were then rebuilt
on the 50,000 profiling traces and run on the 10,000 attack traces, 100
random orderings.

| Attack | What it needs | N_GE |
|---|---|---|
| second-order CPA, centered product, 1 pair (samples 517 x 156) | masks of the profiling set to place the two POIs, nothing at attack time | **383 traces** |
| Gaussian templates on each share, mask summed out (10 POIs per share) | masks of the profiling set | **178 traces** |

![GE on the attack set](figures/j1_ge_curves.png)

Two things to keep in mind before comparing these numbers with anything:

- both attacks use the profiling masks, which a real attacker on a real
  device usually does not have. This is the evaluator's view, and the
  reference that the networks of milestone 2 (which never see a mask) have
  to be judged against;
- the second-order CPA is "POI-profiled": it knows where the two shares
  leak. A blind version would have to search the 244,650 sample pairs.

The template attack has one detail I like: summing over the 256 masks for
each key guess is an XOR convolution, and the Walsh-Hadamard transform turns
it into a product, like an FFT does for an ordinary convolution
(`templates.xor_convolve`).

## Milestone 0: the code checked against theory

Before touching real traces I wanted a case where I know the right answer.
The synthetic generator splits z = Sbox(p XOR k) into d + 1 Boolean shares,
each leaking its Hamming weight plus Gaussian noise. For that model I derived
the correlation a centered-product attack should see:

    rho(d, sigma) = sqrt(2 * 4^-d) / (2 + sigma^2)^((d+1)/2)

(the derivation is in the docstring of `synth.theoretical_rho`). Measured on
200,000 traces, every point lands within 2.1 standard errors of it:

![measured vs theoretical correlation](figures/j0_rho_vs_sigma.png)

Then the three cases every masked-AES study should start with, at sigma = 1,
100 random attack sets each:

![guessing entropy against traces](figures/j0_ge_curves.png)

| Case | N_GE (GE stays <= 1) |
|---|---|
| no masking, first-order CPA | 15 traces |
| first-order masking, first-order CPA | not reached in 5,000 (GE stays around 127, a random guess) |
| first-order masking, second-order CPA | 333 traces |

The grey curve is the negative control: masking does its job against a
first-order attack. The violet one is why masking alone is not the end of the
story. Raw numbers: [results/](results/).

One detail in the metric matters more than it looks: with zero information
all 256 key scores are equal, and a naive "number of keys scored above the
true key" rank says 0, i.e. key found. I count ties as half, so a blind guess
gets rank 127.5 as it should. When I broke this rule on purpose, two tests
caught it.

## Layout

```
src/dlmask/   aes.py (S-box, HW), synth.py (masked traces + theory),
              cpa.py (first and higher-order CPA, one pass for all trace counts),
              metrics.py (rank, GE, success rate, N_GE), snr.py (SNR, POI choice),
              ascad.py (loader + label check), templates.py (pooled Gaussian
              templates, Walsh-Hadamard mask marginalisation), likelihood.py
scripts/      fetch_ascad.py (download + official SHA-256 check),
              j0_synthetic.py, j1_ascad_classical.py: every number and figure
tests/        pytest, hand-computed expected values
results/      CSV behind every figure
figures/      PNG, generated, never edited by hand
```

## Run it

```bash
pip install -r requirements-dev.txt
pip install -e . --no-deps
python -m pytest
python scripts/j0_synthetic.py          # ~40 s
python scripts/fetch_ascad.py --raw     # 4.4 GB download, ~6.2 GB kept on disk
python scripts/j1_ascad_classical.py    # ~80 s
```

Python 3.12 (h5py has no wheel for 3.15 yet).

## Data and licences

ASCAD is published by ANSSI and CEA under a BSD licence
(<https://github.com/ANSSI-FR/ASCAD>). `scripts/fetch_ascad.py` downloads it and checks
every file against the SHA-256 values of the official Readme; it is never
stored in this repository. The code here is MIT.

## References

- Benadjila, Prouff, Strullu, Cagli, Dumas. *Deep learning for side-channel
  analysis and introduction to ASCAD database*. Journal of Cryptographic
  Engineering, 2020.
- Prouff, Rivain, Bévan. *Statistical analysis of second order differential
  power analysis*. IEEE Transactions on Computers, 2009.
- Egger, Schamberger, Tebelmann, Lippert, Sigl. *A second look at the ASCAD
  databases*. COSADE 2022.
