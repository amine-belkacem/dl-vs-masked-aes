# dl-vs-masked-aes

How many power traces does a neural network need to break a masked AES, and
which countermeasure slows it down the most? I put classical higher-order
attacks and neural networks under the same protocol, on the public ASCAD
traces, then add countermeasures one at a time and measure what each one
costs the attacker.

> **Status: milestone 0.** The attack and metric code is done and checked
> against theory on synthetic traces. No real traces and no neural network
> yet. The plan and the success criteria are in [docs/spec.md](docs/spec.md).

## What milestone 0 checks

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
              metrics.py (rank, GE, success rate, N_GE), snr.py
scripts/      j0_synthetic.py: regenerates every number and figure above
tests/        pytest, hand-computed expected values
results/      CSV behind every figure
figures/      PNG, generated, never edited by hand
```

## Run it

```bash
pip install -r requirements-dev.txt
pip install -e . --no-deps
python -m pytest
python scripts/j0_synthetic.py
```

The full script takes about 40 s on my laptop.

## Data and licences

ASCAD is published by ANSSI and CEA under a BSD licence
(<https://github.com/ANSSI-FR/ASCAD>). From milestone 1 on it is downloaded by a
script and never stored in this repository. The code here is MIT.

## References

- Benadjila, Prouff, Strullu, Cagli, Dumas. *Deep learning for side-channel
  analysis and introduction to ASCAD database*. Journal of Cryptographic
  Engineering, 2020.
- Prouff, Rivain, Bévan. *Statistical analysis of second order differential
  power analysis*. IEEE Transactions on Computers, 2009.
- Egger, Schamberger, Tebelmann, Lippert, Sigl. *A second look at the ASCAD
  databases*. COSADE 2022.
