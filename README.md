# dl-vs-masked-aes

How many power traces does a neural network need to break a masked AES, and
which countermeasure slows it down the most? I put classical higher-order
attacks and neural networks under the same protocol, on the public ASCAD
traces, then add countermeasures one at a time and measure what each one
costs the attacker.

> **Status: milestone 3 done.** Four attacks, three desynchronisation
> levels, fixed and variable key, 10 seeds per network. Countermeasures I add
> myself come next. The plan and the success criteria are in
> [docs/spec.md](docs/spec.md).

## Milestone 3: a random time shift, the cheapest countermeasure

The ASCAD files come in three versions: aligned, and with every trace
shifted at random by up to 50 or 100 samples. Shifting costs a defender
almost nothing. Here is what it costs each attack:

![GE per desynchronisation](figures/j3_desync.png)

N_GE is the median over 10 seeds, where a seed that never finds the key
counts as infinite (so failures cannot hide behind the lucky seeds):

| Attack | desync 0 | desync 50 | desync 100 |
|---|---|---|---|
| second-order CPA | 412 | never (10,000) | never |
| templates, masks known at profiling | 115 | 4,200 | never |
| MLP, standardised inputs | **135** (10/10 seeds) | never (0/10) | never (0/10) |
| CNN, Zaid et al. | 825 (6/10) | **192** (8/10) | **237** (8/10) |

Every number is in [results/j3_table.csv](results/j3_table.csv), per seed in
[results/j3_runs/](results/j3_runs/).

The three attacks that look at fixed positions collapse. The two classical
ones lose the sample where each share leaks (the SNR drops from 6.3 to the
estimation floor), and the MLP, which gives each sample its own weight, does
no better. The CNN is built for this: its convolution and pooling kernels
are as wide as the shift. So the answer to "does deep learning break
masking?" depends on what comes with the masking. Against masking alone, a
simple MLP or plain templates are enough. Against masking plus a random
shift, the CNN is the only one left standing.

**Fixing the MLP.** In milestone 2 it failed on every seed. I tried three
input scalings and three learning rates, judged on validation traces only
(`scripts/j3_mlp_select.py`): with [0, 1] or raw inputs it fails at every
learning rate, with standardised inputs it works. Its [0, 1] scaling was the
problem, not its size. Retained setting: standardised, 1e-3, 10 epochs.

**What these numbers do not say.**
- Nothing realigns the traces before the classical attacks. A real
  evaluator would try, so "never" means "never without preprocessing".
- The MLP settings were chosen on aligned traces and reused as they are on
  the shifted ones.
- The templates differ a little from milestone 1 (115 against 178): same
  code, but this run reads every trace count instead of a log grid and picks
  20 points of interest instead of 10.
- The desync CNNs were trained on a Kaggle T4 (about 140 and 175 s per seed,
  against an estimated 4 hours on my CPU); everything else on my laptop. The
  device is written in every row of results.

### Variable key: profiling on random keys, attack on a key never seen

With a fixed key, profiling and attack traces share the same key. In a real
evaluation the attacker profiles their own copy of the device with keys they
choose, then attacks someone else's key. ASCAD has a second campaign for
that: 200,000 profiling traces with a random key each, 100,000 attack traces
with one key, 1,400 samples per trace. Each share leaks about four times
less than in the fixed-key files (SNR 1.5 against 6.3), so this is the harder
set.

![GE, variable key](figures/j3_variable.png)

| Attack (variable key) | desync 0 | desync 50 | desync 100 |
|---|---|---|---|
| second-order CPA | 497 | never | never |
| templates, masks known at profiling | 227 | never | never |
| MLP, standardised, lr 1e-4, 30 epochs | **202** (10/10 seeds) | never (0/10) | never (0/10) |
| CNN, standardised, lr 1e-3, 50 epochs | **204** (8/10) | never (0/10) | never (0/10) |

On aligned traces both networks beat the classical attacks, but only just:
about 200 traces against 227 for the templates. On shifted traces nothing
works, the CNN included, while it broke the fixed key in about 200 traces.

**The fixed-key settings did not transfer.** My first run reused them as
they were: every CNN seed and 9 MLP seeds out of 10 stayed at a loss of
ln 256 = 5.545, the value of a network that has learnt nothing. The leakage
was there (templates and CPA found the key), so I checked the pipeline
first: a small MLP fed only the 10 points of highest SNR broke the
validation key in 274 traces after 5 epochs. Then I re-chose the settings on
variable-key validation traces only (`scripts/j3_select.py`, last 5,000
profiling traces, the attack set is never read), keeping for each network
the learning rate and epoch with the lowest mean validation N_GE over the
seeds tried:

- MLP: 1e-4 works, 3e-5 is slower, 1e-5 has barely started after 50
  epochs (2 seeds each). The fixed-key 1e-3 was too high.
- CNN: with [0, 1] inputs it learns nothing at 5e-3, 1e-3 or 5e-4. With
  standardised inputs and 1e-3 it does (validation N_GE 104 at 50 epochs);
  5e-3 still fails. The same lesson as the MLP in the fixed-key case: the
  input scaling matters more than the architecture.
- Desync CNNs: standardised inputs at 1e-3 and 5e-3, one seed each, both
  stay at 5.545. I stopped there.

**What these numbers do not say.**
- "Never" on shifted traces means "never with the settings I tried", not
  "never". Training with random shifts added (data augmentation) is the
  usual cure, and I have not tried it.
- The selection uses 1 or 2 seeds, so the retained settings are reasonable,
  not optimal.
- The desync CNN rows are the 10-seed runs with the fixed-key settings; the
  re-tuned ones were run on one seed only.
- The variable-key CNNs on aligned traces ran on Kaggle CPUs (about 25 min
  per seed); the MLPs about 6.5 min per seed.

## Milestone 2: neural networks, and how much the seed matters

I rebuilt two reference networks in PyTorch from their published
descriptions: the ASCAD "N0" CNN of Zaid et al. (TCHES 2020, 16,952
parameters) and the best MLP shape of the ASCAD paper (6 dense layers of 200,
352,456 parameters). Same protocol as Zaid et al.: 45,000 traces to train,
5,000 only watched, last epoch kept, no early stopping. The networks never
see a mask. 10 seeds for the CNN, 5 for the MLP, all on my laptop CPU.

![networks vs classical attacks](figures/j2_ge_curves.png)

| | seeds that break the key byte in 10,000 traces | N_GE (GE <= 1), median [IQR] of those | N_GE0 (GE = 0) |
|---|---|---|---|
| second-order CPA (milestone 1) | deterministic | 383 | |
| templates (milestone 1) | deterministic | 178 | |
| CNN, Zaid et al. shape | **6 / 10** | 303 [114, 510] | best two seeds: 256 and 261; median of the six: 1,183 |
| MLP, ASCAD shape | **0 / 5** | | |

Per-seed numbers: [results/j2_runs_cnn.csv](results/j2_runs_cnn.csv),
[results/j2_runs_mlp.csv](results/j2_runs_mlp.csv).

**Against the published 191 traces.** Zaid et al. report 191 traces to reach
GE = 0 (quoted by Berreby and Sauvage, arXiv 2309.13170, section 1.3.2; the
publisher and HAL copies refuse automated access, so I could not read the
number at the source). My two best seeds need 256 and 261 traces, within 1.4x
of it. A *typical* seed does not get there: 4 of 10 never break the byte, and
the median of the six that do is 1,183 traces. So the result is reproducible
in the sense that the architecture can reach it, not in the sense that one
training run will.

**Two things I got wrong first.** My first run failed completely. I had
given every layer the He-uniform initialisation named in the authors' code,
but their output layer has no initializer, so Keras used its default
(Glorot-uniform): weights about 5 times smaller on that layer. With the
larger ones the starting loss sat above ln(256). Fixing it was not enough:
seed 0 still failed, and only a per-epoch look at the validation GE showed
that seed 2 converges cleanly while seeds 0 and 1 overfit after a few epochs
and end at or below random on the validation traces (GE around 200 for seeds 0 and 1, where a blind guess gives 127.5).

**The MLP is not a reproduction.** All five seeds fail and the training loss
barely moves (5.527 against ln 256 = 5.545). I fed it the same [0, 1] scaled
traces as the CNN, with the ASCAD learning rate of 1e-5, and that combination
leaves it under-trained after 200 epochs. I report it as it ran rather than
tune it on the attack set; milestone 3 fixes it (the [0, 1] scaling was to blame).

**Cost.** Median training time on CPU (4 threads, torch 2.15): 315 s for the
CNN, 692 s for the MLP. Two runs (CNN seed 4, MLP seed 2) show over 4,000 s
because the laptop went to sleep in the middle; their attack results are
unaffected.

A sanity check worth mentioning: a small MLP given only the 20 points of
interest of milestone 1 breaks the byte in 226 traces. The data pipeline is
fine; what fails is learning from the raw 700 samples.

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
              templates, Walsh-Hadamard mask marginalisation), likelihood.py,
              nn.py (CNN and MLP in PyTorch, one-cycle schedule, training loop)
scripts/      fetch_ascad.py (download + official SHA-256 check),
              j0_synthetic.py, j1_ascad_classical.py, j2_train.py, j2_report.py,
              j3_mlp_select.py, j3_select.py, j3_classical.py, j3_train.py, j3_report.py,
              make_kaggle_bundle.py, kaggle_run.py (GPU training on Kaggle)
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
python scripts/j2_train.py --model cnn --seeds 0 1 2 3 4 5 6 7 8 9   # ~5 min per seed on CPU
python scripts/j2_train.py --model mlp --seeds 0 1 2 3 4             # ~12 min per seed
python scripts/j2_report.py
python scripts/j3_classical.py
python scripts/j3_train.py --data desync0 --model mlp --scaling standard --lr 1e-3 --epochs 10 --seeds 0 1 2 3 4 5 6 7 8 9
python scripts/fetch_ascad.py --variable   # 3 x 418 MB
python scripts/j3_classical.py --variable
python scripts/j3_select.py --data var_desync0 --model mlp --scaling standard --lrs 1e-4 3e-5 1e-5 --epochs 50 --eval-every 5 --seeds 0 1
python scripts/j3_train.py --data var_desync0 --model mlp --scaling standard --lr 1e-4 --epochs 30 --seeds 0 1 2 3 4 5 6 7 8 9
python scripts/j3_train.py --data var_desync0 --model cnn --scaling standard --lr 1e-3 --epochs 50 --seeds 0 1 2 3 4 5 6 7 8 9
python scripts/j3_report.py
```

The desync CNNs need a GPU: `scripts/make_kaggle_bundle.py` packs the code
into a private Kaggle dataset, and one notebook cell runs
`kaggle_run.py --data desync50 --model cnn_d50 --seeds 0 1 ...`, which
downloads ASCAD there and checks the same SHA-256 values.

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
- Zaid, Bossuet, Habrard, Venelli. *Methodology for efficient CNN
  architectures in profiling attacks*. IACR TCHES 2020(1).
- Berreby, Sauvage. *Investigating efficient deep learning architectures for
  side-channel attacks on AES*. arXiv 2309.13170, 2023.
- Egger, Schamberger, Tebelmann, Lippert, Sigl. *A second look at the ASCAD
  databases*. COSADE 2022.
