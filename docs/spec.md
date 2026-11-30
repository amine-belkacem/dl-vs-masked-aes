# Specification

## Question

Masking is the standard countermeasure against power analysis. Deep learning
attacks have been getting through it with fewer and fewer traces. I want two
numbers, measured under one protocol:

1. how many traces a neural network needs to recover a masked AES key byte,
   compared with the best classical attacks;
2. which countermeasure slows each attack down the most.

And one explanation: does the network really combine the mask and the masked
value, the way a second-order attack does?

## Data

| Set | What it is | Used for |
|---|---|---|
| ASCADv1 fixed key | ATMega8515, first-order Boolean masking, 50k profiling / 10k attack traces, 700 samples | comparison with published results |
| ASCADv1 variable key | same target, random keys during profiling | the realistic case (Egger et al., COSADE 2022, showed that fixed key is easier) |
| ASCADv1 raw traces | full first round | wider windows, simulated shuffling |
| Synthetic | HW leakage + Gaussian noise, d + 1 shares | masking order d = 1, 2, 3 with an exact theory |
| aes128-sidechannel-lab traces (M7) | my post-fit FPGA simulations, naive masking and DOM | simulation vs real silicon |
| ASCADv2 (optional) | STM32, affine masking + shuffling | real countermeasures |

ASCAD is published by ANSSI and CEA under a BSD licence
(<https://github.com/ANSSI-FR/ASCAD>). The files are downloaded by a script and
never committed. Target: z = Sbox(p[2] XOR k[2]), one key byte, not the full key.

## Requirements

| ID | Requirement |
|---|---|
| E1 | Four attacks under one protocol: second-order CPA (centered product), bivariate templates marginalised over the mask, MLP, CNN |
| E2 | Main metric N_GE: smallest trace count from which the guessing entropy stays <= 1, averaged over 100 random draws of the attack set. Success rate reported too |
| E3 | Networks: >= 5 seeds per configuration (10 for final numbers); median, interquartile range and the number of seeds that fail |
| E4 | Countermeasures, >= 4 levels each: noise, desynchronisation, simulated shuffling, masking order d = 1..3 (synthetic). Applied to profiling and attack traces alike |
| E5 | Interpretability: integrated gradients and occlusion against the SNR peaks of mask and masked value, linear probes on hidden layers, Adebayo randomisation check |
| E6 | Cost: GPU hours and parameter count per network |
| E7 | One command per figure, fixed seeds, pinned versions |

## Success criteria

| # | Criterion |
|---|---|
| R1 | Reproduce one published CNN result (ASCADv1 fixed key, no desync) within x2 under the same conditions |
| R2 | N_GE for the four attacks on fixed and variable key, with spread, or an explicit "not broken with N traces" |
| R3 | Synthetic masking: slope of log N_GE vs log sigma within 20 % of theory for d = 1, 2 |
| R4 | >= 4 countermeasures x 4 levels x 2 attacks |
| R5 | Attribution passes the randomisation check; the share of attribution inside the points of interest is reported whatever it is |
| R6 | Green CI, every figure rebuilt by a script, every number backed by a CSV |

Nothing here requires the network to win. If templates match the CNN, that is the result.

## Known limits

One key byte, one 8-bit chip, a simulated (not real) shuffling on ASCADv1, and
published numbers only comparable when the conditions match.
