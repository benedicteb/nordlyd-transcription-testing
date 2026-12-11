# Comparisons

## Primary (pre-registered, lenient scoring)

diff = WER(A) − WER(B) in percentage points (negative = A better), paired over the same utterances and divided by the same reference word counts (noise_probe row: hallucinated words per clip). 95% CI: paired cluster bootstrap (10 000). p_perm: paired cluster sign-flip permutation test (100 000), p = (k+1)/(N+1). p_holm: Holm over this table only. clusters A/B better: speakers (FLEURS: sentences; probe: clips) where A resp. B is better. verdict (pre-registered rule): a winner only if p_holm < 0.05 and the sign holds under every sensitivity scoring below; otherwise 'no clear difference'. If the FLEURS positive control (NB-Whisper vs OpenAI Whisper) is not 'A better', all other verdicts are suspended. NB Samtale rows cluster by connected speaker/recording groups.

| A                      | B                               | dataset                               |   n | diff (95% CI)         | clusters A/B better   |   p_perm |   p_holm | verdict             | question                                                 | status   |
|:-----------------------|:--------------------------------|:--------------------------------------|----:|:----------------------|:----------------------|---------:|---------:|:--------------------|:---------------------------------------------------------|:---------|
| nordlyd-1.7b-ro        | nb-whisper-large-beam5          | fleurs_nb                             | 357 | -0.58 [-1.10, -0.07]  | 71/46 of 247          |  0.02832 |  0.08496 | no clear difference | Nordlyd 1.7B vs NB-Whisper large: read speech            | ok       |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5          | samtale_nb!nooverlap                  | 503 | -7.54 [-9.22, -6.05]  | 13/0 of 13            |  0.00021 |  0.00147 | A better            | … spontaneous Bokmål (NB-anchored)                       | ok       |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5          | samtale_nn!nooverlap                  | 176 | -9.61 [-11.58, -5.70] | 9/0 of 10             |  0.00383 |  0.01915 | A better            | … spontaneous Nynorsk (NB-anchored)                      | ok       |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim-beam5 | samtale_nb@verbatim!nooverlap+vbclean | 449 | +0.61 [-0.26, +1.29]  | 5/8 of 13             |  0.2027  |  0.2027  | no clear difference | verbatim vs verbatim, spontaneous Bokmål                 | ok       |
| nordlyd-0.6b-ro        | nb-whisper-medium-beam5         | fleurs_nb                             | 357 | -0.74 [-1.45, -0.13]  | 71/47 of 247          |  0.02923 |  0.08496 | no clear difference | size-matched (~0.78B vs ~0.76B): read                    | ok       |
| nordlyd-0.6b-ro        | nb-whisper-medium-beam5         | samtale_nb!nooverlap                  | 503 | -8.23 [-9.82, -6.10]  | 11/1 of 13            |  0.00265 |  0.0159  | A better            | size-matched: spontaneous                                | ok       |
| nb-whisper-large-beam5 | whisper-large-v3-beam5          | fleurs_nb                             | 357 | -2.39 [-3.17, -1.64]  | 103/39 of 247         |  1e-05   |  9e-05   | A better            | positive control: NB's data vs OpenAI's, read            | ok       |
| nb-whisper-large-beam5 | whisper-large-v3-beam5          | samtale_nb!nooverlap                  | 503 | +3.33 [+1.64, +5.29]  | 2/10 of 13            |  0.00755 |  0.0302  | B better            | positive control: spontaneous                            | ok       |
| nordlyd-1.7b-ro        | nb-whisper-large                | noise_probe                           | 144 | -1.90 [-3.43, -0.85]  | 25/0 of 56            |  1e-05   |  9e-05   | A better            | hallucinated words per clip on non-speech (raw decoders) | ok       |

## Sensitivity of the primary comparisons (diff in pp, 95% CI)

Does each primary result keep its sign under every scoring? strict = basic normaliser, primary reference; lenient = headline; dedup = lenient with repetitions collapsed on both sides; no runaway = utterances where either system ran away removed; capped = mean per-clip WER capped at 100 %; no-digit clips = only clips whose reference has no digits.

| A                      | B                               | dataset                               | strict                | lenient               | dedup                 | lenient, no runaway in either   | capped per-clip mean   | lenient, no-digit clips   | robust_sign   |
|:-----------------------|:--------------------------------|:--------------------------------------|:----------------------|:----------------------|:----------------------|:--------------------------------|:-----------------------|:--------------------------|:--------------|
| nordlyd-1.7b-ro        | nb-whisper-large-beam5          | fleurs_nb                             | -0.12 [-0.78, +0.51]  | -0.58 [-1.11, -0.08]  | -0.58 [-1.10, -0.09]  | -0.58 [-1.11, -0.09]            | -0.57 [-1.21, +0.02]   | -0.42 [-0.95, +0.11]      | True          |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5          | samtale_nb!nooverlap                  | -6.93 [-8.80, -5.36]  | -7.54 [-9.24, -6.08]  | -7.68 [-9.51, -6.12]  | -7.54 [-9.22, -6.07]            | -5.77 [-7.68, -4.38]   | -7.99 [-9.58, -6.58]      | True          |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5          | samtale_nn!nooverlap                  | -9.08 [-11.06, -5.20] | -9.61 [-11.61, -5.55] | -9.93 [-11.91, -5.74] | -9.61 [-11.57, -5.56]           | -7.48 [-9.62, -3.89]   | -9.53 [-12.11, -4.90]     | True          |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim-beam5 | samtale_nb@verbatim!nooverlap+vbclean | +1.92 [+1.38, +2.43]  | +0.61 [-0.26, +1.31]  | +0.09 [-0.69, +0.80]  | +0.61 [-0.28, +1.29]            | +0.12 [-0.98, +1.19]   | +0.61 [-0.27, +1.29]      | True          |
| nordlyd-0.6b-ro        | nb-whisper-medium-beam5         | fleurs_nb                             | +0.24 [-0.67, +1.11]  | -0.74 [-1.43, -0.12]  | -0.74 [-1.43, -0.12]  | -0.74 [-1.43, -0.12]            | -0.66 [-1.40, +0.10]   | -1.05 [-1.91, -0.30]      | False         |
| nordlyd-0.6b-ro        | nb-whisper-medium-beam5         | samtale_nb!nooverlap                  | -7.63 [-9.27, -5.42]  | -8.23 [-9.88, -6.02]  | -8.41 [-9.97, -6.19]  | -8.23 [-9.82, -6.12]            | -6.84 [-8.46, -5.27]   | -8.57 [-10.37, -6.42]     | True          |
| nb-whisper-large-beam5 | whisper-large-v3-beam5          | fleurs_nb                             | -2.11 [-2.92, -1.31]  | -2.39 [-3.17, -1.62]  | -2.39 [-3.17, -1.62]  | -2.39 [-3.16, -1.63]            | -2.72 [-3.66, -1.80]   | -2.78 [-3.64, -1.94]      | True          |
| nb-whisper-large-beam5 | whisper-large-v3-beam5          | samtale_nb!nooverlap                  | +2.72 [+1.00, +4.56]  | +3.33 [+1.64, +5.26]  | +3.39 [+1.69, +5.32]  | +3.38 [+1.75, +5.25]            | +0.82 [-1.30, +3.25]   | +3.31 [+1.70, +5.27]      | True          |
| nordlyd-1.7b-ro        | nb-whisper-large                | noise_probe                           | nan                   | nan                   | nan                   | nan                             | nan                    | nan                       | True          |

## Exploratory (not corrected for multiple testing; descriptive)

| A                      | B                                  | dataset                | scoring   |    n |   clusters | diff (95% CI)           |   p_perm |
|:-----------------------|:-----------------------------------|:-----------------------|:----------|-----:|-----------:|:------------------------|---------:|
| nordlyd-1.7b-ro        | nb-whisper-large                   | fleurs_nb              | strict    |  357 |        247 | -0.16 [-0.85, +0.50]    |   0.6796 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | fleurs_nb              | lenient   |  357 |        247 | -0.58 [-1.08, -0.09]    |   0.0309 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | fleurs_nb              | dedup     |  357 |        247 | -0.58 [-1.08, -0.08]    |   0.0286 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_nb             | strict    |  766 |         13 | -8.69 [-11.25, -6.35]   |   0.0004 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_nb             | lenient   |  766 |         13 | -9.24 [-11.73, -7.04]   |   0.0004 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_nb             | dedup     |  766 |         13 | -9.51 [-12.16, -7.14]   |   0.0006 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_nb@verbatim    | strict    |  766 |         13 | -8.48 [-10.89, -6.37]   |   0.0003 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_nb@verbatim    | lenient   |  766 |         13 | -8.70 [-11.10, -6.67]   |   0.0004 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_nb@verbatim    | dedup     |  766 |         13 | -8.92 [-11.48, -6.77]   |   0.0004 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_nn             | strict    |  258 |         10 | -11.71 [-14.46, -5.97]  |   0.0021 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_nn             | lenient   |  258 |         10 | -12.24 [-15.00, -6.50]  |   0.0022 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_nn             | dedup     |  258 |         10 | -12.54 [-15.44, -6.51]  |   0.0018 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_nn@verbatim    | strict    |  258 |         10 | -10.79 [-13.52, -5.15]  |   0.0016 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_nn@verbatim    | lenient   |  258 |         10 | -11.25 [-13.98, -5.82]  |   0.0021 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_nn@verbatim    | dedup     |  258 |         10 | -11.48 [-14.20, -5.93]  |   0.002  |
| nordlyd-1.7b-ro        | nb-whisper-large                   | npsc_nb                | strict    | 1000 |         78 | -6.79 [-7.68, -6.01]    |   0.0001 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | npsc_nb                | lenient   | 1000 |         78 | -6.49 [-7.31, -5.78]    |   0.0001 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | npsc_nb                | dedup     | 1000 |         78 | -6.54 [-7.38, -5.84]    |   0.0001 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | npsc_nn                | strict    |  791 |         13 | -7.44 [-15.33, -4.21]   |   0.0003 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | npsc_nn                | lenient   |  791 |         13 | -7.88 [-16.58, -4.26]   |   0.0002 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | npsc_nn                | dedup     |  791 |         13 | -7.63 [-15.46, -4.35]   |   0.0003 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | nst                    | strict    |  991 |         74 | -1.08 [-1.57, -0.59]    |   0.0001 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | nst                    | lenient   |  991 |         74 | -1.87 [-2.36, -1.41]    |   0.0001 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | nst                    | dedup     |  991 |         74 | -1.87 [-2.36, -1.41]    |   0.0001 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | fleurs_noisy           | strict    | 1080 |        120 | -2.61 [-4.26, -1.21]    |   0.0004 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | fleurs_noisy           | lenient   | 1080 |        120 | -2.60 [-4.04, -1.37]    |   0.0001 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | fleurs_noisy           | dedup     | 1080 |        120 | -2.60 [-4.05, -1.39]    |   0.0001 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | fleurs_padded          | strict    |   40 |         38 | +0.66 [-1.59, +2.77]    |   0.6414 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | fleurs_padded          | lenient   |   40 |         38 | -0.80 [-2.63, +0.88]    |   0.4745 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | fleurs_padded          | dedup     |   40 |         38 | -0.80 [-2.61, +0.86]    |   0.4598 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | channel                | strict    |  480 |         72 | -6.05 [-8.96, -3.45]    |   0.0001 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | channel                | lenient   |  480 |         72 | -6.71 [-9.71, -4.06]    |   0.0001 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | channel                | dedup     |  480 |         72 | -6.76 [-9.96, -4.04]    |   0.0001 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | fleurs_trunc           | strict    |  120 |        120 | -0.48 [-1.79, +0.77]    |   0.5128 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | fleurs_trunc           | lenient   |  120 |        120 | -0.71 [-1.96, +0.46]    |   0.2859 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | fleurs_trunc           | dedup     |  120 |        120 | -0.71 [-1.96, +0.41]    |   0.2853 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_trunc          | strict    |  120 |         13 | -7.34 [-11.48, -3.89]   |   0.0105 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_trunc          | lenient   |  120 |         13 | -7.90 [-12.02, -4.71]   |   0.0051 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_trunc          | dedup     |  120 |         13 | -8.07 [-12.46, -4.79]   |   0.0048 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_trunc@verbatim | strict    |  120 |         13 | -7.14 [-11.03, -4.25]   |   0.0043 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_trunc@verbatim | lenient   |  120 |         13 | -7.36 [-11.56, -4.28]   |   0.0053 |
| nordlyd-1.7b-ro        | nb-whisper-large                   | samtale_trunc@verbatim | dedup     |  120 |         13 | -7.50 [-11.62, -4.45]   |   0.0052 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | fleurs_nb              | strict    |  357 |        247 | -1.05 [-1.72, -0.40]    |   0.003  |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | fleurs_nb              | lenient   |  357 |        247 | -1.43 [-1.98, -0.89]    |   0.0001 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | fleurs_nb              | dedup     |  357 |        247 | -1.41 [-1.93, -0.90]    |   0.0001 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | samtale_nb             | strict    |  766 |         13 | +2.35 [+1.79, +3.11]    |   0.0003 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | samtale_nb             | lenient   |  766 |         13 | +0.72 [+0.14, +1.47]    |   0.0372 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | samtale_nb             | dedup     |  766 |         13 | -0.06 [-0.66, +0.70]    |   0.912  |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | samtale_nb@verbatim    | strict    |  766 |         13 | +1.97 [+1.50, +2.52]    |   0.0015 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | samtale_nb@verbatim    | lenient   |  766 |         13 | +0.82 [+0.04, +1.49]    |   0.0582 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | samtale_nb@verbatim    | dedup     |  766 |         13 | +0.14 [-0.55, +0.84]    |   0.6836 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | samtale_nn             | strict    |  258 |         10 | +2.80 [+0.35, +6.93]    |   0.0523 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | samtale_nn             | lenient   |  258 |         10 | +0.74 [-1.08, +4.09]    |   0.5137 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | samtale_nn             | dedup     |  258 |         10 | +0.06 [-1.58, +3.36]    |   0.9801 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | samtale_nn@verbatim    | strict    |  258 |         10 | +3.00 [+1.00, +6.45]    |   0.0225 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | samtale_nn@verbatim    | lenient   |  258 |         10 | +1.19 [-0.22, +4.04]    |   0.1814 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | samtale_nn@verbatim    | dedup     |  258 |         10 | +0.56 [-0.76, +3.27]    |   0.5552 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | npsc_nb                | strict    | 1000 |         78 | +2.72 [+2.21, +3.19]    |   0.0001 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | npsc_nb                | lenient   | 1000 |         78 | +1.67 [+1.25, +2.09]    |   0.0001 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | npsc_nb                | dedup     | 1000 |         78 | +1.54 [+1.12, +1.93]    |   0.0001 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | npsc_nn                | strict    |  791 |         13 | +6.77 [+5.56, +7.65]    |   0.0003 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | npsc_nn                | lenient   |  791 |         13 | +5.56 [+4.81, +6.37]    |   0.0006 |
| nordlyd-1.7b-vb        | nb-whisper-large-verbatim          | npsc_nn                | dedup     |  791 |         13 | +5.47 [+4.73, +6.40]    |   0.0004 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | fleurs_nb              | strict    |  357 |        247 | +0.25 [-0.65, +1.15]    |   0.6029 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | fleurs_nb              | lenient   |  357 |        247 | -0.80 [-1.49, -0.16]    |   0.0173 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | fleurs_nb              | dedup     |  357 |        247 | -0.80 [-1.48, -0.15]    |   0.0161 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | samtale_nb             | strict    |  766 |         13 | -8.69 [-10.98, -6.46]   |   0.0009 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | samtale_nb             | lenient   |  766 |         13 | -9.22 [-11.45, -7.00]   |   0.0011 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | samtale_nb             | dedup     |  766 |         13 | -9.51 [-11.83, -7.23]   |   0.001  |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | samtale_nb@verbatim    | strict    |  766 |         13 | -8.56 [-10.74, -6.44]   |   0.0012 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | samtale_nb@verbatim    | lenient   |  766 |         13 | -8.74 [-10.94, -6.67]   |   0.0008 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | samtale_nb@verbatim    | dedup     |  766 |         13 | -8.98 [-11.21, -6.81]   |   0.0008 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | samtale_nn             | strict    |  258 |         10 | -19.99 [-23.42, -12.82] |   0.0023 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | samtale_nn             | lenient   |  258 |         10 | -20.79 [-24.34, -13.61] |   0.0026 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | samtale_nn             | dedup     |  258 |         10 | -21.41 [-25.05, -13.83] |   0.001  |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | samtale_nn@verbatim    | strict    |  258 |         10 | -18.31 [-21.81, -11.16] |   0.002  |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | samtale_nn@verbatim    | lenient   |  258 |         10 | -19.03 [-22.68, -11.78] |   0.0027 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | samtale_nn@verbatim    | dedup     |  258 |         10 | -19.50 [-23.21, -11.96] |   0.0025 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | npsc_nb                | strict    | 1000 |         78 | -5.89 [-6.80, -5.05]    |   0.0001 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | npsc_nb                | lenient   | 1000 |         78 | -5.54 [-6.44, -4.72]    |   0.0001 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | npsc_nb                | dedup     | 1000 |         78 | -5.57 [-6.45, -4.75]    |   0.0001 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | npsc_nn                | strict    |  791 |         13 | -5.70 [-13.74, -2.15]   |   0.0055 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | npsc_nn                | lenient   |  791 |         13 | -5.73 [-14.16, -2.20]   |   0.0035 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | npsc_nn                | dedup     |  791 |         13 | -5.77 [-14.01, -2.24]   |   0.0042 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | nst                    | strict    |  991 |         74 | -0.58 [-1.05, -0.15]    |   0.0133 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | nst                    | lenient   |  991 |         74 | -1.40 [-1.88, -0.97]    |   0.0001 |
| nordlyd-0.6b-ro        | nb-whisper-medium                  | nst                    | dedup     |  991 |         74 | -1.40 [-1.87, -0.97]    |   0.0001 |
| nordlyd-0.6b-ro        | nb-whisper-large-distil-turbo-beta | fleurs_nb              | strict    |  357 |        247 | -1.69 [-2.95, -0.57]    |   0.0029 |
| nordlyd-0.6b-ro        | nb-whisper-large-distil-turbo-beta | fleurs_nb              | lenient   |  357 |        247 | -2.80 [-3.95, -1.86]    |   0.0001 |
| nordlyd-0.6b-ro        | nb-whisper-large-distil-turbo-beta | fleurs_nb              | dedup     |  357 |        247 | -2.39 [-3.06, -1.71]    |   0.0001 |
| nordlyd-0.6b-ro        | nb-whisper-large-distil-turbo-beta | samtale_nb             | strict    |  766 |         13 | -5.58 [-6.70, -4.08]    |   0.0008 |
| nordlyd-0.6b-ro        | nb-whisper-large-distil-turbo-beta | samtale_nb             | lenient   |  766 |         13 | -6.08 [-7.15, -4.49]    |   0.0008 |
| nordlyd-0.6b-ro        | nb-whisper-large-distil-turbo-beta | samtale_nb             | dedup     |  766 |         13 | -6.26 [-7.36, -4.60]    |   0.0005 |
| nordlyd-0.6b-ro        | nb-whisper-large-distil-turbo-beta | samtale_nb@verbatim    | strict    |  766 |         13 | -5.47 [-6.49, -3.98]    |   0.0005 |
| nordlyd-0.6b-ro        | nb-whisper-large-distil-turbo-beta | samtale_nb@verbatim    | lenient   |  766 |         13 | -5.76 [-6.78, -4.20]    |   0.0006 |
| nordlyd-0.6b-ro        | nb-whisper-large-distil-turbo-beta | samtale_nb@verbatim    | dedup     |  766 |         13 | -5.91 [-7.01, -4.31]    |   0.0007 |
| nordlyd-0.6b-ro        | nb-whisper-large-distil-turbo-beta | npsc_nb                | strict    | 1000 |         78 | -6.12 [-7.10, -5.29]    |   0.0001 |
| nordlyd-0.6b-ro        | nb-whisper-large-distil-turbo-beta | npsc_nb                | lenient   | 1000 |         78 | -5.68 [-6.62, -4.85]    |   0.0001 |
| nordlyd-0.6b-ro        | nb-whisper-large-distil-turbo-beta | npsc_nb                | dedup     | 1000 |         78 | -5.59 [-6.52, -4.77]    |   0.0001 |
| nordlyd-0.6b-ro        | nb-whisper-large-distil-turbo-beta | nst                    | strict    |  991 |         74 | -1.49 [-2.04, -0.97]    |   0.0001 |
| nordlyd-0.6b-ro        | nb-whisper-large-distil-turbo-beta | nst                    | lenient   |  991 |         74 | -2.19 [-2.72, -1.68]    |   0.0001 |
| nordlyd-0.6b-ro        | nb-whisper-large-distil-turbo-beta | nst                    | dedup     |  991 |         74 | -2.17 [-2.71, -1.65]    |   0.0001 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | fleurs_nb              | strict    |  357 |        247 | -2.05 [-3.07, -1.05]    |   0.0001 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | fleurs_nb              | lenient   |  357 |        247 | -3.44 [-4.25, -2.63]    |   0.0001 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | fleurs_nb              | dedup     |  357 |        247 | -3.44 [-4.27, -2.63]    |   0.0001 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | samtale_nb             | strict    |  766 |         13 | -5.99 [-7.32, -4.53]    |   0.0006 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | samtale_nb             | lenient   |  766 |         13 | -6.02 [-7.41, -4.47]    |   0.0002 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | samtale_nb             | dedup     |  766 |         13 | -6.16 [-7.64, -4.54]    |   0.0002 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | samtale_nb@verbatim    | strict    |  766 |         13 | -5.52 [-6.80, -4.15]    |   0.0006 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | samtale_nb@verbatim    | lenient   |  766 |         13 | -5.57 [-6.85, -4.15]    |   0.0003 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | samtale_nb@verbatim    | dedup     |  766 |         13 | -5.68 [-7.04, -4.17]    |   0.0006 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | samtale_nn             | strict    |  258 |         10 | -16.87 [-21.60, -12.51] |   0.0022 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | samtale_nn             | lenient   |  258 |         10 | -17.50 [-21.97, -13.34] |   0.0019 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | samtale_nn             | dedup     |  258 |         10 | -18.14 [-22.88, -13.74] |   0.002  |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | samtale_nn@verbatim    | strict    |  258 |         10 | -14.50 [-18.04, -10.81] |   0.0019 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | samtale_nn@verbatim    | lenient   |  258 |         10 | -15.25 [-18.79, -11.70] |   0.0018 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | samtale_nn@verbatim    | dedup     |  258 |         10 | -15.69 [-19.29, -12.11] |   0.0014 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | npsc_nb                | strict    | 1000 |         78 | -6.10 [-7.59, -4.82]    |   0.0001 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | npsc_nb                | lenient   | 1000 |         78 | -6.08 [-7.47, -4.80]    |   0.0001 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | npsc_nb                | dedup     | 1000 |         78 | -6.11 [-7.50, -4.81]    |   0.0001 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | npsc_nn                | strict    |  791 |         13 | -19.84 [-30.60, -15.07] |   0.0002 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | npsc_nn                | lenient   |  791 |         13 | -20.40 [-30.23, -15.84] |   0.0005 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | npsc_nn                | dedup     |  791 |         13 | -20.49 [-30.55, -16.03] |   0.0003 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | nst                    | strict    |  991 |         74 | -5.51 [-6.43, -4.65]    |   0.0001 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | nst                    | lenient   |  991 |         74 | -6.05 [-6.95, -5.18]    |   0.0001 |
| nordlyd-0.6b-ro        | whisper-large-v3-turbo             | nst                    | dedup     |  991 |         74 | -6.05 [-6.95, -5.18]    |   0.0001 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | fleurs_nb              | strict    |  357 |        247 | -1.42 [-2.03, -0.84]    |   0.0001 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | fleurs_nb              | lenient   |  357 |        247 | -0.74 [-1.16, -0.32]    |   0.001  |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | fleurs_nb              | dedup     |  357 |        247 | -0.74 [-1.17, -0.33]    |   0.0007 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_nb             | strict    |  766 |         13 | +0.93 [+0.30, +1.47]    |   0.0289 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_nb             | lenient   |  766 |         13 | +0.96 [+0.31, +1.50]    |   0.0348 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_nb             | dedup     |  766 |         13 | +0.99 [+0.28, +1.53]    |   0.0393 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_nb@verbatim    | strict    |  766 |         13 | +0.95 [+0.30, +1.47]    |   0.0341 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_nb@verbatim    | lenient   |  766 |         13 | +0.97 [+0.31, +1.48]    |   0.032  |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_nb@verbatim    | dedup     |  766 |         13 | +1.01 [+0.34, +1.52]    |   0.0373 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_nn             | strict    |  258 |         10 | +1.40 [+0.59, +2.61]    |   0.013  |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_nn             | lenient   |  258 |         10 | +1.22 [+0.41, +2.42]    |   0.0408 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_nn             | dedup     |  258 |         10 | +1.31 [+0.45, +2.57]    |   0.041  |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_nn@verbatim    | strict    |  258 |         10 | +1.23 [+0.52, +2.28]    |   0.0127 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_nn@verbatim    | lenient   |  258 |         10 | +1.11 [+0.39, +2.13]    |   0.0381 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_nn@verbatim    | dedup     |  258 |         10 | +1.19 [+0.41, +2.26]    |   0.0413 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | npsc_nb                | strict    | 1000 |         78 | -0.06 [-0.36, +0.21]    |   0.706  |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | npsc_nb                | lenient   | 1000 |         78 | -0.12 [-0.43, +0.18]    |   0.4695 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | npsc_nb                | dedup     | 1000 |         78 | -0.13 [-0.44, +0.16]    |   0.4317 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | npsc_nn                | strict    |  791 |         13 | +0.03 [-0.38, +0.75]    |   0.9401 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | npsc_nn                | lenient   |  791 |         13 | -0.22 [-1.02, +0.45]    |   0.4896 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | npsc_nn                | dedup     |  791 |         13 | -0.22 [-0.97, +0.46]    |   0.4839 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | nst                    | strict    |  991 |         74 | -0.84 [-1.13, -0.55]    |   0.0001 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | nst                    | lenient   |  991 |         74 | -0.82 [-1.10, -0.54]    |   0.0001 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | nst                    | dedup     |  991 |         74 | -0.82 [-1.11, -0.54]    |   0.0001 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | fleurs_noisy           | strict    | 1080 |        120 | -0.23 [-0.87, +0.41]    |   0.4928 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | fleurs_noisy           | lenient   | 1080 |        120 | -0.16 [-0.82, +0.49]    |   0.6403 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | fleurs_noisy           | dedup     | 1080 |        120 | -0.16 [-0.83, +0.50]    |   0.6378 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | fleurs_padded          | strict    |   40 |         38 | +0.13 [-1.15, +1.37]    |   1      |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | fleurs_padded          | lenient   |   40 |         38 | -0.67 [-1.66, +0.12]    |   0.2421 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | fleurs_padded          | dedup     |   40 |         38 | -0.67 [-1.64, +0.12]    |   0.2499 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | channel                | strict    |  480 |         72 | -0.72 [-1.80, +0.04]    |   0.0848 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | channel                | lenient   |  480 |         72 | -0.56 [-1.68, +0.22]    |   0.2126 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | channel                | dedup     |  480 |         72 | -0.58 [-1.68, +0.26]    |   0.2176 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | fleurs_trunc           | strict    |  120 |        120 | -0.22 [-1.13, +0.72]    |   0.6975 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | fleurs_trunc           | lenient   |  120 |        120 | +0.04 [-0.77, +0.86]    |   1      |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | fleurs_trunc           | dedup     |  120 |        120 | +0.04 [-0.76, +0.86]    |   1      |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_trunc          | strict    |  120 |         13 | +0.14 [-0.41, +0.82]    |   0.7087 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_trunc          | lenient   |  120 |         13 | +0.11 [-0.44, +0.74]    |   0.7705 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_trunc          | dedup     |  120 |         13 | +0.18 [-0.39, +0.82]    |   0.6301 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_trunc@verbatim | strict    |  120 |         13 | +0.13 [-0.37, +0.75]    |   0.717  |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_trunc@verbatim | lenient   |  120 |         13 | +0.16 [-0.36, +0.82]    |   0.6532 |
| nordlyd-1.7b-ro        | nordlyd-0.6b-ro                    | samtale_trunc@verbatim | dedup     |  120 |         13 | +0.22 [-0.30, +0.89]    |   0.522  |
| nb-whisper-large       | whisper-large-v3                   | fleurs_nb              | strict    |  357 |        247 | -2.52 [-3.34, -1.74]    |   0.0001 |
| nb-whisper-large       | whisper-large-v3                   | fleurs_nb              | lenient   |  357 |        247 | -2.76 [-3.54, -2.02]    |   0.0001 |
| nb-whisper-large       | whisper-large-v3                   | fleurs_nb              | dedup     |  357 |        247 | -2.76 [-3.53, -2.02]    |   0.0001 |
| nb-whisper-large       | whisper-large-v3                   | samtale_nb             | strict    |  766 |         13 | +2.33 [-0.15, +5.41]    |   0.1215 |
| nb-whisper-large       | whisper-large-v3                   | samtale_nb             | lenient   |  766 |         13 | +2.84 [+0.39, +6.06]    |   0.064  |
| nb-whisper-large       | whisper-large-v3                   | samtale_nb             | dedup     |  766 |         13 | +2.92 [+0.32, +6.20]    |   0.0686 |
| nb-whisper-large       | whisper-large-v3                   | samtale_nb@verbatim    | strict    |  766 |         13 | +2.64 [+0.34, +5.69]    |   0.0672 |
| nb-whisper-large       | whisper-large-v3                   | samtale_nb@verbatim    | lenient   |  766 |         13 | +2.80 [+0.45, +5.80]    |   0.066  |
| nb-whisper-large       | whisper-large-v3                   | samtale_nb@verbatim    | dedup     |  766 |         13 | +2.87 [+0.42, +6.07]    |   0.0621 |
| nb-whisper-large       | whisper-large-v3                   | samtale_nn             | strict    |  258 |         10 | -0.65 [-5.62, +2.24]    |   0.7348 |
| nb-whisper-large       | whisper-large-v3                   | samtale_nn             | lenient   |  258 |         10 | -0.78 [-6.02, +2.22]    |   0.6869 |
| nb-whisper-large       | whisper-large-v3                   | samtale_nn             | dedup     |  258 |         10 | -0.66 [-5.91, +2.33]    |   0.7334 |
| nb-whisper-large       | whisper-large-v3                   | samtale_nn@verbatim    | strict    |  258 |         10 | +0.67 [-4.25, +3.17]    |   0.7398 |
| nb-whisper-large       | whisper-large-v3                   | samtale_nn@verbatim    | lenient   |  258 |         10 | +0.33 [-4.41, +2.92]    |   0.8673 |
| nb-whisper-large       | whisper-large-v3                   | samtale_nn@verbatim    | dedup     |  258 |         10 | +0.54 [-4.26, +3.08]    |   0.7831 |
| nb-whisper-large       | whisper-large-v3                   | npsc_nb                | strict    | 1000 |         78 | +0.98 [-0.32, +2.24]    |   0.1369 |
| nb-whisper-large       | whisper-large-v3                   | npsc_nb                | lenient   | 1000 |         78 | +0.61 [-0.59, +1.82]    |   0.324  |
| nb-whisper-large       | whisper-large-v3                   | npsc_nb                | dedup     | 1000 |         78 | +0.61 [-0.59, +1.82]    |   0.3344 |
| nb-whisper-large       | whisper-large-v3                   | npsc_nn                | strict    |  791 |         13 | -10.40 [-14.02, -6.76]  |   0.0006 |
| nb-whisper-large       | whisper-large-v3                   | npsc_nn                | lenient   |  791 |         13 | -10.75 [-13.47, -7.30]  |   0.0004 |
| nb-whisper-large       | whisper-large-v3                   | npsc_nn                | dedup     |  791 |         13 | -11.10 [-13.87, -8.02]  |   0.0002 |
| nb-whisper-large       | whisper-large-v3                   | nst                    | strict    |  991 |         74 | -4.09 [-4.76, -3.48]    |   0.0001 |
| nb-whisper-large       | whisper-large-v3                   | nst                    | lenient   |  991 |         74 | -3.76 [-4.46, -3.10]    |   0.0001 |
| nb-whisper-large       | whisper-large-v3                   | nst                    | dedup     |  991 |         74 | -3.76 [-4.45, -3.10]    |   0.0001 |
| nb-whisper-large       | whisper-large-v3                   | fleurs_padded          | strict    |   40 |         38 | -9.30 [-18.72, -1.81]   |   0.0092 |
| nb-whisper-large       | whisper-large-v3                   | fleurs_padded          | lenient   |   40 |         38 | -9.19 [-19.18, -1.68]   |   0.0138 |
| nb-whisper-large       | whisper-large-v3                   | fleurs_padded          | dedup     |   40 |         38 | -9.05 [-18.90, -1.61]   |   0.0177 |
| nb-whisper-large       | whisper-large-v3                   | fleurs_trunc           | strict    |  120 |        120 | -1.08 [-2.47, +0.44]    |   0.1677 |
| nb-whisper-large       | whisper-large-v3                   | fleurs_trunc           | lenient   |  120 |        120 | -1.31 [-2.66, +0.19]    |   0.0883 |
| nb-whisper-large       | whisper-large-v3                   | fleurs_trunc           | dedup     |  120 |        120 | -1.35 [-2.74, +0.16]    |   0.072  |
| nb-whisper-large       | whisper-large-v3                   | samtale_trunc          | strict    |  120 |         13 | +3.64 [-1.03, +9.04]    |   0.1976 |
| nb-whisper-large       | whisper-large-v3                   | samtale_trunc          | lenient   |  120 |         13 | +4.19 [-0.26, +9.74]    |   0.1362 |
| nb-whisper-large       | whisper-large-v3                   | samtale_trunc          | dedup     |  120 |         13 | +4.18 [-0.47, +9.80]    |   0.1424 |
| nb-whisper-large       | whisper-large-v3                   | samtale_trunc@verbatim | strict    |  120 |         13 | +3.66 [-0.42, +8.71]    |   0.1424 |
| nb-whisper-large       | whisper-large-v3                   | samtale_trunc@verbatim | lenient   |  120 |         13 | +3.85 [-0.31, +9.04]    |   0.1445 |
| nb-whisper-large       | whisper-large-v3                   | samtale_trunc@verbatim | dedup     |  120 |         13 | +3.83 [-0.42, +9.04]    |   0.149  |
| nordlyd-1.7b-ro        | whisper-large-v3                   | fleurs_nb              | strict    |  357 |        247 | -2.68 [-3.65, -1.74]    |   0.0001 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | fleurs_nb              | lenient   |  357 |        247 | -3.34 [-4.22, -2.47]    |   0.0001 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | fleurs_nb              | dedup     |  357 |        247 | -3.34 [-4.25, -2.49]    |   0.0001 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_nb             | strict    |  766 |         13 | -6.37 [-7.85, -4.48]    |   0.0003 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_nb             | lenient   |  766 |         13 | -6.40 [-7.93, -4.41]    |   0.0002 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_nb             | dedup     |  766 |         13 | -6.59 [-8.19, -4.57]    |   0.0004 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_nb@verbatim    | strict    |  766 |         13 | -5.85 [-7.29, -4.02]    |   0.0003 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_nb@verbatim    | lenient   |  766 |         13 | -5.90 [-7.31, -4.12]    |   0.0004 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_nb@verbatim    | dedup     |  766 |         13 | -6.05 [-7.45, -4.23]    |   0.0002 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_nn             | strict    |  258 |         10 | -12.35 [-14.97, -9.00]  |   0.0011 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_nn             | lenient   |  258 |         10 | -13.02 [-15.28, -9.99]  |   0.0021 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_nn             | dedup     |  258 |         10 | -13.20 [-15.39, -10.04] |   0.0028 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_nn@verbatim    | strict    |  258 |         10 | -10.12 [-11.76, -7.51]  |   0.0024 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_nn@verbatim    | lenient   |  258 |         10 | -10.91 [-12.42, -8.63]  |   0.0026 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_nn@verbatim    | dedup     |  258 |         10 | -10.94 [-12.45, -8.53]  |   0.0018 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | npsc_nb                | strict    | 1000 |         78 | -5.81 [-7.25, -4.56]    |   0.0001 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | npsc_nb                | lenient   | 1000 |         78 | -5.89 [-7.31, -4.61]    |   0.0001 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | npsc_nb                | dedup     | 1000 |         78 | -5.93 [-7.36, -4.66]    |   0.0001 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | npsc_nn                | strict    |  791 |         13 | -17.84 [-27.50, -13.26] |   0.0003 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | npsc_nn                | lenient   |  791 |         13 | -18.63 [-28.03, -14.27] |   0.0004 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | npsc_nn                | dedup     |  791 |         13 | -18.73 [-28.23, -14.42] |   0.0003 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | nst                    | strict    |  991 |         74 | -5.17 [-6.02, -4.37]    |   0.0001 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | nst                    | lenient   |  991 |         74 | -5.64 [-6.44, -4.86]    |   0.0001 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | nst                    | dedup     |  991 |         74 | -5.64 [-6.46, -4.85]    |   0.0001 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | fleurs_padded          | strict    |   40 |         38 | -8.63 [-18.88, -0.95]   |   0.0551 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | fleurs_padded          | lenient   |   40 |         38 | -9.99 [-19.76, -2.68]   |   0.0034 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | fleurs_padded          | dedup     |   40 |         38 | -9.85 [-19.74, -2.46]   |   0.0032 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | fleurs_trunc           | strict    |  120 |        120 | -1.56 [-2.72, -0.40]    |   0.012  |
| nordlyd-1.7b-ro        | whisper-large-v3                   | fleurs_trunc           | lenient   |  120 |        120 | -2.02 [-3.14, -0.93]    |   0.0008 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | fleurs_trunc           | dedup     |  120 |        120 | -2.06 [-3.18, -0.95]    |   0.0006 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_trunc          | strict    |  120 |         13 | -3.70 [-5.38, -2.03]    |   0.0046 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_trunc          | lenient   |  120 |         13 | -3.70 [-5.41, -2.06]    |   0.004  |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_trunc          | dedup     |  120 |         13 | -3.89 [-5.74, -2.19]    |   0.0035 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_trunc@verbatim | strict    |  120 |         13 | -3.48 [-5.11, -1.84]    |   0.0076 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_trunc@verbatim | lenient   |  120 |         13 | -3.50 [-5.10, -1.99]    |   0.0044 |
| nordlyd-1.7b-ro        | whisper-large-v3                   | samtale_trunc@verbatim | dedup     |  120 |         13 | -3.67 [-5.38, -2.11]    |   0.0028 |
| nb-whisper-large-beam5 | nb-whisper-large                   | fleurs_nb              | strict    |  357 |        247 | -0.04 [-0.24, +0.18]    |   0.8205 |
| nb-whisper-large-beam5 | nb-whisper-large                   | fleurs_nb              | lenient   |  357 |        247 | +0.00 [-0.14, +0.15]    |   1      |
| nb-whisper-large-beam5 | nb-whisper-large                   | fleurs_nb              | dedup     |  357 |        247 | +0.00 [-0.14, +0.15]    |   1      |
| nb-whisper-large-beam5 | nb-whisper-large                   | samtale_nb             | strict    |  766 |         13 | -2.50 [-4.51, -0.62]    |   0.0084 |
| nb-whisper-large-beam5 | nb-whisper-large                   | samtale_nb             | lenient   |  766 |         13 | -2.51 [-4.53, -0.64]    |   0.0072 |
| nb-whisper-large-beam5 | nb-whisper-large                   | samtale_nb             | dedup     |  766 |         13 | -2.56 [-4.64, -0.64]    |   0.0091 |
| nb-whisper-large-beam5 | nb-whisper-large                   | samtale_nb@verbatim    | strict    |  766 |         13 | -2.33 [-4.26, -0.57]    |   0.0079 |
| nb-whisper-large-beam5 | nb-whisper-large                   | samtale_nb@verbatim    | lenient   |  766 |         13 | -2.36 [-4.25, -0.55]    |   0.0076 |
| nb-whisper-large-beam5 | nb-whisper-large                   | samtale_nb@verbatim    | dedup     |  766 |         13 | -2.39 [-4.26, -0.57]    |   0.0077 |
| nb-whisper-large-beam5 | nb-whisper-large                   | samtale_nn             | strict    |  258 |         10 | -2.77 [-3.85, -1.22]    |   0.0236 |
| nb-whisper-large-beam5 | nb-whisper-large                   | samtale_nn             | lenient   |  258 |         10 | -2.77 [-3.87, -1.20]    |   0.023  |
| nb-whisper-large-beam5 | nb-whisper-large                   | samtale_nn             | dedup     |  258 |         10 | -2.83 [-3.94, -1.25]    |   0.0226 |
| nb-whisper-large-beam5 | nb-whisper-large                   | samtale_nn@verbatim    | strict    |  258 |         10 | -2.46 [-3.51, -1.03]    |   0.0318 |
| nb-whisper-large-beam5 | nb-whisper-large                   | samtale_nn@verbatim    | lenient   |  258 |         10 | -2.50 [-3.54, -1.03]    |   0.0336 |
| nb-whisper-large-beam5 | nb-whisper-large                   | samtale_nn@verbatim    | dedup     |  258 |         10 | -2.55 [-3.60, -1.06]    |   0.0357 |
| nordlyd-1.7b-ro-beam5  | nordlyd-1.7b-ro                    | fleurs_nb              | strict    |  357 |        247 | -0.03 [-0.13, +0.08]    |   0.8068 |
| nordlyd-1.7b-ro-beam5  | nordlyd-1.7b-ro                    | fleurs_nb              | lenient   |  357 |        247 | -0.04 [-0.14, +0.06]    |   0.6231 |
| nordlyd-1.7b-ro-beam5  | nordlyd-1.7b-ro                    | fleurs_nb              | dedup     |  357 |        247 | -0.05 [-0.16, +0.05]    |   0.4592 |
| nordlyd-1.7b-ro-beam5  | nordlyd-1.7b-ro                    | samtale_nb             | strict    |  766 |         13 | -0.30 [-0.60, -0.05]    |   0.0471 |
| nordlyd-1.7b-ro-beam5  | nordlyd-1.7b-ro                    | samtale_nb             | lenient   |  766 |         13 | -0.31 [-0.62, -0.07]    |   0.0352 |
| nordlyd-1.7b-ro-beam5  | nordlyd-1.7b-ro                    | samtale_nb             | dedup     |  766 |         13 | -0.31 [-0.61, -0.07]    |   0.0315 |
| nordlyd-1.7b-ro-beam5  | nordlyd-1.7b-ro                    | samtale_nb@verbatim    | strict    |  766 |         13 | -0.28 [-0.58, -0.05]    |   0.046  |
| nordlyd-1.7b-ro-beam5  | nordlyd-1.7b-ro                    | samtale_nb@verbatim    | lenient   |  766 |         13 | -0.29 [-0.59, -0.07]    |   0.036  |
| nordlyd-1.7b-ro-beam5  | nordlyd-1.7b-ro                    | samtale_nb@verbatim    | dedup     |  766 |         13 | -0.29 [-0.59, -0.07]    |   0.0347 |
| nordlyd-1.7b-ro-beam5  | nordlyd-1.7b-ro                    | samtale_nn             | strict    |  258 |         10 | -0.29 [-0.54, -0.02]    |   0.1314 |
| nordlyd-1.7b-ro-beam5  | nordlyd-1.7b-ro                    | samtale_nn             | lenient   |  258 |         10 | -0.22 [-0.48, +0.04]    |   0.2417 |
| nordlyd-1.7b-ro-beam5  | nordlyd-1.7b-ro                    | samtale_nn             | dedup     |  258 |         10 | -0.28 [-0.54, -0.02]    |   0.1287 |
| nordlyd-1.7b-ro-beam5  | nordlyd-1.7b-ro                    | samtale_nn@verbatim    | strict    |  258 |         10 | -0.28 [-0.50, -0.08]    |   0.0722 |
| nordlyd-1.7b-ro-beam5  | nordlyd-1.7b-ro                    | samtale_nn@verbatim    | lenient   |  258 |         10 | -0.25 [-0.47, -0.03]    |   0.1286 |
| nordlyd-1.7b-ro-beam5  | nordlyd-1.7b-ro                    | samtale_nn@verbatim    | dedup     |  258 |         10 | -0.31 [-0.52, -0.09]    |   0.0636 |
| whisper-large-v3-beam5 | whisper-large-v3                   | fleurs_nb              | strict    |  357 |        247 | -0.45 [-0.70, -0.21]    |   0.0002 |
| whisper-large-v3-beam5 | whisper-large-v3                   | fleurs_nb              | lenient   |  357 |        247 | -0.37 [-0.60, -0.15]    |   0.0012 |
| whisper-large-v3-beam5 | whisper-large-v3                   | fleurs_nb              | dedup     |  357 |        247 | -0.37 [-0.60, -0.16]    |   0.0011 |
| whisper-large-v3-beam5 | whisper-large-v3                   | samtale_nb             | strict    |  766 |         13 | -0.68 [-2.01, +1.34]    |   0.4932 |
| whisper-large-v3-beam5 | whisper-large-v3                   | samtale_nb             | lenient   |  766 |         13 | -0.69 [-2.08, +1.48]    |   0.5098 |
| whisper-large-v3-beam5 | whisper-large-v3                   | samtale_nb             | dedup     |  766 |         13 | -1.05 [-2.58, +1.10]    |   0.4282 |
| whisper-large-v3-beam5 | whisper-large-v3                   | samtale_nb@verbatim    | strict    |  766 |         13 | -0.72 [-1.97, +1.25]    |   0.4751 |
| whisper-large-v3-beam5 | whisper-large-v3                   | samtale_nb@verbatim    | lenient   |  766 |         13 | -0.71 [-2.00, +1.32]    |   0.4752 |
| whisper-large-v3-beam5 | whisper-large-v3                   | samtale_nb@verbatim    | dedup     |  766 |         13 | -1.03 [-2.45, +0.91]    |   0.395  |
| whisper-large-v3-beam5 | whisper-large-v3                   | samtale_nn             | strict    |  258 |         10 | +1.31 [-0.71, +6.85]    |   0.6562 |
| whisper-large-v3-beam5 | whisper-large-v3                   | samtale_nn             | lenient   |  258 |         10 | +1.35 [-0.75, +6.83]    |   0.6164 |
| whisper-large-v3-beam5 | whisper-large-v3                   | samtale_nn             | dedup     |  258 |         10 | -0.13 [-0.98, +1.31]    |   0.8373 |
| whisper-large-v3-beam5 | whisper-large-v3                   | samtale_nn@verbatim    | strict    |  258 |         10 | +1.05 [-0.79, +6.49]    |   0.7626 |
| whisper-large-v3-beam5 | whisper-large-v3                   | samtale_nn@verbatim    | lenient   |  258 |         10 | +1.09 [-0.80, +6.31]    |   0.7403 |
| whisper-large-v3-beam5 | whisper-large-v3                   | samtale_nn@verbatim    | dedup     |  258 |         10 | -0.36 [-0.98, +0.91]    |   0.5089 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | fleurs_nb              | strict    |  357 |        247 | +0.01 [-0.23, +0.25]    |   1      |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | fleurs_nb              | lenient   |  357 |        247 | -0.05 [-0.25, +0.13]    |   0.6958 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | fleurs_nb              | dedup     |  357 |        247 | -0.05 [-0.25, +0.13]    |   0.6908 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | samtale_nb             | strict    |  766 |         13 | -6.56 [-7.46, -5.48]    |   0.0003 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | samtale_nb             | lenient   |  766 |         13 | -7.67 [-8.45, -6.77]    |   0.0001 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | samtale_nb             | dedup     |  766 |         13 | -6.30 [-7.06, -5.37]    |   0.0004 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | samtale_nb@verbatim    | strict    |  766 |         13 | -7.43 [-8.22, -6.61]    |   0.0004 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | samtale_nb@verbatim    | lenient   |  766 |         13 | -8.40 [-9.08, -7.64]    |   0.001  |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | samtale_nb@verbatim    | dedup     |  766 |         13 | -7.29 [-7.96, -6.57]    |   0.0003 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | samtale_nn             | strict    |  258 |         10 | -6.10 [-8.21, -4.52]    |   0.0023 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | samtale_nn             | lenient   |  258 |         10 | -7.27 [-9.72, -5.65]    |   0.0031 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | samtale_nn             | dedup     |  258 |         10 | -6.16 [-8.37, -4.64]    |   0.0028 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | samtale_nn@verbatim    | strict    |  258 |         10 | -6.75 [-8.88, -5.25]    |   0.0019 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | samtale_nn@verbatim    | lenient   |  258 |         10 | -7.92 [-10.20, -6.38]   |   0.0021 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | samtale_nn@verbatim    | dedup     |  258 |         10 | -6.94 [-8.96, -5.57]    |   0.0021 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | npsc_nb                | strict    | 1000 |         78 | -1.85 [-2.32, -1.44]    |   0.0001 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | npsc_nb                | lenient   | 1000 |         78 | -2.32 [-2.82, -1.86]    |   0.0001 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | npsc_nb                | dedup     | 1000 |         78 | -2.13 [-2.59, -1.69]    |   0.0001 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | npsc_nn                | strict    |  791 |         13 | -1.58 [-2.18, -0.33]    |   0.0514 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | npsc_nn                | lenient   |  791 |         13 | -2.22 [-3.01, -0.43]    |   0.0403 |
| nordlyd-1.7b-vb        | nordlyd-1.7b-ro                    | npsc_nn                | dedup     |  791 |         13 | -2.03 [-2.79, -0.25]    |   0.0557 |
| whisper-large-v3-no    | whisper-large-v3                   | samtale_nn             | strict    |  258 |         10 | +6.56 [+5.54, +8.00]    |   0.0033 |
| whisper-large-v3-no    | whisper-large-v3                   | samtale_nn             | lenient   |  258 |         10 | +6.74 [+5.74, +8.17]    |   0.0022 |
| whisper-large-v3-no    | whisper-large-v3                   | samtale_nn             | dedup     |  258 |         10 | +7.14 [+6.04, +8.80]    |   0.0025 |
| whisper-large-v3-no    | whisper-large-v3                   | samtale_nn@verbatim    | strict    |  258 |         10 | +5.96 [+5.23, +7.01]    |   0.0023 |
| whisper-large-v3-no    | whisper-large-v3                   | samtale_nn@verbatim    | lenient   |  258 |         10 | +6.06 [+5.32, +7.10]    |   0.0016 |
| whisper-large-v3-no    | whisper-large-v3                   | samtale_nn@verbatim    | dedup     |  258 |         10 | +6.42 [+5.59, +7.64]    |   0.0024 |
| whisper-large-v3-no    | whisper-large-v3                   | npsc_nn                | strict    |  791 |         13 | +4.83 [+4.10, +6.10]    |   0.0006 |
| whisper-large-v3-no    | whisper-large-v3                   | npsc_nn                | lenient   |  791 |         13 | +4.80 [+4.06, +6.05]    |   0.0004 |
| whisper-large-v3-no    | whisper-large-v3                   | npsc_nn                | dedup     |  791 |         13 | +4.79 [+4.07, +6.01]    |   0.0006 |
| nordlyd-1.7b-ro        | qwen3-asr-1.7b                     | fleurs_nb              | strict    |  357 |        247 | -53.44 [-55.26, -51.58] |   0.0001 |
| nordlyd-1.7b-ro        | qwen3-asr-1.7b                     | fleurs_nb              | lenient   |  357 |        247 | -54.68 [-56.48, -52.85] |   0.0001 |
| nordlyd-1.7b-ro        | qwen3-asr-1.7b                     | fleurs_nb              | dedup     |  357 |        247 | -54.70 [-56.50, -52.86] |   0.0001 |
| nordlyd-1.7b-ro        | qwen3-asr-1.7b                     | samtale_nb             | strict    |  766 |         13 | -33.91 [-38.18, -29.52] |   0.0005 |
| nordlyd-1.7b-ro        | qwen3-asr-1.7b                     | samtale_nb             | lenient   |  766 |         13 | -34.51 [-38.96, -29.97] |   0.0004 |
| nordlyd-1.7b-ro        | qwen3-asr-1.7b                     | samtale_nb             | dedup     |  766 |         13 | -36.40 [-41.11, -31.72] |   0.0004 |
| nordlyd-1.7b-ro        | qwen3-asr-1.7b                     | samtale_nb@verbatim    | strict    |  766 |         13 | -31.19 [-35.18, -27.08] |   0.0004 |
| nordlyd-1.7b-ro        | qwen3-asr-1.7b                     | samtale_nb@verbatim    | lenient   |  766 |         13 | -31.76 [-35.82, -27.57] |   0.0006 |
| nordlyd-1.7b-ro        | qwen3-asr-1.7b                     | samtale_nb@verbatim    | dedup     |  766 |         13 | -33.32 [-37.57, -29.01] |   0.0002 |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5             | fleurs_nb              | strict    |  357 |        247 | -0.12 [-0.76, +0.53]    |   0.7556 |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5             | fleurs_nb              | lenient   |  357 |        247 | -0.58 [-1.09, -0.09]    |   0.0269 |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5             | fleurs_nb              | dedup     |  357 |        247 | -0.58 [-1.10, -0.09]    |   0.027  |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5             | samtale_nb             | strict    |  766 |         13 | -6.19 [-7.84, -4.57]    |   0.0006 |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5             | samtale_nb             | lenient   |  766 |         13 | -6.73 [-8.28, -5.19]    |   0.0003 |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5             | samtale_nb             | dedup     |  766 |         13 | -6.95 [-8.68, -5.30]    |   0.0003 |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5             | samtale_nb@verbatim    | strict    |  766 |         13 | -6.15 [-7.62, -4.73]    |   0.0002 |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5             | samtale_nb@verbatim    | lenient   |  766 |         13 | -6.34 [-7.85, -4.84]    |   0.0003 |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5             | samtale_nb@verbatim    | dedup     |  766 |         13 | -6.53 [-8.22, -4.92]    |   0.0002 |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5             | samtale_nn             | strict    |  258 |         10 | -8.94 [-10.97, -4.19]   |   0.0105 |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5             | samtale_nn             | lenient   |  258 |         10 | -9.47 [-11.54, -4.74]   |   0.0076 |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5             | samtale_nn             | dedup     |  258 |         10 | -9.71 [-11.82, -4.83]   |   0.0094 |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5             | samtale_nn@verbatim    | strict    |  258 |         10 | -8.33 [-10.38, -3.82]   |   0.0096 |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5             | samtale_nn@verbatim    | lenient   |  258 |         10 | -8.75 [-10.75, -4.43]   |   0.0063 |
| nordlyd-1.7b-ro        | nb-whisper-large-beam5             | samtale_nn@verbatim    | dedup     |  258 |         10 | -8.92 [-10.97, -4.50]   |   0.0084 |
| nb-whisper-large-beam5 | whisper-large-v3-beam5             | fleurs_nb              | strict    |  357 |        247 | -2.11 [-2.94, -1.30]    |   0.0001 |
| nb-whisper-large-beam5 | whisper-large-v3-beam5             | fleurs_nb              | lenient   |  357 |        247 | -2.39 [-3.17, -1.62]    |   0.0001 |
| nb-whisper-large-beam5 | whisper-large-v3-beam5             | fleurs_nb              | dedup     |  357 |        247 | -2.39 [-3.15, -1.61]    |   0.0001 |
| nb-whisper-large-beam5 | whisper-large-v3-beam5             | samtale_nb             | strict    |  766 |         13 | +0.50 [-1.64, +2.94]    |   0.6922 |
| nb-whisper-large-beam5 | whisper-large-v3-beam5             | samtale_nb             | lenient   |  766 |         13 | +1.02 [-1.17, +3.46]    |   0.4248 |
| nb-whisper-large-beam5 | whisper-large-v3-beam5             | samtale_nb             | dedup     |  766 |         13 | +1.41 [-0.65, +3.68]    |   0.2568 |
| nb-whisper-large-beam5 | whisper-large-v3-beam5             | samtale_nb@verbatim    | strict    |  766 |         13 | +1.02 [-0.97, +3.18]    |   0.4025 |
| nb-whisper-large-beam5 | whisper-large-v3-beam5             | samtale_nb@verbatim    | lenient   |  766 |         13 | +1.16 [-0.92, +3.49]    |   0.3585 |
| nb-whisper-large-beam5 | whisper-large-v3-beam5             | samtale_nb@verbatim    | dedup     |  766 |         13 | +1.51 [-0.45, +3.67]    |   0.2074 |
| nb-whisper-large-beam5 | whisper-large-v3-beam5             | samtale_nn             | strict    |  258 |         10 | -4.72 [-13.33, -0.39]   |   0.0707 |
| nb-whisper-large-beam5 | whisper-large-v3-beam5             | samtale_nn             | lenient   |  258 |         10 | -4.89 [-13.60, -0.20]   |   0.0819 |
| nb-whisper-large-beam5 | whisper-large-v3-beam5             | samtale_nn             | dedup     |  258 |         10 | -3.36 [-8.88, +0.26]    |   0.1098 |
| nb-whisper-large-beam5 | whisper-large-v3-beam5             | samtale_nn@verbatim    | strict    |  258 |         10 | -2.85 [-11.31, +1.03]   |   0.2716 |
| nb-whisper-large-beam5 | whisper-large-v3-beam5             | samtale_nn@verbatim    | lenient   |  258 |         10 | -3.25 [-11.66, +0.66]   |   0.1872 |
| nb-whisper-large-beam5 | whisper-large-v3-beam5             | samtale_nn@verbatim    | dedup     |  258 |         10 | -1.65 [-6.40, +1.22]    |   0.3112 |
| qwen3-asr-1.7b-da      | qwen3-asr-1.7b                     | fleurs_nb              | strict    |  357 |        247 | -19.78 [-21.56, -17.98] |   0.0001 |
| qwen3-asr-1.7b-da      | qwen3-asr-1.7b                     | fleurs_nb              | lenient   |  357 |        247 | -20.05 [-21.79, -18.26] |   0.0001 |
| qwen3-asr-1.7b-da      | qwen3-asr-1.7b                     | fleurs_nb              | dedup     |  357 |        247 | -20.05 [-21.81, -18.28] |   0.0001 |
| qwen3-asr-1.7b-da      | qwen3-asr-1.7b                     | samtale_nb             | strict    |  766 |         13 | -7.73 [-10.73, -4.86]   |   0.0007 |
| qwen3-asr-1.7b-da      | qwen3-asr-1.7b                     | samtale_nb             | lenient   |  766 |         13 | -7.90 [-11.03, -4.91]   |   0.0005 |
| qwen3-asr-1.7b-da      | qwen3-asr-1.7b                     | samtale_nb             | dedup     |  766 |         13 | -8.00 [-11.25, -4.91]   |   0.0005 |
| qwen3-asr-1.7b-da      | qwen3-asr-1.7b                     | samtale_nb@verbatim    | strict    |  766 |         13 | -7.33 [-10.05, -4.69]   |   0.0001 |
| qwen3-asr-1.7b-da      | qwen3-asr-1.7b                     | samtale_nb@verbatim    | lenient   |  766 |         13 | -7.45 [-10.29, -4.72]   |   0.0004 |
| qwen3-asr-1.7b-da      | qwen3-asr-1.7b                     | samtale_nb@verbatim    | dedup     |  766 |         13 | -7.61 [-10.67, -4.78]   |   0.0003 |

## Engine / batching parity (same model; A = transformers batch 1)

| system                             | dataset    | engine_b          |   n |   identical_pct | WER B − A (95% CI)   |
|:-----------------------------------|:-----------|:------------------|----:|----------------:|:---------------------|
| nb-whisper-large-beam5             | fleurs_nb  | ct2_bs16          | 357 |            99.4 | -0.00 [-0.00, -0.00] |
| nb-whisper-large-beam5             | fleurs_nb  | ct2_bs32          | 357 |            98.9 | -0.03 [-0.07, -0.00] |
| nb-whisper-large-beam5             | fleurs_nb  | ct2_bs4           | 357 |            98.3 | -0.01 [-0.06, +0.03] |
| nb-whisper-large-beam5             | fleurs_nb  | ct2_bs8           | 357 |            98.6 | -0.00 [-0.04, +0.04] |
| nb-whisper-large-beam5             | fleurs_nb  | transformers_bs4  | 357 |            99.4 | -0.03 [-0.07, -0.00] |
| nb-whisper-large-beam5             | fleurs_nb  | transformers_bs8  | 357 |            99.4 | -0.01 [-0.04, -0.00] |
| nb-whisper-large-distil-turbo-beta | fleurs_nb  | ct2               | 357 |            99.7 | -0.01 [-0.04, -0.00] |
| nb-whisper-large-distil-turbo-beta | fleurs_nb  | ct2_bs16          | 357 |            99.7 | -0.01 [-0.04, -0.00] |
| nb-whisper-large-distil-turbo-beta | fleurs_nb  | ct2_bs32          | 357 |            99.4 | -0.01 [-0.04, -0.00] |
| nb-whisper-large-distil-turbo-beta | fleurs_nb  | ct2_bs4           | 357 |            98.9 | -0.01 [-0.06, +0.03] |
| nb-whisper-large-distil-turbo-beta | fleurs_nb  | ct2_bs8           | 357 |            99.4 | -0.00 [-0.00, -0.00] |
| nb-whisper-large-distil-turbo-beta | fleurs_nb  | transformers_bs16 | 357 |            99.4 | +0.03 [-0.00, +0.07] |
| nb-whisper-large-distil-turbo-beta | fleurs_nb  | transformers_bs32 | 357 |            98.9 | -0.00 [-0.04, +0.04] |
| nb-whisper-large-distil-turbo-beta | fleurs_nb  | transformers_bs4  | 357 |            98.9 | -0.01 [-0.06, +0.03] |
| nb-whisper-large-distil-turbo-beta | fleurs_nb  | transformers_bs8  | 357 |            99.2 | -0.03 [-0.07, -0.00] |
| nb-whisper-large-distil-turbo-beta | samtale_nb | ct2               | 766 |            92.8 | +0.07 [-0.06, +0.31] |
| nb-whisper-large                   | fleurs_nb  | ct2               | 357 |            99.7 | +0.01 [-0.00, +0.04] |
| nb-whisper-large                   | fleurs_nb  | ct2_bs16          | 357 |            99.4 | -0.01 [-0.04, -0.00] |
| nb-whisper-large                   | fleurs_nb  | ct2_bs32          | 357 |            99.2 | -0.00 [-0.04, +0.04] |
| nb-whisper-large                   | fleurs_nb  | ct2_bs4           | 357 |            99.2 | -0.00 [-0.04, +0.04] |
| nb-whisper-large                   | fleurs_nb  | ct2_bs8           | 357 |            99.4 | -0.00 [-0.04, +0.04] |
| nb-whisper-large                   | fleurs_nb  | transformers_bs16 | 357 |           100   | -0.00 [-0.00, -0.00] |
| nb-whisper-large                   | fleurs_nb  | transformers_bs32 | 357 |            99.4 | -0.01 [-0.04, -0.00] |
| nb-whisper-large                   | fleurs_nb  | transformers_bs4  | 357 |            99.7 | -0.00 [-0.00, -0.00] |
| nb-whisper-large                   | fleurs_nb  | transformers_bs8  | 357 |           100   | -0.00 [-0.00, -0.00] |
| nb-whisper-large                   | samtale_nb | ct2               | 766 |            84.5 | -0.00 [-0.02, +0.05] |
| nb-whisper-medium                  | fleurs_nb  | ct2               | 357 |            98.3 | -0.04 [-0.09, -0.00] |
| nb-whisper-medium                  | fleurs_nb  | ct2_bs16          | 357 |            98.6 | -0.04 [-0.09, -0.00] |
| nb-whisper-medium                  | fleurs_nb  | ct2_bs32          | 357 |            97.8 | -0.00 [-0.07, +0.07] |
| nb-whisper-medium                  | fleurs_nb  | ct2_bs4           | 357 |            98   | -0.03 [-0.08, +0.03] |
| nb-whisper-medium                  | fleurs_nb  | ct2_bs8           | 357 |            98   | -0.03 [-0.08, +0.03] |
| nb-whisper-medium                  | fleurs_nb  | transformers_bs16 | 357 |            98.9 | -0.01 [-0.04, -0.00] |
| nb-whisper-medium                  | fleurs_nb  | transformers_bs32 | 357 |            98.6 | -0.01 [-0.06, +0.03] |
| nb-whisper-medium                  | fleurs_nb  | transformers_bs4  | 357 |            99.4 | +0.01 [-0.00, +0.04] |
| nb-whisper-medium                  | fleurs_nb  | transformers_bs8  | 357 |            98.9 | +0.01 [-0.03, +0.06] |
| nb-whisper-medium                  | samtale_nb | ct2               | 766 |            86.8 | -0.02 [-0.08, +0.03] |
| nordlyd-0.6b-ro                    | fleurs_nb  | transformers_bs16 | 357 |            97.2 | +0.07 [+0.01, +0.13] |
| nordlyd-0.6b-ro                    | fleurs_nb  | transformers_bs32 | 357 |            95.8 | -0.04 [-0.16, +0.07] |
| nordlyd-0.6b-ro                    | fleurs_nb  | transformers_bs4  | 357 |            94.4 | -0.03 [-0.12, +0.06] |
| nordlyd-0.6b-ro                    | fleurs_nb  | transformers_bs8  | 357 |            96.1 | +0.03 [-0.05, +0.11] |
| nordlyd-0.6b-ro                    | fleurs_nb  | vllm              | 357 |            81.8 | +0.29 [+0.08, +0.53] |
| nordlyd-0.6b-ro                    | samtale_nb | vllm              | 766 |            76.8 | -0.08 [-0.29, +0.16] |
| nordlyd-1.7b-ro                    | fleurs_nb  | transformers_bs16 | 357 |            97.2 | -0.00 [-0.04, +0.04] |
| nordlyd-1.7b-ro                    | fleurs_nb  | transformers_bs32 | 357 |            98.3 | -0.04 [-0.09, -0.00] |
| nordlyd-1.7b-ro                    | fleurs_nb  | transformers_bs4  | 357 |            97.2 | +0.01 [-0.05, +0.09] |
| nordlyd-1.7b-ro                    | fleurs_nb  | transformers_bs8  | 357 |            98.6 | -0.00 [-0.04, +0.04] |
| nordlyd-1.7b-ro                    | fleurs_nb  | vllm              | 357 |            89.4 | +0.13 [-0.04, +0.33] |
| nordlyd-1.7b-ro                    | samtale_nb | vllm              | 766 |            81.2 | -0.34 [-0.71, -0.15] |
| whisper-large-v3-turbo             | fleurs_nb  | ct2               | 357 |            98.3 | -0.03 [-0.07, -0.00] |
| whisper-large-v3-turbo             | fleurs_nb  | ct2_bs16          | 357 |            97.8 | -0.01 [-0.06, +0.03] |
| whisper-large-v3-turbo             | fleurs_nb  | ct2_bs32          | 357 |            97.8 | -0.00 [-0.04, +0.04] |
| whisper-large-v3-turbo             | fleurs_nb  | ct2_bs4           | 357 |            98   | -0.03 [-0.07, -0.00] |
| whisper-large-v3-turbo             | fleurs_nb  | ct2_bs8           | 357 |            97.8 | -0.00 [-0.05, +0.05] |
| whisper-large-v3-turbo             | fleurs_nb  | transformers_bs16 | 357 |            97.5 | -0.01 [-0.06, +0.03] |
| whisper-large-v3-turbo             | fleurs_nb  | transformers_bs32 | 357 |            98   | -0.01 [-0.06, +0.03] |
| whisper-large-v3-turbo             | fleurs_nb  | transformers_bs4  | 357 |            97.2 | -0.03 [-0.08, +0.03] |
| whisper-large-v3-turbo             | fleurs_nb  | transformers_bs8  | 357 |            98.6 | -0.01 [-0.04, -0.00] |
| whisper-large-v3-turbo             | samtale_nb | ct2               | 766 |            96.3 | +0.01 [-0.12, +0.12] |
| whisper-large-v3                   | fleurs_nb  | ct2               | 357 |            99.7 | -0.00 [-0.00, -0.00] |
| whisper-large-v3                   | samtale_nb | ct2               | 766 |            97.8 | -0.04 [-0.08, -0.00] |

