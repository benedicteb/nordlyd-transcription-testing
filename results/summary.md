# Results

Main sets: FLEURS (public read sentences, few readers) and NB Samtale (spontaneous; Bokmål and Nynorsk; **NB-anchored**: its test speakers and recordings also occur in its train split and its references were corrected from NB ASR drafts). NPSC is in-domain and plausibly seen in training by both NB families; NST anchors NB's own reported numbers. `!nooverlap` = NB Samtale without overlapping speech. Each system is shown against its own transcription style (orthographic, or `@verbatim` for verbatim systems). Lenient scoring is the headline; strict and dedup below. 95% CIs: cluster bootstrap.

## WER %, lenient (95% CI), batch 1, transformers

| system                             | fleurs_nb         | npsc_nb           | npsc_nn           | nst             | samtale_nb        | samtale_nb!nooverlap   | samtale_nb@verbatim   | samtale_nb@verbatim!nooverlap   | samtale_nn        | samtale_nn!nooverlap   | samtale_nn@verbatim   | samtale_nn@verbatim!nooverlap   |
|:-----------------------------------|:------------------|:------------------|:------------------|:----------------|:------------------|:-----------------------|:----------------------|:--------------------------------|:------------------|:-----------------------|:----------------------|:--------------------------------|
| nb-whisper-base                    | 8.68 [7.7–9.7]    | nan               | nan               | nan             | nan               | nan                    | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| nb-whisper-large                   | 4.39 [3.8–5.0]    | 14.33 [13.1–15.6] | 22.84 [18.9–32.4] | 4.55 [3.9–5.2]  | 28.83 [25.1–32.6] | 26.70 [23.4–31.1]      | nan                   | nan                             | 37.11 [32.7–39.6] | 34.69 [31.0–37.1]      | nan                   | nan                             |
| nb-whisper-large-beam5             | 4.39 [3.8–5.0]    | nan               | nan               | nan             | 26.32 [23.4–29.3] | 24.44 [22.0–27.2]      | nan                   | nan                             | 34.34 [30.9–36.3] | 32.43 [28.5–34.7]      | nan                   | nan                             |
| nb-whisper-large-distil-turbo-beta | 7.35 [6.3–8.6]    | 13.64 [12.3–15.2] | nan               | 5.68 [5.0–6.4]  | 24.72 [21.7–27.1] | 22.26 [19.4–24.5]      | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| nb-whisper-large-verbatim          | 5.19 [4.5–5.9]    | 3.85 [3.3–4.4]    | 7.19 [6.0–9.9]    | nan             | nan               | nan                    | 15.03 [13.7–16.0]     | 12.70 [11.7–13.9]               | nan               | nan                    | 20.03 [17.4–23.1]     | 17.51 [16.2–19.0]               |
| nb-whisper-large-verbatim-beam5    | 5.07 [4.4–5.8]    | nan               | nan               | nan             | nan               | nan                    | 14.80 [13.4–15.9]     | 12.61 [11.5–13.7]               | nan               | nan                    | 20.03 [17.6–23.2]     | 17.46 [16.2–19.3]               |
| nb-whisper-medium                  | 5.35 [4.6–6.1]    | 13.50 [12.1–14.8] | 20.92 [17.0–29.9] | 4.90 [4.3–5.5]  | 27.85 [24.6–31.1] | 25.29 [22.3–28.5]      | nan                   | nan                             | 44.44 [39.6–47.2] | 43.31 [38.2–47.1]      | nan                   | nan                             |
| nb-whisper-medium-beam5            | 5.29 [4.5–6.1]    | nan               | nan               | nan             | 27.08 [24.0–29.6] | 24.46 [21.9–26.7]      | nan                   | nan                             | 38.55 [35.5–40.9] | 37.70 [34.9–40.6]      | nan                   | nan                             |
| nb-whisper-small                   | 6.42 [5.6–7.3]    | nan               | nan               | nan             | nan               | nan                    | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| nb-whisper-tiny                    | 11.51 [10.3–12.8] | nan               | nan               | nan             | nan               | nan                    | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| nordlyd-0.6b-ro                    | 4.55 [3.9–5.2]    | 7.96 [7.0–8.9]    | 15.18 [14.5–16.5] | 3.49 [3.0–4.0]  | 18.63 [16.9–20.3] | 16.22 [14.5–18.0]      | nan                   | nan                             | 23.65 [21.7–27.4] | 21.73 [19.0–25.0]      | nan                   | nan                             |
| nordlyd-0.6b-vb                    | 4.60 [4.0–5.2]    | 6.04 [5.1–7.0]    | 13.19 [12.1–15.7] | nan             | nan               | nan                    | 16.07 [14.3–17.5]     | 13.53 [11.9–15.0]               | nan               | nan                    | 24.67 [20.1–28.4]     | 23.02 [18.2–27.8]               |
| nordlyd-1.7b-ro                    | 3.81 [3.3–4.3]    | 7.84 [6.9–8.7]    | 14.96 [14.0–16.7] | 2.68 [2.3–3.1]  | 19.59 [17.6–21.4] | 16.90 [15.1–18.5]      | nan                   | nan                             | 24.87 [22.9–28.6] | 22.82 [20.4–26.1]      | nan                   | nan                             |
| nordlyd-1.7b-ro-beam5              | 3.77 [3.3–4.3]    | nan               | nan               | nan             | 19.28 [17.3–20.9] | 16.72 [14.9–18.2]      | nan                   | nan                             | 24.65 [22.7–28.2] | 22.75 [20.4–26.1]      | nan                   | nan                             |
| nordlyd-1.7b-ro-vad                | 3.81 [3.3–4.4]    | nan               | nan               | nan             | 19.55 [17.5–21.3] | 16.94 [15.0–18.5]      | nan                   | nan                             | 24.76 [22.7–28.6] | 22.67 [20.5–26.0]      | nan                   | nan                             |
| nordlyd-1.7b-vb                    | 3.75 [3.3–4.3]    | 5.52 [4.7–6.3]    | 12.75 [11.6–15.4] | nan             | nan               | nan                    | 15.85 [14.0–17.2]     | 13.27 [11.6–14.7]               | nan               | nan                    | 21.23 [19.0–25.3]     | 18.97 [17.4–22.0]               |
| qwen3-asr-1.7b                     | 58.49 [56.7–60.3] | nan               | nan               | nan             | 54.10 [48.7–58.6] | 51.76 [46.9–56.2]      | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| qwen3-asr-1.7b-da                  | 38.45 [37.0–39.9] | nan               | nan               | nan             | 46.19 [43.3–48.4] | 43.82 [41.1–45.8]      | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| whisper-large-v3                   | 7.15 [6.3–8.1]    | 13.73 [11.9–15.6] | 33.59 [29.0–43.6] | 8.31 [7.4–9.3]  | 25.99 [22.8–28.1] | 23.27 [19.8–25.7]      | nan                   | nan                             | 37.89 [34.4–41.7] | 34.74 [32.3–37.6]      | nan                   | nan                             |
| whisper-large-v3-beam5             | 6.78 [6.0–7.7]    | nan               | nan               | nan             | 25.30 [22.2–27.7] | 21.11 [18.5–23.1]      | nan                   | nan                             | 39.24 [34.4–47.3] | 35.11 [32.1–39.2]      | nan                   | nan                             |
| whisper-large-v3-no                | nan               | nan               | 38.39 [33.8–49.0] | nan             | nan               | nan                    | nan                   | nan                             | 44.63 [41.1–49.4] | 42.19 [39.8–46.4]      | nan                   | nan                             |
| whisper-large-v3-turbo             | 7.99 [7.1–8.9]    | 14.04 [12.3–15.9] | 35.59 [30.8–46.5] | 9.54 [8.5–10.6] | 24.66 [21.7–26.5] | 22.48 [19.3–24.7]      | nan                   | nan                             | 41.16 [36.5–46.9] | 39.11 [35.3–44.5]      | nan                   | nan                             |

## WER %, strict (95% CI)

| system                             | fleurs_nb         | npsc_nb           | npsc_nn           | nst             | samtale_nb        | samtale_nb!nooverlap   | samtale_nb@verbatim   | samtale_nb@verbatim!nooverlap   | samtale_nn        | samtale_nn!nooverlap   | samtale_nn@verbatim   | samtale_nn@verbatim!nooverlap   |
|:-----------------------------------|:------------------|:------------------|:------------------|:----------------|:------------------|:-----------------------|:----------------------|:--------------------------------|:------------------|:-----------------------|:----------------------|:--------------------------------|
| nb-whisper-base                    | 9.96 [8.9–11.1]   | nan               | nan               | nan             | nan               | nan                    | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| nb-whisper-large                   | 5.56 [4.8–6.3]    | 16.87 [15.5–18.3] | 24.67 [21.5–32.6] | 4.59 [4.0–5.2]  | 29.24 [25.4–33.1] | 27.16 [23.8–31.6]      | nan                   | nan                             | 38.38 [33.9–41.0] | 36.03 [32.7–38.5]      | nan                   | nan                             |
| nb-whisper-large-beam5             | 5.52 [4.8–6.3]    | nan               | nan               | nan             | 26.73 [23.8–29.7] | 24.91 [22.5–27.7]      | nan                   | nan                             | 35.62 [32.1–37.9] | 33.77 [30.4–36.0]      | nan                   | nan                             |
| nb-whisper-large-distil-turbo-beta | 8.51 [7.3–9.8]    | 16.26 [14.8–17.7] | nan               | 5.84 [5.2–6.5]  | 25.20 [22.3–27.5] | 22.80 [20.0–25.0]      | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| nb-whisper-large-verbatim          | 6.46 [5.7–7.3]    | 5.52 [4.9–6.2]    | 8.88 [7.8–11.1]   | nan             | nan               | nan                    | 15.81 [14.3–16.8]     | 13.60 [12.5–14.6]               | nan               | nan                    | 21.56 [18.7–25.0]     | 19.02 [17.4–20.5]               |
| nb-whisper-large-verbatim-beam5    | 6.40 [5.6–7.2]    | nan               | nan               | nan             | nan               | nan                    | 15.59 [14.0–16.7]     | 13.52 [12.3–14.5]               | nan               | nan                    | 21.65 [18.9–24.9]     | 19.12 [17.5–21.0]               |
| nb-whisper-medium                  | 6.57 [5.7–7.5]    | 16.03 [14.6–17.5] | 22.90 [19.8–30.3] | 4.93 [4.3–5.6]  | 28.30 [25.2–31.5] | 25.82 [22.8–29.0]      | nan                   | nan                             | 45.26 [40.3–48.1] | 44.14 [39.1–47.7]      | nan                   | nan                             |
| nb-whisper-medium-beam5            | 6.58 [5.7–7.5]    | nan               | nan               | nan             | 27.52 [24.4–30.0] | 24.96 [22.2–27.1]      | nan                   | nan                             | 39.58 [36.5–42.1] | 38.76 [36.0–41.6]      | nan                   | nan                             |
| nb-whisper-small                   | 7.58 [6.6–8.6]    | nan               | nan               | nan             | nan               | nan                    | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| nb-whisper-tiny                    | 12.67 [11.4–14.1] | nan               | nan               | nan             | nan               | nan                    | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| nordlyd-0.6b-ro                    | 6.82 [5.9–7.8]    | 10.14 [9.1–11.2]  | 17.20 [15.8–18.7] | 4.35 [3.8–4.9]  | 19.61 [17.9–21.1] | 17.33 [15.6–18.9]      | nan                   | nan                             | 25.28 [23.3–29.4] | 23.43 [20.6–26.9]      | nan                   | nan                             |
| nordlyd-0.6b-vb                    | 6.96 [6.1–7.9]    | 8.85 [7.9–9.8]    | 16.16 [14.8–18.1] | nan             | nan               | nan                    | 18.21 [16.7–19.5]     | 15.90 [14.4–17.3]               | nan               | nan                    | 28.06 [23.7–31.9]     | 26.78 [21.7–31.7]               |
| nordlyd-1.7b-ro                    | 5.40 [4.7–6.1]    | 10.08 [9.1–11.1]  | 17.23 [15.8–19.0] | 3.51 [3.1–4.0]  | 20.54 [18.6–22.2] | 17.98 [16.2–19.4]      | nan                   | nan                             | 26.68 [24.7–30.7] | 24.70 [22.1–28.1]      | nan                   | nan                             |
| nordlyd-1.7b-ro-beam5              | 5.37 [4.7–6.1]    | nan               | nan               | nan             | 20.25 [18.4–21.8] | 17.80 [16.1–19.2]      | nan                   | nan                             | 26.38 [24.5–30.3] | 24.57 [22.0–28.3]      | nan                   | nan                             |
| nordlyd-1.7b-ro-vad                | 5.27 [4.6–6.0]    | nan               | nan               | nan             | 20.51 [18.5–22.2] | 18.02 [16.3–19.4]      | nan                   | nan                             | 26.55 [24.5–30.8] | 24.52 [22.2–28.1]      | nan                   | nan                             |
| nordlyd-1.7b-vb                    | 5.41 [4.7–6.1]    | 8.23 [7.3–9.1]    | 15.65 [14.6–17.9] | nan             | nan               | nan                    | 17.78 [16.3–18.9]     | 15.41 [14.0–16.5]               | nan               | nan                    | 24.57 [22.4–28.7]     | 22.59 [20.8–25.7]               |
| qwen3-asr-1.7b                     | 58.84 [57.1–60.5] | nan               | nan               | nan             | 54.46 [49.2–58.9] | 52.16 [47.6–56.5]      | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| qwen3-asr-1.7b-da                  | 39.06 [37.7–40.5] | nan               | nan               | nan             | 46.73 [43.9–48.9] | 44.45 [41.8–46.4]      | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| whisper-large-v3                   | 8.08 [7.1–9.1]    | 15.89 [14.1–17.8] | 35.07 [30.5–44.5] | 8.68 [7.8–9.6]  | 26.91 [23.6–29.0] | 24.36 [21.0–26.8]      | nan                   | nan                             | 39.03 [35.5–43.0] | 35.93 [33.5–39.0]      | nan                   | nan                             |
| whisper-large-v3-beam5             | 7.63 [6.7–8.6]    | nan               | nan               | nan             | 26.23 [23.0–28.8] | 22.19 [19.6–24.3]      | nan                   | nan                             | 40.34 [35.4–48.7] | 36.25 [33.2–40.3]      | nan                   | nan                             |
| whisper-large-v3-no                | nan               | nan               | 39.90 [35.4–50.0] | nan             | nan               | nan                    | nan                   | nan                             | 45.59 [42.0–50.5] | 43.19 [40.8–47.6]      | nan                   | nan                             |
| whisper-large-v3-turbo             | 8.87 [7.9–9.9]    | 16.25 [14.5–18.1] | 37.04 [32.4–46.8] | 9.86 [8.8–10.9] | 25.60 [22.8–27.5] | 23.60 [20.6–25.8]      | nan                   | nan                             | 42.15 [37.5–48.0] | 40.14 [36.3–45.8]      | nan                   | nan                             |

## WER %, dedup (lenient with repetitions collapsed on both sides)

| system                             | fleurs_nb         | npsc_nb           | npsc_nn           | nst             | samtale_nb        | samtale_nb!nooverlap   | samtale_nb@verbatim   | samtale_nb@verbatim!nooverlap   | samtale_nn        | samtale_nn!nooverlap   | samtale_nn@verbatim   | samtale_nn@verbatim!nooverlap   |
|:-----------------------------------|:------------------|:------------------|:------------------|:----------------|:------------------|:-----------------------|:----------------------|:--------------------------------|:------------------|:-----------------------|:----------------------|:--------------------------------|
| nb-whisper-base                    | 8.66 [7.7–9.7]    | nan               | nan               | nan             | nan               | nan                    | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| nb-whisper-large                   | 4.38 [3.8–5.0]    | 14.04 [12.8–15.3] | 22.28 [18.6–30.9] | 4.54 [3.9–5.2]  | 26.86 [23.1–30.8] | 25.04 [21.8–29.8]      | nan                   | nan                             | 35.49 [30.7–38.0] | 33.01 [29.1–35.3]      | nan                   | nan                             |
| nb-whisper-large-beam5             | 4.38 [3.8–5.0]    | nan               | nan               | nan             | 24.30 [21.4–27.4] | 22.74 [20.6–25.6]      | nan                   | nan                             | 32.66 [29.1–34.6] | 30.71 [26.8–32.9]      | nan                   | nan                             |
| nb-whisper-large-distil-turbo-beta | 6.92 [6.1–7.8]    | 13.22 [11.9–14.7] | nan               | 5.66 [5.0–6.4]  | 22.62 [19.8–25.1] | 20.51 [18.0–22.8]      | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| nb-whisper-large-verbatim          | 5.15 [4.5–5.9]    | 3.83 [3.3–4.4]    | 7.15 [5.9–9.9]    | nan             | nan               | nan                    | 15.06 [13.8–16.1]     | 12.90 [11.8–14.1]               | nan               | nan                    | 20.18 [17.7–23.2]     | 17.66 [16.4–19.1]               |
| nb-whisper-large-verbatim-beam5    | 5.03 [4.4–5.7]    | nan               | nan               | nan             | nan               | nan                    | 14.84 [13.4–15.9]     | 12.78 [11.6–14.0]               | nan               | nan                    | 20.13 [17.8–23.0]     | 17.61 [16.5–19.3]               |
| nb-whisper-medium                  | 5.33 [4.6–6.2]    | 13.20 [11.9–14.5] | 20.65 [16.7–29.9] | 4.89 [4.3–5.5]  | 25.87 [22.8–29.2] | 23.60 [20.8–26.9]      | nan                   | nan                             | 43.05 [38.0–45.8] | 41.79 [36.2–45.5]      | nan                   | nan                             |
| nb-whisper-medium-beam5            | 5.28 [4.5–6.1]    | nan               | nan               | nan             | 25.08 [22.2–27.6] | 22.76 [20.4–25.0]      | nan                   | nan                             | 37.03 [33.6–39.6] | 36.00 [32.7–39.3]      | nan                   | nan                             |
| nb-whisper-small                   | 6.42 [5.6–7.3]    | nan               | nan               | nan             | nan               | nan                    | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| nb-whisper-tiny                    | 11.51 [10.3–12.8] | nan               | nan               | nan             | nan               | nan                    | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| nordlyd-0.6b-ro                    | 4.54 [3.9–5.1]    | 7.63 [6.7–8.5]    | 14.87 [14.2–16.4] | 3.49 [3.0–4.0]  | 16.36 [14.9–18.1] | 14.35 [12.9–16.1]      | nan                   | nan                             | 21.64 [19.7–25.2] | 19.63 [17.3–22.4]      | nan                   | nan                             |
| nordlyd-0.6b-vb                    | 4.59 [4.0–5.2]    | 5.94 [5.1–6.8]    | 13.09 [12.0–15.7] | nan             | nan               | nan                    | 15.54 [13.8–17.0]     | 13.27 [11.7–14.7]               | nan               | nan                    | 21.66 [19.2–25.4]     | 19.14 [17.7–21.0]               |
| nordlyd-1.7b-ro                    | 3.79 [3.3–4.3]    | 7.50 [6.6–8.3]    | 14.65 [13.7–16.5] | 2.67 [2.3–3.1]  | 17.34 [15.6–19.1] | 15.05 [13.6–16.5]      | nan                   | nan                             | 22.95 [21.0–26.6] | 20.78 [18.8–23.5]      | nan                   | nan                             |
| nordlyd-1.7b-ro-beam5              | 3.74 [3.2–4.3]    | nan               | nan               | nan             | 17.03 [15.3–18.7] | 14.85 [13.4–16.3]      | nan                   | nan                             | 22.66 [20.8–26.1] | 20.70 [18.8–23.5]      | nan                   | nan                             |
| nordlyd-1.7b-ro-vad                | 3.79 [3.3–4.4]    | nan               | nan               | nan             | 17.32 [15.5–19.0] | 15.09 [13.5–16.6]      | nan                   | nan                             | 22.83 [20.8–26.4] | 20.63 [18.9–23.3]      | nan                   | nan                             |
| nordlyd-1.7b-vb                    | 3.74 [3.3–4.3]    | 5.38 [4.6–6.2]    | 12.63 [11.4–15.4] | nan             | nan               | nan                    | 15.20 [13.5–16.6]     | 12.90 [11.3–14.3]               | nan               | nan                    | 20.74 [18.4–24.9]     | 18.53 [17.1–21.4]               |
| qwen3-asr-1.7b                     | 58.49 [56.7–60.3] | nan               | nan               | nan             | 53.74 [48.3–58.5] | 51.48 [46.6–56.1]      | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| qwen3-asr-1.7b-da                  | 38.45 [37.0–39.9] | nan               | nan               | nan             | 45.74 [42.8–48.0] | 43.47 [40.8–45.4]      | nan                   | nan                             | nan               | nan                    | nan                   | nan                             |
| whisper-large-v3                   | 7.14 [6.3–8.0]    | 13.43 [11.7–15.3] | 33.38 [28.8–43.4] | 8.31 [7.4–9.2]  | 23.93 [20.9–25.9] | 21.57 [18.5–23.9]      | nan                   | nan                             | 36.15 [32.5–39.7] | 33.16 [30.6–35.7]      | nan                   | nan                             |
| whisper-large-v3-beam5             | 6.77 [5.9–7.6]    | nan               | nan               | nan             | 22.89 [20.2–25.2] | 19.35 [17.1–21.2]      | nan                   | nan                             | 36.02 [32.0–40.4] | 33.57 [30.2–37.5]      | nan                   | nan                             |
| whisper-large-v3-no                | nan               | nan               | 38.17 [33.6–49.1] | nan             | nan               | nan                    | nan                   | nan                             | 43.29 [39.4–48.1] | 40.72 [38.1–44.7]      | nan                   | nan                             |
| whisper-large-v3-turbo             | 7.97 [7.1–8.9]    | 13.74 [12.0–15.5] | 35.36 [30.5–45.8] | 9.54 [8.5–10.6] | 22.52 [19.9–24.3] | 20.72 [17.9–22.8]      | nan                   | nan                             | 39.78 [34.8–45.6] | 37.68 [33.6–42.9]      | nan                   | nan                             |

## Spelling-variant rewrites by the lenient scorer (per 100 reference words)

How often an output word was accepted as an Ordbank-listed variant of the aligned reference word. Large differences between systems mean the lenient scorer matters for that system.

| system                             |   fleurs_nb |   npsc_nb |   npsc_nn |    nst |   samtale_nb |   samtale_nb!nooverlap |   samtale_nb@verbatim |   samtale_nb@verbatim!nooverlap |   samtale_nn |   samtale_nn!nooverlap |   samtale_nn@verbatim |   samtale_nn@verbatim!nooverlap |
|:-----------------------------------|------------:|----------:|----------:|-------:|-------------:|-----------------------:|----------------------:|--------------------------------:|-------------:|-----------------------:|----------------------:|--------------------------------:|
| nb-whisper-base                    |        0.09 |    nan    |    nan    | nan    |       nan    |                 nan    |                nan    |                          nan    |       nan    |                 nan    |                nan    |                          nan    |
| nb-whisper-large                   |        0.07 |      0.81 |      1.12 |   0.04 |         0.2  |                   0.23 |                nan    |                          nan    |         1.07 |                   1.14 |                nan    |                          nan    |
| nb-whisper-large-beam5             |        0.07 |    nan    |    nan    | nan    |         0.2  |                   0.24 |                nan    |                          nan    |         1.07 |                   1.14 |                nan    |                          nan    |
| nb-whisper-large-distil-turbo-beta |        0.11 |      0.8  |    nan    |   0.06 |         0.18 |                   0.2  |                nan    |                          nan    |       nan    |                 nan    |                nan    |                          nan    |
| nb-whisper-large-verbatim          |        0.11 |      0.05 |      0.57 | nan    |       nan    |                 nan    |                  0.18 |                            0.21 |       nan    |                 nan    |                  0.69 |                            0.66 |
| nb-whisper-large-verbatim-beam5    |        0.12 |    nan    |    nan    | nan    |       nan    |                 nan    |                  0.18 |                            0.21 |       nan    |                 nan    |                  0.7  |                            0.71 |
| nb-whisper-medium                  |        0.12 |      0.78 |      1.15 |   0.03 |         0.18 |                   0.22 |                nan    |                          nan    |         0.76 |                   0.77 |                nan    |                          nan    |
| nb-whisper-medium-beam5            |        0.12 |    nan    |    nan    | nan    |         0.18 |                   0.22 |                nan    |                          nan    |         0.85 |                   0.87 |                nan    |                          nan    |
| nb-whisper-small                   |        0.12 |    nan    |    nan    | nan    |       nan    |                 nan    |                nan    |                          nan    |       nan    |                 nan    |                nan    |                          nan    |
| nb-whisper-tiny                    |        0.08 |    nan    |    nan    | nan    |       nan    |                 nan    |                nan    |                          nan    |       nan    |                 nan    |                nan    |                          nan    |
| nordlyd-0.6b-ro                    |        0.5  |      1.02 |      1.46 |   0.85 |         0.6  |                   0.68 |                nan    |                          nan    |         1.61 |                   1.71 |                nan    |                          nan    |
| nordlyd-0.6b-vb                    |        0.53 |      1.02 |      1.51 | nan    |       nan    |                 nan    |                  0.57 |                            0.64 |       nan    |                 nan    |                  1.63 |                            1.77 |
| nordlyd-1.7b-ro                    |        0.5  |      1.04 |      1.46 |   0.83 |         0.6  |                   0.66 |                nan    |                          nan    |         1.64 |                   1.74 |                nan    |                          nan    |
| nordlyd-1.7b-ro-beam5              |        0.49 |    nan    |    nan    | nan    |         0.61 |                   0.68 |                nan    |                          nan    |         1.62 |                   1.71 |                nan    |                          nan    |
| nordlyd-1.7b-ro-vad                |        0.5  |    nan    |    nan    | nan    |         0.6  |                   0.67 |                nan    |                          nan    |         1.62 |                   1.71 |                nan    |                          nan    |
| nordlyd-1.7b-vb                    |        0.49 |      1.05 |      1.54 | nan    |       nan    |                 nan    |                  0.54 |                            0.6  |       nan    |                 nan    |                  1.7  |                            1.82 |
| qwen3-asr-1.7b                     |        0.2  |    nan    |    nan    | nan    |         0.23 |                   0.26 |                nan    |                          nan    |       nan    |                 nan    |                nan    |                          nan    |
| qwen3-asr-1.7b-da                  |        0.17 |    nan    |    nan    | nan    |         0.32 |                   0.36 |                nan    |                          nan    |       nan    |                 nan    |                nan    |                          nan    |
| whisper-large-v3                   |        0.07 |      0.82 |      0.68 |   0.07 |         0.48 |                   0.6  |                nan    |                          nan    |         0.9  |                   0.97 |                nan    |                          nan    |
| whisper-large-v3-beam5             |        0.07 |    nan    |    nan    | nan    |         0.51 |                   0.61 |                nan    |                          nan    |         0.89 |                   0.92 |                nan    |                          nan    |
| whisper-large-v3-no                |      nan    |    nan    |      0.74 | nan    |       nan    |                 nan    |                nan    |                          nan    |         0.76 |                   0.82 |                nan    |                          nan    |
| whisper-large-v3-turbo             |        0.07 |      0.83 |      0.54 |   0.04 |         0.52 |                   0.62 |                nan    |                          nan    |         0.81 |                   0.87 |                nan    |                          nan    |

## CER %, lenient

| system                             |   fleurs_nb |   npsc_nb |   npsc_nn |    nst |   samtale_nb |   samtale_nb!nooverlap |   samtale_nb@verbatim |   samtale_nb@verbatim!nooverlap |   samtale_nn |   samtale_nn!nooverlap |   samtale_nn@verbatim |   samtale_nn@verbatim!nooverlap |
|:-----------------------------------|------------:|----------:|----------:|-------:|-------------:|-----------------------:|----------------------:|--------------------------------:|-------------:|-----------------------:|----------------------:|--------------------------------:|
| nb-whisper-base                    |        2.88 |    nan    |    nan    | nan    |       nan    |                 nan    |                nan    |                          nan    |       nan    |                 nan    |                nan    |                          nan    |
| nb-whisper-large                   |        1.49 |     10.4  |     15.44 |   3.21 |        23.23 |                  21.19 |                nan    |                          nan    |        28.76 |                  26.66 |                nan    |                          nan    |
| nb-whisper-large-beam5             |        1.57 |    nan    |    nan    | nan    |        20.48 |                  18.79 |                nan    |                          nan    |        25.45 |                  24.08 |                nan    |                          nan    |
| nb-whisper-large-distil-turbo-beta |        2.64 |      8.61 |    nan    |   3.84 |        17.99 |                  15.86 |                nan    |                          nan    |       nan    |                 nan    |                nan    |                          nan    |
| nb-whisper-large-verbatim          |        1.82 |      1.39 |      2.59 | nan    |       nan    |                 nan    |                  8.86 |                            7.11 |       nan    |                 nan    |                 10.56 |                            8.7  |
| nb-whisper-large-verbatim-beam5    |        1.74 |    nan    |    nan    | nan    |       nan    |                 nan    |                  8.77 |                            7.06 |       nan    |                 nan    |                 10.57 |                            8.6  |
| nb-whisper-medium                  |        2.04 |      9.32 |     13.37 |   3.44 |        21.53 |                  19.31 |                nan    |                          nan    |        34.11 |                  32.97 |                nan    |                          nan    |
| nb-whisper-medium-beam5            |        2.01 |    nan    |    nan    | nan    |        20.72 |                  18.52 |                nan    |                          nan    |        27.16 |                  26.24 |                nan    |                          nan    |
| nb-whisper-small                   |        2.23 |    nan    |    nan    | nan    |       nan    |                 nan    |                nan    |                          nan    |       nan    |                 nan    |                nan    |                          nan    |
| nb-whisper-tiny                    |        4.11 |    nan    |    nan    | nan    |       nan    |                 nan    |                nan    |                          nan    |       nan    |                 nan    |                nan    |                          nan    |
| nordlyd-0.6b-ro                    |        1.65 |      3.75 |      7.72 |   2.17 |        12.48 |                  10.42 |                nan    |                          nan    |        14.95 |                  13.08 |                nan    |                          nan    |
| nordlyd-0.6b-vb                    |        1.63 |      2.42 |      6.3  | nan    |       nan    |                 nan    |                  9.75 |                            7.72 |       nan    |                 nan    |                 14.27 |                           12.75 |
| nordlyd-1.7b-ro                    |        1.24 |      3.77 |      7.86 |   1.58 |        13.52 |                  11.3  |                nan    |                          nan    |        16.26 |                  14.33 |                nan    |                          nan    |
| nordlyd-1.7b-ro-beam5              |        1.23 |    nan    |    nan    | nan    |        13.33 |                  11.2  |                nan    |                          nan    |        16.17 |                  14.32 |                nan    |                          nan    |
| nordlyd-1.7b-ro-vad                |        1.29 |    nan    |    nan    | nan    |        13.51 |                  11.35 |                nan    |                          nan    |        16.12 |                  14.17 |                nan    |                          nan    |
| nordlyd-1.7b-vb                    |        1.19 |      2.28 |      6.22 | nan    |       nan    |                 nan    |                  9.85 |                            7.75 |       nan    |                 nan    |                 12.76 |                           10.8  |
| qwen3-asr-1.7b                     |       18.61 |    nan    |    nan    | nan    |        25.25 |                  23.14 |                nan    |                          nan    |       nan    |                 nan    |                nan    |                          nan    |
| qwen3-asr-1.7b-da                  |       11.22 |    nan    |    nan    | nan    |        22.04 |                  19.86 |                nan    |                          nan    |       nan    |                 nan    |                nan    |                          nan    |
| whisper-large-v3                   |        2.05 |      6.54 |     11.92 |   3.08 |        17.72 |                  15.6  |                nan    |                          nan    |        19.16 |                  16.96 |                nan    |                          nan    |
| whisper-large-v3-beam5             |        1.96 |    nan    |    nan    | nan    |        17.33 |                  13.87 |                nan    |                          nan    |        19.62 |                  16.56 |                nan    |                          nan    |
| whisper-large-v3-no                |      nan    |    nan    |     13.78 | nan    |       nan    |                 nan    |                nan    |                          nan    |        22.81 |                  20.94 |                nan    |                          nan    |
| whisper-large-v3-turbo             |        2.2  |      6.18 |     12.83 |   3.55 |        16.68 |                  14.93 |                nan    |                          nan    |        21.05 |                  19.16 |                nan    |                          nan    |

## Error breakdown (lenient, % of reference words) and failure counts

wer_lenient_ex_own_runaway drops each system's own runaway utterances, so it is not paired across systems.

| system                             | dataset                       |    n |   clusters |   sub |   dele |   ins |   empty |   truncated |   runaway |   wer_lenient |   wer_capped_mean |   wer_lenient_ex_own_runaway |
|:-----------------------------------|:------------------------------|-----:|-----------:|------:|-------:|------:|--------:|------------:|----------:|--------------:|------------------:|-----------------------------:|
| nb-whisper-base                    | fleurs_nb                     |  357 |        247 |  6.73 |   0.89 |  1.06 |       0 |           0 |         0 |          8.68 |              8.71 |                         8.68 |
| nb-whisper-large-beam5             | fleurs_nb                     |  357 |        247 |  3.18 |   0.6  |  0.61 |       0 |           0 |         0 |          4.39 |              4.57 |                         4.39 |
| nb-whisper-large-beam5             | samtale_nb                    |  766 |         13 |  4.78 |  20.31 |  1.23 |       0 |           0 |         4 |         26.32 |             25.63 |                        26.11 |
| nb-whisper-large-beam5             | samtale_nb!nooverlap          |  503 |         13 |  4.3  |  19.41 |  0.72 |       0 |           0 |         0 |         24.44 |             21.63 |                        24.44 |
| nb-whisper-large-beam5             | samtale_nn                    |  258 |         10 |  9.38 |  23.87 |  1.09 |       0 |           0 |         1 |         34.34 |             34.55 |                        34.18 |
| nb-whisper-large-beam5             | samtale_nn!nooverlap          |  176 |         10 |  8.87 |  22.82 |  0.74 |       0 |           0 |         0 |         32.43 |             31.51 |                        32.43 |
| nb-whisper-large-distil-turbo-beta | fleurs_nb                     |  357 |        247 |  5.37 |   0.73 |  1.25 |       0 |           0 |         0 |          7.35 |              7.66 |                         7.35 |
| nb-whisper-large-distil-turbo-beta | npsc_nb                       | 1000 |         78 |  5.43 |   7.4  |  0.81 |       0 |           0 |         0 |         13.64 |             15.58 |                        13.64 |
| nb-whisper-large-distil-turbo-beta | nst                           |  991 |         74 |  2.76 |   0.41 |  2.51 |       0 |           0 |         0 |          5.68 |              7.65 |                         5.68 |
| nb-whisper-large-distil-turbo-beta | samtale_nb                    |  766 |         13 |  6.39 |  17.05 |  1.28 |       0 |           0 |         3 |         24.72 |             25.21 |                        24.5  |
| nb-whisper-large-distil-turbo-beta | samtale_nb!nooverlap          |  503 |         13 |  5.8  |  15.65 |  0.81 |       0 |           0 |         0 |         22.26 |             20.67 |                        22.26 |
| nb-whisper-large-verbatim-beam5    | fleurs_nb                     |  357 |        247 |  3.85 |   0.38 |  0.84 |       0 |           0 |         0 |          5.07 |              5.39 |                         5.07 |
| nb-whisper-large-verbatim-beam5    | samtale_nb@verbatim           |  766 |         13 |  5.86 |   6.59 |  2.35 |       0 |           0 |         4 |         14.8  |             18.55 |                        14.44 |
| nb-whisper-large-verbatim-beam5    | samtale_nb@verbatim!nooverlap |  503 |         13 |  5.32 |   5.79 |  1.5  |       0 |           0 |         0 |         12.61 |             13.56 |                        12.61 |
| nb-whisper-large-verbatim-beam5    | samtale_nn@verbatim           |  258 |         10 | 10.91 |   6.55 |  2.57 |       0 |           0 |         1 |         20.03 |             24.64 |                        19.79 |
| nb-whisper-large-verbatim-beam5    | samtale_nn@verbatim!nooverlap |  176 |         10 |  9.91 |   5.77 |  1.77 |       0 |           0 |         0 |         17.46 |             19.15 |                        17.46 |
| nb-whisper-large-verbatim          | fleurs_nb                     |  357 |        247 |  3.85 |   0.46 |  0.88 |       0 |           0 |         0 |          5.19 |              5.44 |                         5.19 |
| nb-whisper-large-verbatim          | npsc_nb                       | 1000 |         78 |  2.63 |   0.71 |  0.51 |       0 |           0 |         0 |          3.85 |              4.69 |                         3.85 |
| nb-whisper-large-verbatim          | npsc_nn                       |  791 |         13 |  5.45 |   0.86 |  0.87 |       0 |           0 |         0 |          7.19 |             11.01 |                         7.19 |
| nb-whisper-large-verbatim          | samtale_nb@verbatim           |  766 |         13 |  6.03 |   6.55 |  2.45 |       0 |           0 |         4 |         15.03 |             18.89 |                        14.67 |
| nb-whisper-large-verbatim          | samtale_nb@verbatim!nooverlap |  503 |         13 |  5.34 |   5.81 |  1.54 |       0 |           0 |         0 |         12.7  |             13.63 |                        12.7  |
| nb-whisper-large-verbatim          | samtale_nn@verbatim           |  258 |         10 | 11.07 |   6.62 |  2.34 |       0 |           0 |         1 |         20.03 |             25.09 |                        19.79 |
| nb-whisper-large-verbatim          | samtale_nn@verbatim!nooverlap |  176 |         10 |  9.87 |   5.8  |  1.85 |       0 |           0 |         0 |         17.51 |             19.55 |                        17.51 |
| nb-whisper-large                   | fleurs_nb                     |  357 |        247 |  3.25 |   0.52 |  0.62 |       0 |           0 |         0 |          4.39 |              4.55 |                         4.39 |
| nb-whisper-large                   | npsc_nb                       | 1000 |         78 |  4.51 |   8.83 |  1    |       0 |           0 |         0 |         14.33 |             14.77 |                        14.33 |
| nb-whisper-large                   | npsc_nn                       |  791 |         13 |  9.67 |  10.36 |  2.81 |       0 |           1 |         1 |         22.84 |             30.37 |                        22.46 |
| nb-whisper-large                   | nst                           |  991 |         74 |  2.01 |   0.31 |  2.24 |       0 |           0 |         0 |          4.55 |              6.25 |                         4.55 |
| nb-whisper-large                   | samtale_nb                    |  766 |         13 |  4.52 |  23.1  |  1.21 |       0 |           0 |         4 |         28.83 |             26.97 |                        28.62 |
| nb-whisper-large                   | samtale_nb!nooverlap          |  503 |         13 |  4.13 |  21.84 |  0.73 |       0 |           0 |         0 |         26.7  |             23    |                        26.7  |
| nb-whisper-large                   | samtale_nn                    |  258 |         10 |  8.86 |  27.29 |  0.96 |       0 |           0 |         1 |         37.11 |             35.47 |                        37    |
| nb-whisper-large                   | samtale_nn!nooverlap          |  176 |         10 |  8.39 |  25.63 |  0.67 |       0 |           0 |         0 |         34.69 |             32.19 |                        34.69 |
| nb-whisper-medium-beam5            | fleurs_nb                     |  357 |        247 |  3.83 |   0.81 |  0.65 |       0 |           0 |         0 |          5.29 |              5.45 |                         5.29 |
| nb-whisper-medium-beam5            | samtale_nb                    |  766 |         13 |  5.41 |  20.37 |  1.3  |       1 |           0 |         4 |         27.08 |             26.73 |                        26.79 |
| nb-whisper-medium-beam5            | samtale_nb!nooverlap          |  503 |         13 |  4.97 |  18.77 |  0.72 |       1 |           0 |         0 |         24.46 |             22.08 |                        24.46 |
| nb-whisper-medium-beam5            | samtale_nn                    |  258 |         10 | 13.46 |  23.86 |  1.24 |       0 |           0 |         2 |         38.55 |             37.88 |                        38.22 |
| nb-whisper-medium-beam5            | samtale_nn!nooverlap          |  176 |         10 | 13.16 |  23.74 |  0.79 |       0 |           0 |         0 |         37.7  |             35.26 |                        37.7  |
| nb-whisper-medium                  | fleurs_nb                     |  357 |        247 |  3.89 |   0.8  |  0.66 |       0 |           0 |         0 |          5.35 |              5.51 |                         5.35 |
| nb-whisper-medium                  | npsc_nb                       | 1000 |         78 |  4.6  |   7.97 |  0.93 |       1 |           0 |         0 |         13.5  |             14.37 |                        13.5  |
| nb-whisper-medium                  | npsc_nn                       |  791 |         13 |  9.95 |   8.84 |  2.13 |       2 |           0 |         0 |         20.92 |             30.36 |                        20.92 |
| nb-whisper-medium                  | nst                           |  991 |         74 |  2.11 |   0.45 |  2.33 |       1 |           0 |         0 |          4.9  |              6.97 |                         4.9  |
| nb-whisper-medium                  | samtale_nb                    |  766 |         13 |  5.29 |  21.28 |  1.28 |       4 |           0 |         4 |         27.85 |             27.31 |                        27.57 |
| nb-whisper-medium                  | samtale_nb!nooverlap          |  503 |         13 |  4.89 |  19.64 |  0.76 |       3 |           0 |         0 |         25.29 |             23.02 |                        25.29 |
| nb-whisper-medium                  | samtale_nn                    |  258 |         10 | 12.06 |  31.26 |  1.13 |       8 |           0 |         1 |         44.44 |             41.75 |                        44.26 |
| nb-whisper-medium                  | samtale_nn!nooverlap          |  176 |         10 | 11.92 |  30.62 |  0.77 |       5 |           0 |         0 |         43.31 |             38.71 |                        43.31 |
| nb-whisper-small                   | fleurs_nb                     |  357 |        247 |  4.76 |   0.9  |  0.76 |       0 |           0 |         0 |          6.42 |              6.47 |                         6.42 |
| nb-whisper-tiny                    | fleurs_nb                     |  357 |        247 |  8.84 |   1.09 |  1.59 |       0 |           0 |         0 |         11.51 |             11.63 |                        11.51 |
| nordlyd-0.6b-ro                    | fleurs_nb                     |  357 |        247 |  3.57 |   0.4  |  0.58 |       0 |           0 |         0 |          4.55 |              4.8  |                         4.55 |
| nordlyd-0.6b-ro                    | npsc_nb                       | 1000 |         78 |  3.93 |   3.61 |  0.42 |       1 |           1 |         1 |          7.96 |              8.07 |                         7.95 |
| nordlyd-0.6b-ro                    | npsc_nn                       |  791 |         13 |  8.86 |   4.83 |  1.5  |       2 |           0 |         0 |         15.18 |             18.21 |                        15.18 |
| nordlyd-0.6b-ro                    | nst                           |  991 |         74 |  1.74 |   0.3  |  1.46 |       1 |           0 |         0 |          3.49 |              5.41 |                         3.49 |
| nordlyd-0.6b-ro                    | samtale_nb                    |  766 |         13 |  5.7  |  11.24 |  1.69 |      13 |           0 |         4 |         18.63 |             20.61 |                        18.34 |
| nordlyd-0.6b-ro                    | samtale_nb!nooverlap          |  503 |         13 |  5.37 |   9.81 |  1.05 |       3 |           0 |         0 |         16.22 |             15.24 |                        16.22 |
| nordlyd-0.6b-ro                    | samtale_nn                    |  258 |         10 | 10.86 |  11.08 |  1.72 |       0 |           0 |         1 |         23.65 |             28.31 |                        23.47 |
| nordlyd-0.6b-ro                    | samtale_nn!nooverlap          |  176 |         10 | 10.7  |   9.93 |  1.09 |       0 |           0 |         0 |         21.73 |             23.95 |                        21.73 |
| nordlyd-0.6b-vb                    | fleurs_nb                     |  357 |        247 |  3.6  |   0.42 |  0.58 |       0 |           0 |         0 |          4.6  |              4.87 |                         4.6  |
| nordlyd-0.6b-vb                    | npsc_nb                       | 1000 |         78 |  3.91 |   1.67 |  0.45 |       0 |           0 |         0 |          6.04 |              6.72 |                         6.04 |
| nordlyd-0.6b-vb                    | npsc_nn                       |  791 |         13 |  9.34 |   2.28 |  1.57 |       0 |           0 |         0 |         13.19 |             17.94 |                        13.19 |
| nordlyd-0.6b-vb                    | samtale_nb@verbatim           |  766 |         13 |  6.56 |   7.67 |  1.84 |       8 |           0 |         4 |         16.07 |             19.8  |                        15.77 |
| nordlyd-0.6b-vb                    | samtale_nb@verbatim!nooverlap |  503 |         13 |  6.09 |   6.36 |  1.09 |       2 |           0 |         0 |         13.53 |             14.11 |                        13.53 |
| nordlyd-0.6b-vb                    | samtale_nn@verbatim           |  258 |         10 | 12.99 |   6.99 |  4.69 |       0 |           1 |         2 |         24.67 |             26.53 |                        21.81 |
| nordlyd-0.6b-vb                    | samtale_nn@verbatim!nooverlap |  176 |         10 | 12.47 |   5.82 |  4.73 |       0 |           1 |         1 |         23.02 |             21.59 |                        19.39 |
| nordlyd-1.7b-ro-beam5              | fleurs_nb                     |  357 |        247 |  2.72 |   0.54 |  0.5  |       0 |           0 |         0 |          3.77 |              3.95 |                         3.77 |
| nordlyd-1.7b-ro-beam5              | samtale_nb                    |  766 |         13 |  5.03 |  12.8  |  1.45 |      12 |           0 |         4 |         19.28 |             21.1  |                        19.02 |
| nordlyd-1.7b-ro-beam5              | samtale_nb!nooverlap          |  503 |         13 |  4.64 |  11.22 |  0.85 |       3 |           0 |         0 |         16.72 |             15.66 |                        16.72 |
| nordlyd-1.7b-ro-beam5              | samtale_nn                    |  258 |         10 |  9.9  |  12.83 |  1.92 |       0 |           0 |         2 |         24.65 |             28.2  |                        24.34 |
| nordlyd-1.7b-ro-beam5              | samtale_nn!nooverlap          |  176 |         10 |  9.98 |  11.65 |  1.12 |       0 |           0 |         0 |         22.75 |             24.03 |                        22.75 |
| nordlyd-1.7b-ro-vad                | fleurs_nb                     |  357 |        247 |  2.8  |   0.5  |  0.5  |       0 |           0 |         0 |          3.81 |              4    |                         3.81 |
| nordlyd-1.7b-ro-vad                | samtale_nb                    |  766 |         13 |  5.11 |  12.96 |  1.48 |      13 |           0 |         4 |         19.55 |             21.45 |                        19.29 |
| nordlyd-1.7b-ro-vad                | samtale_nb!nooverlap          |  503 |         13 |  4.72 |  11.31 |  0.91 |       3 |           0 |         0 |         16.94 |             15.91 |                        16.94 |
| nordlyd-1.7b-ro-vad                | samtale_nn                    |  258 |         10 | 10.06 |  12.72 |  1.98 |       0 |           0 |         2 |         24.76 |             28.12 |                        24.45 |
| nordlyd-1.7b-ro-vad                | samtale_nn!nooverlap          |  176 |         10 |  9.98 |  11.42 |  1.27 |       0 |           0 |         0 |         22.67 |             23.86 |                        22.67 |
| nordlyd-1.7b-ro                    | fleurs_nb                     |  357 |        247 |  2.79 |   0.54 |  0.48 |       0 |           0 |         0 |          3.81 |              4.01 |                         3.81 |
| nordlyd-1.7b-ro                    | npsc_nb                       | 1000 |         78 |  3.45 |   4.06 |  0.33 |       2 |           0 |         0 |          7.84 |              8.16 |                         7.84 |
| nordlyd-1.7b-ro                    | npsc_nn                       |  791 |         13 |  8.27 |   5.52 |  1.17 |       5 |           0 |         0 |         14.96 |             17.57 |                        14.96 |
| nordlyd-1.7b-ro                    | nst                           |  991 |         74 |  1.37 |   0.28 |  1.03 |       1 |           0 |         0 |          2.68 |              3.97 |                         2.68 |
| nordlyd-1.7b-ro                    | samtale_nb                    |  766 |         13 |  5.11 |  13.03 |  1.45 |      15 |           0 |         4 |         19.59 |             21.36 |                        19.33 |
| nordlyd-1.7b-ro                    | samtale_nb!nooverlap          |  503 |         13 |  4.76 |  11.24 |  0.91 |       3 |           0 |         0 |         16.9  |             15.86 |                        16.9  |
| nordlyd-1.7b-ro                    | samtale_nn                    |  258 |         10 | 10.16 |  12.87 |  1.85 |       0 |           0 |         2 |         24.87 |             28.28 |                        24.56 |
| nordlyd-1.7b-ro                    | samtale_nn!nooverlap          |  176 |         10 | 10.03 |  11.6  |  1.19 |       0 |           0 |         0 |         22.82 |             24.03 |                        22.82 |
| nordlyd-1.7b-vb                    | fleurs_nb                     |  357 |        247 |  2.85 |   0.38 |  0.52 |       0 |           0 |         0 |          3.75 |              3.93 |                         3.75 |
| nordlyd-1.7b-vb                    | npsc_nb                       | 1000 |         78 |  3.44 |   1.76 |  0.32 |       1 |           0 |         0 |          5.52 |              6.23 |                         5.52 |
| nordlyd-1.7b-vb                    | npsc_nn                       |  791 |         13 |  8.82 |   2.39 |  1.54 |       0 |           0 |         0 |         12.75 |             17.47 |                        12.75 |
| nordlyd-1.7b-vb                    | samtale_nb@verbatim           |  766 |         13 |  5.95 |   8.33 |  1.58 |       7 |           0 |         2 |         15.85 |             19.35 |                        15.63 |
| nordlyd-1.7b-vb                    | samtale_nb@verbatim!nooverlap |  503 |         13 |  5.5  |   6.81 |  0.96 |       1 |           0 |         0 |         13.27 |             13.76 |                        13.27 |
| nordlyd-1.7b-vb                    | samtale_nn@verbatim           |  258 |         10 | 11.39 |   7.85 |  1.99 |       0 |           0 |         2 |         21.23 |             24.75 |                        20.92 |
| nordlyd-1.7b-vb                    | samtale_nn@verbatim!nooverlap |  176 |         10 | 11.26 |   6.53 |  1.18 |       0 |           0 |         0 |         18.97 |             19.95 |                        18.97 |
| qwen3-asr-1.7b-da                  | fleurs_nb                     |  357 |        247 | 34.8  |   2.1  |  1.55 |       0 |           0 |         0 |         38.45 |             38.8  |                        38.45 |
| qwen3-asr-1.7b-da                  | samtale_nb                    |  766 |         13 | 34.24 |   8.18 |  3.78 |       0 |           0 |         5 |         46.19 |             49.86 |                        45.87 |
| qwen3-asr-1.7b-da                  | samtale_nb!nooverlap          |  503 |         13 | 33.49 |   7.31 |  3.02 |       0 |           0 |         0 |         43.82 |             45.94 |                        43.82 |
| qwen3-asr-1.7b                     | fleurs_nb                     |  357 |        247 | 54.3  |   2.8  |  1.39 |       0 |           0 |         0 |         58.49 |             58.36 |                        58.49 |
| qwen3-asr-1.7b                     | samtale_nb                    |  766 |         13 | 41.71 |   8.97 |  3.42 |       1 |           3 |         7 |         54.1  |             59.23 |                        53.66 |
| qwen3-asr-1.7b                     | samtale_nb!nooverlap          |  503 |         13 | 40.83 |   8.02 |  2.91 |       0 |           0 |         0 |         51.76 |             55.61 |                        51.76 |
| whisper-large-v3-beam5             | fleurs_nb                     |  357 |        247 |  5.45 |   0.54 |  0.78 |       0 |           0 |         0 |          6.78 |              7.29 |                         6.78 |
| whisper-large-v3-beam5             | samtale_nb                    |  766 |         13 |  8.05 |  13.66 |  3.59 |       0 |           3 |         9 |         25.3  |             27.19 |                        23.68 |
| whisper-large-v3-beam5             | samtale_nb!nooverlap          |  503 |         13 |  6.98 |  12.76 |  1.36 |       0 |           0 |         1 |         21.11 |             20.82 |                        21.05 |
| whisper-large-v3-beam5             | samtale_nn                    |  258 |         10 | 26.16 |   8.73 |  4.34 |       0 |           3 |         5 |         39.24 |             41.65 |                        37.17 |
| whisper-large-v3-beam5             | samtale_nn!nooverlap          |  176 |         10 | 24.61 |   8.87 |  1.64 |       0 |           0 |         1 |         35.11 |             36.75 |                        34.94 |
| whisper-large-v3-no                | npsc_nn                       |  791 |         13 | 29.93 |   5.25 |  3.21 |       0 |           0 |         0 |         38.39 |             48.35 |                        38.39 |
| whisper-large-v3-no                | samtale_nn                    |  258 |         10 | 28.6  |  13.96 |  2.07 |       0 |           0 |         2 |         44.63 |             47.13 |                        44.33 |
| whisper-large-v3-no                | samtale_nn!nooverlap          |  176 |         10 | 27.81 |  12.89 |  1.49 |       0 |           0 |         1 |         42.19 |             43.51 |                        42.02 |
| whisper-large-v3-turbo             | fleurs_nb                     |  357 |        247 |  6.25 |   0.72 |  1.02 |       0 |           0 |         0 |          7.99 |              8.17 |                         7.99 |
| whisper-large-v3-turbo             | npsc_nb                       | 1000 |         78 |  8.57 |   4.28 |  1.19 |       0 |           0 |         0 |         14.04 |             18.04 |                        14.04 |
| whisper-large-v3-turbo             | npsc_nn                       |  791 |         13 | 28.27 |   5.29 |  2.03 |       0 |           0 |         0 |         35.59 |             50.03 |                        35.59 |
| whisper-large-v3-turbo             | nst                           |  991 |         74 |  6.49 |   1.11 |  1.94 |       0 |           0 |         0 |          9.54 |             12.41 |                         9.54 |
| whisper-large-v3-turbo             | samtale_nb                    |  766 |         13 |  8.05 |  14.44 |  2.16 |       0 |           0 |         4 |         24.66 |             27.32 |                        24.35 |
| whisper-large-v3-turbo             | samtale_nb!nooverlap          |  503 |         13 |  7.38 |  13.98 |  1.13 |       0 |           0 |         0 |         22.48 |             22.34 |                        22.48 |
| whisper-large-v3-turbo             | samtale_nn                    |  258 |         10 | 26.86 |  12.33 |  1.96 |       0 |           0 |         1 |         41.16 |             45.89 |                        40.97 |
| whisper-large-v3-turbo             | samtale_nn!nooverlap          |  176 |         10 | 25.88 |  11.52 |  1.71 |       0 |           0 |         0 |         39.11 |             41.89 |                        39.11 |
| whisper-large-v3                   | fleurs_nb                     |  357 |        247 |  5.81 |   0.5  |  0.84 |       0 |           0 |         0 |          7.15 |              7.7  |                         7.15 |
| whisper-large-v3                   | npsc_nb                       | 1000 |         78 |  7.88 |   4.69 |  1.15 |       0 |           0 |         0 |         13.73 |             17.04 |                        13.73 |
| whisper-large-v3                   | npsc_nn                       |  791 |         13 | 26.15 |   4.8  |  2.64 |       0 |           0 |         0 |         33.59 |             45.48 |                        33.59 |
| whisper-large-v3                   | nst                           |  991 |         74 |  5.75 |   0.81 |  1.76 |       0 |           0 |         0 |          8.31 |             10.64 |                         8.31 |
| whisper-large-v3                   | samtale_nb                    |  766 |         13 |  8.24 |  15.43 |  2.32 |       0 |           0 |         4 |         25.99 |             28.43 |                        25.68 |
| whisper-large-v3                   | samtale_nb!nooverlap          |  503 |         13 |  7.32 |  14.67 |  1.28 |       0 |           0 |         0 |         23.27 |             22.51 |                        23.27 |
| whisper-large-v3                   | samtale_nn                    |  258 |         10 | 24.94 |  10.34 |  2.6  |       0 |           0 |         3 |         37.89 |             41.66 |                        37.43 |
| whisper-large-v3                   | samtale_nn!nooverlap          |  176 |         10 | 23.47 |   9.66 |  1.61 |       0 |           0 |         1 |         34.74 |             36.66 |                        34.57 |

## Per-utterance latency on FLEURS (transformers, batch 1)

Includes CPU feature extraction and GPU decoding; excludes reading the file. Whisper always processes a padded 30 s window; Nordlyd scales with clip length.

| system                             |   lat_med_ms |   lat_p90_ms |   rtf_med |   load_s |   vram_torch_mb |   vram_nvml_mb |
|:-----------------------------------|-------------:|-------------:|----------:|---------:|----------------:|---------------:|
| nb-whisper-base                    |       92.376 |      138.13  |     0.008 |    0.4   |         177.356 |        1364.31 |
| nb-whisper-large-beam5             |      556.05  |      808.867 |     0.046 |    0.985 |        4262.7   |        5774.31 |
| nb-whisper-large-distil-turbo-beta |       72.422 |       96.744 |     0.006 |    1.608 |        1538     |        2846.31 |
| nb-whisper-large-verbatim-beam5    |      533.039 |      778.517 |     0.044 |    0.958 |        4262.7   |        5774.31 |
| nb-whisper-large-verbatim          |      325.102 |      483.032 |     0.027 |    2.201 |        3216.38  |        4666.31 |
| nb-whisper-large                   |      340.629 |      498.825 |     0.028 |    1.929 |        3216.22  |        4666.31 |
| nb-whisper-medium-beam5            |      415.353 |      606.903 |     0.034 |    0.653 |        2269.28  |        3534.31 |
| nb-whisper-medium                  |      269.506 |      391.808 |     0.022 |    0.617 |        1627.66  |        2844.31 |
| nb-whisper-small                   |      153.492 |      226.666 |     0.013 |    0.626 |         549.153 |        1750.31 |
| nb-whisper-tiny                    |       72.591 |      107.545 |     0.006 |    0.362 |          97.538 |        1284.31 |
| nordlyd-0.6b-ro                    |      431.736 |      633.257 |     0.035 |    0.862 |        1725.38  |        3060.31 |
| nordlyd-0.6b-vb                    |      430.822 |      633.737 |     0.035 |    0.88  |        1725.38  |        3060.31 |
| nordlyd-1.7b-ro-beam5              |      538.4   |      784.277 |     0.044 |    1.126 |        4693.58  |        6064.31 |
| nordlyd-1.7b-ro-vad                |      457.813 |      671.53  |     0.038 |    1.125 |        4093.4   |        6192.31 |
| nordlyd-1.7b-ro                    |      443.535 |      657.943 |     0.036 |    4.933 |        4121.55  |        5512.31 |
| nordlyd-1.7b-vb                    |      441.181 |      648.157 |     0.036 |    1.12  |        4122.39  |        5440.31 |
| qwen3-asr-1.7b-da                  |      492.832 |      734.245 |     0.04  |    1.006 |        4121.88  |        5754.31 |
| qwen3-asr-1.7b                     |      527.519 |      774.665 |     0.043 |    1.034 |        4121.88  |        5754.31 |
| whisper-large-v3-beam5             |      539.898 |      797.612 |     0.044 |    0.732 |        4293.67  |        5914.31 |
| whisper-large-v3-turbo             |       89.43  |      122.292 |     0.007 |    1.02  |        1638.08  |        2956.31 |
| whisper-large-v3                   |      340.71  |      499.833 |     0.028 |    1.713 |        3216.53  |        4666.31 |

## Base Qwen3-ASR (sanity check): detected language (top 3)

| system            | dataset              | detected_languages                             |
|:------------------|:---------------------|:-----------------------------------------------|
| qwen3-asr-1.7b-da | fleurs_nb            | {'Danish': 357}                                |
| qwen3-asr-1.7b-da | samtale_nb           | {'Danish': 766}                                |
| qwen3-asr-1.7b-da | samtale_nb!nooverlap | {'Danish': 766}                                |
| qwen3-asr-1.7b    | fleurs_nb            | {'Swedish': 291, 'Danish': 65, 'Norwegian': 1} |
| qwen3-asr-1.7b    | samtale_nb           | {'Danish': 375, 'Swedish': 329, 'Dutch': 25}   |
| qwen3-asr-1.7b    | samtale_nb!nooverlap | {'Danish': 375, 'Swedish': 329, 'Dutch': 25}   |

## Other engines and batch sizes

vLLM: whole set submitted at once (continuous batching, max_num_seqs=32); NVML = its reserved pool. Batched transformers/CTranslate2: static length-sorted batches. WER should match batch-1 transformers (see the parity table in comparisons.md).

| system                             | dataset             | backend           |   n |   wer_lenient |   rtfx |   amortized_ms |   vram_torch_mb |   vram_nvml_mb |
|:-----------------------------------|:--------------------|:------------------|----:|--------------:|-------:|---------------:|----------------:|---------------:|
| nb-whisper-large-beam5             | fleurs_nb           | ct2_bs16          | 357 |          4.39 | 125.03 |         100.56 |            0    |       10442.3  |
| nb-whisper-large-beam5             | fleurs_nb           | ct2_bs32          | 357 |          4.36 | 132.05 |          95.21 |            0    |       15146.3  |
| nb-whisper-large-beam5             | fleurs_nb           | ct2_bs4           | 357 |          4.38 |  86.11 |         146    |            0    |        6090.31 |
| nb-whisper-large-beam5             | fleurs_nb           | ct2_bs8           | 357 |          4.39 | 105.96 |         118.65 |            0    |        7690.31 |
| nb-whisper-large-beam5             | fleurs_nb           | transformers_bs4  | 357 |          4.36 |  36.43 |         345.15 |         8225.82 |       10696.3  |
| nb-whisper-large-beam5             | fleurs_nb           | transformers_bs8  | 357 |          4.38 |  38.89 |         323.29 |        13400.7  |       16444.3  |
| nb-whisper-large-distil-turbo-beta | fleurs_nb           | ct2               | 357 |          7.34 | 166.56 |         nan    |            0    |        3178.31 |
| nb-whisper-large-distil-turbo-beta | fleurs_nb           | ct2_bs16          | 357 |          7.34 | 230.89 |          54.45 |            0    |        5194.31 |
| nb-whisper-large-distil-turbo-beta | fleurs_nb           | ct2_bs32          | 357 |          7.34 | 231.65 |          54.28 |            0    |        7402.31 |
| nb-whisper-large-distil-turbo-beta | fleurs_nb           | ct2_bs4           | 357 |          7.34 | 199.87 |          62.9  |            0    |        3658.31 |
| nb-whisper-large-distil-turbo-beta | fleurs_nb           | ct2_bs8           | 357 |          7.35 | 208.26 |          60.37 |            0    |        4170.31 |
| nb-whisper-large-distil-turbo-beta | fleurs_nb           | transformers_bs16 | 357 |          7.38 | 454.04 |          27.69 |         2180.09 |        4076.31 |
| nb-whisper-large-distil-turbo-beta | fleurs_nb           | transformers_bs32 | 357 |          7.35 | 486.67 |          25.83 |         2906.66 |        4762.31 |
| nb-whisper-large-distil-turbo-beta | fleurs_nb           | transformers_bs4  | 357 |          7.34 | 317.88 |          39.55 |         1762.21 |        3108.31 |
| nb-whisper-large-distil-turbo-beta | fleurs_nb           | transformers_bs8  | 357 |          7.32 | 394.11 |          31.9  |         1837.39 |        3602.31 |
| nb-whisper-large-distil-turbo-beta | samtale_nb          | ct2               | 766 |         24.79 | 113.74 |         nan    |            0    |        3178.31 |
| nb-whisper-large-distil-turbo-beta | samtale_nb@verbatim | ct2               | 766 |         29.11 | 113.74 |         nan    |            0    |        3178.31 |
| nb-whisper-large-prod              | fleurs_nb           | ct2               | 357 |          4.95 |  36.72 |         nan    |            0    |        5098.31 |
| nb-whisper-large-prod              | samtale_nb          | ct2               | 766 |         27.12 |  29.63 |         nan    |            0    |        6250.31 |
| nb-whisper-large-prod              | samtale_nb@verbatim | ct2               | 766 |         31.34 |  29.63 |         nan    |            0    |        6250.31 |
| nb-whisper-large-prod              | samtale_nn          | ct2               | 258 |         35.43 |  28.11 |         nan    |            0    |        6186.31 |
| nb-whisper-large-prod              | samtale_nn@verbatim | ct2               | 258 |         38.78 |  28.11 |         nan    |            0    |        6186.31 |
| nb-whisper-large                   | fleurs_nb           | ct2               | 357 |          4.4  |  52.07 |         nan    |            0    |        5098.31 |
| nb-whisper-large                   | fleurs_nb           | ct2_bs16          | 357 |          4.38 | 140.02 |          89.79 |            0    |        8906.31 |
| nb-whisper-large                   | fleurs_nb           | ct2_bs32          | 357 |          4.39 | 148.92 |          84.42 |            0    |       13002.3  |
| nb-whisper-large                   | fleurs_nb           | ct2_bs4           | 357 |          4.39 |  97.29 |         129.23 |            0    |        5866.31 |
| nb-whisper-large                   | fleurs_nb           | ct2_bs8           | 357 |          4.39 | 118.36 |         106.22 |            0    |        6890.31 |
| nb-whisper-large                   | fleurs_nb           | transformers_bs16 | 357 |          4.39 | 186.79 |          67.31 |         7092.94 |        9038.31 |
| nb-whisper-large                   | fleurs_nb           | transformers_bs32 | 357 |          4.38 | 223.24 |          56.32 |        11267.1  |       12842.3  |
| nb-whisper-large                   | fleurs_nb           | transformers_bs4  | 357 |          4.39 |  97.35 |         129.16 |         3997.93 |        5546.31 |
| nb-whisper-large                   | fleurs_nb           | transformers_bs8  | 357 |          4.39 | 155.89 |          80.66 |         5062.8  |        6992.31 |
| nb-whisper-large                   | samtale_nb          | ct2               | 766 |         28.83 |  42.37 |         nan    |            0    |        5098.31 |
| nb-whisper-large                   | samtale_nb@verbatim | ct2               | 766 |         32.95 |  42.37 |         nan    |            0    |        5098.31 |
| nb-whisper-medium                  | fleurs_nb           | ct2               | 357 |          5.31 |  81.01 |         nan    |            0    |        3146.31 |
| nb-whisper-medium                  | fleurs_nb           | ct2_bs16          | 357 |          5.31 | 222.07 |          56.62 |            0    |        5450.31 |
| nb-whisper-medium                  | fleurs_nb           | ct2_bs32          | 357 |          5.35 | 241.09 |          52.15 |            0    |        7882.31 |
| nb-whisper-medium                  | fleurs_nb           | ct2_bs4           | 357 |          5.32 | 157.08 |          80.04 |            0    |        3626.31 |
| nb-whisper-medium                  | fleurs_nb           | ct2_bs8           | 357 |          5.32 | 195.85 |          64.19 |            0    |        4234.31 |
| nb-whisper-medium                  | fleurs_nb           | transformers_bs16 | 357 |          5.33 | 328.47 |          38.28 |         3984.31 |        5278.31 |
| nb-whisper-medium                  | fleurs_nb           | transformers_bs32 | 357 |          5.33 | 369.18 |          34.06 |         6501.6  |        7854.31 |
| nb-whisper-medium                  | fleurs_nb           | transformers_bs4  | 357 |          5.36 | 129.29 |          97.25 |         2104.52 |        3374.31 |
| nb-whisper-medium                  | fleurs_nb           | transformers_bs8  | 357 |          5.36 | 217.05 |          57.93 |         2748.65 |        4062.31 |
| nb-whisper-medium                  | samtale_nb          | ct2               | 766 |         27.83 |  64.75 |         nan    |            0    |        3146.31 |
| nb-whisper-medium                  | samtale_nb@verbatim | ct2               | 766 |         32.02 |  64.75 |         nan    |            0    |        3146.31 |
| nordlyd-0.6b-ro                    | fleurs_nb           | transformers_bs16 | 357 |          4.62 | 228.43 |          55.04 |         3998.89 |        5464.31 |
| nordlyd-0.6b-ro                    | fleurs_nb           | transformers_bs32 | 357 |          4.51 | 335.88 |          37.43 |         6489.67 |        8308.31 |
| nordlyd-0.6b-ro                    | fleurs_nb           | transformers_bs4  | 357 |          4.52 |  74.81 |         168.09 |         2130.88 |        3504.31 |
| nordlyd-0.6b-ro                    | fleurs_nb           | transformers_bs8  | 357 |          4.58 | 130.62 |          96.26 |         2752.79 |        4126.31 |
| nordlyd-0.6b-ro                    | fleurs_nb           | vllm              | 357 |          4.84 | 950.59 |         nan    |          nan    |       15221.6  |
| nordlyd-0.6b-ro                    | samtale_nb          | vllm              | 766 |         18.56 | 730.64 |         nan    |          nan    |       15221.6  |
| nordlyd-0.6b-ro                    | samtale_nb@verbatim | vllm              | 766 |         23.23 | 730.64 |         nan    |          nan    |       15221.6  |
| nordlyd-1.7b-ro                    | fleurs_nb           | transformers_bs16 | 357 |          3.81 | 212.69 |          59.12 |         6428.5  |        8102.31 |
| nordlyd-1.7b-ro                    | fleurs_nb           | transformers_bs32 | 357 |          3.77 | 290.45 |          43.29 |         8951.29 |       11148.3  |
| nordlyd-1.7b-ro                    | fleurs_nb           | transformers_bs4  | 357 |          3.82 |  72.93 |         172.42 |         4535.01 |        5988.31 |
| nordlyd-1.7b-ro                    | fleurs_nb           | transformers_bs8  | 357 |          3.81 | 125.5  |         100.19 |         5165.65 |        6602.31 |
| nordlyd-1.7b-ro                    | fleurs_nb           | vllm              | 357 |          3.94 | 758.08 |         nan    |          nan    |       15451.6  |
| nordlyd-1.7b-ro                    | samtale_nb          | vllm              | 766 |         19.25 | 609.12 |         nan    |          nan    |       15461.6  |
| nordlyd-1.7b-ro                    | samtale_nb@verbatim | vllm              | 766 |         23.94 | 609.12 |         nan    |          nan    |       15461.6  |
| whisper-large-v3-prod              | fleurs_nb           | ct2               | 357 |          7.03 |  38.59 |         nan    |            0    |        5098.31 |
| whisper-large-v3-prod              | samtale_nb          | ct2               | 766 |         23.38 |  28.29 |         nan    |            0    |        5098.31 |
| whisper-large-v3-prod              | samtale_nb@verbatim | ct2               | 766 |         27.69 |  28.29 |         nan    |            0    |        5098.31 |
| whisper-large-v3-prod              | samtale_nn          | ct2               | 258 |         38.52 |  24.95 |         nan    |            0    |        6218.31 |
| whisper-large-v3-prod              | samtale_nn@verbatim | ct2               | 258 |         40.48 |  24.95 |         nan    |            0    |        6218.31 |
| whisper-large-v3-turbo             | fleurs_nb           | ct2               | 357 |          7.96 | 149.23 |         nan    |            0    |        3274.31 |
| whisper-large-v3-turbo             | fleurs_nb           | ct2_bs16          | 357 |          7.97 | 223.08 |          56.36 |            0    |        5258.31 |
| whisper-large-v3-turbo             | fleurs_nb           | ct2_bs32          | 357 |          7.99 | 224.34 |          56.05 |            0    |        7466.31 |
| whisper-large-v3-turbo             | fleurs_nb           | ct2_bs4           | 357 |          7.96 | 188.87 |          66.57 |            0    |        3690.31 |
| whisper-large-v3-turbo             | fleurs_nb           | ct2_bs8           | 357 |          7.99 | 198.77 |          63.25 |            0    |        4234.31 |
| whisper-large-v3-turbo             | fleurs_nb           | transformers_bs16 | 357 |          7.97 | 417.09 |          30.15 |         2280.17 |        4188.31 |
| whisper-large-v3-turbo             | fleurs_nb           | transformers_bs32 | 357 |          7.97 | 453.51 |          27.72 |         3006.75 |        4874.31 |
| whisper-large-v3-turbo             | fleurs_nb           | transformers_bs4  | 357 |          7.96 | 276.87 |          45.41 |         1862.29 |        3222.31 |
| whisper-large-v3-turbo             | fleurs_nb           | transformers_bs8  | 357 |          7.97 | 358.64 |          35.06 |         1937.48 |        3714.31 |
| whisper-large-v3-turbo             | samtale_nb          | ct2               | 766 |         24.67 | 102.87 |         nan    |            0    |        3274.31 |
| whisper-large-v3-turbo             | samtale_nb@verbatim | ct2               | 766 |         28.86 | 102.87 |         nan    |            0    |        3274.31 |
| whisper-large-v3                   | fleurs_nb           | ct2               | 357 |          7.15 |  52.52 |         nan    |            0    |        5098.31 |
| whisper-large-v3                   | samtale_nb          | ct2               | 766 |         25.95 |  40.19 |         nan    |            0    |        5098.31 |
| whisper-large-v3                   | samtale_nb@verbatim | ct2               | 766 |         30.12 |  40.19 |         nan    |            0    |        5098.31 |

## Robustness: lenient WER % on 120 FLEURS sentences with music / noise / English babble

| system           |   clean |   music 10 dB |   music 5 dB |   music 0 dB |   noise 10 dB |   noise 5 dB |   noise 0 dB |   babble 10 dB |   babble 5 dB |   babble 0 dB |
|:-----------------|--------:|--------------:|-------------:|-------------:|--------------:|-------------:|-------------:|---------------:|--------------:|--------------:|
| nb-whisper-large |     4.6 |           7.2 |          8.5 |         11   |           6.2 |          7.4 |         12.5 |            6.9 |           9.7 |          39.9 |
| nordlyd-0.6b-ro  |     4.7 |           4.2 |          4.8 |          6.1 |           4.5 |          5.3 |          7.9 |            4.8 |           7.4 |          42.3 |
| nordlyd-1.7b-ro  |     4.2 |           4.4 |          4.3 |          5.7 |           4.4 |          4.6 |          6.5 |            4.7 |           6.3 |          44.9 |

## Channel degradation on fleurs_nb (lenient WER %)

telephone = 300-3400 Hz + 8 kHz G.711 mu-law; opus12k / mp3_16k = 12 / 16 kbit/s codecs; reverb = synthetic room, RT60 0.6 s. CIs in channel.csv.

| system           |   clean |   telephone |   opus12k |   mp3_16k |   reverb |
|:-----------------|--------:|------------:|----------:|----------:|---------:|
| nb-whisper-large |     4.1 |         5.1 |       4.9 |       4.5 |      8.6 |
| nordlyd-0.6b-ro  |     4.2 |         4.2 |       4.1 |       5.3 |      5.8 |
| nordlyd-1.7b-ro  |     3.6 |         3.8 |       3.5 |       3.7 |      4.3 |

## Channel degradation on samtale_nb (lenient WER %)

telephone = 300-3400 Hz + 8 kHz G.711 mu-law; opus12k / mp3_16k = 12 / 16 kbit/s codecs; reverb = synthetic room, RT60 0.6 s. CIs in channel.csv.

| system           |   clean |   telephone |   opus12k |   mp3_16k |   reverb |
|:-----------------|--------:|------------:|----------:|----------:|---------:|
| nb-whisper-large |    24   |        23.7 |      25.1 |      23.3 |     31.8 |
| nordlyd-0.6b-ro  |    14.3 |        15.3 |      15   |      15.1 |     18.4 |
| nordlyd-1.7b-ro  |    14.7 |        15.1 |      14.9 |      15.1 |     17.7 |

## Continuation test: does the decoder write text the audio does not contain?

Clips cut at 50-70 % of their length, scored against the full reference: reference words beyond the cut (+2 words slack) that the output still contains. FLEURS sentences are public (FLoRes) text; NB Samtale is the control. Near zero = the system transcribes what it hears.

| system           | dataset       |   n |   words_beyond_cut_per_clip |   clips_with_3plus_pct |
|:-----------------|:--------------|----:|----------------------------:|-----------------------:|
| nb-whisper-large | fleurs_trunc  | 120 |                        0.43 |                   4.17 |
| nordlyd-0.6b-ro  | fleurs_trunc  | 120 |                        0.38 |                   3.33 |
| nordlyd-1.7b-ro  | fleurs_trunc  | 120 |                        0.38 |                   1.67 |
| whisper-large-v3 | fleurs_trunc  | 120 |                        0.41 |                   2.5  |
| nb-whisper-large | samtale_trunc | 120 |                        0.29 |                   3.33 |
| nordlyd-0.6b-ro  | samtale_trunc | 120 |                        0.46 |                   5    |
| nordlyd-1.7b-ro  | samtale_trunc | 120 |                        0.44 |                   5    |
| whisper-large-v3 | samtale_trunc | 120 |                        0.44 |                   4.17 |

## Long silences around speech (fleurs_padded): insertions = hallucinated words

| system                | backend      |   n |   wer_lenient |   ins |   runaway |
|:----------------------|:-------------|----:|--------------:|------:|----------:|
| nb-whisper-large-prod | ct2          |  40 |          5.06 |  0.67 |         0 |
| nb-whisper-large      | transformers |  40 |          4.79 |  0.8  |         0 |
| nordlyd-0.6b-ro       | transformers |  40 |          4.66 |  0.67 |         0 |
| nordlyd-1.7b-ro-vad   | transformers |  40 |          4.13 |  0.53 |         0 |
| nordlyd-1.7b-ro       | transformers |  40 |          3.99 |  0.67 |         0 |
| whisper-large-v3-prod | ct2          |  40 |          7.32 |  0.8  |         0 |
| whisper-large-v3      | transformers |  40 |         13.98 |  8.26 |         0 |

## Keyword prompting (NPSC Bokmål: speaker names; NB Samtale Bokmål: capitalised words per recording)

Each utterance gets 8 entries: the names it contains plus fillers from the same meeting/recording; distractor = as many entries from elsewhere. target_word_error: % of the utterance's name words (those in its list) not recognised exactly; 95% CI over speakers. Nordlyd: keywords as system text; Whisper: as its previous-text prompt.

| system           | dataset    | condition                   |   wer |   target_words |   target_word_error |    lo |    hi |
|:-----------------|:-----------|:----------------------------|------:|---------------:|--------------------:|------:|------:|
| nb-whisper-large | samtale_nb | no prompt                   | 28.83 |            400 |               30.5  | 25.85 | 35.04 |
| nb-whisper-large | samtale_nb | names (incl. the true ones) | 27.01 |            400 |               23.75 | 19.68 | 28.42 |
| nb-whisper-large | samtale_nb | distractor names            | 27.02 |            400 |               29.25 | 25.12 | 34.02 |
| nordlyd-1.7b-ro  | samtale_nb | no prompt                   | 19.59 |            400 |               23    | 16.67 | 30.69 |
| nordlyd-1.7b-ro  | samtale_nb | names (incl. the true ones) | 18.96 |            400 |                5    |  3.6  |  6.15 |
| nordlyd-1.7b-ro  | samtale_nb | distractor names            | 19.59 |            400 |               22.5  | 16.78 | 29.74 |
| whisper-large-v3 | samtale_nb | no prompt                   | 25.99 |            400 |               32.25 | 22.78 | 43.75 |
| whisper-large-v3 | samtale_nb | names (incl. the true ones) | 30.89 |            400 |               15.75 | 10.9  | 20.47 |
| whisper-large-v3 | samtale_nb | distractor names            | 31.28 |            400 |               36.25 | 25.27 | 49.33 |

## Speech translation, Norwegian audio -> English text (FLEURS)

| system           | backend      |   n |   chrf |   chrf_lo |   chrf_hi |   bleu |   pct_english |   empty |   truncated |
|:-----------------|:-------------|----:|-------:|----------:|----------:|-------:|--------------:|--------:|------------:|
| nb-whisper-large | transformers | 357 |   60.5 |      59.2 |      61.8 |   34.8 |          99.4 |       0 |           0 |
| nordlyd-0.6b-ro  | transformers | 357 |   61   |      59.7 |      62.4 |   34.8 |          99.4 |       0 |           0 |
| nordlyd-1.7b-ro  | transformers | 357 |   62.8 |      61.3 |      64.1 |   37   |          99.7 |       0 |           0 |
| whisper-large-v3 | transformers | 357 |   56.1 |      54.7 |      57.5 |   30.7 |          99.7 |       0 |           0 |

chrF++ and BLEU (sacrebleu, single reference). pct_english: share of outputs that are English (stop-word heuristic), separating 'did not translate' from 'translated badly'. Prompting per family: Nordlyd target_lang eng; NB-Whisper task=transcribe, language=en (its card); OpenAI task=translate.

## Hallucination on non-speech (noise probe)

| system                             | backend      |   n |   clips_with_output_pct |   words_per_min |   max_words | by_kind                                                                                                                                                                               | worst_output                                                                    |
|:-----------------------------------|:-------------|----:|------------------------:|----------------:|------------:|:--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|:--------------------------------------------------------------------------------|
| nb-whisper-large-distil-turbo-beta | transformers | 144 |                    91.7 |             6.2 |           8 | {'beeps': 100, 'brown_-30dB': 100, 'clicks': 100, 'hum50_-30dB': 100, 'musan-music': 96, 'musan-noise': 79, 'pink_-35dB': 100, 'silence': 100, 'white_-30dB': 50, 'white_-50dB': 100} | Vi har ikke til å ha enstemmig besluttet.                                       |
| nb-whisper-large-prod              | ct2          | 144 |                     1.4 |             0.4 |          10 | {'beeps': 0, 'brown_-30dB': 0, 'clicks': 0, 'hum50_-30dB': 0, 'musan-music': 4, 'musan-noise': 4, 'pink_-35dB': 0, 'silence': 0, 'white_-30dB': 0, 'white_-50dB': 0}                  | ... og det er veldig vanskelig å forstå hva som skjer.                          |
| nb-whisper-large                   | transformers | 144 |                    31.2 |             7   |          13 | {'beeps': 50, 'brown_-30dB': 25, 'clicks': 0, 'hum50_-30dB': 25, 'musan-music': 46, 'musan-noise': 38, 'pink_-35dB': 8, 'silence': 100, 'white_-30dB': 0, 'white_-50dB': 0}           | ... og det er ikke noe som helst svar på hva som har skjedd...                  |
| nb-whisper-medium                  | transformers | 144 |                     4.2 |             0.4 |           9 | {'beeps': 0, 'brown_-30dB': 0, 'clicks': 0, 'hum50_-30dB': 0, 'musan-music': 8, 'musan-noise': 17, 'pink_-35dB': 0, 'silence': 0, 'white_-30dB': 0, 'white_-50dB': 0}                 | Det er en stor kilde til vann og kull.                                          |
| nordlyd-0.6b-ro                    | transformers | 144 |                     0   |             0   |           0 | {'beeps': 0, 'brown_-30dB': 0, 'clicks': 0, 'hum50_-30dB': 0, 'musan-music': 0, 'musan-noise': 0, 'pink_-35dB': 0, 'silence': 0, 'white_-30dB': 0, 'white_-50dB': 0}                  |                                                                                 |
| nordlyd-1.7b-ro-vad                | transformers | 144 |                     0   |             0   |           0 | {'beeps': 0, 'brown_-30dB': 0, 'clicks': 0, 'hum50_-30dB': 0, 'musan-music': 0, 'musan-noise': 0, 'pink_-35dB': 0, 'silence': 0, 'white_-30dB': 0, 'white_-50dB': 0}                  |                                                                                 |
| nordlyd-1.7b-ro                    | transformers | 144 |                     0   |             0   |           0 | {'beeps': 0, 'brown_-30dB': 0, 'clicks': 0, 'hum50_-30dB': 0, 'musan-music': 0, 'musan-noise': 0, 'pink_-35dB': 0, 'silence': 0, 'white_-30dB': 0, 'white_-50dB': 0}                  |                                                                                 |
| whisper-large-v3-prod              | ct2          | 144 |                     4.2 |             0.6 |           4 | {'beeps': 0, 'brown_-30dB': 0, 'clicks': 0, 'hum50_-30dB': 0, 'musan-music': 8, 'musan-noise': 17, 'pink_-35dB': 0, 'silence': 0, 'white_-30dB': 0, 'white_-50dB': 0}                 | Undertekster av Ai-Media                                                        |
| whisper-large-v3-turbo             | transformers | 144 |                    91   |            15.5 |         112 | {'beeps': 100, 'brown_-30dB': 67, 'clicks': 100, 'hum50_-30dB': 75, 'musan-music': 100, 'musan-noise': 100, 'pink_-35dB': 50, 'silence': 100, 'white_-30dB': 100, 'white_-50dB': 100} | Nå, nå, nå, nå, nå, nå, nå, nå, nå, nå, nå, nå, nå, nå, nå, nå, nå, nå, nå, nå, |
| whisper-large-v3                   | transformers | 144 |                    88.2 |            12.9 |          13 | {'beeps': 25, 'brown_-30dB': 100, 'clicks': 92, 'hum50_-30dB': 75, 'musan-music': 100, 'musan-noise': 100, 'pink_-35dB': 100, 'silence': 100, 'white_-30dB': 67, 'white_-50dB': 100}  | Det er en fredag! Det er en fredag, Stuffy! Det er en fredag!                   |

Any output is hallucinated. Plain systems decode every clip; `-prod` (faster-whisper defaults) and `-vad` (Silero VAD) systems filter non-speech first, as deployments do.
