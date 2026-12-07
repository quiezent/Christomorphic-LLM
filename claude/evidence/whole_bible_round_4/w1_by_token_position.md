# Round 4: W1 by token position

Computed by the build that assembled this record from the round's score files (`whole_probe.py score`, the per-token log-likelihoods kept for W1). The state after Malachi in full strength, on W1's 300 unread New Testament verses, each alone: nats a verse minus base's, summed over each span of a verse's tokens and averaged over the verses; then the same per token of the span. `verse without its last token` is W1 as the reading scores it, and must equal the readings' table. Every verse has at least 11 tokens; a span never holds a verse's last token, which is shown apart.

| Recipe and run | token 1 | token 2 | tokens 3 to 12 | token 13 to the one before last | verse without its last token | the last token | per token: tokens 3 to 12 | per token: token 13 to the one before last |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| all, canon run 1 | -0.47 | +0.10 | +4.74 | +2.16 | +6.54 | -0.22 | +0.476 | +0.155 |
| all, canon run 2 | -0.42 | +0.08 | +5.22 | +2.38 | +7.26 | -0.27 | +0.524 | +0.171 |
| all, scrambled run 1 | -0.54 | +0.17 | +1.38 | +0.78 | +1.78 | +0.03 | +0.138 | +0.056 |
| all, scrambled run 2 | -0.38 | +0.15 | +2.08 | +0.95 | +2.79 | +0.04 | +0.208 | +0.068 |
| all, stories run 1 | -0.29 | -0.35 | -2.37 | -3.63 | -6.64 | +0.25 | -0.238 | -0.261 |
| qkv, canon run 1 | -0.32 | +0.21 | +4.84 | +2.70 | +7.44 | +0.14 | +0.486 | +0.194 |
| qkv, canon run 2 | -0.33 | +0.23 | +4.93 | +2.75 | +7.58 | +0.04 | +0.495 | +0.197 |
| qkv, scrambled run 1 | -0.37 | +0.14 | +2.36 | +1.28 | +3.41 | +0.13 | +0.237 | +0.092 |
| qkv, scrambled run 2 | -0.39 | +0.11 | +2.18 | +1.26 | +3.16 | +0.13 | +0.219 | +0.090 |
| qkv, stories run 1 | -0.18 | +0.10 | -3.76 | -5.04 | -8.87 | +0.10 | -0.377 | -0.362 |
