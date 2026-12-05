# Qwen4 packed-append price and layer-slice equality

Same protocol as the [Flash-Next price](2026-11-12-fn-layer-slice-price.md):
the native packed append from a 49152-token checkpoint (`qwen4_layer_slice_price`,
UD-Q4_K_XL, M5 Ultra, release build, causal executor and GPU token loop on),
three repetitions per size, minimum shown. The machine was shared and loaded
(load average 21 to 24 across the runs, thermal pressure 1 to 2).

| rows | wall ms | GPU ms | CPU encode ms | commands |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 143-151 | 140-147 | 1.4-2.4 | 1 |
| 342 | 330-338 | 327-333 | 2.1-2.9 | 1 |
| 1383 | 964-981 | 954-972 | 5.3-6.3 | 1 |
| 1798 | 1210-1272 | 1202-1248 | 5.3-8.0 | 1 |
| 2048 | 1356-1383 | 1346-1355 | 5.6-6.7 | 1 |

A least-squares line through the minima is **122 ms + 0.60 ms per row** (GPU;
wall 124 + 0.60), residuals within 5 ms; a second run gives 122 + 0.61. Flash-Next
is 225 + 0.42. Scaling Flash-Next's constants by 40/48 would have predicted 904
ms at 2048 rows against 1346 measured, so the constants are per model.

Row-preserving layer slices at 1/2/4/8 equal boundaries of the model's 40 layers
(5-layer slices at eight cuts) over the same appends, 3 repetitions each, two
runs: final logits bit-identical to the unsliced command and snapshot digest
equal in all 120 sliced runs. The summed slice GPU time equals the unsliced
command's within noise.
