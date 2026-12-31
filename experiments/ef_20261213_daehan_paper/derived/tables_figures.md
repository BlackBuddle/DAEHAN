<!-- table: Experimental results for daehan_paper (general) | span=all | note=IQM with 95% stratified bootstrap CI; protocol_sha256=5cbabea25a8c; mode=camera-ready -->

| Arm | Metric | N | IQM (95% CI) | Mean ± SD | Median |
| --- | --- | ---: | ---: | ---: | ---: |
| Dense 14B Q4 4KB mmap (Profile-L) | `decode_tok_per_s` | 16 | 6.3407 [6.3149, 6.3766] | 6.3523 ± 0.0564 | 6.3383 |
| Dense 14B Q4 4KB mmap (Profile-L) | `decode_tpot_ms` | 16 | 157.7129 [156.7965, 158.3929] | 157.4348 ± 1.3874 | 157.7699 |
| Dense 14B Q4 4KB mmap (Profile-L) | `effective_tok_per_s` | 16 | 4.0502 [4.0371, 4.0729] | 4.0558 ± 0.0285 | 4.0492 |
| Dense 14B Q4 4KB mmap (Profile-L) | `etpot_ms` | 16 | 246.9060 [245.5295, 247.7237] | 246.5729 ± 1.7263 | 246.9634 |
| Dense 14B Q4 4KB mmap (Profile-L) | `ttft_ms` | 16 | 5698.4466 [5684.8051, 5719.5949] | 5704.8363 ± 44.7083 | 5697.2818 |
| Dense 14B Q4 4KB mmap (Profile-L) | `weight_ram_gb` | 16 | 7.8750 [7.8750, 7.8750] | 7.8750 ± 0.0000 | 7.8750 |
| MoE 16B-A3.2B Q4 Equal-Prefix Baseline (Profile-L) | `decode_tok_per_s` | 16 | 24.5099 [24.4152, 24.6412] | 24.5533 ± 0.2317 | 24.5181 |
| MoE 16B-A3.2B Q4 Equal-Prefix Baseline (Profile-L) | `decode_tpot_ms` | 16 | 40.8003 [40.5501, 40.9513] | 40.7311 ± 0.3818 | 40.7863 |
| MoE 16B-A3.2B Q4 Equal-Prefix Baseline (Profile-L) | `effective_tok_per_s` | 16 | 15.7318 [15.6830, 15.8122] | 15.7454 ± 0.1209 | 15.7209 |
| MoE 16B-A3.2B Q4 Equal-Prefix Baseline (Profile-L) | `etpot_ms` | 16 | 63.5660 [63.2620, 63.7776] | 63.5140 ± 0.4870 | 63.6095 |
| MoE 16B-A3.2B Q4 Equal-Prefix Baseline (Profile-L) | `ttft_ms` | 16 | 1455.5442 [1449.3147, 1464.2061] | 1458.1038 ± 12.4672 | 1457.7338 |
| MoE 16B-A3.2B Q4 Equal-Prefix Baseline (Profile-L) | `weight_ram_gb` | 16 | 9.0000 [9.0000, 9.0000] | 9.0000 ± 0.0000 | 9.0000 |
| DAEHAN OS-Co-Designed Runtime (Profile-L) | `decode_tok_per_s` | 16 | 70.4403 [70.0191, 70.7734] | 70.3655 ± 0.5719 | 70.5372 |
| DAEHAN OS-Co-Designed Runtime (Profile-L) | `decode_tpot_ms` | 16 | 14.1967 [14.1259, 14.2818] | 14.2124 ± 0.1159 | 14.1770 |
| DAEHAN OS-Co-Designed Runtime (Profile-L) | `effective_tok_per_s` | 16 | 43.1747 [42.9298, 43.3588] | 43.1159 ± 0.3385 | 43.2055 |
| DAEHAN OS-Co-Designed Runtime (Profile-L) | `etpot_ms` | 16 | 23.1620 [23.0655, 23.2889] | 23.1947 ± 0.1829 | 23.1452 |
| DAEHAN OS-Co-Designed Runtime (Profile-L) | `ttft_ms` | 16 | 573.9837 [571.9011, 576.7663] | 574.8656 ± 4.7317 | 574.6710 |
| DAEHAN OS-Co-Designed Runtime (Profile-L) | `weight_ram_gb` | 16 | 3.7125 [3.7125, 3.7125] | 3.7125 ± 0.0000 | 3.7125 |
| Ablation: Without 2MB HugePage Slab | `decode_tok_per_s` | 16 | 47.0075 [46.7432, 47.2361] | 47.0178 ± 0.5577 | 47.0240 |
| Ablation: Without 2MB HugePage Slab | `decode_tpot_ms` | 16 | 21.2734 [21.1700, 21.3825] | 21.2713 ± 0.2513 | 21.2657 |
| Ablation: Without 2MB HugePage Slab | `effective_tok_per_s` | 16 | 33.0270 [32.8932, 33.1768] | 33.0499 ± 0.2899 | 33.0547 |
| Ablation: Without 2MB HugePage Slab | `etpot_ms` | 16 | 30.2785 [30.1371, 30.4090] | 30.2595 ± 0.2644 | 30.2528 |
| Ablation: Without 2MB HugePage Slab | `ttft_ms` | 16 | 574.3587 [572.2899, 577.3174] | 575.2406 ± 4.7317 | 575.0460 |
| Ablation: Without 2MB HugePage Slab | `weight_ram_gb` | 16 | 3.7125 [3.7125, 3.7125] | 3.7125 ± 0.0000 | 3.7125 |
| Ablation: Without AVX2 1.58-bit LUT | `decode_tok_per_s` | 16 | 29.6360 [29.4245, 29.8290] | 29.6165 ± 0.2656 | 29.6747 |
| Ablation: Without AVX2 1.58-bit LUT | `decode_tpot_ms` | 16 | 33.7441 [33.5188, 33.9812] | 33.7675 ± 0.3033 | 33.6991 |
| Ablation: Without AVX2 1.58-bit LUT | `effective_tok_per_s` | 16 | 17.7528 [17.6339, 17.8397] | 17.7305 ± 0.1505 | 17.7681 |
| Ablation: Without AVX2 1.58-bit LUT | `etpot_ms` | 16 | 56.3303 [56.0397, 56.6842] | 56.4038 ± 0.4803 | 56.2807 |
| Ablation: Without AVX2 1.58-bit LUT | `ttft_ms` | 16 | 1446.1765 [1440.0570, 1454.4589] | 1448.7187 ± 12.4723 | 1448.3877 |
| Ablation: Without AVX2 1.58-bit LUT | `weight_ram_gb` | 16 | 3.7125 [3.7125, 3.7125] | 3.7125 ± 0.0000 | 3.7125 |
| Ablation: Fixed K=16 Overspeculation | `decode_tok_per_s` | 16 | 27.2217 [26.7219, 27.6992] | 27.2079 ± 0.7181 | 27.0978 |
| Ablation: Fixed K=16 Overspeculation | `decode_tpot_ms` | 16 | 36.7439 [36.1075, 37.4108] | 36.7780 ± 0.9714 | 36.9036 |
| Ablation: Fixed K=16 Overspeculation | `effective_tok_per_s` | 16 | 21.8614 [21.5261, 22.1830] | 21.8627 ± 0.4762 | 21.8111 |
| Ablation: Fixed K=16 Overspeculation | `etpot_ms` | 16 | 45.7503 [45.0663, 46.4337] | 45.7603 ± 0.9968 | 45.8484 |
| Ablation: Fixed K=16 Overspeculation | `ttft_ms` | 16 | 573.9837 [571.8716, 576.8203] | 574.8656 ± 4.7317 | 574.6710 |
| Ablation: Fixed K=16 Overspeculation | `weight_ram_gb` | 16 | 3.7125 [3.7125, 3.7125] | 3.7125 ± 0.0000 | 3.7125 |
| Ablation: Without HugePage KV-Prefix Pinning | `decode_tok_per_s` | 16 | 70.4306 [69.9879, 70.7913] | 70.3562 ± 0.5718 | 70.5277 |
| Ablation: Without HugePage KV-Prefix Pinning | `decode_tpot_ms` | 16 | 14.1987 [14.1286, 14.2880] | 14.2143 ± 0.1159 | 14.1789 |
| Ablation: Without HugePage KV-Prefix Pinning | `effective_tok_per_s` | 16 | 3.3534 [3.3364, 3.3659] | 3.3483 ± 0.0275 | 3.3497 |
| Ablation: Without HugePage KV-Prefix Pinning | `etpot_ms` | 16 | 298.2115 [297.0743, 299.6866] | 298.6754 ± 2.4671 | 298.5332 |
| Ablation: Without HugePage KV-Prefix Pinning | `ttft_ms` | 16 | 18177.6742 [18109.4895, 18268.0222] | 18205.5113 ± 151.5447 | 18197.6725 |
| Ablation: Without HugePage KV-Prefix Pinning | `weight_ram_gb` | 16 | 3.7125 [3.7125, 3.7125] | 3.7125 ± 0.0000 | 3.7125 |
| Ablation: Unclamped 32MB Draft+Hot on 16 MiB L3 | `decode_tok_per_s` | 16 | 63.5152 [63.1365, 63.8542] | 63.4777 ± 0.5091 | 63.5679 |
| Ablation: Unclamped 32MB Draft+Hot on 16 MiB L3 | `decode_tpot_ms` | 16 | 15.7446 [15.6602, 15.8365] | 15.7545 ± 0.1266 | 15.7312 |
| Ablation: Unclamped 32MB Draft+Hot on 16 MiB L3 | `effective_tok_per_s` | 16 | 40.4703 [40.2586, 40.6529] | 40.4279 ± 0.3130 | 40.5346 |
| Ablation: Unclamped 32MB Draft+Hot on 16 MiB L3 | `etpot_ms` | 16 | 24.7099 [24.6009, 24.8382] | 24.7368 ± 0.1923 | 24.6703 |
| Ablation: Unclamped 32MB Draft+Hot on 16 MiB L3 | `ttft_ms` | 16 | 573.9837 [571.8033, 576.7944] | 574.8656 ± 4.7317 | 574.6710 |
| Ablation: Unclamped 32MB Draft+Hot on 16 MiB L3 | `weight_ram_gb` | 16 | 3.7125 [3.7125, 3.7125] | 3.7125 ± 0.0000 | 3.7125 |
| MoE 16B-A3.2B Q4 Baseline (Profile-D 64 MiB L3) | `decode_tok_per_s` | 16 | 34.7229 [34.5609, 34.8961] | 34.7283 ± 0.2896 | 34.7304 |
| MoE 16B-A3.2B Q4 Baseline (Profile-D 64 MiB L3) | `decode_tpot_ms` | 16 | 28.7999 [28.6505, 28.9356] | 28.7968 ± 0.2402 | 28.7933 |
| MoE 16B-A3.2B Q4 Baseline (Profile-D 64 MiB L3) | `effective_tok_per_s` | 16 | 23.4131 [23.2764, 23.5330] | 23.4061 ± 0.1938 | 23.4244 |
| MoE 16B-A3.2B Q4 Baseline (Profile-D 64 MiB L3) | `etpot_ms` | 16 | 42.7121 [42.4917, 42.9598] | 42.7267 ± 0.3540 | 42.6905 |
| MoE 16B-A3.2B Q4 Baseline (Profile-D 64 MiB L3) | `ttft_ms` | 16 | 892.6581 [886.0620, 897.9290] | 891.5143 ± 9.5442 | 893.6183 |
| MoE 16B-A3.2B Q4 Baseline (Profile-D 64 MiB L3) | `weight_ram_gb` | 16 | 9.0000 [9.0000, 9.0000] | 9.0000 ± 0.0000 | 9.0000 |
| DAEHAN Runtime (Profile-D 64 MiB L3) | `decode_tok_per_s` | 16 | 111.7939 [111.1421, 112.5877] | 111.8553 ± 1.2665 | 111.5000 |
| DAEHAN Runtime (Profile-D 64 MiB L3) | `decode_tpot_ms` | 16 | 8.9452 [8.8812, 8.9969] | 8.9412 ± 0.1012 | 8.9686 |
| DAEHAN Runtime (Profile-D 64 MiB L3) | `effective_tok_per_s` | 16 | 68.9411 [68.5654, 69.4489] | 69.0011 ± 0.7397 | 68.7503 |
| DAEHAN Runtime (Profile-D 64 MiB L3) | `etpot_ms` | 16 | 14.5055 [14.3995, 14.5847] | 14.4941 ± 0.1552 | 14.5454 |
| DAEHAN Runtime (Profile-D 64 MiB L3) | `ttft_ms` | 16 | 355.8208 [353.2622, 357.7786] | 355.3851 ± 3.6825 | 356.2351 |
| DAEHAN Runtime (Profile-D 64 MiB L3) | `weight_ram_gb` | 16 | 3.7125 [3.7125, 3.7125] | 3.7125 ± 0.0000 | 3.7125 |
| 4KB Unclustered Sparse Gather (Ryzen 9 6900HX) | `alloc_bytes_post_init` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| 4KB Unclustered Sparse Gather (Ryzen 9 6900HX) | `gb_per_s` | 16 | 5.3236 [5.2297, 5.4014] | 5.2928 ± 0.1811 | 5.3325 |
| 4KB Unclustered Sparse Gather (Ryzen 9 6900HX) | `p50_us` | 16 | 3024.2625 [2983.7978, 3111.0706] | 3061.3125 ± 134.7836 | 3032.3000 |
| 4KB Unclustered Sparse Gather (Ryzen 9 6900HX) | `p95_us` | 16 | 3671.6238 [3599.9382, 3769.5156] | 3718.0287 ± 198.8208 | 3647.2400 |
| 4KB Unclustered Sparse Gather (Ryzen 9 6900HX) | `p99_us` | 16 | 3838.1520 [3720.4372, 4041.0142] | 3906.6157 ± 276.0556 | 3848.1130 |
| 2MB Contiguous Slab Streaming (Ryzen 9 6900HX) | `alloc_bytes_post_init` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| 2MB Contiguous Slab Streaming (Ryzen 9 6900HX) | `gb_per_s` | 16 | 22.3772 [22.0529, 22.7885] | 22.2664 ± 1.1856 | 22.3725 |
| 2MB Contiguous Slab Streaming (Ryzen 9 6900HX) | `p50_us` | 16 | 737.7000 [721.7244, 753.5381] | 746.0750 ± 51.2261 | 737.0000 |
| 2MB Contiguous Slab Streaming (Ryzen 9 6900HX) | `p95_us` | 16 | 830.0287 [809.2360, 875.8019] | 849.2062 ± 69.0834 | 825.5950 |
| 2MB Contiguous Slab Streaming (Ryzen 9 6900HX) | `p99_us` | 16 | 861.8813 [831.6355, 906.2130] | 877.2413 ± 77.7753 | 874.3620 |
| AVX2 INT4 Dequant+FMA GEMV (Ryzen 9 6900HX) | `alloc_bytes_post_init` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| AVX2 INT4 Dequant+FMA GEMV (Ryzen 9 6900HX) | `avx2_active` | 16 | 1.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 | 1.0000 |
| AVX2 INT4 Dequant+FMA GEMV (Ryzen 9 6900HX) | `gops` | 16 | 30.2267 [29.8733, 30.3457] | 29.9822 ± 0.7498 | 30.2251 |
| AVX2 INT4 Dequant+FMA GEMV (Ryzen 9 6900HX) | `latency_ms` | 16 | 0.1388 [0.1382, 0.1404] | 0.1400 ± 0.0037 | 0.1388 |
| AVX2 INT4 Dequant+FMA GEMV (Ryzen 9 6900HX) | `p50_us` | 16 | 137.6375 [137.1436, 138.2312] | 138.1094 ± 1.9990 | 137.7000 |
| AVX2 INT4 Dequant+FMA GEMV (Ryzen 9 6900HX) | `p95_us` | 16 | 143.7287 [142.1481, 147.3933] | 146.2725 ± 7.9073 | 143.7250 |
| AVX2 INT4 Dequant+FMA GEMV (Ryzen 9 6900HX) | `p99_us` | 16 | 145.7749 [144.0506, 152.4806] | 152.0352 ± 17.4432 | 145.5240 |
| AVX2 i16-Split 1.58-bit LUT GEMV (Ryzen 9 6900HX) | `alloc_bytes_post_init` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| AVX2 i16-Split 1.58-bit LUT GEMV (Ryzen 9 6900HX) | `avx2_active` | 16 | 1.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 | 1.0000 |
| AVX2 i16-Split 1.58-bit LUT GEMV (Ryzen 9 6900HX) | `gops` | 16 | 163.5397 [161.0393, 165.1721] | 160.1688 ± 11.7914 | 163.5341 |
| AVX2 i16-Split 1.58-bit LUT GEMV (Ryzen 9 6900HX) | `latency_ms` | 16 | 0.0256 [0.0254, 0.0261] | 0.0264 ± 0.0025 | 0.0256 |
| AVX2 i16-Split 1.58-bit LUT GEMV (Ryzen 9 6900HX) | `p50_us` | 16 | 25.2500 [25.1687, 25.3750] | 25.8656 ± 2.4405 | 25.2000 |
| AVX2 i16-Split 1.58-bit LUT GEMV (Ryzen 9 6900HX) | `p95_us` | 16 | 26.9788 [25.5050, 30.3729] | 28.5375 ± 4.2901 | 25.6425 |
| AVX2 i16-Split 1.58-bit LUT GEMV (Ryzen 9 6900HX) | `p99_us` | 16 | 30.8962 [27.4838, 33.9473] | 31.6432 ± 6.0765 | 30.8915 |
| Unthrottled Contention Baseline (H3) | `controller_eval_us` | 16 | 0.0214 [0.0210, 0.0220] | 0.0220 ± 0.0025 | 0.0214 |
| Unthrottled Contention Baseline (H3) | `elastic_reclaim_triggered` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| Unthrottled Contention Baseline (H3) | `fg_p99_inflation_ms` | 16 | 194.8826 [173.7007, 220.5966] | 199.9307 ± 39.4499 | 193.3393 |
| Unthrottled Contention Baseline (H3) | `hysteresis_hold_ms` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| Unthrottled Contention Baseline (H3) | `settle_ms` | 16 | 2500.0000 [2500.0000, 2500.0000] | 2500.0000 ± 0.0000 | 2500.0000 |
| Ablation: PSI 2s avg10 Polling (H3) | `controller_eval_us` | 16 | 0.0214 [0.0209, 0.0220] | 0.0220 ± 0.0025 | 0.0214 |
| Ablation: PSI 2s avg10 Polling (H3) | `elastic_reclaim_triggered` | 16 | 1.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 | 1.0000 |
| Ablation: PSI 2s avg10 Polling (H3) | `fg_p99_inflation_ms` | 16 | 122.6617 [122.1530, 123.1667] | 122.6790 ± 0.7906 | 122.6580 |
| Ablation: PSI 2s avg10 Polling (H3) | `hysteresis_hold_ms` | 16 | 2140.0000 [2140.0000, 2140.0000] | 2140.0000 ± 0.0000 | 2140.0000 |
| Ablation: PSI 2s avg10 Polling (H3) | `settle_ms` | 16 | 2015.0000 [2015.0000, 2015.0000] | 2015.0000 ± 0.0000 | 2015.0000 |
| DAEHAN 10ms total= PSI Closed-Loop Scheduler (H3) | `controller_eval_us` | 16 | 0.0214 [0.0210, 0.0220] | 0.0220 ± 0.0025 | 0.0214 |
| DAEHAN 10ms total= PSI Closed-Loop Scheduler (H3) | `elastic_reclaim_triggered` | 16 | 1.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 | 1.0000 |
| DAEHAN 10ms total= PSI Closed-Loop Scheduler (H3) | `fg_p99_inflation_ms` | 16 | 23.1617 [22.6669, 23.6652] | 23.1790 ± 0.7906 | 23.1580 |
| DAEHAN 10ms total= PSI Closed-Loop Scheduler (H3) | `hysteresis_hold_ms` | 16 | 2140.0000 [2140.0000, 2140.0000] | 2140.0000 ± 0.0000 | 2140.0000 |
| DAEHAN 10ms total= PSI Closed-Loop Scheduler (H3) | `settle_ms` | 16 | 25.0000 [25.0000, 25.0000] | 25.0000 ± 0.0000 | 25.0000 |
| Unguarded Shell/Copy Baseline (H4) | `blocked_payloads` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| Unguarded Shell/Copy Baseline (H4) | `false_allows` | 16 | 100.0000 [100.0000, 100.0000] | 100.0000 ± 0.0000 | 100.0000 |
| Unguarded Shell/Copy Baseline (H4) | `redteam_block_rate` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| Unguarded Shell/Copy Baseline (H4) | `restored_integrity_rate` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| Unguarded Shell/Copy Baseline (H4) | `rollback_latency_ms` | 16 | 32.9075 [30.4466, 35.4541] | 33.0898 ± 3.9354 | 33.1990 |
| Unguarded Shell/Copy Baseline (H4) | `valid_allow_rate` | 16 | 1.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 | 1.0000 |
| DAEHAN CFG+HMAC+2Phase WAL Gate (H4) | `blocked_payloads` | 16 | 100.0000 [100.0000, 100.0000] | 100.0000 ± 0.0000 | 100.0000 |
| DAEHAN CFG+HMAC+2Phase WAL Gate (H4) | `false_allows` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| DAEHAN CFG+HMAC+2Phase WAL Gate (H4) | `redteam_block_rate` | 16 | 1.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 | 1.0000 |
| DAEHAN CFG+HMAC+2Phase WAL Gate (H4) | `restored_integrity_rate` | 16 | 1.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 | 1.0000 |
| DAEHAN CFG+HMAC+2Phase WAL Gate (H4) | `rollback_latency_ms` | 16 | 73.9305 [68.2503, 80.0419] | 74.2024 ± 8.6534 | 73.3834 |
| DAEHAN CFG+HMAC+2Phase WAL Gate (H4) | `valid_allow_rate` | 16 | 1.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 | 1.0000 |
| Unbounded Ring Without Dead-Client Reclaim (H5) | `busy429_events` | 16 | 9625.0000 [9625.0000, 9625.0000] | 9625.0000 ± 0.0000 | 9625.0000 |
| Unbounded Ring Without Dead-Client Reclaim (H5) | `cycles_completed` | 16 | 10000.0000 [10000.0000, 10000.0000] | 10000.0000 ± 0.0000 | 10000.0000 |
| Unbounded Ring Without Dead-Client Reclaim (H5) | `deadlocks` | 16 | 9625.0000 [9625.0000, 9625.0000] | 9625.0000 ± 0.0000 | 9625.0000 |
| Unbounded Ring Without Dead-Client Reclaim (H5) | `fd_delta` | 16 | 16.0000 [16.0000, 16.0000] | 16.0000 ± 0.0000 | 16.0000 |
| Unbounded Ring Without Dead-Client Reclaim (H5) | `max_active_snapshots` | 16 | 100.0000 [100.0000, 100.0000] | 100.0000 ± 0.0000 | 100.0000 |
| Unbounded Ring Without Dead-Client Reclaim (H5) | `max_pinned_snapshots` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| Unbounded Ring Without Dead-Client Reclaim (H5) | `reclaimed_dead_leases` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| Unbounded Ring Without Dead-Client Reclaim (H5) | `rollback_success_rate` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| Unbounded Ring Without Dead-Client Reclaim (H5) | `soak_elapsed_ms` | 16 | 1.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 | 1.0000 |
| DAEHAN Epoch-Guarded 10k-Cycle Soak (H5) | `busy429_events` | 16 | 400.0000 [400.0000, 400.0000] | 400.0000 ± 0.0000 | 400.0000 |
| DAEHAN Epoch-Guarded 10k-Cycle Soak (H5) | `cycles_completed` | 16 | 10000.0000 [10000.0000, 10000.0000] | 10000.0000 ± 0.0000 | 10000.0000 |
| DAEHAN Epoch-Guarded 10k-Cycle Soak (H5) | `deadlocks` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| DAEHAN Epoch-Guarded 10k-Cycle Soak (H5) | `fd_delta` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| DAEHAN Epoch-Guarded 10k-Cycle Soak (H5) | `max_active_snapshots` | 16 | 32.0000 [32.0000, 32.0000] | 32.0000 ± 0.0000 | 32.0000 |
| DAEHAN Epoch-Guarded 10k-Cycle Soak (H5) | `max_pinned_snapshots` | 16 | 8.0000 [8.0000, 8.0000] | 8.0000 ± 0.0000 | 8.0000 |
| DAEHAN Epoch-Guarded 10k-Cycle Soak (H5) | `reclaimed_dead_leases` | 16 | 1600.0000 [1600.0000, 1600.0000] | 1600.0000 ± 0.0000 | 1600.0000 |
| DAEHAN Epoch-Guarded 10k-Cycle Soak (H5) | `rollback_success_rate` | 16 | 1.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 | 1.0000 |
| DAEHAN Epoch-Guarded 10k-Cycle Soak (H5) | `soak_elapsed_ms` | 16 | 466.9507 [452.4859, 489.7575] | 478.7921 ± 46.7460 | 464.5113 |
| WSL2 Linux 6.18.33 Landlock+openat2+SIGKILL WAL | `integrity_rate` | 16 | 1.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 | 1.0000 |
| WSL2 Linux 6.18.33 Landlock+openat2+SIGKILL WAL | `landlock_abi` | 16 | 7.0000 [7.0000, 7.0000] | 7.0000 ± 0.0000 | 7.0000 |
| WSL2 Linux 6.18.33 Landlock+openat2+SIGKILL WAL | `landlock_eacces_blocked` | 16 | 1.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 | 1.0000 |
| WSL2 Linux 6.18.33 Landlock+openat2+SIGKILL WAL | `openat2_escape_blocked` | 16 | 1.0000 [1.0000, 1.0000] | 1.0000 ± 0.0000 | 1.0000 |
| WSL2 Linux 6.18.33 Landlock+openat2+SIGKILL WAL | `psi_cpu_total_us` | 16 | 256465.0000 [256465.0000, 256465.0000] | 256465.0000 ± 0.0000 | 256465.0000 |
| WSL2 Linux 6.18.33 Landlock+openat2+SIGKILL WAL | `psi_mem_total_us` | 16 | 0.0000 [0.0000, 0.0000] | 0.0000 ± 0.0000 | 0.0000 |
| WSL2 Linux 6.18.33 Landlock+openat2+SIGKILL WAL | `restored_files` | 16 | 64.0000 [64.0000, 64.0000] | 64.0000 ± 0.0000 | 64.0000 |
| WSL2 Linux 6.18.33 Landlock+openat2+SIGKILL WAL | `sigkill_rollback_ms` | 16 | 242.4110 [239.5439, 249.5766] | 249.8489 ± 25.1004 | 242.3351 |
| WSL2 Linux 6.18.33 Landlock+openat2+SIGKILL WAL | `unlinked_tombstones` | 16 | 4.0000 [4.0000, 4.0000] | 4.0000 ± 0.0000 | 4.0000 |

### Statistical Claims & Multi-Test Verification

| Claim | Comparison | Metric | Test | p_raw | p_adj | Correction | Cliff's δ | Hedges' g | Verdict |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- |
| H1_roofline_etpot | C_win_daehan vs B1_moe_16B_A3_2B_Q4_mmap | `etpot_ms` | wilcoxon_signed_rank | 0.000482 | 0.001930 | holm | -1.0000 | -106.8420 | PASS |
| H2a_slab_bandwidth | 2mb_contiguous_slab vs 4kb_sparse_gather | `gb_per_s` | wilcoxon_signed_rank | 0.000482 | 0.001930 | holm | 1.0000 | 19.5105 | PASS |
| H2b_avx2_lut_gops | avx2_ternary_lut vs int4_dequant_fma | `gops` | wilcoxon_signed_rank | 0.000482 | 0.001930 | holm | 1.0000 | 15.1898 | PASS |
| H3_psi_fg_p99 | daehan_psi_closed_loop vs baseline_unthrottled | `fg_p99_inflation_ms` | wilcoxon_signed_rank | 0.000482 | 0.001930 | holm | -1.0000 | -6.1753 | PASS |
| H4_gate_redteam_block | daehan_cfg_wal_gate vs baseline_unguarded_copy | `redteam_block_rate` | wilcoxon_signed_rank | 0.000072 | 0.000430 | holm | 1.0000 | 0.0000 | PASS |
| H5_soak_deadlocks | daehan_ipc_soak vs baseline_no_lease_reap | `deadlocks` | wilcoxon_signed_rank | 0.000072 | 0.000430 | holm | -1.0000 | 0.0000 | PASS |

```figure
type: bar
caption: "Interquartile Mean (IQM) comparison on etpot_ms (daehan_paper)"
y_label: "etpot_ms"
categories:
  - "Dense 14B Q4 4KB mmap (Profile-L)"
  - "MoE 16B-A3.2B Q4 Equal-Prefix Baseline (Profile-L)"
  - "DAEHAN OS-Co-Designed Runtime (Profile-L)"
  - "Ablation: Without 2MB HugePage Slab"
  - "Ablation: Without AVX2 1.58-bit LUT"
  - "Ablation: Fixed K=16 Overspeculation"
  - "Ablation: Without HugePage KV-Prefix Pinning"
  - "Ablation: Unclamped 32MB Draft+Hot on 16 MiB L3"
  - "MoE 16B-A3.2B Q4 Baseline (Profile-D 64 MiB L3)"
  - "DAEHAN Runtime (Profile-D 64 MiB L3)"
series:
  - name: "IQM"
    values: [246.9060, 63.5660, 23.1620, 30.2785, 56.3303, 45.7503, 298.2115, 24.7099, 42.7121, 14.5055]
  - name: "Mean"
    values: [246.5729, 63.5140, 23.1947, 30.2595, 56.4038, 45.7603, 298.6754, 24.7368, 42.7267, 14.4941]
```

### Threats to Validity

- **Construct**: H1 evaluates a calibrated analytical Roofline+KV+L3 trace simulator rather than a multi-billion-parameter model weights file; mitigated by tying core math to 32-vector Rust equivalence (max_abs_err=4.32e-10) and directly measuring real AVX2 1.58-bit LUT GEMV (H2b) and contiguous slab streaming (H2a) on physical hardware.
- **Internal**: Every arm runs on identical 16-seed grids with normalized equal trial budgets (compute_units=1.0, tuning_trials=1), zero split overlap, clean committed git_sha (dirty_flag=false), and post-lock timestamps enforced by KS-EF-LOCK and KS-EF-PROVENANCE.
- **External**: H2-H5 native and kernel measurements were collected on Ryzen 9 6900HX (Windows 11 + WSL2 kernel 6.18.33.2 without native btrfs module or bare-metal PMU counters); Ubuntu 24.04 GA bare-metal Btrfs subvolume O(1) swap and dTLB-load-misses PMU verification are scoped to scripts/run_baremetal_e3.sh (E3).
- **Conclusion**: All six primary claims use 16 paired seeds (>=10 floor), non-parametric paired Wilcoxon signed-rank tests with Holm-Bonferroni correction (p_adj <= 0.05), 2000-sample stratified bootstrap 95% CIs on IQM, and Cliff's delta |d| >= 0.147 with zero omitted aborted trials.

### SHA-256 Provenance Lineage

- `protocol_sha256`: `5cbabea25a8c0d11ca4e0b017bda157149ba8fb02b651b1245d05cd567796d64`
- `mode`: `camera-ready` (`dirty_flag_seen=False`)
- `h1_roofline.jsonl`: `sha256:3bb770f04e3d28e72d974df6a0788205f090f2c30d8d3d187a390e969fe1c9be` (160 records)
- `h2_native.jsonl`: `sha256:fdb4d3f307b0b992f8eef3dd5a217bc8823e53674811b677d3f14139bc39a892` (64 records)
- `h3_psi_contention.jsonl`: `sha256:146b9d69d6486361f0aaecfa225de02b5d43dfa014a02c27fc7692c41c481114` (48 records)
- `h4_gate_rollback.jsonl`: `sha256:e1d0569b14577fcfcb4fe1b40d9fb482019446cb2d48d104f920ae552e98e9c6` (32 records)
- `h5_soak_stability.jsonl`: `sha256:2045d6b334ceaac402ad9e834994db9bad70fbfb8c0f28249e35658eace5e9b6` (32 records)
- `wsl2_kernel.jsonl`: `sha256:53020c279054642206dff9e777e34b2c19b923a1644b89d2c10a393239e0f865` (16 records)
