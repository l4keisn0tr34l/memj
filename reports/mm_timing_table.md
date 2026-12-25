# Memory Maze timing test (25 Dec, 19:06-19:12 IST, RTX 3060 Ti 8 GB, 7,126 MiB free at start)

Full recipe: batch 8 trajectories, 128 teacher-forced targets, 16 rollout starts x 4 steps. GPU time per step measured after warm-up; peak VRAM from PyTorch.

| run | ok | s/step | peak allocated (MiB) | peak reserved (MiB) | 50k steps alone (h) |
|---|---|---|---|---|---|
| Bh_soft | out of memory | - | 6482 (at failure) | 6752 (at failure) | - |
| Bh_soft+ckpt | out of memory | - | 6350 (at failure) | 7164 (at failure) | - |
| Bh_soft+chunk2 | out of memory | - | 7409 (at failure) | 7494 (at failure) | - |
| Bh_soft+chunk4 | yes | 1.275 | 5257 | 5380 | 17.7 |
| Bh_soft+chunk8 | yes | 2.436 | 3628 | 3720 | 33.8 |
| Bh_soft+ckpt+chunk2 | yes | 1.351 | 6145 | 6514 | 18.8 |
| Bh_soft+ckpt+chunk4 | yes | 2.052 | 4056 | 4262 | 28.5 |
| Bh_hard | yes | 0.331 | 5230 | 5344 | 4.6 |
| A | yes | 0.284 | 4253 | 4352 | 3.9 |
| B | yes | 0.338 | 5638 | 5724 | 4.7 |
| C | yes | 0.290 | 4671 | 4694 | 4.0 |
| D | yes | 0.328 | 4335 | 4478 | 4.6 |
| E | yes | 0.313 | 4335 | 4478 | 4.4 |
| G | yes | 0.354 | 2688 | 3122 | 4.9 |
| Bc | yes | 0.334 | 5230 | 5344 | 4.6 |

Loader (trajectories per second; 8 needed per step): 2 workers 41, 4 workers 82, 6 workers 100. Data wait per step with 4 workers: 0.004 s.

Judge: 1,527,866 parameters, 0.0093 s/step, peak 116 MiB.

Bh_soft = the soft phase at its widest (all candidates kept); +chunkN = targets and rollout rows split into N parts with gradients summed (same loss and gradients, tested); +ckpt = gradient checkpointing of the predictor. Bh_hard = the hard phase (k = 8).
