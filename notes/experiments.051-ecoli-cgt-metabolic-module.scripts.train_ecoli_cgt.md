---
id: fw817y9tofazq3738rp4j7w
title: Train_ecoli_cgt
desc: ''
updated: 1796832344976
created: 1796832344976
---

## 2026.12.09 - Trainer

One task, one pinned split, one seed per run. Logs `train/loss` and `val/loss` each epoch, keeps the epoch with the lowest validation loss, scores with `task.score`, and leaves the test part locked unless `--unlock-test REASON` is given. `--flux` puts the iML1515 flux layer on the forward path for the single-target tasks. Run from `experiments/051-ecoli-cgt-metabolic-module/scripts`:

```bash
python train_ecoli_cgt.py --task ecoli-growth-rate-campos2018 --flux
```
