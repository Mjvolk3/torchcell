---
id: m7nw7opxip3nzrvdewz0pxh
title: Leaderboard
desc: ''
updated: 1797028204806
created: 1797028204806
---

## 2026.12.11 - Read a task's leaderboard as a table

`leaderboard(task, split=None, target="macro", verified_only=False)` returns one row per scored submission with `val_<metric>` and `test_<metric>` columns; `split=None` gives every board of the task. `leaderboard_tasks()` lists the boards the service holds. Both use the two public routes (`/tasks/search`, `/leaderboard/{slug}`) through the standard library, so reading needs no account, no extra dependency and no submission quota. The address is `TC_BENCH_URL`, else the staging service, the only tier that exists today; `DEFAULT_URL` moves to production when that tier is stood up.
