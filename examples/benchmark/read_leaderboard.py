# examples/benchmark/read_leaderboard.py
# [[examples.benchmark.read_leaderboard]]
# https://github.com/Mjvolk3/torchcell/tree/main/examples/benchmark/read_leaderboard.py
"""Read the public leaderboard of a benchmark task into a table.

Reading needs no account and does not count against the submission quota. Develop a
model locally against the scores already on the board, and submit once it is ready.

    pip install torchcell
    python read_leaderboard.py
"""

import pandas as pd

from torchcell.tasks import leaderboard, leaderboard_tasks

pd.set_option("display.width", 160)
pd.set_option("display.max_colwidth", 60)

TASK = "ecoli-growth-rate-campos2018"

boards = leaderboard_tasks()  # every task and split that has a board
print(boards[["task", "split"]].to_string(index=False))

board = leaderboard(TASK, split="random_s0")  # one board, best first
print(board[["rank", "method", "val_spearman", "test_spearman"]].head(10))

every_split = leaderboard(TASK)  # all boards of the task, one block per split
best = every_split[every_split["rank"] == 1]
print(best[["split", "method", "val_spearman", "test_spearman"]])

every_split.to_csv(f"{TASK}.leaderboard.csv", index=False)
