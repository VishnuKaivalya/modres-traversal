# Robot exploration walks

Page: https://vishnukaivalya.github.io/modres-traversal/

Shows how our exploration simulator walks a floor plan: which rooms the robot has visited, which it can see through open passages and which are still behind closed doors. For each of the 25 / 50 / 75 % snapshots it also shows the graph, labels and node features the model gets.

All 8,098 benchmark plans are included, with five ways of picking the next room (nearest to entrance, fewest doors away, shortest walk, door first, random). The robot starts at the front door. Seeds per plan: 0, plus the seeds `gnn/train.py` uses for that plan's split with default settings (train 10000–10004, validation 20000–20002, test 30000–30002; split seed 0).

To open one plan directly, add `#plan-<id>` to the address, for example `#plan-210`.

## Data

`data/` is written by `export_traversals.py`. It has to be run from a checkout of the modres_alpha repo, and the dataset and benchmark id paths at the top of the script point to my machine, so change them first:

```
python export_traversals.py data all
```

![QR code to the page](qr.png)
