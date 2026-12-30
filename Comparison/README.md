# Comparison

Results of `../Neural Networks/compare_losses.py`. Every run of the script overwrites the files in `<DATASET_SIZE> Trained/`.

| File | Contents |
|---|---|
| `Comparison.png` | Success rate and SWC of all systems. Bars: mean of the seeds, dots: single seeds. |
| `<System>.png` | Rollouts of the expert, PIBC and BC from the same starts (first seed). Red = failure, other colours = the route of a successful run, black dot = end of the run. |
| `summary.csv` | One row per system and metric: PIBC, BC, difference, 95% interval, verdict. **Start here.** |
| `success.csv` | Share of runs that meet each success criterion. Also what happens when the expert's own controls are replayed on the true dynamics. |
| `routes.csv` | Which routes the successful runs take and how long they are. One digit per obstacle: 1 = passed on the upper-left side, 0 = lower-right. |
| `rollouts.csv` | One row per rollout (system, loss, seed, start state) with every metric. |

## How the comparison is done

1. All networks drive from the same 200 test starts with the true dynamics (Cart-pole: 187, for the other 13 the expert found no solution).
   No network was trained on these starts.
   Every test start is solved on the route that belongs to it, so the expert cost is that of its own route.
2. Every rollout is scored over its full length. Simple and Unicycle succeed only if they stay in the goal region from the step at which they
   enter it until the last step. The main score is **SWC, success weighted by cost**: 0 if the run fails, otherwise
   min(1, expert cost / rollout cost). It rewards runs that are both safe and cheap.
3. PIBC and BC are compared pair by pair: same seed, same start.
4. Cost, driven distance, clearance, pole angle and smoothness only use the starts at which both succeed (column `pairs`). On Unicycle BC succeeds in
   only 2 of 1000 runs, so these rows mean nothing there.
5. The 95% interval comes from resampling seeds and starts. If it contains 0, the verdict is "no clear difference".

All metrics are defined at the top of `compare_losses.py`.
