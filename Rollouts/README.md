# Rollouts

Closed-loop rollouts of the trained networks, as GIFs. Made by `../Neural Networks/predict_*.py`.

| Folder | Contents |
|---|---|
| `<N> rollout/PIBC/` | Rollouts of the PIBC networks in `../Networks/Trained/<N> Trained/PIBC` |
| `<N> rollout/BC/` | Rollouts of the BC networks in `../Networks/Trained/<N> Trained/BC` (`LOSS_TYPE = "bc"`) |

`<N>` is the size of the training dataset. Every GIF shows one run from the start state of a random dataset trajectory. There is one GIF per
system; running the predict script again replaces it. The rollouts of the comparison are in `../Comparison/`.
