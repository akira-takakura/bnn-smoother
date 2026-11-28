# Fig. 4 reproduction and LIBERO video

The CPU reproduction uses the published archive of 27,000 episodes. The archived mean success rates are 79.82% (Proposed), 63.13% (KBNN), 63.57% (TAGI), and 49.41% (SGD), matching the paper at its reported precision. The archive has 15 seeds and 30 checkpoints spaced 10 samples apart. The paper describes 20 trials and evaluation every 5 samples.

![Success rates aggregated from the published episode archive](vla_success_rate.png)

[Success aggregates](summary.json) · [Learning curves](curves.json) · [CPU adapter prediction check](cpu-probes.json) · [Interactive yaw diagram](control-yaw.html)

Retraining all four adapters on each of the 15 seeds reproduced the archived probe predictions with a maximum absolute error of `2.2351741790771484e-7` across 60 runs, within the `1e-6` tolerance. Success rates come from the archived episodes. The CPU check compares adapter predictions.

## Record a matched comparison

The archived outcomes for seed `113005`, task `0`, and episode `1` (initial state index `11`) provide a selected example. At 55 training samples, all four methods succeed in the archive. At 65, five samples after the first yaw change, Proposed succeeds and the three baselines fail in the archive. This selection illustrates the difference and is conditional on the archived outcomes. Report the observed outcomes of the recorded reruns separately.

From the repo root, train the adapters on the one stream:

```sh
uv run python run_vla_experiment.py --stage train --seed 113005 --verify-probes --save-adapters
```

On a CUDA GPU, use the pinned [OpenPI and LIBERO revisions](../../configs/fig4_vla.yaml) and [rollout setup](../../README.md#fresh-rollouts-need-a-second-environment). Set `ADAPTERS` to the generated `out/vla_*/adapters` directory. Set `OPENPI`, `LIBERO`, and `CHECKPOINT` to the source trees and π₀.₅ PyTorch checkpoint, respectively.

```sh
uv run --project vla/rollout python vla/rollout/evaluate.py \
    --adapters "$ADAPTERS" --output out/fig4_video \
    --openpi-root "$OPENPI" --libero-root "$LIBERO" --base-checkpoint "$CHECKPOINT" \
    --seed 113005 --samples-seen 55 --samples-seen 65 --task 0 --episode 1 \
    --record-video --execute
```

The evaluator writes each camera recording next to its episode JSON under `out/fig4_video/episodes/`. The JSON reports the actual success, number of steps, and yaw in radians. Each clip is a separate evaluation episode with the same initial state. The yaw remains fixed within the episode.

To compose the eight recordings into one two-stage comparison:

```sh
uv run --project vla/rollout python reproduction/fig4/compare_videos.py \
    out/fig4_video/results.json out/fig4_video/comparison.mp4
```
