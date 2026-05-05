# MAPPO vs Meta Adaptation

## Settings

- MAPPO timesteps: `512`
- Episode length: `100`
- Failure step: `50`
- Meta checkpoint: `None`

## Scenario Table

| Scenario | MAPPO Reward | Meta Reward | MAPPO Drift | Meta Drift | MAPPO Vel | Meta Vel | Meta Health Acc | Meta Eff MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| config_0_2 | -121.784 | -1.334 | 0.242 | 0.235 | 0.702 | 0.825 | 0.215 | 0.501 |
| config_1_1 | -121.774 | -1.334 | 0.243 | 0.235 | 0.705 | 0.824 | 0.555 | 0.307 |
| config_2_0 | -121.799 | -1.334 | 0.242 | 0.235 | 0.698 | 0.825 | 0.135 | 0.494 |

## Notes

- Reward values are not directly comparable in absolute scale unless both methods are evaluated under the same reward accumulation convention.
- Drift and velocity are the safer metrics to discuss in a final report.
- If the meta model was evaluated without a meaningful checkpoint, treat the result as a weak baseline only.
