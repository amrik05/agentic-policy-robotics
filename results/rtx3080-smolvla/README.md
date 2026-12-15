# RTX 3080 SmolVLA inference results

Standalone LIBERO-Object: 10 tasks, three matched starts per task, seed 0, 10 executed actions before replanning, no quantization in the denoising sweep. Latency is synchronized action-chunk prediction time excluding the first call, not end-to-end episode time.

| Steps | Success | Median of task medians | Reduction vs. stock |
| ---: | ---: | ---: | ---: |
| 10 | 28/30 | 652.5 ms | 0.0% |
| 8 | 28/30 | 521.3 ms | 20.1% |
| 5 | 27/30 | 380.2 ms | 41.7% |

## Failure analysis

Task 3, start 0: both stock and five-step grasped the bottle. At about 4.75 s of replay time, five-step lost it during transport; stock completed placement. The replay cannot distinguish a slip from an early release.

Eight steps was tested after reviewing five-step results and reused the same starts. This is a tuning result, not independent validation or an RPent result.

## Separate INT8 pilot

On six matched starts (tasks 0 and 7), stock and weight-only INT8 both scored 5/6. INT8 targeted 48 action-expert feed-forward linear layers. It reduced peak PyTorch allocation by 2.6% but increased prediction latency by 11–14%.
