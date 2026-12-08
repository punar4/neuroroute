| System | Accuracy | Cost / 1K requests | p50 latency | p95 latency | Escalated | Abstained |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Always small | 95.9% | $0.1009 | 9 ms | 3397 ms |  | 0% |
| Always medium | 79.6% | $0.1909 | 5 ms | 4120 ms |  | 0% |
| Always large | 73.5% | $0.5671 | 997 ms | 7217 ms |  | 0% |
| Random router | 83.0% | $0.2863 | 337 ms | 7217 ms |  | 0% |
| Oracle (cheapest correct tier) | 95.9% | $0.1009 | 9 ms | 3397 ms |  | 0% |
| **NeuroRoute (calibrated), budget 0.5** | 93.9% | $0.1845 | 3 ms | 7071 ms | 4% | 0% |

| Slice (NeuroRoute, budget 0.5) | Items | Accuracy | Cost / 1K | Final tier counts |
| --- | ---: | ---: | ---: | --- |
| easy | 13 | 92% | $0.0787 | 1: 13 |
| handbook | 10 | 100% | $0.1730 | 1: 6, 2: 4 |
| hard_reasoning | 3 | 100% | $0.0763 | 1: 3 |
| high_risk | 7 | 86% | $0.3368 | 1: 2, 2: 5 |
| image | 3 | 100% | $0.8027 | 2: 3 |
| math | 13 | 92% | $0.0993 | 1: 13 |
