[Back to the README](../README.md)

# Results on made-up heads

The first test, before any real scan. It used computer-made heads and a simple stand-in detector, not a trained AI.

24 made-up patients; the stand-in detector flagged 3, leaving 21 "all clear" scans.

| Region | Scans where a limit could be given | Limit, best to worst scan |
|---|---|---|
| Deep | 21 of 21 | 0.4 to 6 ml |
| Skull base | 21 of 21 | 7.2 to 21 ml |
| Top | 19 of 21 | 8.6 to 30 ml |
| Edge | 10 of 21 | 17.6 to 30 ml |

**The limits held.** New bleeds planted at the limit size were caught 97% of the time (2,758 of 2,840). Kinds of
bleed the limits had never seen did as well, at 98% (2,778 of 2,840). The target was at least 90%.

**The per-patient part has not proved itself.** I used each scan's own results to predict which of 3,360 unseen
bleeds would be missed, and compared that with simply using the average of the other patients:

| Prediction from | Ranking (AUC, higher is better) | Error (Brier, lower is better) |
|---|---|---|
| Bleed size only | 0.867 | 0.142 |
| Size and region, averaged over other patients | **0.887** | **0.134** |
| This patient's own scan | 0.880 | 0.136 |

The last two are too close to separate (95% range of the difference: -0.007 to +0.004). Mixing them didn't clearly
help either. In these heads, where a bleed sits matters far more than whose head it is. That could change with real
patients and a real AI, but these heads vary only as much as I made them vary, so they can't settle it.

![Predicted against actual share of new bleeds found](../images/reliability.png)

Predictions leaned cautious: more of the new bleeds were found than Blindspot expected.

![One made-up head, with a map of the bleed size typically needed at each spot](../images/blind-map.png)

The map shows the typical size needed around each spot. Brighter means blinder.
