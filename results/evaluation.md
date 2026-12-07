# Evaluation on the provided samples

| Real image | Parts judged | Actually missing | Predicted missing | Exact match |
|---|---|---|---|---|
| `AI_sample_CAD/BG_00.png` | 14 | - | - | yes |
| `AI_sample_CAD/BG_00_TestImage.png` | 14 | hex nut style 1 gradeab_iso-7_BRep_1.021, large_washer_1 | hex nut style 1 gradeab_iso-7_BRep_1.021, large_washer_1 | yes |
| `AI_sample_CAD/BG_00_TestImage2.png` | 14 | large_washer_1 | large_washer_1 | yes |
| `AI_sample_CAD/BG_00_TestImage3.png` | 14 | hex nut style 1 gradeab_iso-7_BRep_1.017 | hex nut style 1 gradeab_iso-7_BRep_1.017 | yes |
| `AI_sample_CAD/TestCase2/BG_00.png` | 8 | Bolts_M8_1, Bolts_M8_2 | Bolts_M8_1, Bolts_M8_2 | yes |

Part-level: 64 decisions, accuracy 100.0%, missing-part recall 6/6, false alarms 0.

Parts hidden in the CAD view (NOT_VISIBLE) are reported separately and are not counted here.
