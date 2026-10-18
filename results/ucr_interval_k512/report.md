# ucr_interval_k512

datasets=92  resamples per dataset=[1]  failed=[]

**ucr_interval_k512: mean acc 0.8583**

| vs | common | theirs | ours | Δ | win | loss | tie |
|---|---|---|---|---|---|---|---|
| flat | 90 | 0.8339 | 0.8573 | +0.0234 | 64 | 14 | 12 |
| stage1b_w32 | 92 | 0.8388 | 0.8583 | +0.0195 | 59 | 21 | 12 |
| rocketpfn | 92 | 0.8852 | 0.8583 | -0.0270 | 29 | 54 | 9 |

vs flat worst: [('BeetleFly', -0.15), ('SonyAIBORobotSurface1', -0.04), ('FordB', -0.037), ('OliveOil', -0.033), ('ChlorineConcentration', -0.02)]
vs flat best:  [('OSULeaf', 0.103), ('Trace', 0.12), ('SemgHandMovementCh2', 0.14), ('ToeSegmentation2', 0.146), ('ToeSegmentation1', 0.237)]

vs stage1b_w32 worst: [('ShapeletSim', -0.461), ('Worms', -0.234), ('LargeKitchenAppliances', -0.184), ('HouseTwenty', -0.134), ('SonyAIBORobotSurface1', -0.131)]
vs stage1b_w32 best:  [('ECGFiveDays', 0.185), ('CinCECGTorso', 0.186), ('TwoLeadECG', 0.196), ('Wine', 0.278), ('EthanolLevel', 0.39)]

vs rocketpfn worst: [('ShapeletSim', -0.522), ('OSULeaf', -0.306), ('Worms', -0.247), ('LargeKitchenAppliances', -0.216), ('InlineSkate', -0.158)]
vs rocketpfn best:  [('OliveOil', 0.067), ('SemgHandMovementCh2', 0.069), ('CinCECGTorso', 0.099), ('EthanolLevel', 0.1), ('ChlorineConcentration', 0.201)]
