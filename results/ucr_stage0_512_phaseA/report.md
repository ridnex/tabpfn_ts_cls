# ucr_stage0_512_phaseA

datasets=92  resamples per dataset=[30]  failed=[]

**ucr_stage0_512_phaseA: mean acc 0.8820**

| vs | common | theirs | ours | Δ | win | loss | tie |
|---|---|---|---|---|---|---|---|
| flat | 90 | 0.8437 | 0.8828 | +0.0392 | 61 | 25 | 4 |
| stage1b_w32 | 92 | 0.8526 | 0.8820 | +0.0294 | 70 | 18 | 4 |
| rocketpfn | 92 | 0.8954 | 0.8820 | -0.0134 | 10 | 80 | 2 |

vs flat worst: [('ChlorineConcentration', -0.21), ('EthanolLevel', -0.113), ('Beef', -0.094), ('SmoothSubspace', -0.058), ('Ham', -0.054)]
vs flat best:  [('LargeKitchenAppliances', 0.232), ('ToeSegmentation2', 0.234), ('OSULeaf', 0.289), ('ToeSegmentation1', 0.346), ('ShapeletSim', 0.506)]

vs stage1b_w32 worst: [('ChlorineConcentration', -0.088), ('SmoothSubspace', -0.046), ('BeetleFly', -0.035), ('PowerCons', -0.023), ('Ham', -0.021)]
vs stage1b_w32 best:  [('TwoLeadECG', 0.123), ('OSULeaf', 0.124), ('InlineSkate', 0.138), ('CinCECGTorso', 0.179), ('EthanolLevel', 0.305)]

vs rocketpfn worst: [('RefrigerationDevices', -0.081), ('Car', -0.077), ('ACSF1', -0.067), ('Lightning2', -0.052), ('BeetleFly', -0.052)]
vs rocketpfn best:  [('PowerCons', 0.011), ('InsectEPGRegularTrain', 0.015), ('OliveOil', 0.026), ('InsectEPGSmallTrain', 0.071), ('CinCECGTorso', 0.097)]
