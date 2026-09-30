# ucr_stage0_1024

datasets=92  resamples per dataset=[30]  failed=[]

**ucr_stage0_1024: mean acc 0.8895**

| vs | common | theirs | ours | Δ | win | loss | tie |
|---|---|---|---|---|---|---|---|
| flat | 90 | 0.8437 | 0.8904 | +0.0468 | 66 | 21 | 3 |
| stage1b_w32 | 92 | 0.8526 | 0.8895 | +0.0369 | 76 | 12 | 4 |
| rocketpfn | 92 | 0.8954 | 0.8895 | -0.0059 | 24 | 66 | 2 |

vs flat worst: [('ChlorineConcentration', -0.207), ('EthanolLevel', -0.124), ('Beef', -0.052), ('Ham', -0.044), ('SmoothSubspace', -0.031)]
vs flat best:  [('LargeKitchenAppliances', 0.231), ('ToeSegmentation2', 0.251), ('OSULeaf', 0.281), ('ToeSegmentation1', 0.358), ('ShapeletSim', 0.506)]

vs stage1b_w32 worst: [('ChlorineConcentration', -0.084), ('SmoothSubspace', -0.019), ('PowerCons', -0.018), ('BeetleFly', -0.017), ('Worms', -0.016)]
vs stage1b_w32 best:  [('Beef', 0.12), ('InlineSkate', 0.128), ('TwoLeadECG', 0.13), ('CinCECGTorso', 0.202), ('EthanolLevel', 0.293)]

vs rocketpfn worst: [('RefrigerationDevices', -0.06), ('ACSF1', -0.041), ('OSULeaf', -0.041), ('Fish', -0.036), ('Car', -0.036)]
vs rocketpfn best:  [('InsectEPGRegularTrain', 0.015), ('OliveOil', 0.016), ('PowerCons', 0.016), ('InsectEPGSmallTrain', 0.071), ('CinCECGTorso', 0.12)]
