# ucr_stage0_1024_phaseinit_e8

datasets=92  resamples per dataset=[30]  failed=[]

**ucr_stage0_1024_phaseinit_e8: mean acc 0.8928**

| vs | common | theirs | ours | Δ | win | loss | tie |
|---|---|---|---|---|---|---|---|
| flat | 90 | 0.8437 | 0.8938 | +0.0501 | 66 | 22 | 2 |
| stage1b_w32 | 92 | 0.8526 | 0.8928 | +0.0402 | 78 | 10 | 4 |
| rocketpfn | 92 | 0.8954 | 0.8928 | -0.0026 | 28 | 62 | 2 |

vs flat worst: [('ChlorineConcentration', -0.179), ('EthanolLevel', -0.091), ('Beef', -0.052), ('Ham', -0.038), ('PowerCons', -0.03)]
vs flat best:  [('LargeKitchenAppliances', 0.238), ('ToeSegmentation2', 0.249), ('OSULeaf', 0.316), ('ToeSegmentation1', 0.351), ('ShapeletSim', 0.506)]

vs stage1b_w32 worst: [('ChlorineConcentration', -0.056), ('PowerCons', -0.022), ('BeetleFly', -0.01), ('SmoothSubspace', -0.009), ('DistalPhalanxOutlineAgeGroup', -0.005)]
vs stage1b_w32 best:  [('TwoLeadECG', 0.126), ('OSULeaf', 0.151), ('InlineSkate', 0.193), ('CinCECGTorso', 0.204), ('EthanolLevel', 0.326)]

vs rocketpfn worst: [('RefrigerationDevices', -0.066), ('Car', -0.055), ('ACSF1', -0.035), ('ArrowHead', -0.035), ('SonyAIBORobotSurface1', -0.031)]
vs rocketpfn best:  [('OliveOil', 0.027), ('ChlorineConcentration', 0.028), ('InlineSkate', 0.036), ('InsectEPGSmallTrain', 0.071), ('CinCECGTorso', 0.122)]
