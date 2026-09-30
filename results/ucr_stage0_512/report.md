# ucr_stage0_512

datasets=92  resamples per dataset=[30]  failed=[]

**ucr_stage0_512: mean acc 0.8870**

| vs | common | theirs | ours | Δ | win | loss | tie |
|---|---|---|---|---|---|---|---|
| flat | 90 | 0.8437 | 0.8878 | +0.0441 | 64 | 22 | 4 |
| stage1b_w32 | 92 | 0.8526 | 0.8870 | +0.0344 | 76 | 11 | 5 |
| rocketpfn | 92 | 0.8954 | 0.8870 | -0.0084 | 22 | 67 | 3 |

vs flat worst: [('ChlorineConcentration', -0.195), ('EthanolLevel', -0.124), ('Beef', -0.113), ('SmoothSubspace', -0.038), ('Ham', -0.031)]
vs flat best:  [('LargeKitchenAppliances', 0.229), ('ToeSegmentation2', 0.235), ('OSULeaf', 0.266), ('ToeSegmentation1', 0.362), ('ShapeletSim', 0.506)]

vs stage1b_w32 worst: [('ChlorineConcentration', -0.073), ('SmoothSubspace', -0.026), ('BeetleFly', -0.02), ('Worms', -0.019), ('PowerCons', -0.016)]
vs stage1b_w32 best:  [('ScreenType', 0.109), ('TwoLeadECG', 0.129), ('InlineSkate', 0.131), ('CinCECGTorso', 0.189), ('EthanolLevel', 0.294)]

vs rocketpfn worst: [('ACSF1', -0.081), ('RefrigerationDevices', -0.06), ('OSULeaf', -0.056), ('Beef', -0.047), ('Car', -0.045)]
vs rocketpfn best:  [('InsectEPGRegularTrain', 0.015), ('PowerCons', 0.018), ('OliveOil', 0.02), ('InsectEPGSmallTrain', 0.071), ('CinCECGTorso', 0.107)]
