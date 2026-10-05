# ucr_stage0_512_phaseY_B

datasets=92  resamples per dataset=[30]  failed=[]

**ucr_stage0_512_phaseY_B: mean acc 0.8892**

| vs | common | theirs | ours | Δ | win | loss | tie |
|---|---|---|---|---|---|---|---|
| flat | 90 | 0.8437 | 0.8899 | +0.0462 | 63 | 24 | 3 |
| stage1b_w32 | 92 | 0.8526 | 0.8892 | +0.0366 | 76 | 12 | 4 |
| rocketpfn | 92 | 0.8954 | 0.8892 | -0.0062 | 28 | 60 | 4 |

vs flat worst: [('ChlorineConcentration', -0.193), ('EthanolLevel', -0.121), ('Beef', -0.092), ('SmoothSubspace', -0.046), ('Ham', -0.039)]
vs flat best:  [('LargeKitchenAppliances', 0.232), ('ToeSegmentation2', 0.242), ('OSULeaf', 0.291), ('ToeSegmentation1', 0.355), ('ShapeletSim', 0.506)]

vs stage1b_w32 worst: [('ChlorineConcentration', -0.071), ('SmoothSubspace', -0.034), ('BeetleFly', -0.022), ('PowerCons', -0.015), ('MedicalImages', -0.011)]
vs stage1b_w32 best:  [('TwoLeadECG', 0.128), ('ScreenType', 0.128), ('InlineSkate', 0.173), ('CinCECGTorso', 0.188), ('EthanolLevel', 0.297)]

vs rocketpfn worst: [('ACSF1', -0.071), ('RefrigerationDevices', -0.056), ('Lightning2', -0.044), ('ArrowHead', -0.04), ('BeetleFly', -0.038)]
vs rocketpfn best:  [('InsectEPGRegularTrain', 0.015), ('InlineSkate', 0.015), ('PowerCons', 0.019), ('InsectEPGSmallTrain', 0.071), ('CinCECGTorso', 0.106)]
