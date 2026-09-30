# ucr_stage0_1024_e8

datasets=92  resamples per dataset=[30]  failed=[]

**ucr_stage0_1024_e8: mean acc 0.8948**

| vs | common | theirs | ours | Δ | win | loss | tie |
|---|---|---|---|---|---|---|---|
| flat | 90 | 0.8437 | 0.8958 | +0.0522 | 69 | 19 | 2 |
| stage1b_w32 | 92 | 0.8526 | 0.8948 | +0.0422 | 80 | 8 | 4 |
| rocketpfn | 92 | 0.8954 | 0.8948 | -0.0006 | 37 | 53 | 2 |

vs flat worst: [('ChlorineConcentration', -0.187), ('EthanolLevel', -0.103), ('PowerCons', -0.029), ('MiddlePhalanxOutlineAgeGroup', -0.025), ('SmoothSubspace', -0.02)]
vs flat best:  [('LargeKitchenAppliances', 0.236), ('ToeSegmentation2', 0.257), ('OSULeaf', 0.3), ('ToeSegmentation1', 0.36), ('ShapeletSim', 0.506)]

vs stage1b_w32 worst: [('ChlorineConcentration', -0.065), ('PowerCons', -0.021), ('BeetleFly', -0.015), ('SmoothSubspace', -0.008), ('MiddlePhalanxOutlineAgeGroup', -0.005)]
vs stage1b_w32 best:  [('OSULeaf', 0.135), ('InlineSkate', 0.149), ('Beef', 0.159), ('CinCECGTorso', 0.21), ('EthanolLevel', 0.315)]

vs rocketpfn worst: [('RefrigerationDevices', -0.071), ('ACSF1', -0.035), ('MiddlePhalanxOutlineAgeGroup', -0.035), ('Car', -0.033), ('BeetleFly', -0.032)]
vs rocketpfn best:  [('SemgHandMovementCh2', 0.024), ('Haptics', 0.027), ('Beef', 0.053), ('InsectEPGSmallTrain', 0.071), ('CinCECGTorso', 0.127)]
