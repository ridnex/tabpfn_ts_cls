# ucr_stage0_512_phaseY_B_e8

datasets=92  resamples per dataset=[30]  failed=[]

**ucr_stage0_512_phaseY_B_e8: mean acc 0.8929**

| vs | common | theirs | ours | Δ | win | loss | tie |
|---|---|---|---|---|---|---|---|
| flat | 90 | 0.8437 | 0.8937 | +0.0500 | 68 | 19 | 3 |
| stage1b_w32 | 92 | 0.8526 | 0.8929 | +0.0403 | 78 | 9 | 5 |
| rocketpfn | 92 | 0.8954 | 0.8929 | -0.0025 | 34 | 54 | 4 |

vs flat worst: [('ChlorineConcentration', -0.189), ('EthanolLevel', -0.09), ('Beef', -0.047), ('SmoothSubspace', -0.034), ('Ham', -0.028)]
vs flat best:  [('LargeKitchenAppliances', 0.236), ('ToeSegmentation2', 0.257), ('OSULeaf', 0.297), ('ToeSegmentation1', 0.362), ('ShapeletSim', 0.506)]

vs stage1b_w32 worst: [('ChlorineConcentration', -0.066), ('SmoothSubspace', -0.022), ('PowerCons', -0.011), ('BeetleFly', -0.01), ('MedicalImages', -0.009)]
vs stage1b_w32 best:  [('ScreenType', 0.129), ('OSULeaf', 0.132), ('InlineSkate', 0.17), ('CinCECGTorso', 0.197), ('EthanolLevel', 0.327)]

vs rocketpfn worst: [('RefrigerationDevices', -0.086), ('ACSF1', -0.047), ('Car', -0.033), ('MedicalImages', -0.028), ('Herring', -0.027)]
vs rocketpfn best:  [('OliveOil', 0.023), ('PowerCons', 0.023), ('SemgHandMovementCh2', 0.025), ('InsectEPGSmallTrain', 0.071), ('CinCECGTorso', 0.115)]
