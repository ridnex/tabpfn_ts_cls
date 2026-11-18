# ucr_interval_k256_m8e1_gpu_v100

datasets=92  resamples per dataset=[30]  failed=[]

**ucr_interval_k256_m8e1_gpu_v100: mean acc 0.8708**

| vs | common | theirs | ours | Δ | win | loss | tie |
|---|---|---|---|---|---|---|---|
| flat | 90 | 0.8437 | 0.8704 | +0.0268 | 71 | 14 | 5 |
| stage1b_w32 | 92 | 0.8526 | 0.8708 | +0.0182 | 62 | 25 | 5 |
| rocketpfn | 92 | 0.8954 | 0.8708 | -0.0246 | 31 | 58 | 3 |

vs flat worst: [('FordB', -0.047), ('FordA', -0.034), ('ChlorineConcentration', -0.027), ('Herring', -0.011), ('ACSF1', -0.009)]
vs flat best:  [('SemgHandMovementCh2', 0.119), ('ScreenType', 0.139), ('Computers', 0.159), ('ToeSegmentation2', 0.178), ('ToeSegmentation1', 0.213)]

vs stage1b_w32 worst: [('ShapeletSim', -0.452), ('LargeKitchenAppliances', -0.138), ('ToeSegmentation1', -0.116), ('Worms', -0.111), ('OSULeaf', -0.103)]
vs stage1b_w32 best:  [('TwoLeadECG', 0.115), ('Rock', 0.163), ('CinCECGTorso', 0.216), ('Beef', 0.232), ('EthanolLevel', 0.414)]

vs rocketpfn worst: [('ShapeletSim', -0.497), ('OSULeaf', -0.26), ('LargeKitchenAppliances', -0.184), ('ToeSegmentation1', -0.147), ('RefrigerationDevices', -0.134)]
vs rocketpfn best:  [('InsectEPGSmallTrain', 0.071), ('EthanolLevel', 0.088), ('Beef', 0.127), ('CinCECGTorso', 0.134), ('ChlorineConcentration', 0.18)]
