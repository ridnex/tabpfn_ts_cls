# ucr_stage0_512_e8

datasets=92  resamples per dataset=[30]  failed=[]

**ucr_stage0_512_e8: mean acc 0.8921**

| vs | common | theirs | ours | Δ | win | loss | tie |
|---|---|---|---|---|---|---|---|
| flat | 90 | 0.8437 | 0.8930 | +0.0493 | 69 | 18 | 3 |
| stage1b_w32 | 92 | 0.8526 | 0.8921 | +0.0395 | 78 | 10 | 4 |
| rocketpfn | 92 | 0.8954 | 0.8921 | -0.0033 | 30 | 58 | 4 |

vs flat worst: [('ChlorineConcentration', -0.186), ('EthanolLevel', -0.119), ('SmoothSubspace', -0.034), ('Beef', -0.033), ('MiddlePhalanxOutlineAgeGroup', -0.021)]
vs flat best:  [('LargeKitchenAppliances', 0.235), ('ToeSegmentation2', 0.248), ('OSULeaf', 0.293), ('ToeSegmentation1', 0.36), ('ShapeletSim', 0.506)]

vs stage1b_w32 worst: [('ChlorineConcentration', -0.064), ('SmoothSubspace', -0.022), ('PowerCons', -0.011), ('DistalPhalanxOutlineAgeGroup', -0.008), ('Worms', -0.006)]
vs stage1b_w32 best:  [('TwoLeadECG', 0.129), ('Beef', 0.139), ('InlineSkate', 0.152), ('CinCECGTorso', 0.198), ('EthanolLevel', 0.299)]

vs rocketpfn worst: [('RefrigerationDevices', -0.081), ('ACSF1', -0.057), ('Car', -0.039), ('MiddlePhalanxOutlineAgeGroup', -0.031), ('ArrowHead', -0.031)]
vs rocketpfn best:  [('PowerCons', 0.024), ('OliveOil', 0.03), ('Beef', 0.033), ('InsectEPGSmallTrain', 0.071), ('CinCECGTorso', 0.116)]
