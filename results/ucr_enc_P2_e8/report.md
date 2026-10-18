# ucr_enc_P2_e8

datasets=92  resamples per dataset=[30]  failed=[]

**ucr_enc_P2_e8: mean acc 0.8698**

| vs | common | theirs | ours | Δ | win | loss | tie |
|---|---|---|---|---|---|---|---|
| flat | 90 | 0.8437 | 0.8713 | +0.0276 | 52 | 35 | 3 |
| stage1b_w32 | 92 | 0.8526 | 0.8698 | +0.0172 | 60 | 27 | 5 |
| rocketpfn | 92 | 0.8954 | 0.8698 | -0.0256 | 18 | 70 | 4 |

vs flat worst: [('EthanolLevel', -0.463), ('ChlorineConcentration', -0.237), ('ACSF1', -0.172), ('Wine', -0.151), ('Beef', -0.127)]
vs flat best:  [('LargeKitchenAppliances', 0.222), ('ToeSegmentation2', 0.262), ('OSULeaf', 0.296), ('ToeSegmentation1', 0.377), ('ShapeletSim', 0.506)]

vs stage1b_w32 worst: [('ACSF1', -0.165), ('ChlorineConcentration', -0.114), ('Wine', -0.105), ('Ham', -0.055), ('PowerCons', -0.049)]
vs stage1b_w32 best:  [('TwoLeadECG', 0.103), ('Haptics', 0.105), ('ScreenType', 0.106), ('InlineSkate', 0.109), ('OSULeaf', 0.131)]

vs rocketpfn worst: [('EthanolLevel', -0.372), ('ACSF1', -0.268), ('Wine', -0.153), ('OliveOil', -0.097), ('FaceFour', -0.089)]
vs rocketpfn best:  [('ToeSegmentation1', 0.017), ('BeetleFly', 0.033), ('Worms', 0.039), ('Lightning2', 0.04), ('InsectEPGSmallTrain', 0.071)]
