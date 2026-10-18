# ucr_enc_P1

datasets=92  resamples per dataset=[30]  failed=[]

**ucr_enc_P1: mean acc 0.8579**

| vs | common | theirs | ours | Δ | win | loss | tie |
|---|---|---|---|---|---|---|---|
| flat | 90 | 0.8437 | 0.8593 | +0.0157 | 50 | 38 | 2 |
| stage1b_w32 | 92 | 0.8526 | 0.8579 | +0.0053 | 61 | 26 | 5 |
| rocketpfn | 92 | 0.8954 | 0.8579 | -0.0375 | 15 | 75 | 2 |

vs flat worst: [('EthanolLevel', -0.553), ('Wine', -0.411), ('ACSF1', -0.327), ('OliveOil', -0.252), ('ChlorineConcentration', -0.206)]
vs flat best:  [('LargeKitchenAppliances', 0.22), ('ToeSegmentation2', 0.225), ('OSULeaf', 0.275), ('ToeSegmentation1', 0.359), ('ShapeletSim', 0.505)]

vs stage1b_w32 worst: [('Wine', -0.365), ('ACSF1', -0.32), ('OliveOil', -0.148), ('EthanolLevel', -0.136), ('ChlorineConcentration', -0.084)]
vs stage1b_w32 best:  [('TwoLeadECG', 0.088), ('Lightning2', 0.09), ('ScreenType', 0.096), ('InlineSkate', 0.104), ('OSULeaf', 0.11)]

vs rocketpfn worst: [('EthanolLevel', -0.462), ('ACSF1', -0.423), ('Wine', -0.414), ('OliveOil', -0.227), ('CinCECGTorso', -0.126)]
vs rocketpfn best:  [('DistalPhalanxOutlineCorrect', 0.009), ('SemgHandMovementCh2', 0.01), ('InsectEPGRegularTrain', 0.015), ('Lightning2', 0.034), ('InsectEPGSmallTrain', 0.071)]
