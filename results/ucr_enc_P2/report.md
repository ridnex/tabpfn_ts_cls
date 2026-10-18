# ucr_enc_P2

datasets=92  resamples per dataset=[30]  failed=[]

**ucr_enc_P2: mean acc 0.8670**

| vs | common | theirs | ours | Δ | win | loss | tie |
|---|---|---|---|---|---|---|---|
| flat | 90 | 0.8437 | 0.8685 | +0.0248 | 51 | 36 | 3 |
| stage1b_w32 | 92 | 0.8526 | 0.8670 | +0.0144 | 60 | 27 | 5 |
| rocketpfn | 92 | 0.8954 | 0.8670 | -0.0284 | 18 | 70 | 4 |

vs flat worst: [('EthanolLevel', -0.515), ('ChlorineConcentration', -0.251), ('ACSF1', -0.199), ('OliveOil', -0.156), ('Wine', -0.152)]
vs flat best:  [('LargeKitchenAppliances', 0.222), ('ToeSegmentation2', 0.261), ('OSULeaf', 0.295), ('ToeSegmentation1', 0.378), ('ShapeletSim', 0.506)]

vs stage1b_w32 worst: [('ACSF1', -0.192), ('ChlorineConcentration', -0.129), ('Wine', -0.107), ('EthanolLevel', -0.098), ('Ham', -0.056)]
vs stage1b_w32 best:  [('TwoLeadECG', 0.102), ('Haptics', 0.103), ('ScreenType', 0.105), ('InlineSkate', 0.107), ('OSULeaf', 0.13)]

vs rocketpfn worst: [('EthanolLevel', -0.424), ('ACSF1', -0.296), ('Wine', -0.155), ('OliveOil', -0.13), ('FaceFour', -0.094)]
vs rocketpfn best:  [('ToeSegmentation1', 0.018), ('BeetleFly', 0.033), ('Worms', 0.037), ('Lightning2', 0.038), ('InsectEPGSmallTrain', 0.071)]
