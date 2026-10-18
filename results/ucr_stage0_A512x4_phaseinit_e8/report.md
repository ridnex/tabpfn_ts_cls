# ucr_stage0_A512x4_phaseinit_e8

datasets=92  resamples per dataset=[30]  failed=[]

**ucr_stage0_A512x4_phaseinit_e8: mean acc 0.9016**

| vs | common | theirs | ours | Δ | win | loss | tie |
|---|---|---|---|---|---|---|---|
| flat | 90 | 0.8437 | 0.9020 | +0.0583 | 70 | 16 | 4 |
| stage1b_w32 | 92 | 0.8526 | 0.9016 | +0.0490 | 82 | 6 | 4 |
| rocketpfn | 92 | 0.8954 | 0.9016 | +0.0062 | 52 | 36 | 4 |

vs flat worst: [('ChlorineConcentration', -0.18), ('EthanolLevel', -0.087), ('Beef', -0.031), ('PowerCons', -0.025), ('Ham', -0.021)]
vs flat best:  [('ToeSegmentation2', 0.266), ('InlineSkate', 0.283), ('OSULeaf', 0.336), ('ToeSegmentation1', 0.365), ('ShapeletSim', 0.506)]

vs stage1b_w32 worst: [('ChlorineConcentration', -0.057), ('PowerCons', -0.017), ('Earthquakes', -0.005), ('DistalPhalanxOutlineAgeGroup', -0.004), ('SmoothSubspace', -0.003)]
vs stage1b_w32 best:  [('Rock', 0.153), ('OSULeaf', 0.171), ('CinCECGTorso', 0.212), ('InlineSkate', 0.269), ('EthanolLevel', 0.331)]

vs rocketpfn worst: [('Lightning2', -0.048), ('RefrigerationDevices', -0.036), ('ACSF1', -0.027), ('MiddlePhalanxOutlineAgeGroup', -0.02), ('FaceFour', -0.02)]
vs rocketpfn best:  [('Beef', 0.036), ('Rock', 0.051), ('InsectEPGSmallTrain', 0.071), ('InlineSkate', 0.112), ('CinCECGTorso', 0.13)]
