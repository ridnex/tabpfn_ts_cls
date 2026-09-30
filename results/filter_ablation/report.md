datasets=92 resamples=[0, 1, 2, 3, 4]
drift: {'w_trainable': 0.007089013233780861, 'b_trainable': 0.008756257593631744, 'w_random_changed': False}

| variant | acc | Δ vs full |
|---|---|---|
| full | 0.8846 | +0.0000 |
| trainable_reset | 0.8840 | -0.0005 |
| random_only | 0.8803 | -0.0043 |
| trainable_only | 0.8812 | -0.0034 |
| no_PPV | 0.8788 | -0.0058 |
| only_PPV | 0.8715 | -0.0131 |
| no_MPV | 0.8781 | -0.0064 |
| only_MPV | 0.8697 | -0.0148 |
| no_MIPV | 0.8812 | -0.0034 |
| only_MIPV | 0.8436 | -0.0410 |
| no_LSPV | 0.8806 | -0.0040 |
| only_LSPV | 0.8496 | -0.0350 |
