# Checkpoints

Pretrained weights are not included.

```text
checkpoints/
├── IMDGN_houston_to_pavia/model{epoch}.pth
└── IMDGN_pavia_to_houston/model{epoch}.pth
```

Training saves the original `state_dict` format without conversion. Evaluation loads the same format and scans checkpoint indices through `models_to_test` in each `evaluate_*.py` file.

