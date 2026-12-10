# Data layout

Raw datasets are not distributed with this repository.

```text
raw/
├── PaviaU/{paviaU.mat,paviaU_gt.mat}
├── PaviaC/{pavia.mat,pavia_gt.mat}
├── Houston2013/{Houston.mat,Houston_gt.mat}
└── Houston2018/{HoustonU.mat,HoustonU_gt.mat}

IMDGN_houston_to_pavia/
├── gen_H13/{img_norm_all.npy,gt_norm_all.npy}
├── gen_H18/{img_norm_all.npy,gt_norm_all.npy}
├── gen_PU/{img_norm_all.npy,gt_norm_all.npy}
└── gen_PC/{img_norm_all.npy,gt_norm_all.npy}

IMDGN_pavia_to_houston/
├── gen_PU/{img_norm_all.npy,gt_norm_all.npy}
├── gen_PC/{img_norm_all.npy,gt_norm_all.npy}
├── gen_H13/{img_norm_all.npy,gt_norm_all.npy}
└── gen_H18/{img_norm_all.npy,gt_norm_all.npy}
```

Generate these `.npy` files with the corresponding `preprocess_*.py` script. The preprocessing logic and array formats are unchanged from the original code.

