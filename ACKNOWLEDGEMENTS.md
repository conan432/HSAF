# Acknowledgements

This repository is implemented on top of the public [UniRank](https://github.com/salmon1802/UniRank) benchmark (Apache License 2.0). HSAF reuses UniRank's unified data processing, blocked Parquet loading, feature-map construction, distributed training loop, multi-task evaluation, and several baseline implementations. We thank the UniRank authors for making this infrastructure publicly available.

The preprocessing scripts and dataset schemas in `data_preparation/` and `docs/dataset.md` are adapted from UniRank. The shared runtime under `unirank/` is a modified copy of the corresponding code in the original UniRank repository; changes are limited to the HSAF experiment interface, data contracts, and compatibility with the reported configurations. The baseline implementations in `model_zoo/` (including RankMixer, HeMix, OneTrans, HyFormer, EST, UltraHSTU, UniMixer, and TokenMixer) are adapted from the corresponding UniRank implementations. The HSAF-specific additions are exposed through `model_zoo/HSAF.py`, `model_zoo/EviTime.py`, `model_zoo/EviTime_gatecalib_use_time.py`, and `model_zoo/StateAsFeature.py`, together with the added tokenizer and interaction modules under `unirank/pytorch/`.

For clarity, files that are copied or adapted from UniRank retain the UniRank attribution and Apache License 2.0 notice in their file headers where applicable. Files introduced specifically for HSAF are original HSAF additions and are distributed under the repository license, while any adapted portions remain subject to the original UniRank Apache License 2.0 terms. The complete license text is provided in [`LICENSE`](LICENSE).

If you use this code, please cite both HSAF and UniRank:

```bibtex
@misc{li2026unirank,
  author = {Li, Honghao and Wang, Xianquan and Zhang, Zibin and Zhang, Yi and Lin, Kangyi and Zhang, Yiwen},
  title = {{UniRank}: Benchmarking Ranking Models for Unified Sequential Modeling and Feature Interaction},
  year = {2026},
  howpublished = {arXiv:2607.19987}
}
```
