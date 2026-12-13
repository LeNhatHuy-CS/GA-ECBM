# Third-party notices

## ECBM (xmed-lab/ECBM)

The experiments run the official ECBM implementation, cloned at commit
`d38c43aeb22a44465aa5344af5a3b7bad72211ae` from <https://github.com/xmed-lab/ECBM>. This repository does not copy that
code. It contains exact-string edits applied to a clone (`ga_ecbm/official/patch.py`, `kaggle/official_repo.patch`,
`kaggle/results/seed*/patches.diff`, with a few context lines from the official files), and modules that subclass or
call its classes (`ga_ecbm/`, `kaggle/ga_ecbm.py`, `kaggle/ga_litmodel.py`). The ECBM inference used for scoring
(`ga_ecbm/scoring/ecbm_inference.py`) follows `GradientInference.run_optim` of the official code. ECBM is distributed under the following license:

```
MIT License

Copyright (c) 2024 xmed-lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

Reference: X. Xu, Y. Qin, L. Mi, H. Wang, X. Li. Energy-Based Concept Bottleneck Models: Unifying Prediction, Concept
Intervention, and Probabilistic Interpretations. ICLR 2024.

## Datasets (not included)

- CUB-200-2011: C. Wah, S. Branson, P. Welinder, P. Perona, S. Belongie. The Caltech-UCSD Birds-200-2011 Dataset.
  Technical Report CNS-TR-2011-001, Caltech, 2011. Concept annotation and splits: P. W. Koh et al. Concept Bottleneck
  Models. ICML 2020. Downloaded from the original sources.
- CelebA: Z. Liu, P. Luo, X. Wang, X. Tang. Deep Learning Face Attributes in the Wild. ICCV 2015. Available for
  non-commercial research. No CelebA images are included in this repository; `results/` holds per-image predictions,
  labels and concept values of the test cases (derived from the attribute annotations) for the paired statistics.
