"""GA-ECBM: concept intervention with an additive global energy and an exact posterior, on top of the official ECBM code.

Subpackages:
- ga_ecbm.model, ga_ecbm.variants, ga_ecbm.litmodels: the model, its ablation variants and the LightningModules;
- ga_ecbm.official: patch for the official repository (xmed-lab/ECBM, commit d38c43a) and runtime shims;
- ga_ecbm.scoring: intervention protocol, ECBM gradient inference, GA-ECBM closed-form inference, metrics;
- ga_ecbm.pipeline: jobs of the paper, training and scoring on the GPUs of one machine;
- ga_ecbm.datasets: CUB-200-2011 and CelebA in the layout of the official code;
- ga_ecbm.analysis: result tables, criteria, paired bootstrap, figures and qualitative cases of the paper.

Modules that build models import the official code, so they need a clone on sys.path (ga_ecbm.official.use_official);
the other modules need only NumPy.
"""
