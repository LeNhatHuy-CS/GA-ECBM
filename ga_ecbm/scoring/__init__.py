"""Scoring of trained models with and without concept intervention (validation; the test split only on request).

Both models are scored on the same cases and the same verified-concept subsets (protocol.py). Modules:
- protocol:       the verified-concept subsets of each dataset;
- ecbm_inference: the official ECBM gradient inference (GradientInference.run_optim) on precomputed features;
- ga_inference:   GA-ECBM closed-form inference (posterior, joint MAP, posterior with w(k) = 1);
- metrics:        accuracy, Macro F1, overall concept accuracy, accuracy of the unverified concepts;
- evaluate:       one model on every subset: curve, intervention AUC, harm and help rates, per-case arrays;
- loading:        official code on sys.path, model arguments, checkpoint, loaders, backbone pass;
- score:          the command line: one trained job on one or more splits, written to score_<split>.json.
"""
