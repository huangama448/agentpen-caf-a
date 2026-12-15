# U1 score interface

Each parquet contains hid and score for the same 2300 old-set titles in original order. Larger score means higher predicted binary D or higher probability of flip. D-missing titles (US 18, CN 2) receive predictions but are excluded from AUROC evaluation.

mlp_L27 and gte use the mean probability across seeds 0, 1, 2. gte is the GTE MLP baseline. The report separately lists GTE LR and the mean of per-seed AUROCs, which can differ from the AUROC of averaged probabilities. surface uses standardized LR with the registered surface features. US Flesch uses a documented syllable approximation, and the LM master dictionary supplies 297 uncertainty terms.

D uses one locally reconstructed L27 model ensemble for all 2300 titles. Reconstruction uses the originally frozen C, weight decay, epochs and seeds, trained only on the new set. PyTorch and sklearn versions differ from the prior server. The rebuilt models do not exactly reproduce original per-title probabilities. See results/probe_ext/ablation/rebuild_US.json and rebuild_CN.json. The original paper comparisons retain the original server scores. flip uses the complete original saved scores.

Labels and hidden vectors have been verified against B's original MANIFEST. Both markets retain the original market-specific D thresholds and 1e-6 tolerance. S5 and A5 are not used in the U1 method selection. The new and old sets overlap in calendar period and are disjoint by hid.
