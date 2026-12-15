# U1 score interface

Each parquet contains hid and score for the same 2300 old-set titles in original order. Larger score means higher predicted binary D or higher probability of flip. D-missing titles (US 18, CN 2) receive predictions but are excluded from AUROC evaluation.

mlp_L27 and gte use the mean probability across seeds 0, 1, 2. gte is the GTE MLP baseline. The report separately lists GTE LR and the mean of per-seed AUROCs, which can differ from the AUROC of averaged probabilities. surface uses standardized LR with the registered surface features. US Flesch uses a documented syllable approximation, and the LM master dictionary supplies 297 uncertainty terms.

D uses the original server environment. All four server score files were verified against original saved predictions. Maximum per-seed MLP discrepancy is below 3.2e-8 and maximum LR discrepancy below 1.4e-7. The source script SHA256 matches the original frozen script. See original_env_check/environment_check.json for all dependency versions and comparisons. Both D and flip use the original models, with D including previously unscored missing-label rows. Previous local reconstructed D files have been superseded. Only supplied labels determine which rows participate in evaluation.

Labels and hidden vectors have been verified against B's original MANIFEST. Both markets retain the original market-specific D thresholds and 1e-6 tolerance. S5 and A5 are not used in the U1 method selection. The new and old sets overlap in calendar period and are disjoint by hid.
