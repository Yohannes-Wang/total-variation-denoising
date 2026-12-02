# Progress

- Baseline is Chambolle's fixed-point iteration in `src/baseline.py`. Lambda is an argument.
- The change is only the rule `lambda = alpha * sigma_hat^2`, in `src/modified.py`. The loop is shared.
- Alpha is chosen on validation seeds 100–109. Test seeds 1000–1019 are not used for that choice.
- Seeds 0–4 are reserved for development and are not in the final table.
- The stress set is a checkerboard written onto the clean image, seeds 2000–2019, sigma 0.20.
- Fixed lambda is the chosen alpha times `0.10^2`, then held for every noise level. That is the ablation: same solver, same iteration cap, the adaptive rule switched off.
