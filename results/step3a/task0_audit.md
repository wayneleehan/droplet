# Step 3A Task 0 audit

1. D0 constant: diameter_mm unique = [3.0] over 3265 drops. width/(spread*D0) in [0.950,1.050] (mean 0.9999, sd 0.0290; ~U(0.95,1.05) = impact.jitter_frac=0.05); corr(spread,W)=0.977, R2(log spread~log W)=0.954 (+logL,alpha: 0.954).

   => spread_factor = W/D0 up to an unobservable +-5% render jitter (spread itself = 1.170*We_n^0.224, resid 0.66%); predicting spread as W/3 has median |rel err| 2.5%. No separate spread head (redundant with width). Also W/L == sin(alpha) exactly (ratio sd 3.1e-08).

2. Oracle 0B-3 noisy condition (apply_noise) perturbs ['L', 'W', 'a', 'spread', 'tail', 'th']; spine/satellite counts are NOT noised (counts_noised=False).

3. config_snapshot augment: blur sigma [0.0, 1.2] px, JPEG q [75, 95], noise std [1.0, 4.0], lighting 0.03, paper_texture strength 1.5 (all enabled=True); dye opacity [0.6, 0.9], bleed {'coated': 0.05, 'copy': 0.4} (paper=coated).

   Empirical (5 scenes): paper high-pass std 1.44 grey levels, 8px-block boundary/inner gradient ratio 2.249 (>1 suggests JPEG blocking) -> degradations are baked into the PNGs.
