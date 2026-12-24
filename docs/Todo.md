# Todo: state of the notebooks

The notebooks for chapters 2, 4, 5, 12 and 13 were copied from RegressionAndOtherStoriesCmdStanPluto.jl and corrected where they differed from the R scripts. Chapter 3 was rewritten to follow its R scripts.

The estimates were compared with the output of the R scripts (R 4.3.3, arm 1.13-1, lme4). They were not compared with the printed book page by page.

The comparison of the Stan models with the reference estimates is on ARMModeling.jl's page [Results per chapter](https://github.com/ARMModelingJulia/ARMModeling.jl/blob/main/docs/src/results.md).

## Agrees with R

- [x] 2: confidence interval of section 2.3 and the death penalty polls. The rest of the notebook has simulated examples only.
- [x] 3: all regressions, the prediction interval and the external validation.
- [x] 4: `earn ~ height`, 1192 people.
- [x] 5: vote on income for 1992 and for every election from 1952 to 2000; switching wells on distance, and on distance and arsenic.
- [x] 12: complete pooling, no pooling, partial pooling without and with `floor`, and with uranium.
- [x] 13: varying intercepts and slopes, without and with uranium.

## Corrected

- 2: the t quantiles are exact, not from 1000 random draws.
- 4: the 187 people without earnings are left out, as in R. The Stan model no longer has strong priors, which made the uncertainties about 10 times too small.
- 12, 13: a radon measurement of 0 is replaced by 0.1 *before* taking the log. The notebooks set the log itself to 0.1 for all 69 measurements of 1 or less.
- 12: the "no pooling" line now comes from a no pooling regression with a common slope. The error bars of the multilevel model are the posterior standard deviations; they were divided by the square root of the sample size again.
- 12, 13: MixedModels.jl uses REML, the default of `lmer`.

- 12, 13: the county intercepts of the Stan models are written directly as `a ~ normal(mu_a, sigma_a)`, without `offset` and `multiplier`. With them, one of the four chains sometimes got stuck at `sigma_a = 0` (R_hat about 1.5): in 3 of 40 runs of the model with `floor` and 1 of 40 without it. The direct form had none in 40 runs of each, and is faster.

## Differs from R

- 13: for the model with uranium, `lmer` with its default optimizer stops early (REML criterion 2132.2, no variation between county intercepts). MixedModels.jl finds the better fit (2126.6), and so does `lmer` with `optimizer = "bobyqa"`.
- 5, appendix A: the Stan model has `normal(0, 1)` priors. The estimates are close to those of `glm`.
- 12, 13: the Stan models have weak priors where the book's Bugs models have flat ones. The estimates are close to those of `lmer`.

## Still to write

- [ ] 2: weighted averages and the interval for a ratio by simulation (`2.3_CI.R`).
- [ ] 4: sections 4.2 to 4.7.
- [ ] 5: figures 5.8 to 5.11, and sections 5.5 to 5.8. Section 5.3 is only a heading.
- [ ] 12: figures 12.5 and 12.6, and sections 12.6 and 12.8.
- [ ] 13: figures 13.1 and 13.2, the Stan versions of the models with varying slopes, and sections 13.4 and 13.5.
- [ ] Chapters 6 to 11, 14 and 16 to 25 have no notebook yet.

## Before the first registration

- [ ] Register ARMModeling.jl, then ARMCmdStanPlutoSupport.jl, and then remove `[sources]` from `Project.toml`.
