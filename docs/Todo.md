# Todo: state of the notebooks

The notebooks for chapters 2, 4, 5, 12 and 13 were copied from RegressionAndOtherStoriesCmdStanPluto.jl and corrected where they differed from the R scripts. Chapter 3 was rewritten to follow its R scripts; 6 to 11, 14 and 16 to 25 are new.

The estimates were compared with the output of the R scripts (R 4.3.3, arm 1.13-1, lme4). They were not compared with the printed book page by page.

The comparison of the Stan models with the reference estimates is on ARMModeling.jl's page [Results per chapter](https://armmodelingjulia.github.io/ARMModeling.jl/dev/results/).

## Agrees with R

- [x] 2: confidence interval of section 2.3 and the death penalty polls. The rest of the notebook has simulated examples only.
- [x] 3: all regressions, the prediction interval and the external validation.
- [x] 4: all regressions of sections 4.1, 4.2 and 4.4 to 4.7.
- [x] 5: vote on income for 1992 and for every election from 1952 to 2000; all regressions, the error rates and the average predictive comparisons of the wells data (5.4 to 5.7); exercise 5.11, except 1964.
- [x] 6: Poisson (also with overdispersion), probit and logistic regressions, and the two parts of the earnings model.
- [x] 7: the regressions, the prediction interval for earnings, and the 1990 election: 247.7 Democratic districts (sd 2.9), as with R's `sim`.
- [x] 8: the regressions; with replicated data, the share of simulations with more zeros than the roach data (0.18 for the `quasipoisson` model) and the changes of direction in the unemployment series (23, 0.96).
- [x] 9: all regressions, and the average treatment effect in grade 4.
- [x] 10: the regression discontinuity models, the instrumental variables estimates and their adjusted standard errors (computed as in the script; `tsls` was not run).
- [x] 12: complete pooling, no pooling, partial pooling without and with `floor`, and with uranium; the predictions of section 12.8.
- [x] 13: varying intercepts and slopes, without and with uranium; the earnings models by ethnicity, and the flight simulator data.
- [x] 14: the two models of section 14.1, and the unweighted and weighted averages.
- [x] 16: the radon models and the predictions of section 16.6.
- [x] 17: the radon, flight simulator and election models. MixedModels.jl was compared with `lmer` and `glmer`, because the scripts have only Bugs models.
- [x] 18: the radon models, and the regressions and the maximum likelihood estimate for the censored weights. The Gibbs samplers in Julia agree with Stan.
- [x] 19: the radon and flight simulator models, and the regression with centered predictors.
- [x] 20: the CD4 model.
- [x] 21: the three radon models of section 21.7.
- [x] 22: the analysis of variance table of the pilots.
- [x] 23: the electric company models, for each grade and for all grades together, and two-stage least squares for Sesame Street.
- [x] 24: the logistic regression for the dogs.
- [x] 25: the regressions for the earnings.
- [x] 11: the shares of smokers in figure 11.5.

## Corrected

- 2: the t quantiles are exact, not from 1000 random draws.
- 4: the 187 people without earnings are left out, as in R. The Stan model no longer has strong priors, which made the uncertainties about 10 times too small.
- 12, 13: a radon measurement of 0 is replaced by 0.1 *before* taking the log. The notebooks set the log itself to 0.1 for all 69 measurements of 1 or less.
- 12: the "no pooling" line now comes from a no pooling regression with a common slope. The error bars of the multilevel model are the posterior standard deviations; they were divided by the square root of the sample size again.
- 12, 13: MixedModels.jl uses REML, the default of `lmer`.

- 12, 13: the county intercepts of the Stan models are written directly as `a ~ normal(mu_a, sigma_a)`, without `offset` and `multiplier`. With them, one of the four chains sometimes got stuck at `sigma_a = 0` (R_hat about 1.5): in 3 of 40 runs of the model with `floor` and 1 of 40 without it. The direct form had none in 40 runs of each, and is faster.

## Differs from R

- 13: for the model with uranium, `lmer` with its default optimizer stops early (REML criterion 2132.2, no variation between county intercepts). MixedModels.jl finds the better fit (2126.6), and so does `lmer` with `optimizer = "bobyqa"`.
- 5, exercise 5.11: in 1964 no black respondent voted Republican, so `glm` has no finite estimate and R and Julia stop at different values. The Stan models have `normal(0, 2.5)` priors.
- 6: the police stops and the storable votes are not available. The notebook has the roach data of chapter 8 and simulated votes instead.
- 10: the birth weight data are not available. Section 10.3 has simulated data instead.
- 5, appendix A: the Stan model has `normal(0, 1)` priors. The estimates are close to those of `glm`.
- 13: the earnings models with four ethnic groups have a singular fit in `lmer` and MixedModels.jl (a correlation of -1 or 1). The Stan models don't, and depend on the priors for the standard deviations.
- 16: in Stan instead of Bugs. The script of section 16.5 uses `winter` without defining it; the notebook defines it from the month of the measurement.
- 14: `candidate_effects.dat` and `election88.dta` are not available, so the earlier votes are not corrected for the candidates' home states.
- 18: the social network data are not available, so 18.7 has simulated data.
- 17: the police stops and the storable votes are not available, so 17.5 and 17.6 have simulated data. The robit model has 4 degrees of freedom instead of estimating them.
- 12, 13: some Stan models have weak priors where the book's Bugs models have flat ones. The estimates are close to those of `lmer`.

## Still to write

- [ ] 2: weighted averages and the interval for a ratio by simulation (`2.3_CI.R`).
- [ ] 13: the Latin square data of figure 13.12.
- [ ] 9: figures 9.10 and 9.11 (no R script).
- [ ] 10: figures 10.3 to 10.5 (birth weight data).
- [ ] Chapter 15 has no notebook: it has no R scripts.

## Before the first registration

- [x] Register ARMModeling.jl.
- [ ] Register ARMCmdStanPlutoSupport.jl (submitted), and then remove `[sources]` from `Project.toml`.
