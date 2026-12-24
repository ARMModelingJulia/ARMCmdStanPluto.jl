### A Pluto.jl notebook ###
# v0.19.38

using Markdown
using InteractiveUtils

# ╔═╡ 96732ac2-1342-5c11-9c73-42ae71dce7bc
md"## 25-Missing-data imputation."

# ╔═╡ f6d10a64-8c15-53d8-82cf-d1c378503916
md" ###### Widen the cells."

# ╔═╡ 4152a393-eede-5701-87b9-bae6dfb47316
html"""
<style>
    main {
        margin: 0 auto;
        max-width: 2000px;
        padding-left: max(160px, 10%);
        padding-right: max(160px, 15%);
    }
</style>
"""

# ╔═╡ 3e92ff3e-4e83-5631-a4c9-f4932c546f10
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ 96d1747a-47e8-54d7-85ac-b8424b2af582
using Pkg

# ╔═╡ 6a5f8e8e-60d9-52dd-8a8e-a321103e9aa4
Pkg.activate(expanduser("~/.julia/dev/ARMCmdStanPluto"))

# ╔═╡ db8d98f8-346f-5bb1-b239-98fa5088e8e7
begin
    # Specific to this notebook
    using GLM
    using Random

    # Graphics related
    using CairoMakie

    # Include basic packages
    using ARMCmdStanPlutoSupport
end

# ╔═╡ b47ffd69-62f4-560b-9a05-b1d59006f1b1
md"""
This notebook follows the scripts of chapter 25, with the data of the Social Indicators Survey of families in New York City.
"""

# ╔═╡ fbe2d1eb-4342-55b1-a024-c05f3027fcfb
md"### 25.1 Missing data in R and Bugs."

# ╔═╡ 5cf7b22b-ff33-5165-baa4-aff539863036
md"In the survey, -9 means that the respondent refused to say or did not know whether they had a source of income, -5 that they had it but did not give the amount, and 999999 is a missing amount. `rearn` and `tearn` are the earnings of the respondent and the spouse; `earnings` is in thousands of dollars."

# ╔═╡ 46e5ba07-aa4c-5f3d-9f55-e1d16f78b907
begin
	wave3 = CSV.read(arm_datadir("sis", "siswave3v4impute3.csv"), DataFrame; missingstring=["", "NA"])
	na_fix(a) = ismissing(a) || a < 0 || a == 999999 ? missing : Float64(a)
	let df = wave3[:, [:sex, :race, :educ_r, :r_age, :police]]
		df.earnings = (na_fix.(wave3.rearn) .+ na_fix.(wave3.tearn)) ./ 1000
		df[91:95, :]
	end
end

# ╔═╡ baab540b-6714-50e3-b131-592e59645a99
md"In Julia, a missing value is `missing`. Like `NA` in R, it stays missing in a sum, so that `earnings` is missing if one of the two earnings is."

# ╔═╡ adfee126-bacb-509b-b865-553a662825be
md"### 25.4 Random imputation of a single variable."

# ╔═╡ 6443beb3-1c75-5833-99ee-8e0606a7925d
sis = let
	is_any(a) = Int.(coalesce.(a .> 0, false))
	earnings = na_fix.(wave3.rearn) .+ na_fix.(wave3.tearn)
	earnings[coalesce.(wave3.workmos .== 0, false)] .= 0
	DataFrame(; earnings=earnings ./ 1000, earnings_top=min.(earnings ./ 1000, 100),
		male=Int.(wave3.sex .== 1), over65=Int.(wave3.r_age .> 65), white=Int.(coalesce.(wave3.race .== 1, false)),
		immig=coalesce.(wave3.immig, 0), educ_r=coalesce.(wave3.educ_r, 2.5), workmos=wave3.workmos, workhrs_top=min.(wave3.workhrs, 40),
		any_ssi=is_any(wave3.ssi), any_welfare=is_any(wave3.welfare), any_charity=is_any(wave3.charity),
		interest=na_fix.(wave3.interest) ./ 1000)
end;

# ╔═╡ 1bb650e1-a45e-5bba-b2b6-885c18e08f92
let
	e = sis.earnings
	(respondents=length(e), missing_earnings=count(ismissing, e), zero=count(==(0), skipmissing(e)), missing_interest=count(ismissing, sis.interest))
end

# ╔═╡ 6b1f9ed3-db06-5e4a-95b2-67aacd83d701
md" #### Simple random imputation."

# ╔═╡ 801dc97f-92d4-59a3-ad44-7ee0cefe15ed
md"Each missing value gets a random value from the observed ones. This ignores all that is known about the person."

# ╔═╡ 081bef18-5e8e-5fdf-b525-29a24eb32218
function random_imp(a)
	observed = collect(skipmissing(a))
	[ismissing(x) ? rand(observed) : x for x in a]
end

# ╔═╡ 8101ef27-c681-5226-b245-292734b3ab5b
begin
	Random.seed!(254)
	earnings_imp = random_imp(sis.earnings)
	(mean_observed=mean(skipmissing(sis.earnings)), mean_imputed=mean(earnings_imp[ismissing.(sis.earnings)]))
end

# ╔═╡ 493c889d-54f3-532b-a785-8b50205b54c4
md" #### Regression predictions for deterministic imputation."

# ╔═╡ ab8d76ef-bb5e-56cd-bf08-07ca84b73c1f
md" ##### A regression for the positive earnings."

# ╔═╡ ff340222-2eb2-5b1d-8acf-7776f9a02fd4
begin
	missing_e = ismissing.(sis.earnings)
	positive = coalesce.(sis.earnings .> 0, false)
	lm_imp_1 = lm(@formula(earnings ~ male + over65 + white + immig + educ_r + workmos + workhrs_top + any_ssi + any_welfare + any_charity), sis[positive, :])
end

# ╔═╡ ab6a992c-d482-5a01-adb4-2ed6cb94b953
begin
	impute(a, a_impute) = coalesce.(a, a_impute)
	earnings_imp_1 = impute(sis.earnings, predict(lm_imp_1, sis))
	extrema(earnings_imp_1[missing_e])
end

# ╔═╡ 788b62d8-5210-50a1-a0d0-c0f4a33f839c
md" #### Transforming and topcoding."

# ╔═╡ 4b61d35f-5555-5ab9-8efb-f86d0d3f3a10
md"The square root of the earnings, with earnings above 100 thousand dollars set to 100, gives predictions that are less sensitive to a few very high earnings, and that are positive."

# ╔═╡ 934e0ae3-4da8-5d1e-a310-9bb95181d098
lm_imp_2 = lm(@formula(sqrt(earnings_top) ~ male + over65 + white + immig + educ_r + workmos + workhrs_top + any_ssi + any_welfare + any_charity),
	sis[positive, :])

# ╔═╡ 034e361c-d640-5f15-b7d0-37bfe7bae8a8
md" ##### The same regression in Stan. For the respondents with missing earnings, `y_mis` is a draw from the posterior predictive distribution: a random imputation that also includes the uncertainty about the coefficients. The QR decomposition of the centered predictors makes the coefficients nearly independent, for faster sampling."

# ╔═╡ c6cbe74d-c1ce-5bbc-b40c-da7569892b27
earnings_stan = "
data {
	int<lower=1> N;
	int<lower=1> K;       // number of predictors, without the intercept
	matrix[N, K] X;
	vector[N] y;
	int<lower=0> N_mis;   // respondents with missing earnings
	matrix[N_mis, K] X_mis;
}
transformed data {
	row_vector[K] x_mean;
	matrix[N, K] Q;
	matrix[K, K] R_inv;
	for (k in 1:K) x_mean[k] = mean(X[, k]);
	{
		matrix[N, K] X_c = X - rep_matrix(x_mean, N);
		Q = qr_thin_Q(X_c) * sqrt(N - 1.0);
		R_inv = inverse(qr_thin_R(X_c) / sqrt(N - 1.0));
	}
}
parameters {
	real alpha;           // intercept for the centered predictors
	vector[K] theta;
	real<lower=0> sigma;
}
model {
	y ~ normal_id_glm(Q, alpha, theta, sigma);
}
generated quantities {
	vector[K] b = R_inv * theta;
	real a = alpha - x_mean * b;
	vector[N_mis] pred_mis = a + X_mis * b;
	array[N_mis] real y_mis = normal_rng(pred_mis, sigma);
}";

# ╔═╡ a1e6769b-7db9-52e4-9ea6-a3f560ebd59b
earnings_sm = StanModel("earnings_25", earnings_stan);

# ╔═╡ 9ad5607c-cd7b-51b4-8e9f-ba96d0d5df77
begin
	x_names = [:male, :over65, :white, :immig, :educ_r, :workmos, :workhrs_top, :any_ssi, :any_welfare, :any_charity]
	X_sis = Matrix{Float64}(sis[:, x_names])
	fit_earnings = stan(earnings_sm, Sample(); data=(N=count(positive), K=10, X=X_sis[positive, :], y=sqrt.(Float64.(sis.earnings_top[positive])),
		N_mis=count(missing_e), X_mis=X_sis[missing_e, :]))
	post_earnings = posterior_df(fit_earnings)
	fit_summary(fit_earnings, [:a, :b, :sigma])
end

# ╔═╡ 6b233318-81de-5f08-951e-13c7aac0e8c8
compare_estimates(lm_imp_2, post_earnings, ["a"; ["b.$k" for k in 1:10]])

# ╔═╡ 53506e44-4a08-5b5b-a9ad-992b50da73fb
begin
	pred_2 = min.(predict(lm_imp_2, sis) .^ 2, 100)                # deterministic
	earnings_imp_2 = impute(sis.earnings_top, pred_2)
end;

# ╔═╡ 82ffcbd6-3031-51a0-9c9c-aa613a716f65
md" #### Random regression imputation."

# ╔═╡ 091bb69e-0be2-595d-811d-c39a8b694367
md" ##### With the least squares estimates, as in the script, and with one draw from Stan."

# ╔═╡ aff4d852-47f9-5702-ac56-1d5dd4aae095
begin
	Random.seed!(255)
	sigma_2 = sqrt(deviance(lm_imp_2) / dof_residual(lm_imp_2))
	pred_4 = min.((predict(lm_imp_2, sis) .+ sigma_2 .* randn(nrow(sis))) .^ 2, 100)
	earnings_imp_4 = impute(sis.earnings_top, pred_4)
	y_mis = Matrix(post_earnings[:, r"^y_mis\."])                  # a row per draw
	stan_imp = min.(y_mis[1, :] .^ 2, 100)
	DataFrame(; imputation=["deterministic", "random", "random, Stan"], mean=mean.([earnings_imp_2[missing_e], earnings_imp_4[missing_e], stan_imp]),
		sd=std.([earnings_imp_2[missing_e], earnings_imp_4[missing_e], stan_imp]))
end

# ╔═╡ cf65117b-d85e-52c2-bbb3-9d1442e4e5e5
md" ###### Figure 25.1. The observed earnings above 0, and the imputed earnings. Earnings of 100 are in the last bar. Deterministic imputation gives earnings that vary too little."

# ╔═╡ 5b946d64-5cd6-581d-843f-1fa6ff1df570
let
	f = Figure(; size=(1000, 300))
	for (col, (title, e)) in enumerate((("Observed earnings (excluding 0's)", Float64.(sis.earnings_top[positive])), ("Deterministic imputation", earnings_imp_2[missing_e]),
			("Random imputation", earnings_imp_4[missing_e])))
		ax = Axis(f[1, col]; title, xlabel="earnings", limits=(0, 100, 0, nothing))
		hist!(ax, min.(e, 99.9); bins=0:10:100, color=:lightgray, strokecolor=:black, strokewidth=1)
	end
	f
end

# ╔═╡ 606e4fb6-93ea-56a6-a989-e9386b055ae7
md" ###### Figure 25.2. The observed (gray) and imputed (black) earnings against the regression prediction."

# ╔═╡ 82517cff-ceed-53d9-8ae7-1185d71b9661
let
	f = Figure(; size=(900, 400))
	for (col, (title, e)) in enumerate((("Deterministic imputation", earnings_imp_2), ("Random imputation", earnings_imp_4)))
		ax = Axis(f[1, col]; title, xlabel="Regression prediction", ylabel="Imputed income", limits=(0, 80, -2, 103))
		scatter!(ax, pred_2[positive], Float64.(sis.earnings_top[positive]); color=:gray70, markersize=4)
		scatter!(ax, pred_2[missing_e], e[missing_e]; color=:black, markersize=6)
	end
	f
end

# ╔═╡ f7897911-4060-5441-be04-2fad08dc1d3a
md" #### Two-stage imputation model."

# ╔═╡ 55fb051c-c820-5d49-9e68-bb72b9ef6343
md"The first model predicts whether the earnings are positive, the second one the amount. The months and hours of work are not used here."

# ╔═╡ 59773261-0741-5013-a24a-2aee2acdae5b
glm_sign = glm(@formula((earnings > 0) ~ male + over65 + white + immig + educ_r + any_ssi + any_welfare + any_charity), sis[.!missing_e, :], Binomial())

# ╔═╡ 48fc919d-fd39-5084-894f-19e40e339f5d
sign_stan = "
data {
	int<lower=1> N;
	int<lower=1> K;
	matrix[N, K] X;
	array[N] int<lower=0, upper=1> y;
	int<lower=0> N_mis;
	matrix[N_mis, K] X_mis;
}
transformed data {
	row_vector[K] x_mean;
	matrix[N, K] X_c;
	for (k in 1:K) {
		x_mean[k] = mean(X[, k]);
		X_c[, k] = X[, k] - x_mean[k];
	}
}
parameters {
	real alpha;
	vector[K] b;
}
model {
	y ~ bernoulli_logit_glm(X_c, alpha, b);
}
generated quantities {
	real a = alpha - x_mean * b;
	array[N_mis] int positive_mis = bernoulli_logit_rng(a + X_mis * b);
}";

# ╔═╡ 26e388bb-c811-566c-bc35-110e9c455f5a
sign_sm = StanModel("sign", sign_stan);

# ╔═╡ aff4c979-44dc-5529-9a4d-6b47e3c15d41
begin
	x_names_2 = setdiff(x_names, [:workmos, :workhrs_top])
	X_2 = Matrix{Float64}(sis[:, x_names_2])
	fit_sign = stan(sign_sm, Sample(); data=(N=count(.!missing_e), K=8, X=X_2[.!missing_e, :], y=Int.(positive[.!missing_e]), N_mis=count(missing_e), X_mis=X_2[missing_e, :]))
	post_sign = posterior_df(fit_sign)
	fit_summary(fit_sign, [:a, :b])
end

# ╔═╡ f6b7008f-e958-5947-bb85-112750add771
compare_estimates(glm_sign, post_sign, ["a"; ["b.$k" for k in 1:8]])

# ╔═╡ 0ba1086b-23fa-569f-93f1-7c03b60713d8
lm_ifpos = lm(@formula(sqrt(earnings_top) ~ male + over65 + white + immig + educ_r + any_ssi + any_welfare + any_charity), sis[positive, :])

# ╔═╡ f2acb9e8-8946-5e85-ac0e-d8f92d4588ce
begin
	fit_ifpos = stan(earnings_sm, Sample(); data=(N=count(positive), K=8, X=X_2[positive, :], y=sqrt.(Float64.(sis.earnings_top[positive])),
		N_mis=count(missing_e), X_mis=X_2[missing_e, :]))
	post_ifpos = posterior_df(fit_ifpos)
	compare_estimates(lm_ifpos, post_ifpos, ["a"; ["b.$k" for k in 1:8]])
end

# ╔═╡ d1bc8aa4-f486-5c85-b485-7e674b2ccd36
md" ##### The combined imputations: a row for each draw. The first one corresponds to the single imputation of the script."

# ╔═╡ c1ae22ba-cc4a-567e-a785-18cfb48c883b
begin
	imputations = Matrix(post_sign[:, r"^positive_mis\."]) .* min.(Matrix(post_ifpos[:, r"^y_mis\."]) .^ 2, 100)
	(share_zero=mean(imputations .== 0), mean_first=mean(imputations[1, :]), mean_all=mean(imputations))
end

# ╔═╡ dd6f2df6-d15d-5e86-a109-de8d2b5f4b4b
md" ##### The mean earnings with 5 random imputations of the missing values. They differ little, because most earnings are known."

# ╔═╡ 56c4d2cd-c0d7-5c56-b722-309d6d97a74c
[round(mean(impute(sis.earnings_top, 0.0)) + sum(imputations[s, :]) / nrow(sis); digits=2) for s in 1:5]

# ╔═╡ 89386474-740b-5308-bea9-80331cfa0f4d
md"### 25.5 Imputation of several missing variables."

# ╔═╡ 2a595dab-6b35-574f-86f8-41e990349b4e
md"Interest income has missing values too. Iterative regression imputation predicts the missing values of each variable from the other one and the complete predictors, in turn, with the latest imputations."

# ╔═╡ f18ae9bb-5b8b-5e2a-9a56-741b16ecbf8c
begin
	Random.seed!(256)
	iterative = sis[:, :]
	iterative.interest_imp = random_imp(sis.interest)
	iterative.earnings_imp = random_imp(sis.earnings)
	missing_i = ismissing.(sis.interest)
	random_pred(m) = predict(m, iterative) .+ sqrt(deviance(m) / dof_residual(m)) .* randn(nrow(iterative))
	trace_imp = map(1:10) do s
		lm_1 = lm(@formula(earnings ~ interest_imp + male + over65 + white + immig + educ_r + workmos + workhrs_top + any_ssi + any_welfare + any_charity),
			iterative[.!missing_e, :])
		iterative.earnings_imp = impute(sis.earnings, random_pred(lm_1))
		lm_2 = lm(@formula(interest ~ earnings_imp + male + over65 + white + immig + educ_r + workmos + workhrs_top + any_ssi + any_welfare + any_charity),
			iterative[.!missing_i, :])
		iterative.interest_imp = impute(sis.interest, random_pred(lm_2))
		(step=s, mean_earnings=mean(iterative.earnings_imp[missing_e]), mean_interest=mean(iterative.interest_imp[missing_i]),
			b_interest=coef(lm_1)[2], b_earnings=coef(lm_2)[2])
	end
	DataFrame(trace_imp)
end

# ╔═╡ 76880309-4721-59b9-9461-3a4c434f932f
md"The means of the imputed values change at random from step to step, without a trend, so 10 steps are enough. The script computes the predictions with `predict(lm.1)`, which leaves out the rows with missing outcomes; here they are predictions for all respondents. These linear models on the original scale can give negative earnings and interest. As in the script, they show only the method."

# ╔═╡ Cell order:
# ╟─96732ac2-1342-5c11-9c73-42ae71dce7bc
# ╟─f6d10a64-8c15-53d8-82cf-d1c378503916
# ╠═4152a393-eede-5701-87b9-bae6dfb47316
# ╟─3e92ff3e-4e83-5631-a4c9-f4932c546f10
# ╠═96d1747a-47e8-54d7-85ac-b8424b2af582
# ╠═6a5f8e8e-60d9-52dd-8a8e-a321103e9aa4
# ╠═db8d98f8-346f-5bb1-b239-98fa5088e8e7
# ╟─b47ffd69-62f4-560b-9a05-b1d59006f1b1
# ╟─fbe2d1eb-4342-55b1-a024-c05f3027fcfb
# ╟─5cf7b22b-ff33-5165-baa4-aff539863036
# ╠═46e5ba07-aa4c-5f3d-9f55-e1d16f78b907
# ╟─baab540b-6714-50e3-b131-592e59645a99
# ╟─adfee126-bacb-509b-b865-553a662825be
# ╠═6443beb3-1c75-5833-99ee-8e0606a7925d
# ╠═1bb650e1-a45e-5bba-b2b6-885c18e08f92
# ╟─6b1f9ed3-db06-5e4a-95b2-67aacd83d701
# ╟─801dc97f-92d4-59a3-ad44-7ee0cefe15ed
# ╠═081bef18-5e8e-5fdf-b525-29a24eb32218
# ╠═8101ef27-c681-5226-b245-292734b3ab5b
# ╟─493c889d-54f3-532b-a785-8b50205b54c4
# ╟─ab8d76ef-bb5e-56cd-bf08-07ca84b73c1f
# ╠═ff340222-2eb2-5b1d-8acf-7776f9a02fd4
# ╠═ab6a992c-d482-5a01-adb4-2ed6cb94b953
# ╟─788b62d8-5210-50a1-a0d0-c0f4a33f839c
# ╟─4b61d35f-5555-5ab9-8efb-f86d0d3f3a10
# ╠═934e0ae3-4da8-5d1e-a310-9bb95181d098
# ╟─034e361c-d640-5f15-b7d0-37bfe7bae8a8
# ╠═c6cbe74d-c1ce-5bbc-b40c-da7569892b27
# ╠═a1e6769b-7db9-52e4-9ea6-a3f560ebd59b
# ╠═9ad5607c-cd7b-51b4-8e9f-ba96d0d5df77
# ╠═6b233318-81de-5f08-951e-13c7aac0e8c8
# ╠═53506e44-4a08-5b5b-a9ad-992b50da73fb
# ╟─82ffcbd6-3031-51a0-9c9c-aa613a716f65
# ╟─091bb69e-0be2-595d-811d-c39a8b694367
# ╠═aff4d852-47f9-5702-ac56-1d5dd4aae095
# ╟─cf65117b-d85e-52c2-bbb3-9d1442e4e5e5
# ╠═5b946d64-5cd6-581d-843f-1fa6ff1df570
# ╟─606e4fb6-93ea-56a6-a989-e9386b055ae7
# ╠═82517cff-ceed-53d9-8ae7-1185d71b9661
# ╟─f7897911-4060-5441-be04-2fad08dc1d3a
# ╟─55fb051c-c820-5d49-9e68-bb72b9ef6343
# ╠═59773261-0741-5013-a24a-2aee2acdae5b
# ╠═48fc919d-fd39-5084-894f-19e40e339f5d
# ╠═26e388bb-c811-566c-bc35-110e9c455f5a
# ╠═aff4c979-44dc-5529-9a4d-6b47e3c15d41
# ╠═f6b7008f-e958-5947-bb85-112750add771
# ╠═0ba1086b-23fa-569f-93f1-7c03b60713d8
# ╠═f2acb9e8-8946-5e85-ac0e-d8f92d4588ce
# ╟─d1bc8aa4-f486-5c85-b485-7e674b2ccd36
# ╠═c1ae22ba-cc4a-567e-a785-18cfb48c883b
# ╟─dd6f2df6-d15d-5e86-a109-de8d2b5f4b4b
# ╠═56c4d2cd-c0d7-5c56-b722-309d6d97a74c
# ╟─89386474-740b-5308-bea9-80331cfa0f4d
# ╟─2a595dab-6b35-574f-86f8-41e990349b4e
# ╠═f18ae9bb-5b8b-5e2a-9a56-741b16ecbf8c
# ╟─76880309-4721-59b9-9461-3a4c434f932f
