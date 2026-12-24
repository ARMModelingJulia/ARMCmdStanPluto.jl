### A Pluto.jl notebook ###
# v0.19.38

using Markdown
using InteractiveUtils

# ╔═╡ 2871cb60-b1e4-527a-b010-df8319fd4998
md"## 16-Multilevel modeling in Stan and Julia: the basics."

# ╔═╡ 3567c0e4-1e2d-502e-b13c-1a3967e8c8b8
md" ###### Widen the cells."

# ╔═╡ 77bd8d02-4917-5e00-98e3-7dd375cdeac2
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

# ╔═╡ 6f1d0989-3591-5a6b-81be-18f9d1d109b5
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ 322a3091-5080-515b-8197-1c125ad8e6e4
using Pkg

# ╔═╡ b7934d7f-ce61-549b-bc91-a1a8cce0d111
Pkg.activate(expanduser("~/.julia/dev/ARMCmdStanPluto"))

# ╔═╡ fd6a94f9-a744-52a7-a42e-b6b5ef9d8f4e
begin
    # Specific to this notebook
    using GLM
    using MixedModels

    # Graphics related
    using CairoMakie

    # Include basic packages
    using ARMCmdStanPlutoSupport
end

# ╔═╡ 897b6ff0-65a8-5c1f-ae61-e1a5d90351df
md"""
This notebook follows the R scripts `16.3_Fitting & understanding a varying-intercept mlm using R and Bugs.R` to `16.10_Open-ended modeling in Bugs.R`, with Stan programs in place of the Bugs models. There are no R scripts for sections 16.1 and 16.2.

The Bugs models have very wide priors: `dnorm(0, .0001)` for the coefficients and `dunif(0, 100)` for the standard deviations. The Stan programs have flat priors on the same parameters.
"""

# ╔═╡ a18c7e4b-0315-5df2-8966-35e531902f35
md"### 16.3 Fitting and understanding a varying-intercept multilevel model."

# ╔═╡ 0dc9c8fe-910b-5df2-9013-4ab040f964c7
md"The radon measurements of 919 houses in the 85 counties of Minnesota, prepared as in chapter 12."

# ╔═╡ e04ad365-ce5a-56c4-87fd-42dcabfb7a43
houses, counties = minnesota_radon();

# ╔═╡ 6f007607-4603-57fe-b77e-73135eceec1d
first(houses, 5)

# ╔═╡ 356f8e3c-5c7a-5fd5-9957-c037615ac124
first(counties, 5)

# ╔═╡ 8f3c4a40-e6f4-5069-9423-c6984277c761
md" ##### Classical regressions: complete pooling, and no pooling with an indicator for each county. In the second one the first coefficient is the slope."

# ╔═╡ 9e017675-7efb-5053-8ed7-2c8684556b43
pooled_lm = lm(@formula(log_radon ~ floor), houses)

# ╔═╡ a8a39858-9f6d-5eee-a59d-3bd68ad42197
unpooled_lm = lm(Float64.([houses.floor houses.county .== (1:85)']), houses.log_radon);

# ╔═╡ 9f06f243-c574-5542-bc52-945af7333abb
(slope=round(coef(unpooled_lm)[1]; digits=3), se=round(stderror(unpooled_lm)[1]; digits=3))

# ╔═╡ 53732ddb-01ec-52c5-bae0-83eebfc173b1
md" ##### The varying-intercept model with MixedModels.jl."

# ╔═╡ eec7387c-c96b-5a92-a309-2adecf1b4e3c
radon_1_mm = fit(MixedModel, @formula(log_radon ~ floor + (1 | county)), houses; REML=true)

# ╔═╡ f35882f9-1e96-504c-9f59-3a3b27d5c8a5
md" ##### The same model in Stan (`radon.1.bug`)."

# ╔═╡ 8dead978-5a33-527e-897d-3289c2990db0
radon_1_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of counties
	array[N] int<lower=1, upper=J> county;
	vector[N] x;                             // floor
	vector[N] y;
}
parameters {
	vector[J] a;
	real b;
	real mu_a;
	real<lower=0> sigma_a;
	real<lower=0> sigma_y;
}
model {
	a ~ normal(mu_a, sigma_a);
	y ~ normal(a[county] + b * x, sigma_y);
}";

# ╔═╡ d46a46f1-1b8d-5ea3-929c-c8bb019d6236
radon_1_sm = StanModel("radon_1", radon_1_stan);

# ╔═╡ 9870caa8-817f-5978-a846-121b7ff695a8
radon_data = (N=nrow(houses), J=nrow(counties), county=houses.county, x=houses.floor, u=counties.log_uranium, y=houses.log_radon);

# ╔═╡ ed37a90e-805d-5b90-9ddc-4d934f05da1f
md"With 20 iterations, half of them warmup, the chains have not converged: R_hat is far above 1. A run like this is only a quick check that the program works."

# ╔═╡ 18b17a75-eb93-5745-b74d-fdeeee224c50
let
	quick = stan(radon_1_sm, Sample(; num_warmup=10, num_samples=10); data=radon_data)
	fit_summary(quick, [:b, :mu_a, :sigma_a, :sigma_y])[:, ["name", "Mean", "R_hat"]]
end

# ╔═╡ 21931d39-6c08-5f08-8d13-abd6edb4fada
begin
	fit_1 = stan(radon_1_sm, Sample(); data=radon_data)
	post_1 = posterior_df(fit_1)
	fit_summary(fit_1, [:b, :mu_a, :sigma_a, :sigma_y])
end

# ╔═╡ 5a8dc3b8-855a-5f0d-a8e0-01cf10a4bb09
compare_estimates(radon_1_mm, post_1, [:mu_a, :b])

# ╔═╡ 487c21ac-d677-572a-a47b-971ef63bc7f1
a_1 = Matrix(post_1[:, ["a.$j" for j in 1:85]]);   # a row per draw, a column per county

# ╔═╡ f3d952dc-fdf9-5c0d-992b-4aa0e5324668
md" ###### The county intercepts with 50% and 95% intervals, in the order of the counties."

# ╔═╡ 25f7749d-2f08-5832-b796-3c8011fae516
let
	f = Figure(; size=(1100, 400))
	ax = Axis(f[1, 1]; xlabel="County", ylabel="Intercept")
	q(p) = [quantile(a, p) for a in eachcol(a_1)]
	rangebars!(ax, 1:85, q(0.025), q(0.975); color=:gray)
	rangebars!(ax, 1:85, q(0.25), q(0.75); color=:black, linewidth=3)
	scatter!(ax, 1:85, q(0.5); color=:darkred, markersize=6)
	f
end

# ╔═╡ a123fe24-3e6e-5dd5-85ec-de770223df2f
md" ###### Figure 12.4 again, now with the posterior medians: complete pooling (dashed), no pooling (gray) and the multilevel model (red)."

# ╔═╡ ac1554f5-c703-5657-af43-c3aaa98c464d
let
	f = Figure(; size=default_figure_resolution)
	x = [-0.1, 1.1]
	selected = [36, 1, 35, 21, 14, 71, 61, 70]
	y_limits = extrema(houses.log_radon[in.(houses.county, Ref(selected))]) .+ (-0.2, 0.2)
	for (i, j) in enumerate(selected)
		ax = Axis(f[fldmod1(i, 4)...]; title=counties.name[j], xlabel="floor", ylabel="log radon level", limits=(x..., y_limits...))
		d = houses[houses.county .== j, :]
		scatter!(ax, jitter.(d.floor, 0.05), d.log_radon; color=:black, markersize=6)
		lines!(ax, x, coef(pooled_lm)[1] .+ coef(pooled_lm)[2] .* x; color=:gray, linestyle=:dash)
		lines!(ax, x, coef(unpooled_lm)[j + 1] .+ coef(unpooled_lm)[1] .* x; color=:gray)
		lines!(ax, x, median(a_1[:, j]) .+ median(post_1.b) .* x; color=:darkred, linewidth=2)
	end
	f
end

# ╔═╡ 8931f292-d759-5e64-b26e-29f99ea9679d
md" ###### Figure 12.3b again: the county intercepts against the number of houses. The line is the intercept with complete pooling."

# ╔═╡ d36ba4f4-70f2-5bd3-9bc7-666e323b6759
let
	f = Figure(; size=(800, 450))
	ax = Axis(f[1, 1]; xscale=log10, xlabel="Sample size in county", ylabel="Intercept (multilevel model)", xticks=[1, 3, 10, 30, 100])
	n = counties.n .* exp.(rand(Uniform(-0.1, 0.1), 85))
	a_median, a_sd = median.(eachcol(a_1)), std.(eachcol(a_1))
	rangebars!(ax, n, a_median .- a_sd, a_median .+ a_sd; color=:gray)
	scatter!(ax, n, a_median; color=:black, markersize=7)
	hlines!(ax, coef(pooled_lm)[1]; color=:darkred)
	f
end

# ╔═╡ 86751ee2-60cb-5b44-8e0b-aee2d550c24c
md"### 16.4 Step by step through a Stan model, as called from Julia."

# ╔═╡ 264e8522-9e28-5ea3-88c7-8a4ca33e3348
md" ###### Figure 16.2. The first 200 iterations of `mu_a` in four chains, with the warmup."

# ╔═╡ 77594a2c-6f77-509c-9c27-5bb23e8291f9
let
	start = stan(radon_1_sm, Sample(; num_warmup=200, num_samples=300, save_warmup=true); data=radon_data)
	mu_a = reshape(stan_variable(start, :mu_a; warmup=true), :, 4)       # a column per chain
	f = Figure(; size=(900, 350))
	ax = Axis(f[1, 1]; xlabel="Iteration", ylabel="mu_a")
	for (chain, color) in enumerate([:black, :darkred, :darkblue, :darkorange])
		lines!(ax, 1:200, mu_a[1:200, chain]; color, linewidth=1)
	end
	f
end

# ╔═╡ ee3eaca3-308f-54e2-ae4a-2000544b46b1
md" ##### Accessing the simulations: a 90% interval for the slope, and the probability that the average radon level is higher in county 36 (Lac Qui Parle) than in county 26 (Hennepin)."

# ╔═╡ 2540e274-2c0e-533b-b4eb-366f5fd1462c
round.(quantile(post_1.b, [0.05, 0.95]); digits=2)

# ╔═╡ 739ee989-a3e6-5a50-8eb7-24832551e662
mean(a_1[:, 36] .> a_1[:, 26])

# ╔═╡ 4adca882-fcf5-5caf-a2f6-c935df20a298
md" ##### Fitted values and residuals."

# ╔═╡ 02d3ac45-5612-56e1-be39-0057e64c8ee4
let
	y_hat = median.(eachcol(a_1))[houses.county] .+ median(post_1.b) .* houses.floor
	f = Figure(; size=(700, 400))
	ax = Axis(f[1, 1]; xlabel="Fitted value", ylabel="Residual")
	hlines!(ax, 0; color=:gray)
	scatter!(ax, y_hat, houses.log_radon .- y_hat; color=:black, markersize=4)
	f
end

# ╔═╡ 6a1dff96-609a-5145-a349-29666775bb4e
md" ##### Numeric calculations: the difference in radon level between a random house without basement in Lac Qui Parle and one in Hennepin county."

# ╔═╡ 6adb8e9a-6cf6-5807-8105-ec7d6deb4603
radon_difference = let
	Random.seed!(164)
	radon(j) = exp.(rand.(Normal.(a_1[:, j] .+ post_1.b, post_1.sigma_y)))
	radon(36) .- radon(26)
end;

# ╔═╡ 18550089-d6c4-5e4a-81a4-34755c82b370
(mean=round(mean(radon_difference); digits=1), sd=round(std(radon_difference); digits=1))

# ╔═╡ 4fc3587c-0787-59a5-8686-8b07080960ed
md"### 16.5 Adding individual- and group-level predictors."

# ╔═╡ 41dc430e-7e43-5288-8099-4e6e975f5bbd
md" ##### Complete pooling and no pooling in Stan."

# ╔═╡ c98e6da1-78d4-5e72-8cb5-4b4b769fc848
pooled_stan = "
data {
	int<lower=1> N;
	vector[N] x;
	vector[N] y;
}
parameters {
	real a;
	real b;
	real<lower=0> sigma_y;
}
model {
	y ~ normal(a + b * x, sigma_y);
}";

# ╔═╡ 8349bbb5-e7e4-5d64-a813-7bd1f6a46f31
pooled_sm = StanModel("pooled", pooled_stan);

# ╔═╡ d4df7fb8-b33b-5b85-893d-25c1bef7bbbf
begin
	fit_pooled = stan(pooled_sm, Sample(); data=(N=radon_data.N, x=radon_data.x, y=radon_data.y))
	compare_estimates(pooled_lm, posterior_df(fit_pooled), [:a, :b])
end

# ╔═╡ bda2a8df-0581-5648-95e3-d10a6533a3a1
unpooled_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;
	array[N] int<lower=1, upper=J> county;
	vector[N] x;
	vector[N] y;
}
parameters {
	vector[J] a;                             // flat priors: no pooling
	real b;
	real<lower=0> sigma_y;
}
model {
	y ~ normal(a[county] + b * x, sigma_y);
}";

# ╔═╡ ae9ac6f0-d9d9-5a16-8595-2a0160addfe5
unpooled_sm = StanModel("unpooled", unpooled_stan);

# ╔═╡ b198bef6-0d52-5154-a376-740828555b4a
begin
	fit_unpooled = stan(unpooled_sm, Sample(); data=radon_data)
	post_unpooled = posterior_df(fit_unpooled)
	DataFrame(coefficient=["slope", counties.name[1:4]...], estimate=round.(coef(unpooled_lm)[1:5]; digits=3), se=round.(stderror(unpooled_lm)[1:5]; digits=3),
		stan_mean=[round(mean(post_unpooled[!, p]); digits=3) for p in ["b", "a.1", "a.2", "a.3", "a.4"]],
		stan_sd=[round(std(post_unpooled[!, p]); digits=3) for p in ["b", "a.1", "a.2", "a.3", "a.4"]])
end

# ╔═╡ 85ab40ab-943c-535f-9cb6-bbcbc6adfb57
md" ##### Classical regression with multiple predictors, in matrix notation. The script does not define `winter`. Here it is 1 for measurements that started in December, January or February."

# ╔═╡ cb8907c5-f132-53d9-abdf-a5a464a66840
houses.winter = Int.(in.(houses.month, Ref((12, 1, 2))));

# ╔═╡ 9a87bee9-979d-5474-9fe8-b9143b1134d6
winter_lm = lm(@formula(log_radon ~ floor * winter), houses)

# ╔═╡ 7d4f6c3d-8061-528b-b83c-87054fcd9cb4
matrix_stan = "
data {
	int<lower=1> N;
	int<lower=1> K;                          // number of columns, with the constant
	matrix[N, K] X;
	vector[N] y;
}
parameters {
	vector[K] b;
	real<lower=0> sigma_y;
}
model {
	y ~ normal(X * b, sigma_y);
}";

# ╔═╡ e72c64f3-b9c2-5e08-8f3f-adb9d1662426
matrix_sm = StanModel("matrix", matrix_stan);

# ╔═╡ cee8ed09-fae4-51be-baf9-2ed1d119366c
begin
	fit_winter = stan(matrix_sm, Sample(); data=(N=nrow(houses), K=4, X=modelmatrix(winter_lm), y=houses.log_radon))
	compare_estimates(winter_lm, posterior_df(fit_winter), ["b.$k" for k in 1:4])
end

# ╔═╡ f0817b84-cc2d-502d-984b-816232e9bd72
md" ##### Multilevel model with a group-level predictor, the uranium level of the county (`radon.2.bug`). The county intercepts are `a[j] ~ normal(g_0 + g_1 * u[j], sigma_a)`. The program writes them as `g_0 + g_1 * u[j] + sigma_a * eta[j]`, with standard normal `eta[j]`. That is the same model, but it samples much better because `sigma_a` is small. In 12 runs, the direct form had R_hat values up to 1.1, and this form none above 1.01. There are no explicit priors on the other parameters, so they have flat priors."

# ╔═╡ 8876aa20-6463-5fc4-babe-b7bfe66a023f
houses.log_uranium = counties.log_uranium[houses.county];

# ╔═╡ c9aa6024-db59-576d-9e84-939f177e6fdd
radon_2_mm = fit(MixedModel, @formula(log_radon ~ floor + log_uranium + (1 | county)), houses; REML=true)

# ╔═╡ 69313c7e-c11c-5ddf-8b82-c5baee3a41d6
radon_2_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of counties
	array[N] int<lower=1, upper=J> county;
	vector[N] x;                             // floor
	vector[J] u;                             // log uranium of the counties
	vector[N] y;
}
parameters {
	real b;
	real g_0;
	real g_1;
	real<lower=0> sigma_a;
	real<lower=0> sigma_y;
	vector[J] eta;                           // standardized county errors
}
transformed parameters {
	vector[J] a = g_0 + g_1 * u + sigma_a * eta;
}
model {
	eta ~ std_normal();                      // so a ~ normal(g_0 + g_1 * u, sigma_a)
	y ~ normal(a[county] + b * x, sigma_y);
}
generated quantities {
	// Section 16.6: new houses without basement, in county 26 and in a new county with average uranium
	real y_tilde_26 = normal_rng(a[26] + b, sigma_y);
	real a_tilde = normal_rng(g_0 + g_1 * mean(u), sigma_a);
	real y_tilde_new = normal_rng(a_tilde + b, sigma_y);
}";

# ╔═╡ bd521d45-2a86-55db-a622-1d9615799814
radon_2_sm = StanModel("radon_2", radon_2_stan);

# ╔═╡ ac71cc33-2cf8-5c0b-bbb0-f94e28c06f2c
begin
	fit_2 = stan(radon_2_sm, Sample(); data=radon_data)
	post_2 = posterior_df(fit_2)
	compare_estimates(radon_2_mm, post_2, [:g_0, :b, :g_1])
end

# ╔═╡ 33c407f4-448f-5f58-8e1d-9e3471066580
model_summary(post_2, [:b, :g_0, :g_1, :sigma_a, :sigma_y])

# ╔═╡ fc7831e3-fa5b-5cd1-8368-d3d56cbb7cc6
md"### 16.6 Predictions for new observations and new groups."

# ╔═╡ be2cb8e7-efb6-5367-a8cb-c5083eefb35c
md"In Bugs, a prediction is a missing value that is added to the data. In Stan, it goes in the `generated quantities` block, as above in `radon_2_stan`. These are 50% intervals of the radon level of a new house without basement in Hennepin county, and in a new county:"

# ╔═╡ 01994642-cb66-5295-8128-b13e54684cfb
(hennepin=round.(quantile(exp.(post_2.y_tilde_26), [0.25, 0.75]); digits=1),
	new_county=round.(quantile(exp.(post_2.y_tilde_new), [0.25, 0.75]); digits=1))

# ╔═╡ d643ad98-010a-5207-826a-c808834646de
md" ##### The same predictions in Julia, from the posterior draws:"

# ╔═╡ af2e74e4-c095-5725-872f-8f679be46a3f
let
	Random.seed!(166)
	hennepin = rand.(Normal.(post_2[!, "a.26"] .+ post_2.b, post_2.sigma_y))
	a_tilde = rand.(Normal.(post_2.g_0 .+ post_2.g_1 .* mean(counties.log_uranium), post_2.sigma_a))
	new_county = rand.(Normal.(a_tilde .+ post_2.b, post_2.sigma_y))
	(hennepin=round.(quantile(exp.(hennepin), [0.25, 0.75]); digits=1), new_county=round.(quantile(exp.(new_county), [0.25, 0.75]); digits=1))
end

# ╔═╡ 14ec1f38-0a6a-56fe-8d2c-cf74c57b9f81
md"### 16.7 Fake-data simulation."

# ╔═╡ e8194378-d7e0-5ed1-94e6-4246665f6283
md"Take the posterior medians as the true parameters, simulate new county intercepts and new data, fit the model to them, and compare."

# ╔═╡ 1606994d-f66d-5d2a-b7e3-2690ae1bf82d
begin
	Random.seed!(167)
	true_values = (b=median(post_2.b), g_0=median(post_2.g_0), g_1=median(post_2.g_1), sigma_a=median(post_2.sigma_a), sigma_y=median(post_2.sigma_y))
	a_true = rand.(Normal.(true_values.g_0 .+ true_values.g_1 .* counties.log_uranium, true_values.sigma_a))
	y_fake = rand.(Normal.(a_true[houses.county] .+ true_values.b .* houses.floor, true_values.sigma_y))
end;

# ╔═╡ 99e6f6fe-0700-52af-807e-4ba1c10e8d81
begin
	fit_fake = stan(radon_2_sm, Sample(); data=merge(radon_data, (; y=y_fake)))
	post_fake = posterior_df(fit_fake)
	insertcols(model_summary(post_fake, collect(keys(true_values))), 2, :true_value => round.(collect(true_values); digits=3))
end

# ╔═╡ f8223ea0-31f2-502e-95b2-72d9f724f453
md" ##### The share of the 85 county intercepts that are inside their 50% interval. The script compares each `a.true[j]` with the quantiles of all intercepts together; this uses the quantiles of `a[j]`."

# ╔═╡ 6693d336-27ea-51a5-a8d1-befa31270b58
mean(1:85) do j
	low, high = quantile(post_fake[!, "a.$j"], [0.25, 0.75])
	low < a_true[j] < high
end

# ╔═╡ 132810f7-d16a-54ae-afcf-cf2f66014dee
md"### 16.8 The principles of modeling in Stan."

# ╔═╡ 56b0cf09-05f4-555d-9bf7-540cf9dbc7ae
md"A parameter can also be given as data. Here `sigma_y` and `sigma_a` are known, 0.7 and 0.4 as in the script. The only change in the program is that their declarations move from `parameters` to `data`."

# ╔═╡ e9dfdba9-4038-5618-b35a-3e4895297a89
radon_3_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;
	array[N] int<lower=1, upper=J> county;
	vector[N] x;
	vector[J] u;
	vector[N] y;
	real<lower=0> sigma_a;
	real<lower=0> sigma_y;
}
parameters {
	real b;
	real g_0;
	real g_1;
	vector[J] a;
}
model {
	a ~ normal(g_0 + g_1 * u, sigma_a);
	y ~ normal(a[county] + b * x, sigma_y);
}";

# ╔═╡ 4fc541cb-14cd-5287-81b0-fb9951f2f173
radon_3_sm = StanModel("radon_3", radon_3_stan);

# ╔═╡ 54748d91-e70a-59de-9ba3-3f85b377e7dc
begin
	fit_3 = stan(radon_3_sm, Sample(); data=merge(radon_data, (sigma_a=0.4, sigma_y=0.7)))
	model_summary(posterior_df(fit_3), [:b, :g_0, :g_1])
end

# ╔═╡ 38ff3b8d-05e8-59b2-87b4-998834a07e3a
md"### 16.9 Practical issues of implementation."

# ╔═╡ d9c41252-1a8d-5ef0-83db-a7b45cac90ed
md"The Bugs code of this section changes one part of the model at a time. The script has no data for it, so this shows three of the changes with the radon data: other variances for some of the units, a variance for each group with a distribution of its own, and t distributed errors.

Transformed predictors such as `x.sq <- x^2` can be computed in Julia and passed as data, or written in the Stan model: `y ~ normal(a[school] + b[1] * x + b[2] * square(x), sigma_y)`. Nonlinear functions of parameters are allowed too: `y ~ normal(a[school] + b * exp(-g * x), sigma_y)`."

# ╔═╡ 92687887-a1b8-5a42-b310-6602bc09071b
md" ##### Different variances for measurements in the basement and on the first floor."

# ╔═╡ 5e4c949a-ce7a-5115-b8c5-838d7c3c8197
floor_sd_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of counties
	array[N] int<lower=1, upper=J> county;
	vector[N] x;                             // floor
	vector[J] u;                             // log uranium of the counties
	vector[N] y;
}
parameters {
	real b;
	real g_0;
	real g_1;
	real<lower=0> sigma_a;
	vector<lower=0>[2] sigma_y;              // basement, first floor
	vector[J] eta;                           // standardized county errors
}
transformed parameters {
	vector[J] a = g_0 + g_1 * u + sigma_a * eta;
}
model {
	eta ~ std_normal();                      // so a ~ normal(g_0 + g_1 * u, sigma_a)
	for (i in 1:N) y[i] ~ normal(a[county[i]] + b * x[i], sigma_y[x[i] == 1 ? 2 : 1]);
}";

# ╔═╡ eece2d19-adc3-52c5-8185-a6ed1ec1dd0d
floor_sd_sm = StanModel("floor_sd", floor_sd_stan);

# ╔═╡ ad0cbe1f-16fa-5f58-9392-ebc802c5c4d0
begin
	fit_floor_sd = stan(floor_sd_sm, Sample(); data=radon_data)
	model_summary(posterior_df(fit_floor_sd), ["b", "sigma_a", "sigma_y.1", "sigma_y.2"])
end

# ╔═╡ 14d3b82a-a11d-5e8b-aa53-1b5fee533938
md" ##### A variance for each county, with a lognormal distribution."

# ╔═╡ 88b3bf40-fae8-5430-8a49-56dd4c7b859b
county_sd_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of counties
	array[N] int<lower=1, upper=J> county;
	vector[N] x;                             // floor
	vector[J] u;                             // log uranium of the counties
	vector[N] y;
}
parameters {
	real b;
	real g_0;
	real g_1;
	real<lower=0> sigma_a;
	real mu_log_sigma;
	real<lower=0> sigma_log_sigma;
	vector[J] eta_sigma;
	vector[J] eta;                           // standardized county errors
}
transformed parameters {
	vector[J] a = g_0 + g_1 * u + sigma_a * eta;
	vector[J] sigma_y = exp(mu_log_sigma + sigma_log_sigma * eta_sigma);
}
model {
	eta ~ std_normal();                      // so a ~ normal(g_0 + g_1 * u, sigma_a)
	eta_sigma ~ std_normal();
	y ~ normal(a[county] + b * x, sigma_y[county]);
}";

# ╔═╡ 02e977b9-c499-53a9-be6d-fb5a4e1b2ddf
county_sd_sm = StanModel("county_sd", county_sd_stan);

# ╔═╡ dbb8023a-64ae-5a0f-b616-7b08f787a93a
begin
	fit_county_sd = stan(county_sd_sm, Sample(); data=radon_data)
	post_county_sd = posterior_df(fit_county_sd)
	model_summary(post_county_sd, [:b, :sigma_a, :mu_log_sigma, :sigma_log_sigma])
end

# ╔═╡ d061b154-ba93-572f-bf0d-0b1442cf3b46
md" ###### The standard deviation of the log radon level within each county, with 50% intervals, against the number of houses."

# ╔═╡ ad16f529-6f9b-5021-81f9-43827192e370
let
	sigma = [post_county_sd[!, "sigma_y.$j"] for j in 1:85]
	f = Figure(; size=(800, 400))
	ax = Axis(f[1, 1]; xscale=log10, xlabel="Sample size in county", ylabel="Standard deviation within the county", xticks=[1, 3, 10, 30, 100])
	n = counties.n .* exp.(rand(Uniform(-0.1, 0.1), 85))
	rangebars!(ax, n, quantile.(sigma, 0.25), quantile.(sigma, 0.75); color=:gray)
	scatter!(ax, n, median.(sigma); color=:black, markersize=7)
	f
end

# ╔═╡ fcb25e61-0681-5cee-a96c-42d7483e7fb7
md" ##### Errors with a t distribution. Its degrees of freedom are `1 / nu_inv`, and `nu_inv` has a uniform prior between 0 (normal distribution) and 0.5."

# ╔═╡ ed8df7e8-1214-5608-9577-9a488833fcf9
t_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of counties
	array[N] int<lower=1, upper=J> county;
	vector[N] x;                             // floor
	vector[J] u;                             // log uranium of the counties
	vector[N] y;
}
parameters {
	real b;
	real g_0;
	real g_1;
	real<lower=0> sigma_a;
	real<lower=0> sigma_y;
	real<lower=0, upper=0.5> nu_inv;
	vector[J] eta;                           // standardized county errors
}
transformed parameters {
	vector[J] a = g_0 + g_1 * u + sigma_a * eta;
}
model {
	eta ~ std_normal();                      // so a ~ normal(g_0 + g_1 * u, sigma_a)
	y ~ student_t(1 / nu_inv, a[county] + b * x, sigma_y);
}";

# ╔═╡ 03cb7238-08de-569b-b423-bf4dd30f1e49
t_sm = StanModel("t_errors", t_stan);

# ╔═╡ d01a2ffb-a676-50cf-8558-0a9b5363fcbb
begin
	fit_t = stan(t_sm, Sample(); data=radon_data)
	post_t = posterior_df(fit_t)
	post_t.nu = 1 ./ post_t.nu_inv
	model_summary(post_t, [:b, :sigma_a, :sigma_y, :nu])
end

# ╔═╡ d2f0593e-adb4-5d4a-aea2-0768ed5934fd
md"### 16.10 Open-ended modeling in Stan."

# ╔═╡ d0f2fadb-dd6d-5b1b-9b4f-a7beaf88cf56
md"Bugs needs starting values from a function `inits`. Stan draws them between -2 and 2 on the unconstrained scale, which is usually good enough. The keyword `init` of `stan` sets other ones, for example one set for each chain:"

# ╔═╡ 830a5069-0f97-5e02-9450-676556c08565
let
	Random.seed!(1610)
	init = [(a=randn(85), b=randn(), mu_a=randn(), sigma_a=rand(Uniform(0.1, 10)), sigma_y=rand(Uniform(0.1, 10))) for chain in 1:4]
	fit_init = stan(radon_1_sm, Sample(); data=radon_data, init)
	fit_summary(fit_init, [:b, :mu_a, :sigma_a, :sigma_y])[:, ["name", "Mean", "StdDev", "R_hat"]]
end

# ╔═╡ Cell order:
# ╟─2871cb60-b1e4-527a-b010-df8319fd4998
# ╟─3567c0e4-1e2d-502e-b13c-1a3967e8c8b8
# ╠═77bd8d02-4917-5e00-98e3-7dd375cdeac2
# ╟─6f1d0989-3591-5a6b-81be-18f9d1d109b5
# ╠═322a3091-5080-515b-8197-1c125ad8e6e4
# ╠═b7934d7f-ce61-549b-bc91-a1a8cce0d111
# ╠═fd6a94f9-a744-52a7-a42e-b6b5ef9d8f4e
# ╟─897b6ff0-65a8-5c1f-ae61-e1a5d90351df
# ╟─a18c7e4b-0315-5df2-8966-35e531902f35
# ╟─0dc9c8fe-910b-5df2-9013-4ab040f964c7
# ╠═e04ad365-ce5a-56c4-87fd-42dcabfb7a43
# ╠═6f007607-4603-57fe-b77e-73135eceec1d
# ╠═356f8e3c-5c7a-5fd5-9957-c037615ac124
# ╟─8f3c4a40-e6f4-5069-9423-c6984277c761
# ╠═9e017675-7efb-5053-8ed7-2c8684556b43
# ╠═a8a39858-9f6d-5eee-a59d-3bd68ad42197
# ╠═9f06f243-c574-5542-bc52-945af7333abb
# ╟─53732ddb-01ec-52c5-bae0-83eebfc173b1
# ╠═eec7387c-c96b-5a92-a309-2adecf1b4e3c
# ╟─f35882f9-1e96-504c-9f59-3a3b27d5c8a5
# ╠═8dead978-5a33-527e-897d-3289c2990db0
# ╠═d46a46f1-1b8d-5ea3-929c-c8bb019d6236
# ╠═9870caa8-817f-5978-a846-121b7ff695a8
# ╟─ed37a90e-805d-5b90-9ddc-4d934f05da1f
# ╠═18b17a75-eb93-5745-b74d-fdeeee224c50
# ╠═21931d39-6c08-5f08-8d13-abd6edb4fada
# ╠═5a8dc3b8-855a-5f0d-a8e0-01cf10a4bb09
# ╠═487c21ac-d677-572a-a47b-971ef63bc7f1
# ╟─f3d952dc-fdf9-5c0d-992b-4aa0e5324668
# ╠═25f7749d-2f08-5832-b796-3c8011fae516
# ╟─a123fe24-3e6e-5dd5-85ec-de770223df2f
# ╠═ac1554f5-c703-5657-af43-c3aaa98c464d
# ╟─8931f292-d759-5e64-b26e-29f99ea9679d
# ╠═d36ba4f4-70f2-5bd3-9bc7-666e323b6759
# ╟─86751ee2-60cb-5b44-8e0b-aee2d550c24c
# ╟─264e8522-9e28-5ea3-88c7-8a4ca33e3348
# ╠═77594a2c-6f77-509c-9c27-5bb23e8291f9
# ╟─ee3eaca3-308f-54e2-ae4a-2000544b46b1
# ╠═2540e274-2c0e-533b-b4eb-366f5fd1462c
# ╠═739ee989-a3e6-5a50-8eb7-24832551e662
# ╟─4adca882-fcf5-5caf-a2f6-c935df20a298
# ╠═02d3ac45-5612-56e1-be39-0057e64c8ee4
# ╟─6a1dff96-609a-5145-a349-29666775bb4e
# ╠═6adb8e9a-6cf6-5807-8105-ec7d6deb4603
# ╠═18550089-d6c4-5e4a-81a4-34755c82b370
# ╟─4fc3587c-0787-59a5-8686-8b07080960ed
# ╟─41dc430e-7e43-5288-8099-4e6e975f5bbd
# ╠═c98e6da1-78d4-5e72-8cb5-4b4b769fc848
# ╠═8349bbb5-e7e4-5d64-a813-7bd1f6a46f31
# ╠═d4df7fb8-b33b-5b85-893d-25c1bef7bbbf
# ╠═bda2a8df-0581-5648-95e3-d10a6533a3a1
# ╠═ae9ac6f0-d9d9-5a16-8595-2a0160addfe5
# ╠═b198bef6-0d52-5154-a376-740828555b4a
# ╟─85ab40ab-943c-535f-9cb6-bbcbc6adfb57
# ╠═cb8907c5-f132-53d9-abdf-a5a464a66840
# ╠═9a87bee9-979d-5474-9fe8-b9143b1134d6
# ╠═7d4f6c3d-8061-528b-b83c-87054fcd9cb4
# ╠═e72c64f3-b9c2-5e08-8f3f-adb9d1662426
# ╠═cee8ed09-fae4-51be-baf9-2ed1d119366c
# ╟─f0817b84-cc2d-502d-984b-816232e9bd72
# ╠═8876aa20-6463-5fc4-babe-b7bfe66a023f
# ╠═c9aa6024-db59-576d-9e84-939f177e6fdd
# ╠═69313c7e-c11c-5ddf-8b82-c5baee3a41d6
# ╠═bd521d45-2a86-55db-a622-1d9615799814
# ╠═ac71cc33-2cf8-5c0b-bbb0-f94e28c06f2c
# ╠═33c407f4-448f-5f58-8e1d-9e3471066580
# ╟─fc7831e3-fa5b-5cd1-8368-d3d56cbb7cc6
# ╟─be2cb8e7-efb6-5367-a8cb-c5083eefb35c
# ╠═01994642-cb66-5295-8128-b13e54684cfb
# ╟─d643ad98-010a-5207-826a-c808834646de
# ╠═af2e74e4-c095-5725-872f-8f679be46a3f
# ╟─14ec1f38-0a6a-56fe-8d2c-cf74c57b9f81
# ╟─e8194378-d7e0-5ed1-94e6-4246665f6283
# ╠═1606994d-f66d-5d2a-b7e3-2690ae1bf82d
# ╠═99e6f6fe-0700-52af-807e-4ba1c10e8d81
# ╟─f8223ea0-31f2-502e-95b2-72d9f724f453
# ╠═6693d336-27ea-51a5-a8d1-befa31270b58
# ╟─132810f7-d16a-54ae-afcf-cf2f66014dee
# ╟─56b0cf09-05f4-555d-9bf7-540cf9dbc7ae
# ╠═e9dfdba9-4038-5618-b35a-3e4895297a89
# ╠═4fc541cb-14cd-5287-81b0-fb9951f2f173
# ╠═54748d91-e70a-59de-9ba3-3f85b377e7dc
# ╟─38ff3b8d-05e8-59b2-87b4-998834a07e3a
# ╟─d9c41252-1a8d-5ef0-83db-a7b45cac90ed
# ╟─92687887-a1b8-5a42-b310-6602bc09071b
# ╠═5e4c949a-ce7a-5115-b8c5-838d7c3c8197
# ╠═eece2d19-adc3-52c5-8185-a6ed1ec1dd0d
# ╠═ad0cbe1f-16fa-5f58-9392-ebc802c5c4d0
# ╟─14d3b82a-a11d-5e8b-aa53-1b5fee533938
# ╠═88b3bf40-fae8-5430-8a49-56dd4c7b859b
# ╠═02e977b9-c499-53a9-be6d-fb5a4e1b2ddf
# ╠═dbb8023a-64ae-5a0f-b616-7b08f787a93a
# ╟─d061b154-ba93-572f-bf0d-0b1442cf3b46
# ╠═ad16f529-6f9b-5021-81f9-43827192e370
# ╟─fcb25e61-0681-5cee-a96c-42d7483e7fb7
# ╠═ed8df7e8-1214-5608-9577-9a488833fcf9
# ╠═03cb7238-08de-569b-b423-bf4dd30f1e49
# ╠═d01a2ffb-a676-50cf-8558-0a9b5363fcbb
# ╟─d2f0593e-adb4-5d4a-aea2-0768ed5934fd
# ╟─d0f2fadb-dd6d-5b1b-9b4f-a7beaf88cf56
# ╠═830a5069-0f97-5e02-9450-676556c08565
