### A Pluto.jl notebook ###
# v0.19.38

using Markdown
using InteractiveUtils

# ╔═╡ d3c796bb-35fa-5f4e-b4bb-50ec8103e472
md"## 19-Debugging and speeding convergence."

# ╔═╡ 86886031-557c-5f41-a5fd-d1f4a73591b2
md" ###### Widen the cells."

# ╔═╡ b15eefcc-3094-553a-9847-dbc14f2bc08e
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

# ╔═╡ 4d8afa2b-3195-5089-85d1-06d4e33d5c7e
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ cfc2f0f6-fb4f-584c-b96c-9c1460b9ecf0
using Pkg

# ╔═╡ a21b79ab-d6a4-5bd8-b461-dd5f08da495f
Pkg.activate(expanduser("~/.julia/dev/ARMCmdStanPluto"))

# ╔═╡ 03ad9c17-3307-5a85-9c2d-904779424759
begin
    # Specific to this notebook
    using GLM
    using MixedModels
    using Random

    # Graphics related
    using CairoMakie

    # Include basic packages
    using ARMCmdStanPlutoSupport
end

# ╔═╡ b1c06c80-ce1f-585d-9850-ce4532be122f
md"""
This notebook follows the R scripts and Bugs models of chapter 19. The book speeds up the Gibbs sampler of Bugs with centered predictors, redundant parameters and parameter expansion. Stan uses Hamiltonian Monte Carlo, for which some of these methods help and others don't. The tables below compare the different forms: `ess` is the smallest effective sample size of the parameters shown, and `ess_per_s` the same per second. The times depend on the computer.
"""

# ╔═╡ a6e57978-1eab-54b9-a9ff-c0dd6405f9be
# The smallest effective sample size and the largest R_hat of some parameters, and the number of divergent transitions
function compare_forms(fits, pars)
	rows = map(collect(fits)) do (form, fit)
		s = fit_summary(fit, pars)
		k = argmin(s.ESS_bulk)
		(; form, ess=round(Int, s.ESS_bulk[k]), ess_per_s=round(s[k, "ESS_bulk/s"]; digits=1), R_hat=round(maximum(s.R_hat); digits=3),
			divergent=sum(sampler_diagnostics(fit).divergent))
	end
	DataFrame(rows)
end

# ╔═╡ ddf3c809-8555-5f7e-85bd-8052be7dee70
md"### 19.2 General methods for reducing computational requirements."

# ╔═╡ 7ff84637-8a1e-590a-b222-ab5c93e4f8ad
md"A model can first be tried with a random subset of the data, such as a tenth of the respondents of the election poll of chapter 14. The estimates are less precise, but errors in the program show up quickly."

# ╔═╡ 16f2ae6e-b41a-5e4c-b192-6adac4d4ec43
begin
	polls = CSV.read(arm_datadir("election88", "polls_subset.csv"), DataFrame)
	polls = dropmissing(polls[:, [:bush, :state, :edu, :age, :female, :black]], :bush)
	Random.seed!(192)
	some_polls = polls[randperm(nrow(polls))[1:(nrow(polls) ÷ 10)], :]
	(all=nrow(polls), subset=nrow(some_polls))
end

# ╔═╡ 2725a3cf-a90f-5ea9-b43d-89af96249738
poll_lm = glm(@formula(bush ~ female + black), polls, Binomial())

# ╔═╡ d6ebc651-1d6c-5170-a5b6-36b4f8ea0551
some_poll_lm = glm(@formula(bush ~ female + black), some_polls, Binomial())

# ╔═╡ a1fe0ebc-f24b-5205-a578-3c9bc56f2221
md"### 19.3 Simple linear transformations."

# ╔═╡ 153a3d20-0e7c-5d62-9a9b-c175ca89c615
md"The script has only the two lines that center the predictors. As an example, this fits the regression of section 3.3, the test scores of children given the education and the IQ of their mothers and the interaction, with the predictors as they are and centered."

# ╔═╡ 8bae9776-7277-5ae0-82b1-02010701e9f3
kidiq = CSV.read(arm_datadir("KidIQ", "kidiq.csv"), DataFrame);

# ╔═╡ b1a5cfe9-b5b8-53c7-81fc-e69803d997ea
regression_stan = "
data {
	int<lower=1> N;
	vector[N] x1;
	vector[N] x2;
	vector[N] y;
}
parameters {
	real a;
	real b1;
	real b2;
	real b12;
	real<lower=0> sigma;
}
model {
	y ~ normal(a + b1 * x1 + b2 * x2 + b12 * x1 .* x2, sigma);
}";

# ╔═╡ 60862d6c-66f0-533f-8ecc-bbbf9e912d8d
regression_sm = StanModel("regression", regression_stan);

# ╔═╡ 0a5e2c11-faca-5fb7-b18a-fe2761929c82
begin
	x1, x2 = Float64.(kidiq.mom_hs), Float64.(kidiq.mom_iq)
	z1, z2 = x1 .- mean(x1), x2 .- mean(x2)
	fit_uncentered = stan(regression_sm, Sample(); data=(N=nrow(kidiq), x1, x2, y=kidiq.kid_score))
	fit_centered = stan(regression_sm, Sample(); data=(N=nrow(kidiq), x1=z1, x2=z2, y=kidiq.kid_score))
	compare_forms(["not centered" => fit_uncentered, "centered" => fit_centered], [:a, :b1, :b2, :b12, :sigma])
end

# ╔═╡ f6446af7-791f-5653-9440-81e1e7dd1d73
centered_lm = lm(@formula(kid_score ~ z1 * z2), DataFrame(; kid_score=Float64.(kidiq.kid_score), z1, z2))

# ╔═╡ a626f385-4f80-5b5a-b1b8-d047a2e4f6a1
compare_estimates(centered_lm, posterior_df(fit_centered), [:a, :b1, :b2, :b12])

# ╔═╡ 9da46f0d-74c7-54b2-9c7a-a0018de5e955
md"Centering makes the coefficients almost independent of each other, which helps every sampler. The interaction is the same in both forms."

# ╔═╡ 9867c34a-008b-580c-94f4-0a93906a659a
md"### 19.4 Redundant parameters and intentionally nonidentifiable models."

# ╔═╡ c621efdc-58f7-5ca8-8820-7acf489c9b7e
md" #### A simple nested model: radon."

# ╔═╡ 286eeca6-8723-53a4-8b7b-452472042231
houses, counties = minnesota_radon();

# ╔═╡ 0cff7cfa-17f8-557b-a5bb-89d7a6966363
radon_data = (N=nrow(houses), J=85, county=houses.county, y=houses.log_radon);

# ╔═╡ 76994763-ebac-5c59-9714-550e348acce0
md" ##### The first form: `eta[j]` has mean 0."

# ╔═╡ 41cf0b0d-bb84-5212-bcae-1343c214575c
nested_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;
	array[N] int<lower=1, upper=J> county;
	vector[N] y;
}
parameters {
	real mu;
	real<lower=0> sigma_y;
	real<lower=0> sigma_eta;
	vector[J] eta;
}
model {
	eta ~ normal(0, sigma_eta);
	y ~ normal(mu + eta[county], sigma_y);
}
generated quantities {
	real mu_adj = mu + mean(eta);
	vector[J] eta_adj = eta - mean(eta);
}";

# ╔═╡ 6d49b11f-40e7-5f96-ad8e-dc27aa79f502
nested_sm = StanModel("nested", nested_stan);

# ╔═╡ ff1a92ed-0c15-596d-b807-130e39a018f2
md" ##### The redundant form (`M4.bug`): `eta` has a mean `mu_eta` as well. Only the sum of `mu` and `mu_eta` is determined by the data. The priors `normal(0, 100)` for both, as in Bugs, are needed for a proper posterior distribution. `mu_adj` and `eta_adj` are well determined."

# ╔═╡ 14f212db-8e58-582f-943d-c8a090a37990
redundant_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;
	array[N] int<lower=1, upper=J> county;
	vector[N] y;
}
parameters {
	real mu;
	real mu_eta;
	real<lower=0> sigma_y;
	real<lower=0> sigma_eta;
	vector[J] eta;
}
model {
	mu ~ normal(0, 100);
	mu_eta ~ normal(0, 100);
	eta ~ normal(mu_eta, sigma_eta);
	y ~ normal(mu + eta[county], sigma_y);
}
generated quantities {
	real mu_adj = mu + mean(eta);
	vector[J] eta_adj = eta - mean(eta);
}";

# ╔═╡ dbbcd0c7-e659-5981-ab65-6110424ddf74
redundant_sm = StanModel("redundant", redundant_stan);

# ╔═╡ 83a86e78-3f29-58a2-b173-8242d0e5a992
md" ##### The form of the earlier chapters: standard normal `eta`, multiplied by `sigma_eta`."

# ╔═╡ e9ee7d42-148b-55ed-aeb1-b25813172e81
standard_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;
	array[N] int<lower=1, upper=J> county;
	vector[N] y;
}
parameters {
	real mu;
	real<lower=0> sigma_y;
	real<lower=0> sigma_eta;
	vector[J] eta_raw;
}
transformed parameters {
	vector[J] eta = sigma_eta * eta_raw;
}
model {
	eta_raw ~ std_normal();
	y ~ normal(mu + eta[county], sigma_y);
}
generated quantities {
	real mu_adj = mu + mean(eta);
	vector[J] eta_adj = eta - mean(eta);
}";

# ╔═╡ 64c2bf13-23a1-5be8-b703-626ef963a50a
standard_sm = StanModel("standard", standard_stan);

# ╔═╡ ffb4bf4f-f554-5ecb-9a93-fea8b0e19a39
begin
	fit_nested = stan(nested_sm, Sample(); data=radon_data)
	fit_redundant = stan(redundant_sm, Sample(); data=radon_data)
	fit_standard = stan(standard_sm, Sample(); data=radon_data)
	fit_summary(fit_redundant, [:mu, :mu_eta, :mu_adj, :sigma_y, :sigma_eta])
end

# ╔═╡ b9b95013-2600-554f-8e3e-14d1894255a7
compare_forms(["eta with mean 0" => fit_nested, "redundant mean" => fit_redundant, "standard normal eta" => fit_standard], [:mu_adj, :sigma_y, :sigma_eta, :eta_adj])

# ╔═╡ bf575d9d-b10f-5e3e-b0eb-900519e65acc
radon_mm = fit(MixedModel, @formula(log_radon ~ 1 + (1 | county)), houses; REML=true)

# ╔═╡ 28a6b52c-f483-5d46-986a-a953e4ca31c6
compare_estimates(radon_mm, posterior_df(fit_nested), [:mu])

# ╔═╡ 010533fc-e203-5387-a941-8d59303fa276
md"In Bugs, the redundant mean speeds up convergence. In Stan it slows the sampler down, because `mu` and `mu_eta` can be anywhere on a long, narrow ridge. The adjusted parameters are useful with every sampler: they are the parameters that the data determine well."

# ╔═╡ 53250829-6845-5b20-ab78-d39925959fcc
md" ###### `mu` and `mu_eta` in the redundant form, and `mu_adj`. The posterior distribution of `mu` has a standard deviation of about 70, so these draws cover only a small part of the ridge."

# ╔═╡ c3f43571-8534-539c-96ad-84a0c51c982c
let
	post = posterior_df(fit_redundant)
	f = Figure(; size=(900, 350))
	ax = Axis(f[1, 1]; xlabel="mu", ylabel="mu_eta")
	scatter!(ax, post.mu, post.mu_eta; color=(:black, 0.2), markersize=4)
	ax = Axis(f[1, 2]; xlabel="mu_adj")
	hist!(ax, post.mu_adj; bins=40, color=:lightgray, strokewidth=1)
	f
end

# ╔═╡ 6e6b3c26-65b4-5a61-b109-4eaad97b9faa
md" #### A non-nested model: flight simulator."

# ╔═╡ 1e27b75c-6c59-5a28-b22b-aeb7b1376c00
pilots = let
	df = dropmissing(CSV.read(arm_datadir("pilots", "pilots.csv"), DataFrame))
	df = combine(groupby(df, [:group, :scenario]), :recovered => mean => :y)
	df.treatment = [findfirst(==(g), unique(df.group)) for g in df.group]
	df.airport = [findfirst(==(s), unique(df.scenario)) for s in df.scenario]
	df
end;

# ╔═╡ aa178a8d-83a4-58d0-b2c8-28a367a9dec0
pilots_data = (N=nrow(pilots), J=5, K=8, treatment=pilots.treatment, airport=pilots.airport, y=pilots.y);

# ╔═╡ 12a40e13-54ff-5dd5-9eb3-cdf7e3d0f7ea
md" ##### The redundant form (`pilots.ch19.bug`), with half-normal priors for the standard deviations of the treatments and airports."

# ╔═╡ bc649a84-f58c-584a-88bc-f7a38c0f59a8
pilots_redundant_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of treatments
	int<lower=1> K;                          // number of airports
	array[N] int<lower=1, upper=J> treatment;
	array[N] int<lower=1, upper=K> airport;
	vector[N] y;
}
parameters {
	real mu;
	real mu_g;
	real mu_d;
	real<lower=0> sigma_g;
	real<lower=0> sigma_d;
	real<lower=0> sigma_y;
	vector[J] g;
	vector[K] d;
}
model {
	mu ~ normal(0, 100);
	mu_g ~ normal(0, 100);
	mu_d ~ normal(0, 100);
	g ~ normal(mu_g, sigma_g);
	d ~ normal(mu_d, sigma_d);
	sigma_g ~ normal(0, 1);
	sigma_d ~ normal(0, 1);
	y ~ normal(mu + g[treatment] + d[airport], sigma_y);
}
generated quantities {
	real mu_adj = mu + mean(g) + mean(d);
	vector[J] g_adj = g - mean(g);
	vector[K] d_adj = d - mean(d);
}";

# ╔═╡ 4bf7a3ad-a369-5c8f-be6d-e40420896c48
pilots_redundant_sm = StanModel("pilots_redundant", pilots_redundant_stan);

# ╔═╡ 398d1ded-6449-51fb-b52f-fac25b30025b
begin
	fit_pilots_redundant = stan(pilots_redundant_sm, Sample(; delta=0.99); data=pilots_data)
	fit_summary(fit_pilots_redundant, [:mu_adj, :g_adj, :d_adj, :sigma_y, :sigma_g, :sigma_d])
end

# ╔═╡ ac0502cf-cf9d-541f-9df1-387ec876b56b
md" #### Multilevel logistic regression: the election poll."

# ╔═╡ 92e80970-e457-5dfb-8a29-fb93220cae35
md"This is the model of section 17.4 with the adjusted effects of `election.ch19.bug`: the effects of age, education and their combination minus their mean, and `mu_adj` with all the means. Without the redundant means, the adjusted parameters can still be computed from the draws."

# ╔═╡ fde7e608-a878-535f-8f61-8b9797d53516
begin
	region = [3,4,4,3,4,4,1,1,5,3,3,4,4,2,2,2,2,3,3,1,1,1,2,2,3,2,4,2,4,1,1,4,1,3,2,2,3,4,1,1,3,2,3,3,4,1,3,4,1,2,4]
	v_prev = CSV.read(arm_datadir("election88", "presvote.csv"), DataFrame).g76_84pr
	election_data = (N=nrow(polls), n_age=4, n_edu=4, n_state=51, n_region=5, y=polls.bush, female=polls.female, black=polls.black,
		age=polls.age, edu=polls.edu, state=polls.state, region, v_prev)
end;

# ╔═╡ d9b96c61-04f4-56a8-b3fd-a52a409ba31f
election_stan = "
data {
	int<lower=1> N;
	int<lower=1> n_age;
	int<lower=1> n_edu;
	int<lower=1> n_state;
	int<lower=1> n_region;
	array[N] int<lower=0, upper=1> y;
	vector[N] female;
	vector[N] black;
	array[N] int<lower=1, upper=n_age> age;
	array[N] int<lower=1, upper=n_edu> edu;
	array[N] int<lower=1, upper=n_state> state;
	array[n_state] int<lower=1, upper=n_region> region;
	vector[n_state] v_prev;
}
parameters {
	real b_0;
	real b_female;
	real b_black;
	real b_female_black;
	real b_v_prev;
	real<lower=0> sigma_age;
	real<lower=0> sigma_edu;
	real<lower=0> sigma_age_edu;
	real<lower=0> sigma_state;
	real<lower=0> sigma_region;
	vector[n_age] eta_age;
	vector[n_edu] eta_edu;
	matrix[n_age, n_edu] eta_age_edu;
	vector[n_state] eta_state;
	vector[n_region] eta_region;
}
transformed parameters {
	vector[n_age] a_age = sigma_age * eta_age;
	vector[n_edu] a_edu = sigma_edu * eta_edu;
	matrix[n_age, n_edu] a_age_edu = sigma_age_edu * eta_age_edu;
	vector[n_region] a_region = sigma_region * eta_region;
	vector[n_state] a_state = a_region[region] + b_v_prev * (v_prev - mean(v_prev)) + sigma_state * eta_state;
}
model {
	vector[N] Xbeta = b_0 + b_female * female + b_black * black + b_female_black * female .* black
		+ a_age[age] + a_edu[edu] + a_state[state];
	for (i in 1:N) Xbeta[i] += a_age_edu[age[i], edu[i]];

	eta_age ~ std_normal();
	eta_edu ~ std_normal();
	to_vector(eta_age_edu) ~ std_normal();
	eta_state ~ std_normal();
	eta_region ~ std_normal();
	sigma_age ~ normal(0, 1);
	sigma_edu ~ normal(0, 1);
	sigma_age_edu ~ normal(0, 1);
	sigma_state ~ normal(0, 1);
	sigma_region ~ normal(0, 1);
	y ~ bernoulli_logit(Xbeta);
}
generated quantities {
	real mu_adj = b_0 + mean(a_age) + mean(a_edu) + mean(a_age_edu) + mean(a_state);
	vector[n_age] a_age_adj = a_age - mean(a_age);
	vector[n_edu] a_edu_adj = a_edu - mean(a_edu);
	vector[n_region] a_region_adj = a_region - mean(a_region);
}";

# ╔═╡ b06748aa-1834-5326-bae0-669a523981ab
election_sm = StanModel("election_19", election_stan);

# ╔═╡ 691cae5f-6eea-5ffc-9224-0355d328b20d
begin
	fit_election = stan(election_sm, Sample(; delta=0.998); data=election_data)
	fit_summary(fit_election, [:b_0, :mu_adj, :a_age, :a_age_adj, :a_edu, :a_edu_adj, :a_region, :a_region_adj])
end

# ╔═╡ 1d4ff550-eb07-57c3-ab07-c0f3616ecf05
md"The standard deviations (`StdDev`) of `mu_adj` and of the adjusted effects are smaller than those of `b_0` and the effects themselves."

# ╔═╡ c95e541a-e528-595e-836d-3d07e28aadbb
md"### 19.5 Parameter expansion."

# ╔═╡ ac101f38-f583-5936-bf23-91efab06501d
md" #### Flight simulator."

# ╔═╡ 7326acb3-392d-58c3-9afc-bb12adef656a
md"In `pilots.19.5.bug`, the effects are the product of a factor `xi` and raw effects: `g[j] = xi_g * (g_raw[j] - mean(g_raw))`, and `sigma_g = xi_g * sigma_g_raw`. That frees the Gibbs sampler when `sigma_g` is close to 0. The data determine only the products. Here the redundant factors have half-normal priors with scale 1."

# ╔═╡ a5f30417-9bf3-5406-93fb-afec2963918d
pilots_expanded_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of treatments
	int<lower=1> K;                          // number of airports
	array[N] int<lower=1, upper=J> treatment;
	array[N] int<lower=1, upper=K> airport;
	vector[N] y;
}
parameters {
	real mu;
	real<lower=0> sigma_y;
	real<lower=0> xi_g;
	real<lower=0> xi_d;
	real<lower=0> sigma_g_raw;
	real<lower=0> sigma_d_raw;
	vector[J] g_raw;
	vector[K] d_raw;
}
transformed parameters {
	vector[J] g = xi_g * (g_raw - mean(g_raw));
	vector[K] d = xi_d * (d_raw - mean(d_raw));
	real sigma_g = xi_g * sigma_g_raw;
	real sigma_d = xi_d * sigma_d_raw;
}
model {
	g_raw ~ normal(0, sigma_g_raw);
	d_raw ~ normal(0, sigma_d_raw);
	xi_g ~ normal(0, 1);
	xi_d ~ normal(0, 1);
	sigma_g_raw ~ normal(0, 1);
	sigma_d_raw ~ normal(0, 1);
	y ~ normal(mu + g[treatment] + d[airport], sigma_y);
}";

# ╔═╡ 8a0746cd-a208-5d0f-b8ea-8e749a66fb89
pilots_expanded_sm = StanModel("pilots_expanded", pilots_expanded_stan);

# ╔═╡ 50c0a7a0-454e-5796-86fa-ee04fb840994
md" ##### With `sigma_g_raw = 1` and `sigma_d_raw = 1` nothing is redundant, and `xi` is the standard deviation itself. That is the form with standard normal `eta` used in this and earlier chapters."

# ╔═╡ 8f9e9c14-8e1e-5365-8d44-041d36bed745
pilots_standard_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of treatments
	int<lower=1> K;                          // number of airports
	array[N] int<lower=1, upper=J> treatment;
	array[N] int<lower=1, upper=K> airport;
	vector[N] y;
}
parameters {
	real mu;
	real<lower=0> sigma_y;
	real<lower=0> sigma_g;
	real<lower=0> sigma_d;
	vector[J] eta_g;
	vector[K] eta_d;
}
transformed parameters {
	vector[J] g = sigma_g * eta_g;
	vector[K] d = sigma_d * eta_d;
}
model {
	eta_g ~ std_normal();
	eta_d ~ std_normal();
	sigma_g ~ normal(0, 1);
	sigma_d ~ normal(0, 1);
	y ~ normal(mu + g[treatment] + d[airport], sigma_y);
}
generated quantities {
	real mu_adj = mu + mean(g) + mean(d);
}";

# ╔═╡ d1b905f2-9a13-5379-890d-60606b4fbbdb
pilots_standard_sm = StanModel("pilots_standard", pilots_standard_stan);

# ╔═╡ 8b734da2-bbc2-5e5d-802f-aea263687dfd
begin
	fit_pilots_expanded = stan(pilots_expanded_sm, Sample(; delta=0.99); data=pilots_data)
	fit_pilots_standard = stan(pilots_standard_sm, Sample(; delta=0.99); data=pilots_data)
	fit_summary(fit_pilots_expanded, [:mu, :sigma_y, :sigma_g, :sigma_d])
end

# ╔═╡ 5efc3de3-2f26-5b76-9c8c-6d3e8034dc72
compare_forms(["redundant means (19.4)" => fit_pilots_redundant, "parameter expansion" => fit_pilots_expanded, "standard normal eta" => fit_pilots_standard], [:sigma_y, :sigma_g, :sigma_d])

# ╔═╡ 54768b3b-86d2-574c-a873-483c27d85296
md"In Stan only the last form samples well. The redundant means and the expanded parameters leave directions that the data don't determine, which gives small effective sample sizes and divergent transitions. In the expanded form `mu` is the mean of these treatments and airports, like `mu_adj` in the other forms. The product of two half-normal parameters has another prior than one half-normal parameter, so the standard deviations differ a little between the forms."

# ╔═╡ 6af80caa-11e2-51e7-a043-43c37c9545ab
pilots_mm = fit(MixedModel, @formula(y ~ 1 + (1 | treatment) + (1 | airport)), pilots; REML=true, contrasts=Dict(:treatment => Grouping(), :airport => Grouping()))

# ╔═╡ c3a0749d-c3a5-5226-8047-aac602363e7e
md" #### Survey responses."

# ╔═╡ d995805f-58c7-5829-8e5c-791c426f2788
md"The book also expands the parameters of the election model. The program of section 19.4 above already has that form, with a raw standard deviation of 1 for each group of effects."

# ╔═╡ ffd104ca-2bc2-5a5f-9ea3-8075b0aefc07
md" #### Item response theory."

# ╔═╡ 077462a9-a00c-58d6-9206-e4bac3ad58f0
md"Person `j` answers question `k` correctly with probability `logit⁻¹(g[k] * (a[j] - b[k]))`: `a` is the ability, `b` the difficulty and `g` the discrimination. The difficulty has a predictor `x`. Shifting and scaling `a` and `b` together, and scaling `g` the other way, gives the same probabilities. The adjusted parameters are those for which the abilities have mean 0 and standard deviation 1. There are no data in the script, so this simulates 200 persons and 20 questions.\n\nThe Bugs code in the script still has some lines of the election model, and uses the index `j` where it needs `k` for the questions."

# ╔═╡ 9fea1199-c7ca-514b-9a6c-3afb5b80740d
irt = let
	Random.seed!(195)
	a = randn(200)
	a = (a .- mean(a)) ./ std(a)
	x = randn(20)
	b = 0.2 .+ 0.8 .* x .+ rand(Normal(0, 0.4), 20)
	g = exp.(rand(Normal(0.2, 0.3), 20))
	j, k = repeat(1:200; inner=20), repeat(1:20; outer=200)
	y = Int.(rand(4000) .< logistic.(g[k] .* (a[j] .- b[k])))
	(; a, b, g, x, j, k, y)
end;

# ╔═╡ ef8e9eb8-b448-53bf-a6a5-bab5974f9a9a
irt_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;                          // number of persons
	int<lower=1> K;                          // number of questions
	array[N] int<lower=1, upper=J> j;
	array[N] int<lower=1, upper=K> k;
	vector[K] x;                             // predictor of the difficulty
	array[N] int<lower=0, upper=1> y;
}
parameters {
	vector[J] a_raw;
	vector[K] b_raw;
	vector<lower=0>[K] g_raw;
	real b_0_raw;
	real d_raw;
	real mu_g_raw;
	real<lower=0> sigma_b_raw;
	real<lower=0> sigma_g_raw;
}
model {
	a_raw ~ std_normal();                    // sets the location and the scale
	b_raw ~ normal(b_0_raw + d_raw * x, sigma_b_raw);
	g_raw ~ normal(mu_g_raw, sigma_g_raw);
	mu_g_raw ~ normal(0, 5);
	sigma_b_raw ~ normal(0, 1);
	sigma_g_raw ~ normal(0, 1);
	y ~ bernoulli_logit(g_raw[k] .* (a_raw[j] - b_raw[k]));
}
generated quantities {
	real shift = mean(a_raw);
	real scale = sd(a_raw);
	vector[J] a = (a_raw - shift) / scale;
	vector[K] b = (b_raw - shift) / scale;
	vector[K] g = g_raw * scale;
	real d = d_raw / scale;
}";

# ╔═╡ ccbf4140-6c20-58d5-b06e-b4ba6f9157a2
irt_sm = StanModel("irt", irt_stan);

# ╔═╡ d0a324eb-e919-5b93-87b1-b28196e90599
md"If `a` is divided by `scale`, then so is the slope of the difficulty: `d = d_raw / scale`. The Bugs code multiplies by it."

# ╔═╡ 4a9275b2-a417-58ee-8295-505e36dd0769
begin
	fit_irt = stan(irt_sm, Sample(); data=(; N=4000, J=200, K=20, irt.j, irt.k, irt.x, irt.y))
	fit_summary(fit_irt, [:d, :d_raw, :sigma_b_raw, :mu_g_raw, :sigma_g_raw, :shift, :scale])
end

# ╔═╡ 2a0405bf-9fa9-53da-8a5d-fa151e09fc6c
md" ###### The adjusted parameters (medians and 95% intervals) against the values used in the simulation."

# ╔═╡ 4f070485-8b72-5e1f-bac0-fb21fc3143e4
let
	post = posterior_df(fit_irt)
	f = Figure(; size=(1100, 380))
	for (i, (v, title, truth)) in enumerate((("a", "ability", irt.a), ("b", "difficulty", irt.b), ("g", "discrimination", irt.g)))
		ax = Axis(f[1, i]; title, xlabel="simulation", ylabel="estimate")
		draws = [post[:, "$v.$j"] for j in eachindex(truth)]
		rangebars!(ax, truth, quantile.(draws, 0.025), quantile.(draws, 0.975); color=(:gray, 0.5))
		scatter!(ax, truth, median.(draws); color=:black, markersize=5)
		ablines!(ax, 0, 1; color=:darkred, linestyle=:dash)
	end
	f
end

# ╔═╡ cbef4a5d-e623-52b5-9f10-27fb044015ad
md"### 19.6 Using redundant parameters to construct an informative prior distribution for multilevel variance parameters."

# ╔═╡ ec0959e4-bdce-5c55-a600-6b951a31c2dd
md"Coaching for a test in eight schools: the estimated effects `y` with known standard errors `sigma_y`."

# ╔═╡ 4870369a-acd8-5e1d-86ef-642366c4cecc
schools = CSV.read(arm_datadir("schools", "schools.csv"), DataFrame)

# ╔═╡ 027b9b85-d386-55d1-bae8-2315d9c6ab48
md" ##### A uniform prior for `sigma_theta` (`schools.bug`)."

# ╔═╡ 72349562-cd3e-58c8-8e7c-7e4fc76ead39
schools_stan = "
data {
	int<lower=1> J;                          // number of schools
	vector[J] y;
	vector<lower=0>[J] sigma_y;
}
parameters {
	real mu_theta;
	real<lower=0, upper=1000> sigma_theta;
	vector[J] eta;
}
transformed parameters {
	vector[J] theta = mu_theta + sigma_theta * eta;
}
model {
	eta ~ std_normal();                      // so theta ~ normal(mu_theta, sigma_theta)
	y ~ normal(theta, sigma_y);
}";

# ╔═╡ d355eda6-f081-5e56-858f-14b469553a51
schools_sm = StanModel("schools", schools_stan);

# ╔═╡ e533f67b-cd08-5f31-9924-d85164af518f
begin
	schools_data = (J=nrow(schools), y=schools.estimate, sigma_y=schools.sd)
	fit_schools = stan(schools_sm, Sample(; delta=0.99); data=schools_data)
	fit_summary(fit_schools, [:theta, :mu_theta, :sigma_theta])
end

# ╔═╡ d3ad9b00-cd54-523a-a751-e177b164207d
md" ##### A half-Cauchy prior, built from redundant parameters: `sigma_theta = |xi| / sqrt(tau_eta)` with a normal `xi` and a chi-squared `tau_eta`. The scale of the prior is 25."

# ╔═╡ 76c18ef2-eb0d-5b97-880f-52c99ddc89f4
schools_cauchy_stan = "
data {
	int<lower=1> J;
	vector[J] y;
	vector<lower=0>[J] sigma_y;
	real<lower=0> prior_scale;
}
parameters {
	real mu_theta;
	real<lower=0> xi;                        // the absolute value of xi of the Bugs model
	real<lower=0> tau_eta;
	vector[J] eta_raw;
}
transformed parameters {
	real sigma_theta = xi / sqrt(tau_eta);
	vector[J] theta = mu_theta + sigma_theta * eta_raw;
}
model {
	xi ~ normal(0, prior_scale);
	tau_eta ~ gamma(0.5, 0.5);               // chi-squared with 1 degree of freedom
	eta_raw ~ std_normal();
	y ~ normal(theta, sigma_y);
}";

# ╔═╡ 9e2bdd1a-1eb4-5ef2-9a47-ae6130d8ddf9
schools_cauchy_sm = StanModel("schools_cauchy", schools_cauchy_stan);

# ╔═╡ 06590654-cfd4-50ff-9528-f602a359aada
begin
	fit_cauchy = stan(schools_cauchy_sm, Sample(; delta=0.99); data=(; schools_data..., prior_scale=25))
	fit_summary(fit_cauchy, [:theta, :mu_theta, :sigma_theta])
end

# ╔═╡ 2227bf11-74c4-54a2-ac44-058268078e84
md" ##### In Stan, `cauchy` gives the same prior directly."

# ╔═╡ 4f333507-ba79-5798-8104-1ff23b9f6cb0
direct_stan = replace(schools_stan, "real<lower=0, upper=1000> sigma_theta" => "real<lower=0> sigma_theta", "	eta ~ std_normal(); " => "	sigma_theta ~ cauchy(0, 25);
	eta ~ std_normal(); ");

# ╔═╡ 7be15a57-e6d1-562c-ac66-b03d73a787ab
direct_sm = StanModel("schools_direct", direct_stan);

# ╔═╡ 98bea748-275c-5b04-a2ad-70ceacc68c18
begin
	fit_direct = stan(direct_sm, Sample(; delta=0.99); data=schools_data)
	fit_summary(fit_direct, [:mu_theta, :sigma_theta])
end

# ╔═╡ 88e9a2d8-5e86-5a99-8e0e-602fa6bd17c4
md" ###### The posterior distribution of `sigma_theta` with the two priors (black line: the half-Cauchy prior). The first three schools show what happens with fewer groups: with a uniform prior, very large values keep a high probability, and the half-Cauchy prior prevents that."

# ╔═╡ 0aa4ddc6-cbf1-5787-a63e-52b834ebff8f
begin
	three_data = (J=3, y=schools_data.y[1:3], sigma_y=schools_data.sigma_y[1:3])
	fit_three = stan(schools_sm, Sample(; delta=0.999, num_samples=4000); data=three_data)
	fit_three_cauchy = stan(schools_cauchy_sm, Sample(; delta=0.999, num_samples=4000); data=(; three_data..., prior_scale=25))
	DataFrame(schools=[8, 8, 3, 3], prior=repeat(["uniform", "half-Cauchy"], 2),
		sigma_median=[round(median(stan_variable(f, :sigma_theta)); digits=1) for f in (fit_schools, fit_cauchy, fit_three, fit_three_cauchy)],
		sigma_95=[round(quantile(vec(stan_variable(f, :sigma_theta)), 0.95); digits=1) for f in (fit_schools, fit_cauchy, fit_three, fit_three_cauchy)])
end

# ╔═╡ 6d6f842c-aef0-573d-955f-751a47df65b0
let
	f = Figure(; size=(1000, 550))
	for (row, n, fits, top) in ((1, 8, (fit_schools, fit_cauchy), 50), (2, 3, (fit_three, fit_three_cauchy), 200)), col in 1:2
		title = "$n schools, $(("uniform", "half-Cauchy")[col]) prior"
		ax = Axis(f[row, col]; title, xlabel="sigma_theta", limits=(0, top, 0, nothing))
		s = vec(stan_variable(fits[col], :sigma_theta))
		edges = range(0, top; length=41)
		density = [count(x -> edges[i] <= x < edges[i + 1], s) for i in 1:40] ./ (length(s) * step(edges))
		barplot!(ax, edges[1:40] .+ step(edges) / 2, density; gap=0, color=:lightgray, strokewidth=1)
		col == 2 && lines!(ax, 0:0.5:top, 2 .* pdf.(Cauchy(0, 25), 0:0.5:top); color=:black, linewidth=2)
	end
	f
end

# ╔═╡ Cell order:
# ╟─d3c796bb-35fa-5f4e-b4bb-50ec8103e472
# ╟─86886031-557c-5f41-a5fd-d1f4a73591b2
# ╠═b15eefcc-3094-553a-9847-dbc14f2bc08e
# ╟─4d8afa2b-3195-5089-85d1-06d4e33d5c7e
# ╠═cfc2f0f6-fb4f-584c-b96c-9c1460b9ecf0
# ╠═a21b79ab-d6a4-5bd8-b461-dd5f08da495f
# ╠═03ad9c17-3307-5a85-9c2d-904779424759
# ╟─b1c06c80-ce1f-585d-9850-ce4532be122f
# ╠═a6e57978-1eab-54b9-a9ff-c0dd6405f9be
# ╟─ddf3c809-8555-5f7e-85bd-8052be7dee70
# ╟─7ff84637-8a1e-590a-b222-ab5c93e4f8ad
# ╠═16f2ae6e-b41a-5e4c-b192-6adac4d4ec43
# ╠═2725a3cf-a90f-5ea9-b43d-89af96249738
# ╠═d6ebc651-1d6c-5170-a5b6-36b4f8ea0551
# ╟─a1fe0ebc-f24b-5205-a578-3c9bc56f2221
# ╟─153a3d20-0e7c-5d62-9a9b-c175ca89c615
# ╠═8bae9776-7277-5ae0-82b1-02010701e9f3
# ╠═b1a5cfe9-b5b8-53c7-81fc-e69803d997ea
# ╠═60862d6c-66f0-533f-8ecc-bbbf9e912d8d
# ╠═0a5e2c11-faca-5fb7-b18a-fe2761929c82
# ╠═f6446af7-791f-5653-9440-81e1e7dd1d73
# ╠═a626f385-4f80-5b5a-b1b8-d047a2e4f6a1
# ╟─9da46f0d-74c7-54b2-9c7a-a0018de5e955
# ╟─9867c34a-008b-580c-94f4-0a93906a659a
# ╟─c621efdc-58f7-5ca8-8820-7acf489c9b7e
# ╠═286eeca6-8723-53a4-8b7b-452472042231
# ╠═0cff7cfa-17f8-557b-a5bb-89d7a6966363
# ╟─76994763-ebac-5c59-9714-550e348acce0
# ╠═41cf0b0d-bb84-5212-bcae-1343c214575c
# ╠═6d49b11f-40e7-5f96-ad8e-dc27aa79f502
# ╟─ff1a92ed-0c15-596d-b807-130e39a018f2
# ╠═14f212db-8e58-582f-943d-c8a090a37990
# ╠═dbbcd0c7-e659-5981-ab65-6110424ddf74
# ╟─83a86e78-3f29-58a2-b173-8242d0e5a992
# ╠═e9ee7d42-148b-55ed-aeb1-b25813172e81
# ╠═64c2bf13-23a1-5be8-b703-626ef963a50a
# ╠═ffb4bf4f-f554-5ecb-9a93-fea8b0e19a39
# ╠═b9b95013-2600-554f-8e3e-14d1894255a7
# ╠═bf575d9d-b10f-5e3e-b0eb-900519e65acc
# ╠═28a6b52c-f483-5d46-986a-a953e4ca31c6
# ╟─010533fc-e203-5387-a941-8d59303fa276
# ╟─53250829-6845-5b20-ab78-d39925959fcc
# ╠═c3f43571-8534-539c-96ad-84a0c51c982c
# ╟─6e6b3c26-65b4-5a61-b109-4eaad97b9faa
# ╠═1e27b75c-6c59-5a28-b22b-aeb7b1376c00
# ╠═aa178a8d-83a4-58d0-b2c8-28a367a9dec0
# ╟─12a40e13-54ff-5dd5-9eb3-cdf7e3d0f7ea
# ╠═bc649a84-f58c-584a-88bc-f7a38c0f59a8
# ╠═4bf7a3ad-a369-5c8f-be6d-e40420896c48
# ╠═398d1ded-6449-51fb-b52f-fac25b30025b
# ╟─ac0502cf-cf9d-541f-9df1-387ec876b56b
# ╟─92e80970-e457-5dfb-8a29-fb93220cae35
# ╠═fde7e608-a878-535f-8f61-8b9797d53516
# ╠═d9b96c61-04f4-56a8-b3fd-a52a409ba31f
# ╠═b06748aa-1834-5326-bae0-669a523981ab
# ╠═691cae5f-6eea-5ffc-9224-0355d328b20d
# ╟─1d4ff550-eb07-57c3-ab07-c0f3616ecf05
# ╟─c95e541a-e528-595e-836d-3d07e28aadbb
# ╟─ac101f38-f583-5936-bf23-91efab06501d
# ╟─7326acb3-392d-58c3-9afc-bb12adef656a
# ╠═a5f30417-9bf3-5406-93fb-afec2963918d
# ╠═8a0746cd-a208-5d0f-b8ea-8e749a66fb89
# ╟─50c0a7a0-454e-5796-86fa-ee04fb840994
# ╠═8f9e9c14-8e1e-5365-8d44-041d36bed745
# ╠═d1b905f2-9a13-5379-890d-60606b4fbbdb
# ╠═8b734da2-bbc2-5e5d-802f-aea263687dfd
# ╠═5efc3de3-2f26-5b76-9c8c-6d3e8034dc72
# ╟─54768b3b-86d2-574c-a873-483c27d85296
# ╠═6af80caa-11e2-51e7-a043-43c37c9545ab
# ╟─c3a0749d-c3a5-5226-8047-aac602363e7e
# ╟─d995805f-58c7-5829-8e5c-791c426f2788
# ╟─ffd104ca-2bc2-5a5f-9ea3-8075b0aefc07
# ╟─077462a9-a00c-58d6-9206-e4bac3ad58f0
# ╠═9fea1199-c7ca-514b-9a6c-3afb5b80740d
# ╠═ef8e9eb8-b448-53bf-a6a5-bab5974f9a9a
# ╠═ccbf4140-6c20-58d5-b06e-b4ba6f9157a2
# ╟─d0a324eb-e919-5b93-87b1-b28196e90599
# ╠═4a9275b2-a417-58ee-8295-505e36dd0769
# ╟─2a0405bf-9fa9-53da-8a5d-fa151e09fc6c
# ╠═4f070485-8b72-5e1f-bac0-fb21fc3143e4
# ╟─cbef4a5d-e623-52b5-9f10-27fb044015ad
# ╟─ec0959e4-bdce-5c55-a600-6b951a31c2dd
# ╠═4870369a-acd8-5e1d-86ef-642366c4cecc
# ╟─027b9b85-d386-55d1-bae8-2315d9c6ab48
# ╠═72349562-cd3e-58c8-8e7c-7e4fc76ead39
# ╠═d355eda6-f081-5e56-858f-14b469553a51
# ╠═e533f67b-cd08-5f31-9924-d85164af518f
# ╟─d3ad9b00-cd54-523a-a751-e177b164207d
# ╠═76c18ef2-eb0d-5b97-880f-52c99ddc89f4
# ╠═9e2bdd1a-1eb4-5ef2-9a47-ae6130d8ddf9
# ╠═06590654-cfd4-50ff-9528-f602a359aada
# ╟─2227bf11-74c4-54a2-ac44-058268078e84
# ╠═4f333507-ba79-5798-8104-1ff23b9f6cb0
# ╠═7be15a57-e6d1-562c-ac66-b03d73a787ab
# ╠═98bea748-275c-5b04-a2ad-70ceacc68c18
# ╟─88e9a2d8-5e86-5a99-8e0e-602fa6bd17c4
# ╠═0aa4ddc6-cbf1-5787-a63e-52b834ebff8f
# ╠═6d6f842c-aef0-573d-955f-751a47df65b0
