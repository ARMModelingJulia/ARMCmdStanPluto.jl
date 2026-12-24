### A Pluto.jl notebook ###
# v0.19.38

using Markdown
using InteractiveUtils

# ╔═╡ d79f59b2-bb39-5e8c-a29a-5b0364cc03f4
md"## 22-Analysis of variance."

# ╔═╡ 9fcdea02-34b5-5f11-9c45-53e37cdcfa41
md" ###### Widen the cells."

# ╔═╡ 5d7d0c02-b62b-5be4-9b69-2ea26669f696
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

# ╔═╡ 47a1fc3b-4363-5932-8ed8-17c97d9e85ab
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ 3a03ad12-3671-5906-bf8a-689f10e15a24
using Pkg

# ╔═╡ 2a448e7a-4369-571d-a780-55f96feeed81
Pkg.activate(expanduser("~/.julia/dev/ARMCmdStanPluto"))

# ╔═╡ 9ce2509b-6c33-5f3f-853a-c3e8a8da0d2b
begin
    # Specific to this notebook
    using GLM
    using MixedModels

    # Graphics related
    using CairoMakie

    # Include basic packages
    using ARMCmdStanPlutoSupport
end

# ╔═╡ 11ef6ffa-2080-5a7c-9116-79eda6659e7d
md"""
This notebook follows the scripts of sections 22.1 and 22.4.
"""

# ╔═╡ 76764d27-c872-5dac-a90c-bcc5925f357d
md"### 22.1 Classical analysis of variance."

# ╔═╡ bc04b3b8-8b4b-5f53-adc5-abd3b5d4d3e8
md"The flight simulator data of section 13.5: the success rates of pilots with 5 treatments, each at the same 8 airports."

# ╔═╡ 6c428bf7-281c-5e21-bb4e-7a9c0e31a0af
begin
	pilots = dropmissing(CSV.read(arm_datadir("pilots", "pilots.csv"), DataFrame))
	pilots = combine(groupby(pilots, [:group, :scenario]), :recovered => mean => :y)
	pilots.treatment = [findfirst(==(g), unique(pilots.group)) for g in pilots.group]
	pilots.airport = [findfirst(==(s), unique(pilots.scenario)) for s in pilots.scenario]
	unstack(pilots, :treatment, :airport, :y; renamecols=k -> "airport $k")
end

# ╔═╡ 35bfdd7d-472c-5221-a3de-7d413b093709
md" ##### The table of `aov`. The design is balanced, so the order of the factors does not matter."

# ╔═╡ f70ebc16-f65e-58e6-82f6-90b0b43b9e06
anova_table = let
	y = pilots.y
	J, K = maximum(pilots.treatment), maximum(pilots.airport)
	mean_t = [mean(y[pilots.treatment .== j]) for j in 1:J]
	mean_a = [mean(y[pilots.airport .== k]) for k in 1:K]
	residual = y .- mean_t[pilots.treatment] .- mean_a[pilots.airport] .+ mean(y)
	ss = [K * sum(abs2, mean_t .- mean(y)), J * sum(abs2, mean_a .- mean(y)), sum(abs2, residual)]
	df = [J - 1, K - 1, (J - 1) * (K - 1)]
	ms = ss ./ df
	F = ms[1:2] ./ ms[3]
	DataFrame(; source=["treatment", "airport", "residuals"], df, sum_sq=ss, mean_sq=ms, F=[F; missing],
		p=[ccdf.(FDist.(df[1:2], df[3]), F); missing])
end

# ╔═╡ 7b670e3f-d97e-56d9-a02a-9e667292a219
md" ##### The same F tests with linear models."

# ╔═╡ 89c7ac65-2338-5c82-8429-42b38a82b09a
let
	groups = Dict(:treatment => DummyCoding(), :airport => DummyCoding())
	both = lm(@formula(y ~ treatment + airport), pilots; contrasts=groups)
	(treatment=ftest(lm(@formula(y ~ airport), pilots; contrasts=groups).model, both.model),
		airport=ftest(lm(@formula(y ~ treatment), pilots; contrasts=groups).model, both.model))
end

# ╔═╡ 3ac44f72-fd49-5c10-b096-55b2f3e7330f
md"The success rates differ much between the airports (F = 11), while the differences between the treatments are not larger than expected from the residual variance (F = 0.4)."

# ╔═╡ 8f997850-f9c9-5070-b046-4132877a2f7b
md" #### From the mean squares to the standard deviations of a multilevel model."

# ╔═╡ 717a3e4f-fe7a-5e91-862a-51002de11aa3
md"The expected mean square of the airports is `sigma_y² + 5 sigma_airport²`, so the table gives estimates of the standard deviations. For a balanced design, these are the REML estimates of the multilevel model. A negative estimate of a variance becomes 0."

# ╔═╡ 370e3f28-51f3-5623-9db0-805603487e1a
let
	ms = anova_table.mean_sq
	(treatment=sqrt(max(0, (ms[1] - ms[3]) / 8)), airport=sqrt(max(0, (ms[2] - ms[3]) / 5)), residual=sqrt(ms[3]))
end

# ╔═╡ be2dd369-df06-5b06-b833-5479cf174dd6
pilots_mm = fit(MixedModel, @formula(y ~ 1 + (1 | treatment) + (1 | airport)), pilots; REML=true, contrasts=Dict(:treatment => Grouping(), :airport => Grouping()))

# ╔═╡ fd9d46ba-6ffb-5118-9b1b-36707c92154b
md"With the variance of the treatments at 0, the residual standard deviation of the multilevel model also uses the 4 degrees of freedom of the treatments. Section 21.2 has the Stan model for these data, with the standard deviations of each batch of effects."

# ╔═╡ 7057a13d-8198-5c15-9ddb-8b54071f37e6
md"### 22.4 Doing analysis of variance using multilevel models."

# ╔═╡ 5391a3e1-635e-5001-b9f6-65839dbd19a8
md"The radon measurements in the 85 counties of Minnesota, without predictors. The model computes the finite-population standard deviations of the counties, `s_a`, and of the houses, `s_y`."

# ╔═╡ 0d359b98-6fdc-5a3f-9ced-3acfb4178bfd
houses, counties = minnesota_radon();

# ╔═╡ 2326d431-b059-5826-8bba-0c3334f1e46f
anova_stan = "
data {
	int<lower=1> N;
	int<lower=1> J;
	array[N] int<lower=1, upper=J> county;
	vector[N] y;
}
parameters {
	real mu_a;
	real<lower=0> sigma_a;
	real<lower=0> sigma_y;
	vector[J] eta;
}
transformed parameters {
	vector[J] a = mu_a + sigma_a * eta;
}
model {
	eta ~ std_normal();
	sigma_a ~ normal(0, 1);
	y ~ normal(a[county], sigma_y);
}
generated quantities {
	real s_y = sd(y - a[county]);
	real s_a = sd(a);
}";

# ╔═╡ 99a6443d-b397-51e3-812a-c52d2a1633f2
anova_sm = StanModel("anova", anova_stan);

# ╔═╡ 6ee0ce8e-0ad5-50e4-944c-5e903c3f4eae
begin
	fit_anova = stan(anova_sm, Sample(); data=(N=nrow(houses), J=85, houses.county, y=houses.log_radon))
	post_anova = posterior_df(fit_anova)
	fit_summary(fit_anova, [:mu_a, :sigma_y, :s_y, :sigma_a, :s_a])
end

# ╔═╡ 8ba7e4f5-1173-53f0-a53e-df6699c36cd8
radon_mm = fit(MixedModel, @formula(log_radon ~ 1 + (1 | county)), houses; REML=true)

# ╔═╡ ac49ddd7-f6a8-567f-ab1c-423bf4b95988
compare_estimates(radon_mm, post_anova, [:mu_a])

# ╔═╡ 1549406d-7cea-588e-854e-a3422468cf0e
md" ###### The analysis of variance as a graph: the finite-population standard deviations, with 50% and 95% intervals."

# ╔═╡ fe55d6bd-2462-5486-86b2-c42d6201d947
let
	f = Figure(; size=(600, 200))
	ax = Axis(f[1, 1]; xlabel="standard deviation of log radon", yticks=(1:2, ["houses (919)", "counties (85)"]), limits=(0, 1, 0.5, 2.5))
	for (i, s) in enumerate((:s_y, :s_a))
		q = quantile(post_anova[:, s], [0.025, 0.25, 0.5, 0.75, 0.975])
		lines!(ax, q[[1, 5]], [i, i]; color=:black, linewidth=1)
		lines!(ax, q[[2, 4]], [i, i]; color=:black, linewidth=4)
		scatter!(ax, q[3], i; color=:black, markersize=10)
	end
	f
end

# ╔═╡ e355d8be-362a-58d6-b245-804ef3f3e94c
md" ##### For comparison: the F test for differences between the counties."

# ╔═╡ ebd7be02-4aa1-5908-929e-23fdfcd9b4bf
let
	county_lm = lm(@formula(log_radon ~ county), houses; contrasts=Dict(:county => DummyCoding()))
	ftest(lm(@formula(log_radon ~ 1), houses).model, county_lm.model)
end

# ╔═╡ Cell order:
# ╟─d79f59b2-bb39-5e8c-a29a-5b0364cc03f4
# ╟─9fcdea02-34b5-5f11-9c45-53e37cdcfa41
# ╠═5d7d0c02-b62b-5be4-9b69-2ea26669f696
# ╟─47a1fc3b-4363-5932-8ed8-17c97d9e85ab
# ╠═3a03ad12-3671-5906-bf8a-689f10e15a24
# ╠═2a448e7a-4369-571d-a780-55f96feeed81
# ╠═9ce2509b-6c33-5f3f-853a-c3e8a8da0d2b
# ╟─11ef6ffa-2080-5a7c-9116-79eda6659e7d
# ╟─76764d27-c872-5dac-a90c-bcc5925f357d
# ╟─bc04b3b8-8b4b-5f53-adc5-abd3b5d4d3e8
# ╠═6c428bf7-281c-5e21-bb4e-7a9c0e31a0af
# ╟─35bfdd7d-472c-5221-a3de-7d413b093709
# ╠═f70ebc16-f65e-58e6-82f6-90b0b43b9e06
# ╟─7b670e3f-d97e-56d9-a02a-9e667292a219
# ╠═89c7ac65-2338-5c82-8429-42b38a82b09a
# ╟─3ac44f72-fd49-5c10-b096-55b2f3e7330f
# ╟─8f997850-f9c9-5070-b046-4132877a2f7b
# ╟─717a3e4f-fe7a-5e91-862a-51002de11aa3
# ╠═370e3f28-51f3-5623-9db0-805603487e1a
# ╠═be2dd369-df06-5b06-b833-5479cf174dd6
# ╟─fd9d46ba-6ffb-5118-9b1b-36707c92154b
# ╟─7057a13d-8198-5c15-9ddb-8b54071f37e6
# ╟─5391a3e1-635e-5001-b9f6-65839dbd19a8
# ╠═0d359b98-6fdc-5a3f-9ced-3acfb4178bfd
# ╠═2326d431-b059-5826-8bba-0c3334f1e46f
# ╠═99a6443d-b397-51e3-812a-c52d2a1633f2
# ╠═6ee0ce8e-0ad5-50e4-944c-5e903c3f4eae
# ╠═8ba7e4f5-1173-53f0-a53e-df6699c36cd8
# ╠═ac49ddd7-f6a8-567f-ab1c-423bf4b95988
# ╟─1549406d-7cea-588e-854e-a3422468cf0e
# ╠═fe55d6bd-2462-5486-86b2-c42d6201d947
# ╟─e355d8be-362a-58d6-b245-804ef3f3e94c
# ╠═ebd7be02-4aa1-5908-929e-23fdfcd9b4bf
