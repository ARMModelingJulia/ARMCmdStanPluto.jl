### A Pluto.jl notebook ###
# v0.19.38

using Markdown
using InteractiveUtils

# ╔═╡ 46bfe11d-5b82-50dc-8d49-031cef4fb80e
md"## 11-Multilevel structures."

# ╔═╡ 524fdef0-0e67-5ef8-9a7c-a13196fa225e
md" ###### Widen the cells."

# ╔═╡ 36fca16f-dd83-5a7f-9b13-191402b64cfc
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

# ╔═╡ ad4c905d-54d0-5ac4-8753-3c79b63c878e
md"###### A typical set of Julia packages to include in notebooks."

# ╔═╡ d3c23896-bc7a-5702-9d31-82c33175bff4
using Pkg

# ╔═╡ 1f91d7ac-ffb3-51ce-9ef1-1ba1d8bc5bab
Pkg.activate(expanduser("~/.julia/dev/ARMCmdStanPluto"))

# ╔═╡ a13ac7e6-f65e-5d2b-8da3-055160c6b845
begin
    # Specific to this notebook

    # Graphics related
    using CairoMakie

    # Include basic packages
    using ARMCmdStanPlutoSupport
end

# ╔═╡ 457d93d4-1d17-585b-8c3e-f2e5d9cb9f0f
md"""
This notebook follows the R script `11.3_Repeated measurements, time-series cross sections & other.R`. The chapter describes data structures and fits no models.
"""

# ╔═╡ 41526a1c-1405-5c50-ac89-6bfe35a64cc0
md"### 11.3 Repeated measurements, time-series cross sections, and other non-nested structures."

# ╔═╡ c923803e-43c0-5df6-ac8e-0964d00fbcdf
md" #### Repeated measurements: smoking by Australian adolescents."

# ╔═╡ 82cf01ae-afc3-5584-8707-fe4d589529fc
md"The students were asked in up to 6 waves, half a year apart, whether they smoked regularly. The script expects separate columns for the smoking of the mother and the father. The available file has one, `parsmk`, which is 1 if at least one parent smokes. In `sex_1_f`, 1 is a girl."

# ╔═╡ 10086014-1170-5d92-978b-87db5766a3ce
begin
	smoking = CSV.read(arm_datadir("smoking", "smoke_pub.csv"), DataFrame)
	rename!(smoking, :newid => :person, :sex_1_f => :female, :smkreg => :smokes)
	first(smoking, 8)
end

# ╔═╡ 84f814c2-ac7a-5c3b-9003-c7cdcefa03f3
(observations=nrow(smoking), persons=length(unique(smoking.person)), waves=extrema(smoking.wave))

# ╔═╡ 0051a563-09e8-5332-866f-fc1a17eb3226
md" ##### The number of waves in which each person took part."

# ╔═╡ 3c24f4e6-1ef8-540e-b44b-981f35b705fe
sort(combine(groupby(combine(groupby(smoking, :person), nrow => :waves), :waves), nrow => :persons), :waves)

# ╔═╡ 7b8e675e-07b4-53ca-9a1c-89b5c1c7bc8e
md" #### Storing the outcomes in a single data matrix."

# ╔═╡ 819bbce8-e987-5a0c-a028-bb911385dd9b
md"One row per person, with a column for each wave. A wave in which the person did not take part is `missing`."

# ╔═╡ df97c984-1366-5b9b-8ead-17806b24337a
begin
	single = unstack(smoking, [:person, :female, :parsmk], :wave, :smokes; renamecols=w -> "wave_$w")
	first(single, 5)
end

# ╔═╡ 3dcc0b09-cf36-5bbb-a790-3e0e30382fc0
y_matrix = Matrix(single[:, r"^wave_"])

# ╔═╡ dd1f3b26-da34-5468-ba6e-fa62265c8c20
md" #### Storing the outcomes in two data matrices."

# ╔═╡ 8c157e78-66b2-59fc-abe8-4f2119fb7617
md"One table with a row per observation, and one with a row per person. Multilevel models use this form: `y[i]` is observation `i`, `person[i]` the person, and `female[person[i]]` a predictor at the level of the persons."

# ╔═╡ 78a8e431-f30c-597c-bad9-3c58a2efe2ab
obs_data = smoking[:, [:person, :wave, :smokes]]

# ╔═╡ 01ee4726-f178-54ad-b1a5-da7c3b166119
person_data = combine(groupby(smoking, :person; sort=true), :female => first => :female, :parsmk => first => :parsmk)

# ╔═╡ 05e2e267-b366-5524-b4b9-f0ff7e8eac07
md" ##### The predictors have the same value in all waves of a person."

# ╔═╡ 4786dae8-ed06-5c03-94b6-107475547eec
all(length(unique(g.female)) == 1 && length(unique(g.parsmk)) == 1 for g in groupby(smoking, :person))

# ╔═╡ e4873c54-7aea-5515-9afe-9e47c6e616ff
md" #### The overall rate of smoking."

# ╔═╡ c2053161-7cbc-5229-9f7c-ab0a168392ed
begin
	rate = combine(groupby(smoking, [:female, :wave]; sort=true), :smokes => mean => :rate, nrow => :n)
	overall = combine(groupby(smoking, :wave; sort=true), :smokes => mean => :rate, nrow => :n)
end

# ╔═╡ 9881d16a-558f-5fcd-bdff-ea09093bb5f2
md" ###### Figure 11.5. The share of the students who smoke regularly, in each wave."

# ╔═╡ 0464638e-b5f3-5ad4-a949-906236e58806
let
	f = Figure(; size=(600, 400))
	ax = Axis(f[1, 1]; xlabel="wave of study", ylabel="proportion of regular smokers", xticks=1:6, limits=(0.5, 6.5, 0, 0.25))
	for (value, label, color) in ((1, "girls", :darkred), (0, "boys", :darkblue))
		d = rate[rate.female .== value, :]
		scatterlines!(ax, d.wave, d.rate; color, label)
	end
	scatterlines!(ax, overall.wave, overall.rate; color=:black, linewidth=3, label="all")
	axislegend(ax; position=:rb)
	f
end

# ╔═╡ 37eabe0c-58cc-50c8-a9a7-99e8c6155d67
md" #### Time-series cross-sectional data, and other non-nested structures."

# ╔═╡ 38824819-38c2-59e8-92e6-6e54f264bf9d
md"The script has no code for these. Chapter 13 has examples of non-nested models: the pilots, with treatments and airports, and the earnings, with ethnic groups and ages."

# ╔═╡ Cell order:
# ╟─46bfe11d-5b82-50dc-8d49-031cef4fb80e
# ╟─524fdef0-0e67-5ef8-9a7c-a13196fa225e
# ╠═36fca16f-dd83-5a7f-9b13-191402b64cfc
# ╟─ad4c905d-54d0-5ac4-8753-3c79b63c878e
# ╠═d3c23896-bc7a-5702-9d31-82c33175bff4
# ╠═1f91d7ac-ffb3-51ce-9ef1-1ba1d8bc5bab
# ╠═a13ac7e6-f65e-5d2b-8da3-055160c6b845
# ╟─457d93d4-1d17-585b-8c3e-f2e5d9cb9f0f
# ╟─41526a1c-1405-5c50-ac89-6bfe35a64cc0
# ╟─c923803e-43c0-5df6-ac8e-0964d00fbcdf
# ╟─82cf01ae-afc3-5584-8707-fe4d589529fc
# ╠═10086014-1170-5d92-978b-87db5766a3ce
# ╠═84f814c2-ac7a-5c3b-9003-c7cdcefa03f3
# ╟─0051a563-09e8-5332-866f-fc1a17eb3226
# ╠═3c24f4e6-1ef8-540e-b44b-981f35b705fe
# ╟─7b8e675e-07b4-53ca-9a1c-89b5c1c7bc8e
# ╟─819bbce8-e987-5a0c-a028-bb911385dd9b
# ╠═df97c984-1366-5b9b-8ead-17806b24337a
# ╠═3dcc0b09-cf36-5bbb-a790-3e0e30382fc0
# ╟─dd1f3b26-da34-5468-ba6e-fa62265c8c20
# ╟─8c157e78-66b2-59fc-abe8-4f2119fb7617
# ╠═78a8e431-f30c-597c-bad9-3c58a2efe2ab
# ╠═01ee4726-f178-54ad-b1a5-da7c3b166119
# ╟─05e2e267-b366-5524-b4b9-f0ff7e8eac07
# ╠═4786dae8-ed06-5c03-94b6-107475547eec
# ╟─e4873c54-7aea-5515-9afe-9e47c6e616ff
# ╠═c2053161-7cbc-5229-9f7c-ab0a168392ed
# ╟─9881d16a-558f-5fcd-bdff-ea09093bb5f2
# ╠═0464638e-b5f3-5ad4-a949-906236e58806
# ╟─37eabe0c-58cc-50c8-a9a7-99e8c6155d67
# ╟─38824819-38c2-59e8-92e6-6e54f264bf9d
