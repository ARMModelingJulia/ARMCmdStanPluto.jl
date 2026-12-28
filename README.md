# ARMCmdStanPluto.jl

![Lifecycle](https://img.shields.io/badge/lifecycle-active-green.svg)
[![Notebooks](https://github.com/ARMModelingJulia/ARMCmdStanPluto.jl/actions/workflows/Notebooks.yml/badge.svg)](https://github.com/ARMModelingJulia/ARMCmdStanPluto.jl/actions/workflows/Notebooks.yml)

## Purpose

This project contains Pluto notebooks with Julia versions of the examples in ["Data Analysis Using Regression and Multilevel/Hierarchical Models" (`ARM`)](http://www.stat.columbia.edu/~gelman/arm/) by Andrew Gelman and Jennifer Hill. The notebooks are intended to be used in conjunction with the book and follow its R scripts chapter by chapter.

The notebooks use Stan (the `cmdstan` executable) through [CmdStan.jl](https://github.com/StanJulia/CmdStan.jl). Support functions and datasets come from [ARMModeling.jl](https://github.com/ARMModelingJulia/ARMModeling.jl), which is loaded by [ARMCmdStanPlutoSupport.jl](https://github.com/ARMModelingJulia/ARMCmdStanPlutoSupport.jl). Plots use (Cairo)Makie.jl; least squares and maximum likelihood fits use GLM.jl and MixedModels.jl.

This is work in progress: [`docs/Todo.md`](docs/Todo.md) lists what is there, what is missing and how the results compare with the R scripts. A summary is in ARMModeling.jl's documentation: [Results per chapter](https://armmodelingjulia.github.io/ARMModeling.jl/dev/results/).

## Usage

The notebooks need:

* Julia 1.11 or later.
* A CmdStan installation (≥ 2.40). Point CmdStan.jl to it with `ENV["CMDSTAN"]` (or `ENV["JULIA_CMDSTAN_HOME"]`), e.g. in `~/.julia/config/startup.jl`; see the CmdStan.jl README for details.

1. ARMModeling.jl is registered, so step 2 installs it. Until ARMCmdStanPlutoSupport.jl is registered, it has to be next to this project in `~/.julia/dev`, without `.jl` in the folder names; `[sources]` in `Project.toml` points to it:

```
~/.julia/dev/ARMCmdStanPlutoSupport
~/.julia/dev/ARMCmdStanPluto
```

2. Install the dependencies:

```
$ cd ~/.julia/dev/ARMCmdStanPluto
$ julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

3. Start a Pluto notebook server from an environment that includes `Pluto`:

```
$ cd notebooks
$ julia

julia> using Pluto
julia> Pluto.run()
```

4. A Pluto page opens in your browser. Select a notebook in the `open a file` entry box, e.g. type `./ARM/`.

## Using Pluto's package management (or not!)

The notebooks start with `Pkg.activate(expanduser("~/.julia/dev/ARMCmdStanPluto"))`, so they run inside this project's environment instead of Pluto's built-in package manager. This requires the project to be in `~/.julia/dev` as shown above.

The notebook files are saved in the format of Pluto 1.1.2. Another version changes the version line, and possibly the places of cells, when it opens a notebook: see [Notebook file format](https://armmodelingjulia.github.io/ARMModeling.jl/dev/notebook_format/).

## Testing

`test/runtests.jl` runs every notebook top to bottom, each in its own Julia process, and checks that every cell runs. It does not check the results.

```
$ julia --project=. test/runtests.jl
$ ARM_NOTEBOOKS="ARM/03,ARM/12" julia --project=. test/runtests.jl
```

`ARM_NOTEBOOKS` selects notebooks, `ARM_NTASKS` sets how many run at once (default 4) and `ARM_TIMEOUT` the seconds allowed per notebook (default 1200). [Testing the notebooks](https://armmodelingjulia.github.io/ARMModeling.jl/dev/testing/) has more examples.

## License

The code in this project is released under the [MIT License](LICENSE.md). The datasets come with ARMModeling.jl and remain under the terms of their original sources.

## Acknowledgements

Of course, without the book by Andrew Gelman and Jennifer Hill, this project would not have been possible.

The first notebooks were copied from [RegressionAndOtherStoriesCmdStanPluto.jl](https://github.com/RegressionAndOtherStoriesJulia/RegressionAndOtherStoriesCmdStanPluto.jl), and the project follows the structure of [StatisticalRethinkingCmdStanPluto.jl](https://github.com/StatisticalRethinkingJulia/StatisticalRethinkingCmdStanPluto.jl).
