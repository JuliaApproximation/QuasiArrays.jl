# Building the documentation

From the repository root, install the documentation dependencies and build the
HTML pages.

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(PackageSpec(path=pwd())); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Open `docs/build/index.html` to browse the result. The build checks the doctests
in the pages and docstrings. On GitHub Actions, download the `documentation`
artifact from the Documentation workflow and open its `index.html`.
