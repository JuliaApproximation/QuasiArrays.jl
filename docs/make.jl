using Documenter, QuasiArrays

DocMeta.setdocmeta!(QuasiArrays, :DocTestSetup, :(using QuasiArrays); recursive=true)

makedocs(
    sitename="QuasiArrays.jl",
    modules=[QuasiArrays],
    checkdocs=:exports,
    format=Documenter.HTML(prettyurls=get(ENV, "CI", nothing) == "true", edit_link="master"),
    pages=[
        "Getting started" => "index.md",
        "Indexing and axes" => "indexing.md",
        "Linear algebra" => "linear-algebra.md",
        "Continuous axes" => "continuous.md",
        "API reference" => "reference.md",
    ],
)

deploydocs(
    repo="github.com/JuliaApproximation/QuasiArrays.jl.git",
    devbranch="master",
    push_preview=true,
)
