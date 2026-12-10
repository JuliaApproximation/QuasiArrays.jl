using Documenter, QuasiArrays

DocMeta.setdocmeta!(QuasiArrays, :DocTestSetup, :(using QuasiArrays); recursive=true)

makedocs(
    sitename="QuasiArrays.jl",
    modules=[QuasiArrays],
    checkdocs=:exports,
    format=Documenter.HTML(prettyurls=false, edit_link="master"),
    pages=[
        "Getting started" => "index.md",
        "Indexing and axes" => "indexing.md",
        "Linear algebra" => "linear-algebra.md",
        "Continuous axes" => "continuous.md",
        "API reference" => "reference.md",
    ],
)
