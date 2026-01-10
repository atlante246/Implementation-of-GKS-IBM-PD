#!/bin/bash
julia run.jl
julia -t 2 run.jl
julia -t 4 run.jl
julia -t 8 run.jl
julia -t 16 run.jl