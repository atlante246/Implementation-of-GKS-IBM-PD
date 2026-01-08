using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", "environment"))
Pkg.instantiate()

using Peridynamics

project_root = normpath(joinpath(@__DIR__, "..", ".."))
include("bb_flux_fluid.jl")
include("m1sub.jl")
include(joinpath(project_root, "src", "modify.jl"))
include(joinpath(project_root, "src", "boundary_sort.jl"))
using Distributions

l = 0.05
w = 0.05
a = 0.005
Δx = l/500
δ = 3.015Δx 
b = 0.04772 
dt = 1.3367e-8
nt = 1250

pos, vol = uniform_box(l, w+6Δx, Δx, Δx)

body = Body(BBTMaterial(), pos, vol)
material!(body; horizon=3.015Δx, E=1.92e11, rho=8.0e3, epsilon_c=b, kc=100.0, aph=1.0e-6, cv=400.0, rft=273, dx = Δx, D = 2) 

point_set!(p -> (p[2] >= w / 2), body, :outer_area1)
point_set!(p -> (p[2] <= -w /2), body, :outer_area2)

velocity_bc!(t -> 20.0, body, :outer_area1, :y)
velocity_bc!(t -> -20.0, body, :outer_area2, :y)

point_set!(p -> abs(p[1])<= a && (p[2] >= 0.0), body, :u_n)
point_set!(p -> abs(p[1])<= a && (p[2] <= 0.0), body, :d_n)
precrack!(body, :u_n, :d_n)       

dim_int = 2
vv = DirectV(nt, dt)
job = Job(body, vv; freq=10, path=joinpath(@__DIR__, "ret_c"))
thd, hst, pd_out = @time m_submit(job, "mech");
#
function cal_len(pd_out, hst, dt)
    inds = Vector{Int}()
    len_t = fill(0.0, 2, size(pd_out, 1))
    for i in eachindex(pd_out)
        len_t[1, i] = dt * i
        xms, xis = findmax(pd_out[i][1, hst[i]])
        inx = hst[i][xis]
        push!(inds, inx)
        len_t[2, i] = xms
    end
    return len_t
end