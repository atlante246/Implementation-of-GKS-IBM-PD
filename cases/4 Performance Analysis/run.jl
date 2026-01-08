using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", "environment"))
Pkg.instantiate()

using KitBase, Peridynamics, Plots, DelimitedFiles, Colors, OffsetArrays
using Base.Threads: @threads
using ProgressMeter: @showprogress

using Base.Threads
println("Number of threads: ", nthreads())

cd(@__DIR__)

current_path = pwd()

project_root = normpath(joinpath(@__DIR__, "..", ".."))

include(joinpath(project_root, "src", "bb_flux_fluid.jl"))
include("full_cou_sub.jl")
include(joinpath(project_root, "src", "modify.jl"))
include(joinpath(project_root, "src", "boundary_sort.jl"))

include(joinpath(project_root, "src", "tools.jl"))
include(joinpath(project_root, "src", "my_boundarys.jl"))
include("ibm.jl")
include(joinpath(project_root, "src", "output_vtk.jl"))
include(joinpath(project_root, "src", "evolution.jl"))
include(joinpath(project_root, "src", "geometry.jl"))
include(joinpath(project_root, "src", "geometry_ib.jl"))
include(joinpath(project_root, "src", "mesh.jl"))

#--- fluid ---#
set = Setup(
    case = "rectangle",
    space = "2d0f0v",
    boundary = ["fix", "riemann", "extra", "extra"],
    limiter = "vanleer",
    cfl = 0.2,
    maxTime = 2.0,
    flux = "gks",
    hasForce = false,
    )

tem_ref = 244.514
rho_ref = 0.399
u_ref = (2 * 8.31 * tem_ref / (29 * 0.001))^0.5
l_ref = 1.0
p_ref = 28004.91 * 2
t_ref = l_ref / u_ref
μ_ref = rho_ref * u_ref * l_ref

ps = PSpace2D(-4, 4, 1600, -4, 4, 1600, 1, 1)

vs = nothing

U_∞ = 1.7 * sound_speed(1.0, 1.4)
Re = 200000.0

gas = Gas(Kn = 1e-3, Ma = 0.1, Pr = 0.71, K = 1.0, γ = 1.4, μᵣ = U_∞ / Re, ω = 0.74)

prim0 = [1.0, 0.0, 0.0, 1.0]
prim1 = [1.0, U_∞, 0.0, 1.0]

fw = function (x, y, args...)        
    pr = bc(x, y, args...)
    prim_conserve(pr, gas.γ)
end

bc = function (x, y, args...)
    if x < 16.0
        return prim1
    else
        return prim0
    end
end

ib0 = IB(fw, bc, NamedTuple())

ks = SolverSet(set, ps, vs, gas, ib0)
ctr, a1face, a2face = init_fvm(ks; structarray = true)

dtf = timestep(ks, ctr, 0.0) * t_ref

nt = 10

mt = fill(0.0, 4, nt)

res = zeros(4)

# output_path_fluid = joinpath(current_path, "fluid")
# if isdir(output_path_fluid)
#     recursive_delete_files(output_path_fluid)
#     rm(output_path_fluid)
# end
# mkpath(output_path_fluid)

# output_path_fluid_txt = joinpath(current_path, "fluid_txt")
# if isdir(output_path_fluid_txt)
#     recursive_delete_files(output_path_fluid_txt)
#     rm(output_path_fluid_txt)
# end
# mkpath(output_path_fluid_txt)

# output_path_solid = joinpath(current_path, "solid")
# if isdir(output_path_solid)
#     recursive_delete_files(output_path_solid)
#     rm(output_path_solid)
# end
# mkpath(output_path_solid)

# Solid
radius = 0.5
Δx = 0.0049
δ = 4 * Δx

pos, vol = uniform_box(2.0, 2.0, Δx, Δx)
circle = findall(p->pos[1, p]^2 + pos[2, p]^2 < 1.0, 1:size(pos, 2))
pos = pos[:,circle]
vol = vol[circle]

hull_indices  = boundary(pos, Δx) 

boundarys = [[pos[1,iter] / l_ref, pos[2,iter] / l_ref] for iter in hull_indices]
ib, gc_nids, ghost_ctr = build_ib(ks.ps, boundarys)

body = Body(BBTMaterial(), pos, vol)
material!(body; horizon=δ, E=4.0e7, rho=1.0e2, epsilon_c=0.01, kc=60, aph=11.5e-6, cv=472.0, rft=273, dx = Δx, D = 2)

point_set!(p -> true, body, :press_area)

press_3bc = fill(0.0, 3, size(pos, 2))
forcedensity_bc!(press_3bc, body, :press_area)

anim_f = Animation()
anim_s = Animation()
anim_cx = Animation() 
anim_cy = Animation() 
anims = [anim_f, anim_s, anim_cx, anim_cy]

dim_int = 2  

tth,ttm = cal_thermal_step(100.0, 2.0e8, 400.0, δ, Δx, 1.0e2, dim_int)     
dv = DirectV(nt, minimum([tth,ttm,dtf]))
job = Job(body, dv; path=joinpath(@__DIR__, "couplings_solid"), freq=500, fields=(:displacement, :temperature, :damage))
  
@time ret = cou_submit(job,"mech", ks, anims, press_3bc)

cd(@__DIR__)

writedlm("./output/output" * string(nthreads()) * ".txt", mt)