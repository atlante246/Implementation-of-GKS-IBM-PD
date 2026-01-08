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

n_points = 40
x_min, x_max = -2.0, -4.0

t = range(0.0, 1.0+1.0/n_points, length=n_points+2)

a = 2.0
X1 = reverse(x_min .+ (x_max - x_min) .* (exp.(a * t) .- 1.0) ./ (exp(a) - 1.0))

X2 = range(-2.0, 2.0, length=257)

n_points = 60
x_min, x_max = 2.0, 16.0

t = range(0.0, 1.0+1.0/n_points, length=n_points+2)

a = 4.0
X3 = x_min .+ (x_max - x_min) .* (exp.(a * t) .- 1.0) ./ (exp(a) - 1.0)

X = unique(vcat(X1, X2, X3))

n_points = 30
x_min, x_max = -2.0, -12.0

t = range(0.0, 1.0+1.0/n_points, length=n_points+2)

a = 4.5
Y1 = reverse(x_min .+ (x_max - x_min) .* (exp.(a * t) .- 1.0) ./ (exp(a) - 1.0))

Y2 = range(-2.0, 2.0, length=257)

n_points = 30
x_min, x_max = 2.0, 12.0

t = range(0.0, 1.0+1.0/n_points, length=n_points+2)

a = 4.5
Y3 = x_min .+ (x_max - x_min) .* (exp.(a * t) .- 1.0) ./ (exp(a) - 1.0)

Y = unique(vcat(Y1, Y2, Y3))

ps = build_mesh(-4.0, 16.0, size(X, 1) - 3, -12.0, 12.0, size(Y, 1) - 3, X, Y)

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

# 
primary_data = readdlm("input.txt")

aa = 0

for i in axes(ps.x, 1)
    for j in axes(ps.x, 2)
        global aa += 1
        ctr[i, j].prim .= primary_data[aa, 3:6]
        ctr[i, j].prim[4] = 1.0 / ctr[i, j].prim[4]
        ctr[i, j].w .= prim_conserve(ctr[i, j].prim, gas.γ)
    end
end

dtf = timestep(ks, ctr, 0.0) * t_ref

nt = 10000

res = zeros(4)

output_path_fluid = joinpath(current_path, "fluid")
if isdir(output_path_fluid)
    recursive_delete_files(output_path_fluid)
    rm(output_path_fluid)
end
mkpath(output_path_fluid)

output_path_fluid_txt = joinpath(current_path, "fluid_txt")
if isdir(output_path_fluid_txt)
    recursive_delete_files(output_path_fluid_txt)
    rm(output_path_fluid_txt)
end
mkpath(output_path_fluid_txt)

output_path_solid = joinpath(current_path, "solid")
if isdir(output_path_solid)
    recursive_delete_files(output_path_solid)
    rm(output_path_solid)
end
mkpath(output_path_solid)

# Solid
radius = 1.0
Δx = 0.005
δ = 4 * Δx
m = 6

pos, vol = uniform_box(2.0, 2.0, Δx, Δx)
circle = findall(p->pos[1, p]^2 + pos[2, p]^2 < 1.0, 1:size(pos, 2))
pos = pos[:,circle]
vol = vol[circle]

hull_indices  = boundary(pos, Δx) 

# hull_indices = reverse(hull_indices)

boundarys = [[pos[1,iter] / l_ref, pos[2,iter] / l_ref] for iter in hull_indices]
ib, gc_nids, ghost_ctr = build_ib(ks.ps, boundarys)

body = Body(BBTMaterial(), pos, vol)
material!(body; horizon=δ, E=4.0e7, rho=1.0e2, epsilon_c=0.01, kc=60, aph=11.5e-6, cv=472.0, rft=273, dx = Δx, D = 2)

point_set!(p -> true, body, :press_area)

press_3bc = fill(0.0, 3, size(pos, 2))   

forcedensity_bc!(press_3bc, body, :press_area)

sp = [-0.2, 0.0]
lc = 0.4
ex = 1.0 
ey = sqrt(1.0- ex^2)  
ep = sp .+ lc*[ex, ey]
nx = -ey
ny = ex

u_n = Symbol("cu_area")
d_n = Symbol("cd_area")

point_set!(p -> (0 < (p[1]-sp[1])*ex + (p[2]-sp[2])*ey < lc) && 
(0.0 < (p[1]-sp[1])*nx + (p[2]-sp[2])*ny < 6Δx) , body, u_n)

point_set!(p -> (0 < (p[1]-sp[1])*ex + (p[2]-sp[2])*ey < lc) && 
(0.0 > (p[1]-sp[1])*nx + (p[2]-sp[2])*ny > -6Δx) , body, d_n)

precrack!(body, u_n, d_n)       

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