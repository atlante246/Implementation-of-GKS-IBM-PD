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


#--- fluid ---#
set = Setup(
    case = "rectangle",
    space = "2d0f0v",
    boundary = ["fix", "extra", "mirror", "mirror"],
    limiter = "vanleer",
    cfl = 0.2,
    maxTime = 2.0,
    flux = "hllc",
    hasForce = false,
    )
nx1 = 40
nx2 = 200
nx3 = 240
ny = 65

tem_ref = 293.2126
rho_ref = 1.2
u_ref = 410.2845
l_ref = 1.0
p_ref = 101000 * 2
t_ref = l_ref / u_ref

ps1 = PSpace2D(0.0, 0.04, nx1, 0.0, 0.065, ny, 1, 1)
ps2 = PSpace2D(0.04, 0.06, nx2, 0.0, 0.065, ny, 1, 1)
ps3 = PSpace2D(0.06, 0.3, nx3, 0.0, 0.065, ny, 1, 1)

field_names = [:x, :y, :dx, :dy, :vertices, :areas, :n]

# 用于存储新创建的 OffsetArrays
new_fields = Dict{Symbol, OffsetArray}()

for field_name in field_names
    X1 = getfield(ps1, field_name)
    X2 = getfield(ps2, field_name)
    X3 = getfield(ps3, field_name)

    if ndims(X1) == 2
        combined_data = vcat(X1[0:nx1, :], X2[1:nx2, :], X3[1:nx3+1, :])
        new_offsets = (0:size(combined_data, 1)-1, 0:size(combined_data, 2)-1)
    elseif ndims(X1) == 3
        combined_data = vcat(X1[0:nx1, :, :], X2[1:nx2, :, :], X3[1:nx3+1, :, :])
        new_offsets = (0:size(combined_data, 1)-1, 0:size(combined_data, 2)-1, 1:size(combined_data, 3))
    else 
        combined_data = vcat(X1[0:nx1, :, :, :], X2[1:nx2, :, :, :], X3[1:nx3+1, :, :, :])
        new_offsets = (0:size(combined_data, 1)-1, 0:size(combined_data, 2)-1, 1:size(combined_data, 3), 1:size(combined_data, 4))
    end

    new_var_name = Symbol(string(field_name) * "_new")
    
    # 创建新的 OffsetArray 并存储到字典中
    new_fields[new_var_name] = OffsetArray(combined_data, new_offsets)
end

# 从字典中提取新创建的字段
ps = PSpace2D(0.0, 0.3, nx1+nx2+nx3, 0.0, 0.065, ny, 
                new_fields[:x_new], 
                new_fields[:y_new], 
                new_fields[:dx_new], 
                new_fields[:dy_new], 
                new_fields[:vertices_new], 
                new_fields[:areas_new], 
                new_fields[:n_new])

vs = nothing
gas = Gas(Kn = 1e-3, Ma = 0.8, K = 1.0, γ = 1.4)

prim0 = [1.0, 0.0, 0.0, 1.0]
prim1 = [1.3583, 0.2671, 0.0, 1 / 1.1349]

fw = function (x, y, args...)        
    pr = bc(x, y, args...)
    prim_conserve(pr, gas.γ)
end

bc = function (x, y, args...)
    if x < 0.05
        return prim1
    else
        return prim0
    end
end

ib0 = IB(fw, bc, NamedTuple())

ks = SolverSet(set, ps, vs, gas, ib0)
ctr, a1face, a2face = init_fvm(ks; structarray = true)

# old_ctr = deepcopy(ctr)

dtf = timestep(ks, ctr, 0.0) * t_ref

nt = 70000

# Solid
l = 0.05
Δx = l/200
δ = 3.015 * Δx

pos, vol =uniform_box(0.02l, l+3Δx, Δx, Δx; center_x=0.05+0.01l, center_y=0.5l-1.5Δx, center_z=0)    
body = Body(BBTMaterial(), pos, vol)
material!(body; horizon=3.015Δx, E=2.2e11, rho=7.6e3, epsilon_c=10, kc=60, aph=11.5e-6, cv=472.0, rft=273, dx = Δx, D = 2)

hull_indices  = boundary(pos, Δx)

boundarys = [[pos[1,iter], pos[2,iter]] for iter in hull_indices]    
ib, gc_nids, ghost_ctr = build_ib(ks.ps, boundarys)

point_set!(p -> (abs(p[1]-0.05-0.01l) > (0.01l-Δx) || p[2] > (l-Δx)) && p[2] > 0.0, body, :press_area)

point_set!(p -> p[2] < 0.0, body, :fixed_area)
velocity_bc!(t -> 0.0, body, :fixed_area, :x)
velocity_bc!(t -> 0.0, body, :fixed_area, :y)
velocity_bc!(t -> 0.0, body, :fixed_area, :z)

press_3bc = fill(0.0, 3, size(pos, 2))
forcedensity_bc!(press_3bc, body, :press_area)

anim_f = Animation()
anim_s = Animation()
anim_cx = Animation() 
anim_cy = Animation() 
anims = [anim_f, anim_s, anim_cx, anim_cy]
dim_int = 2   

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

if isfile(joinpath(current_path, "tot_press.txt"))
    rm(joinpath(current_path, "tot_press.txt"))
end
    
tth,ttm = cal_thermal_step(60.0, 2.2e11, 472.0, δ, Δx, 7.6e3, dim_int)     
dv = DirectV(nt, minimum([tth,ttm,dtf]))
job = Job(body, dv; path=joinpath(@__DIR__, "couplings_solid"), freq=500, fields=(:displacement, :temperature, :damage))

  
@time cou_submit(job,"mech", ks, anims, press_3bc)

# gif(anim_cx, "anim_central_tem_x.gif")
# gif(anim_cy, "anim_central_tem_y.gif")

cd(@__DIR__)
