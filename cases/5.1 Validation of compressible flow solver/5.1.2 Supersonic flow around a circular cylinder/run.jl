using Pkg
Pkg.activate(joinpath(@__DIR__, "..", "..", "..", "environment"))
Pkg.instantiate()

using KitBase, Peridynamics, Plots, DelimitedFiles, Colors, OffsetArrays
using Base.Threads: @threads
using ProgressMeter: @showprogress

using Base.Threads
println("Number of threads: ", nthreads())

cd(@__DIR__)

current_path = pwd()

project_root = normpath(joinpath(@__DIR__, "..", "..", ".."))

include(joinpath(project_root, "src", "ibm.jl"))
include(joinpath(project_root, "src", "tools.jl"))
include(joinpath(project_root, "src", "output_vtk.jl"))
include(joinpath(project_root, "src", "my_boundarys.jl"))
include(joinpath(project_root, "src", "evolution.jl"))
include(joinpath(project_root, "src", "geometry.jl"))
include(joinpath(project_root, "src", "geometry_ib.jl"))
include(joinpath(project_root, "src", "mesh.jl"))

#--- fluid ---#
set = Setup(
    case = "rectangle",
    space = "2d0f0v",
    boundary = ["fix", "extra", "extra", "extra"],
    limiter = "vanleer",
    cfl = 0.2,
    maxTime = 2.0,
    flux = "gks",
    hasForce = false,
    )

tem_ref = 1.0

n_points = 40  # 网格点的数量
x_min, x_max = 1.0, 0.0  # 定义物理空间的范围

# 生成均匀分布的参数空间
t = range(0.0, 1.0+1.0/n_points, length=n_points+2)

# 指数变换，控制指数衰减速度的参数
a = 2.0  # 你可以调整这个参数来控制网格的非均匀性
X1 = reverse(x_min .+ (x_max - x_min) .* (exp.(a * t) .- 1.0) ./ (exp(a) - 1.0))

X2 = range(1.0, 3.0, length=257)

n_points = 60  # 网格点的数量
x_min, x_max = 3.0, 10.0  # 定义物理空间的范围

# 生成均匀分布的参数空间
t = range(0.0, 1.0+1.0/n_points, length=n_points+2)

# 指数变换，控制指数衰减速度的参数
a = 4.0  # 你可以调整这个参数来控制网格的非均匀性
X3 = x_min .+ (x_max - x_min) .* (exp.(a * t) .- 1.0) ./ (exp(a) - 1.0)

X = unique(vcat(X1, X2, X3))

n_points = 30  # 网格点的数量
x_min, x_max = 5.0, 0.0  # 定义物理空间的范围

# 生成均匀分布的参数空间
t = range(0.0, 1.0+1.0/n_points, length=n_points+2)

# 指数变换，控制指数衰减速度的参数
a = 4.5  # 你可以调整这个参数来控制网格的非均匀性
Y1 = reverse(x_min .+ (x_max - x_min) .* (exp.(a * t) .- 1.0) ./ (exp(a) - 1.0))

Y2 = range(5.0, 7.0, length=257)

n_points = 30  # 网格点的数量
x_min, x_max = 7.0, 12.0  # 定义物理空间的范围

# 生成均匀分布的参数空间
t = range(0.0, 1.0+1.0/n_points, length=n_points+2)

# 指数变换，控制指数衰减速度的参数
a = 4.5  # 你可以调整这个参数来控制网格的非均匀性
Y3 = x_min .+ (x_max - x_min) .* (exp.(a * t) .- 1.0) ./ (exp(a) - 1.0)

Y = unique(vcat(Y1, Y2, Y3))

ps = build_mesh(0.0, 10.0, size(X, 1) - 3, 0.0, 12.0, size(Y, 1) - 3, X, Y)

# ps = PSpace2D(0.0, 60.0, 600, 0.0, 50.0, 500, 1, 1)
vs = nothing

U_∞ = 2.0 * sound_speed(1.0, 1.4)
Re = 300.0

gas = Gas(Kn = 1e-3, Ma = 0.1, Pr = 0.71, K = 1.0, γ = 1.4, μᵣ = U_∞ / Re, ω = 0.74)

prim0 = [1.0, 0.0, 0.0, 1.0]
prim1 = [1.0, U_∞, 0.0, 1.0]

fw = function (x, y, args...)        
    pr = bc(x, y, args...)
    prim_conserve(pr, gas.γ)
end

bc = function (x, y, args...)
    if x < 100.0
        return prim1
    else
        return prim0
    end
end

ib0 = IB(fw, bc, NamedTuple())

function circle_bounary(cx, cy, r, num = 257)
    t = range(0.0, 2π, length = num)
    theta = [(t[iter] + t[iter+1])*0.5 for iter in 1:size(t, 1)-1]
    circle = [[cx + r * cos(theta[iter]), cy + r * sin(theta[iter])] for iter in axes(theta, 1)]
    return circle
end

boundarys = circle_bounary(2.0, 6.0, 0.5)
temperature = [1.0 + 0.5 * U_∞^2 for iter in axes(boundarys, 1)]

ks = SolverSet(set, ps, vs, gas, ib0)
ctr, a1face, a2face = init_fvm(ks; structarray = true)
ib, gc_nids, ghost_ctr = build_ib(ps, boundarys)

dtf = timestep(ks, ctr, 0.0)

nt = 20000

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

@showprogress for tt in 1:nt
    update_ghost!(ctr, ks.ps, ks.gas, ib, gc_nids, ghost_ctr, boundarys, temperature; slip = false)

    my_gks_evolve!(ks, ctr, a1face, a2face, ib, ghost_ctr, dtf)

    update_field!(ks, ctr, a1face, a2face, ib.flags, res)

    for i in axes(ib.flags, 1), j in axes(ib.flags, 2)
        if ib.flags[i,j] == -2 || ib.flags[i,j] == 0
            ctr[i,j].prim .= prim0
        end
    end

    if mod(tt, 10) == 0

        write_fluid_vtk(ks, ctr, output_path_fluid, tt, dtf)

        # 打开文件进行写入
        open(joinpath(output_path_fluid_txt, string(tt) * "output.txt"), "w") do file
            
            for i in axes(ps.x, 1)
                for j in axes(ps.x, 2)
                    #if ps.x[i, j] < 0.1
                        line = "$(ps.x[i,j]) $(ps.y[i,j]) $(ctr[i,j].prim[1]) $(ctr[i,j].prim[2]) $(ctr[i,j].prim[3]) $(1.0 / ctr[i,j].prim[end])  $(0.5 * ctr[i,j].prim[1] / ctr[i,j].prim[end])"
                        println(file, line)
                    #end
                end
            end

        end
    end
end

