
using Peridynamics, TimerOutputs, ProgressMeter, Base.Threads

struct BBTMaterial <: Peridynamics.AbstractMaterial end

struct BBTPointParameters <: Peridynamics.AbstractPointParameters
    δ::Float64
    rho::Float64
    E::Float64
    nu::Float64
    G::Float64
    K::Float64
    λ::Float64
    μ::Float64
    Gc::Float64
    εc::Float64
    bc::Float64
    kc::Float64 # thermal conductivity
    kp::Float64 # microconductivity
    aph::Float64 # thermal expansion
    cv::Float64 # specific heat capacity
    rft::Float64 # Reference temperature
    dx::Float64
end

mutable struct Pdpoints <: Peridynamics.AbstractStorage
    position::Matrix{Float64}
    displacement::Matrix{Float64}
    damage::Vector{Float64}
    temperature::Matrix{Float64}
    
    function Pdpoints(n_points::Int)
        position = zeros(3,n_points)
        displacement = zeros(3,n_points)        
        temperature = zeros(1, n_points)  
        damage = zeros(n_points)  
        new(position, displacement, damage, temperature)
    end 
     
    function Pdpoints(pos::Matrix{Float64}, disp::Matrix{Float64}, damage::Vector{Float64}, temp::Matrix{Float64})
        new(pos, disp, damage, temp)
    end 
          
end

struct Mjob{S<:Peridynamics.SpatialSetup, T<:Peridynamics.AbstractTimeSolver}
    spatial_setup::S
    time_solver::T

    function Mjob(spatial_setup::S, time_solver::T) where {S,T}
        Peridynamics.pre_submission_check(spatial_setup)
        return new{S,T}(spatial_setup, time_solver)
    end
end

mutable struct DirectV <: Peridynamics.AbstractTimeSolver
    sys_steps::Int
    Δt::Float64

    function DirectV(sys_steps::Int, stepsize::Real)
        new(sys_steps, stepsize)
    end
end

mutable struct Mbond
    neighbor::Int
    length::Float64
    vol_m::Float64    ### voleme modify coefficient 
    surf_th::Float64  ### surface modify coefficient of thermal zone
    surf_mh::Float64  ### surface modify coefficient of deformation zone 
end

struct MbondDiscretization <: Peridynamics.AbstractDiscretization
    bonds::Vector{Mbond}
    n_neighbors::Vector{Int}
    bond_ids::Vector{UnitRange{Int}}
    volume::Vector{Float64}
end

struct Mparameters 
    dx::Float64
    δ::Float64
    kc::Float64 # thermal conductivity
    kp::Float64 # microconductivity
    E::Float64
    bc::Float64
end


@inline Peridynamics.point_param_type(::BBTMaterial) = BBTPointParameters

@inline function Peridynamics.allowed_material_kwargs(::BBTMaterial)
    return (Peridynamics.DEFAULT_POINT_KWARGS..., :kc, :aph, :cv, :rft, :dx, :D)
end

function Peridynamics.get_point_params(::BBTMaterial, p::Dict{Symbol,Any})
    δ = Peridynamics.get_horizon(p)
    rho = Peridynamics.get_density(p)
    if haskey(p, :nu)
        msg = "keyword `nu` is not allowed for BBTMaterial!\n"
        msg *= "Bond-based peridynamics has a limitation on the possion ratio.\n"
        msg *= "Therefore, when using BBTMaterial, `nu` is hardcoded as 1/3 for 2D && 1/4 for 3D.\n"
        throw(ArgumentError(msg))
    end
    
    if haskey(p, :D)
        p[:nu] = 0.33
    else 
        p[:nu] = 1/4    
    end
    
    E, nu, G, K, λ, μ = Peridynamics.get_elastic_params(p)
    Gc, εc = Peridynamics.get_frac_params(p, δ, K)
    kc, aph, cv, rft, dx = get_thermal_params(p, δ)
    
    if haskey(p, :D) #2D 
        bc = 9 * E / (π * dx * δ^3) # bond constant
        kp = 6 * kc / (π * dx * δ^3) # microcndicitvity constant
    else #3D
        bc = 12 * E / (π * δ^4) 
        kp = 6 * kc / (π * δ^4) 
    end    

    return BBTPointParameters(δ, rho, E, nu, G, K, λ, μ, Gc, εc, bc, kc, kp, aph, cv, rft, dx)
end

function get_thermal_params(p::Dict{Symbol,Any}, δ)
    haskey(p, :kc) || throw(UndefKeywordError(:kc))
    haskey(p, :aph) || throw(UndefKeywordError(:aph))
    haskey(p, :cv) || throw(UndefKeywordError(:cv))
    haskey(p, :rft) || throw(UndefKeywordError(:rft))
    haskey(p, :dx) || throw(UndefKeywordError(:dx))

    kc::Float64 = float(p[:kc])
    kc ≤ 0 && throw(ArgumentError("`kc` should be larger than zero!\n"))
    aph::Float64 = float(p[:aph])
    aph ≤ 0 && throw(ArgumentError("`aph` should be larger than zero!\n"))
    cv::Float64 = float(p[:cv])
    cv ≤ 0 && throw(ArgumentError("`cv` should be larger than zero!\n"))
    rft::Float64 = float(p[:rft])
    rft ≤ 0 && throw(ArgumentError("`rft` should be larger than zero!\n"))
    dx::Float64 = float(p[:dx])
    dx ≤ 0 && throw(ArgumentError("`dx` should be larger than zero!\n"))
        
    return kc, aph, cv, rft, dx
end

@inline Peridynamics.discretization_type(::BBTMaterial) = Peridynamics.BondDiscretization

@inline function Peridynamics.init_discretization(body::Body{BBTMaterial}, args...)
    return Peridynamics.init_bond_discretization(body, args...)
end

struct BBTVerletStorage <: Peridynamics.AbstractStorage
    position::Matrix{Float64}
    displacement::Matrix{Float64}
    velocity::Matrix{Float64}
    velocity_half::Matrix{Float64}
    acceleration::Matrix{Float64}
    b_int::Matrix{Float64}
    b_ext::Matrix{Float64}
    damage::Vector{Float64}
    bond_active::Vector{Bool}
    n_active_bonds::Vector{Int}
    temperature::Matrix{Float64}
    pflux::Matrix{Float64}
    hsource::Matrix{Float64}
end

const BBTStorage = Union{BBTVerletStorage}

@inline Peridynamics.storage_type(::BBTMaterial, ::DirectV) = BBTVerletStorage

function Peridynamics.init_storage(::Body{BBTMaterial}, ::DirectV,
                                   bd::Peridynamics.BondDiscretization,
                                   ch::Peridynamics.ChunkHandler)
    n_loc_points = length(ch.loc_points)
    n_points_with_halo = length(ch.point_ids)
    position = copy(bd.position)
    displacement = zeros(3, n_loc_points)
    velocity = zeros(3, n_points_with_halo)
    velocity_half = zeros(3, n_loc_points)
    acceleration = zeros(3, n_loc_points)
    b_int = zeros(3, n_loc_points)
    b_ext = zeros(3, n_loc_points)
    damage = zeros(n_loc_points)
    bond_active = ones(Bool, length(bd.bonds))
    n_active_bonds = copy(bd.n_neighbors)
    temperature = zeros(1, n_points_with_halo)
    pflux = zeros(1, n_loc_points)
    hsource = zeros(1, n_loc_points)
    return BBTVerletStorage(position, displacement, velocity, velocity_half, acceleration,
                            b_int, b_ext, damage, bond_active, n_active_bonds, temperature,
                            pflux, hsource)
end

Peridynamics.storage_field(s::BBTStorage, ::Val{:temperature}) = getfield(s, :temperature)
Peridynamics.storage_field(s::BBTStorage, ::Val{:pflux}) = getfield(s, :pflux)
Peridynamics.storage_field(s::BBTStorage, ::Val{:hsource}) = getfield(s, :hsource)

@inline function Peridynamics.get_halo_read_fields(s::BBTStorage)
    return (s.position, s.velocity, s.temperature)
end
@inline Peridynamics.get_halo_write_fields(::BBTStorage) = ()

const BBTBodyChunk = Union{Peridynamics.BodyChunk{BBTMaterial,P,D,S},
                           Peridynamics.MultiParamBodyChunk{BBTMaterial,P,D,S}} where {P,D,S}

function calc_pflux!(b::BBTBodyChunk, mbd::MbondDiscretization)
    b.store.pflux .= 0.0
    for point_id in Peridynamics.each_point_idx(b)
        pflux_point!(b.store, b.dscr, b.mat, Peridynamics.get_param(b, point_id), point_id, mbd)
    end
    return nothing
end

function pflux_point!(s::BBTStorage, bd::Peridynamics.BondDiscretization, ::BBTMaterial,
                      param::BBTPointParameters, i::Int, mbd::MbondDiscretization)
    for bond_id in Peridynamics.each_bond_idx(bd, i)
        bond = bd.bonds[bond_id]
        j, L = bond.neighbor, bond.length
        volm, mof_th = mbd.bonds[bond_id].vol_m, mbd.bonds[bond_id].surf_th
        
        Δxijx = s.position[1, j] - s.position[1, i]
        Δxijy = s.position[2, j] - s.position[2, i]
        Δxijz = s.position[3, j] - s.position[3, i]
        Δvijx = s.velocity[1, j] - s.velocity[1, i]
        Δvijy = s.velocity[2, j] - s.velocity[2, i]
        Δvijz = s.velocity[3, j] - s.velocity[3, i]
        l = sqrt(Δxijx * Δxijx + Δxijy * Δxijy + Δxijz * Δxijz)
        ev = (Δxijx * Δvijx + Δxijy * Δvijy + Δxijz * Δvijz) / l
        Δtem = s.temperature[1, j] - s.temperature[1, i]
        s.pflux[1, i] += s.bond_active[bond_id] * (param.kp * Δtem / L -
                      ev * 0.5 * param.rft * param.bc * param.aph) * bd.volume[j] * volm * mof_th
    end
    return nothing
end

@inline function update_temperature!(b::Peridynamics.AbstractBodyChunk, Δt::Float64)
    for point_id in Peridynamics.each_point_idx(b)
        param = Peridynamics.get_param(b, point_id)
        k = Δt / (param.rho * param.cv)
        _update_temperature!(b.store.temperature, b.store.pflux, b.store.hsource, k, point_id)
    end
    return nothing
end

@inline function _update_temperature!(temperature, pflux, hsource, k, i)
    temperature[1, i] += (pflux[1, i] + hsource[1, i]) * k
    return nothing
end

function cou_calc_force_density!(b::BBTBodyChunk, mbd::Vector{Vector{Mbond}})
    b.store.b_int .= 0
    b.store.n_active_bonds .= 0
    for point_id in Peridynamics.each_point_idx(b)
        param = Peridynamics.get_param(b, point_id)
        mbonds = mbd[point_id]
        cou_force_density_point!(b.store, b.dscr, b.mat, param, point_id, mbonds)
    end
    return nothing
end

function cou_force_density_point!(s::BBTStorage, bd::Peridynamics.BondDiscretization,
::BBTMaterial, param::BBTPointParameters, i::Int, mbonds::Vector{Mbond})                                           
    n = 0
    for bond_id in Peridynamics.each_bond_idx(bd, i)
        bond = bd.bonds[bond_id]
        j, L = bond.neighbor, bond.length  
        n += 1
        @assert L == mbonds[n].length   
        volm, mof_mh = mbonds[n].vol_m, mbonds[n].surf_mh

        # current bond length
        Δxijx = s.position[1, j] - s.position[1, i]
        Δxijy = s.position[2, j] - s.position[2, i]
        Δxijz = s.position[3, j] - s.position[3, i]
        l = sqrt(Δxijx * Δxijx + Δxijy * Δxijy + Δxijz * Δxijz)

        # bond strain
        εm = (l - L) / L
        εt = 0.5 * (s.temperature[1, j] + s.temperature[1, i]) * param.aph
        ε = εm - εt

        # failure mechanism
        if ε > param.εc && bond.fail_permit
            s.bond_active[bond_id] = false
        end
        s.n_active_bonds[i] += s.bond_active[bond_id] * round((param.δ/L))^10

        # update of force density
        temp = s.bond_active[bond_id] * param.bc * ε / l * bd.volume[j]  * volm * mof_mh
        s.b_int[1, i] += temp * Δxijx
        s.b_int[2, i] += temp * Δxijy
        s.b_int[3, i] += temp * Δxijz
    end

    return nothing
end

function th_solve_timestep_dire!(dh::Peridynamics.ThreadsDataHandler, Δt::Float64, n::Int, options::Peridynamics.ExportOptions)
    t = n * Δt
    @threads :static for chunk_id in eachindex(dh.chunks)
        chunk = dh.chunks[chunk_id]
        Peridynamics.apply_bcs!(chunk, t)
        calc_pflux!(chunk, mbd)
        update_temperature!(chunk, Δt)
        Peridynamics.export_results(dh, options, chunk_id, n, t)
    end
    return dh
end

function th_solve_timestep_dire!(dh::Peridynamics.MPIDataHandler, Δt::Float64, n::Int, options::Peridynamics.ExportOptions)
    t = n * Δt
    chunk = dh.chunk
    Peridynamics.@timeit_debug Peridynamics.TO "apply_bcs!" Peridynamics.apply_bcs!(chunk, t)
    Peridynamics.@timeit_debug Peridynamics.TO "exchange_read_fields!" Peridynamics.exchange_read_fields!(dh)
    Peridynamics.@timeit_debug Peridynamics.TO "calc_pflux!" calc_pflux!(chunk, mbd)
    Peridynamics.@timeit_debug Peridynamics.TO "update_temperature!" update_temperature!(chunk, Δt)
    Peridynamics.@timeit_debug Peridynamics.TO "export_results" Peridynamics.export_results(dh, options, n, t)
    return dh
end

function me_solve_timestep_dire!(dh::Peridynamics.ThreadsDataHandler, Δt::Float64, Δt½::Float64, n::Int, options::Peridynamics.ExportOptions, ch_mbd::Vector{Vector{Vector{Mbond}}})
    t = n * Δt
    @threads :static for chunk_id in eachindex(dh.chunks)
        chunk = dh.chunks[chunk_id]
        Peridynamics.update_vel_half!(chunk, Δt½)
        Peridynamics.apply_bcs!(chunk, t)
        Peridynamics.update_disp_and_pos!(chunk, Δt)
    end
    @threads :static for chunk_id in eachindex(dh.chunks)
        Peridynamics.exchange_read_fields!(dh, chunk_id)
        cou_calc_force_density!(dh.chunks[chunk_id], ch_mbd[chunk_id])
    end
    @threads :static for chunk_id in eachindex(dh.chunks)
        Peridynamics.exchange_write_fields!(dh, chunk_id)
        chunk = dh.chunks[chunk_id]
        Peridynamics.calc_damage!(chunk)
        Peridynamics.update_acc_and_vel!(chunk, Δt½)
        Peridynamics.export_results(dh, options, chunk_id, n, t)
    end
    return dh
end

function me_solve_timestep_dire!(dh::Peridynamics.MPIDataHandler, Δt::Float64, Δt½::Float64, n::Int, options::Peridynamics.ExportOptions)
    t = n * Δt
    chunk = dh.chunk
    @timeit_debug TO "update_vel_half!" Peridynamics.update_vel_half!(chunk, Δt½)
    @timeit_debug TO "apply_bcs!" Peridynamics.apply_bcs!(chunk, t)
    @timeit_debug TO "update_disp_and_pos!" Peridynamics.update_disp_and_pos!(chunk, Δt)
    @timeit_debug TO "exchange_read_fields!" Peridynamics.exchange_read_fields!(dh)
    @timeit_debug TO "calc_force_density!" cou_calc_force_density!(chunk,ch_mbd[chunk_id])
    @timeit_debug TO "exchange_write_fields!" Peridynamics.exchange_write_fields!(dh)
    @timeit_debug TO "calc_damage!" Peridynamics.calc_damage!(chunk)
    @timeit_debug TO "update_acc_and_vel!" Peridynamics.update_acc_and_vel!(chunk, Δt½)
    @timeit_debug TO "export_results" Peridynamics.export_results(dh, options, n, t)
    return dh
end

function cou_solve_timestep_dire!(dh::Peridynamics.ThreadsDataHandler, Δt::Float64, Δt½::Float64, n::Int, options::Peridynamics.ExportOptions)
    t = n * Δt
    @threads :static for chunk_id in eachindex(dh.chunks)
        chunk = dh.chunks[chunk_id]
        Peridynamics.update_vel_half!(chunk, Δt½)
        Peridynamics.apply_bcs!(chunk, t)
        Peridynamics.update_disp_and_pos!(chunk, Δt)
    end
    @threads :static for chunk_id in eachindex(dh.chunks)
        Peridynamics.exchange_read_fields!(dh, chunk_id)
        chunk = dh.chunks[chunk_id]
        calc_pflux!(chunk,mbd)
        update_temperature!(chunk, Δt)
    end
    @threads :static for chunk_id in eachindex(dh.chunks)
        Peridynamics.exchange_read_fields!(dh, chunk_id)
        cou_calc_force_density!(dh.chunks[chunk_id], mbd)
    end
    @threads :static for chunk_id in eachindex(dh.chunks)
        Peridynamics.exchange_write_fields!(dh, chunk_id)
        chunk = dh.chunks[chunk_id]
        Peridynamics.calc_damage!(chunk)
        Peridynamics.update_acc_and_vel!(chunk, Δt½)
        Peridynamics.export_results(dh, options, chunk_id, n, t)
    end
    return dh
end

function cou_solve_timestep_dire!(dh::Peridynamics.MPIDataHandler, Δt::Float64, Δt½::Float64, 
n::Int, options::Peridynamics.ExportOptions)
    t = n * Δt
    chunk = dh.chunk
    Peridynamics.@timeit_debug Peridynamics.TO "update_vel_half!" Peridynamics.update_vel_half!(chunk, Δt½)
    Peridynamics.@timeit_debug Peridynamics.TO "apply_bcs!" Peridynamics.apply_bcs!(chunk, t)
    Peridynamics.@timeit_debug Peridynamics.TO "update_disp_and_pos!" Peridynamics.update_disp_and_pos!(chunk, Δt)
    Peridynamics.@timeit_debug Peridynamics.TO "exchange_read_fields!" Peridynamics.exchange_read_fields!(dh)
    Peridynamics.@timeit_debug Peridynamics.TO "calc_pflux!" calc_pflux!(chunk, mbd)
    Peridynamics.@timeit_debug Peridynamics.TO "update_temperature!" update_temperature!(chunk, Δt)
    Peridynamics.@timeit_debug Peridynamics.TO "exchange_read_fields!" Peridynamics.exchange_read_fields!(dh)
    Peridynamics.@timeit_debug Peridynamics.TO "calc_force_density!" cou_calc_force_density!(chunk, mbd)
    Peridynamics.@timeit_debug Peridynamics.TO "exchange_write_fields!" Peridynamics.exchange_write_fields!(dh)
    Peridynamics.@timeit_debug Peridynamics.TO "calc_damage!" Peridynamics.calc_damage!(chunk)
    Peridynamics.@timeit_debug Peridynamics.TO "update_acc_and_vel!" Peridynamics.update_acc_and_vel!(chunk, Δt½)
    Peridynamics.@timeit_debug Peridynamics.TO "export_results" Peridynamics.export_results(dh, options, n, t)
    return dh
end

function hsource_bc!(f::F, b::Body, name::Symbol) where {F<:Function}
    Peridynamics.check_if_set_is_defined(b.point_sets, name)
    type = Peridynamics.check_condition_function(f)
    if type === :sdbc
        sdbc = Peridynamics.SingleDimBC(f, :hsource, name, 0x1)
        Peridynamics._condition!(b.single_dim_bcs, sdbc)
    elseif type === :pdsdbc
        pdsdbc = Peridynamics.PosDepSingleDimBC(f, :hsource, name, 0x1)
        Peridynamics._condition!(b.posdep_single_dim_bcs, pdsdbc)
    end
    return nothing
end

function hsource_bc!(f::Matrix, b::Body, name::Symbol)
    vbc = Peridynamics.VBC(f, :hsource, name)
    Peridynamics._condition!(b.v_bcs, vbc)
    return nothing
end

function temperature_bc!(f::F, b::Body, name::Symbol) where {F<:Function}
    Peridynamics.check_if_set_is_defined(b.point_sets, name)
    type = Peridynamics.check_condition_function(f)
    if type === :sdbc
        sdbc = Peridynamics.SingleDimBC(f, :temperature, name, 0x1)
        Peridynamics._condition!(b.single_dim_bcs, sdbc)
    elseif type === :pdsdbc
        pdsdbc = Peridynamics.PosDepSingleDimBC(f, :temperature, name, 0x1)
        Peridynamics._condition!(b.posdep_single_dim_bcs, pdsdbc)
    end
    return nothing
end

function temperature_bc!(f::Matrix, b::Body, name::Symbol)
    vbc = Peridynamics.VBC(f, :temperature, name)
    Peridynamics._condition!(b.v_bcs, vbc)
    return nothing
end

function temperature_ic!(b::Body, name::Symbol, value::Real)
    Peridynamics.check_if_set_is_defined(b.point_sets, name)
    sdic = Peridynamics.SingleDimIC(convert(Float64, value), :temperature, name, 0x1)
    Peridynamics._condition!(b.single_dim_ics, sdic)
    return nothing
end

function forcedensity_bc!(f::Matrix, b::Body, name::Symbol)
    vbc = Peridynamics.VBC(f, :b_ext, name)
    Peridynamics._condition!(b.v_bcs, vbc)
    return nothing
end

#=
function velocity_bc!(f::F, b::Body, name::Symbol, d::Union{Integer,Symbol}) where {F<:Function}
    Peridynamics.check_if_set_is_defined(b.point_sets, name)
    type = Peridynamics.check_condition_function(f)
    dim = Peridynamics.get_dim(d)
    if type === :sdbc
        sdbc = Peridynamics.SingleDimBC(f, :velocity_half, name, dim)
        Peridynamics._condition!(b.single_dim_bcs, sdbc)
    elseif type === :pdsdbc
        pdsdbc = Peridynamics.PosDepSingleDimBC(f, :velocity_half, name, dim)
        Peridynamics._condition!(b.posdep_single_dim_bcs, pdsdbc)
    end
    return nothing
end

function velocity_bc!(f::Matrix, b::Body, name::Symbol)
    vbc = Peridynamics.VBC(f, :velocity_half, name)
    Peridynamics._condition!(b.v_bcs, vbc)
    return nothing
end
=#

function cal_thermal_step(kc::Float64, E::Float64, cv::Float64, δ::Float64, Δx::Float64, rho::Float64, dim::Int)       
    if dim == 2
        kp = 6 * kc / (π * δ^3 * Δx)
        bc = 9 * E / (π * δ^3 * Δx)
    else 
        bc = 12 * E / (π * δ^4)
        kp = 6 * kc / (π * δ^4)
    end        
    dt_th = cv * rho / (kp * (Δx)^2 * 50)
    dt_me = sqrt(2 * rho /(bc * (Δx)^2 * 50))    
    return dt_th, dt_me
end

function get_git_info()
    repo = LibGit2.GitRepo(pkgdir(@__MODULE__))
    head_name = LibGit2.headname(repo)
    head_oid = LibGit2.head_oid(repo)
    git_info = "GIT-INFO: "
    if head_name == "main"
        git_info *= "commit: $head_oid"
    else
        git_info *= "branch: $head_name, commit: $head_oid"
    end
    for tag in LibGit2.tag_list(repo)
        if LibGit2.target(LibGit2.GitObject(repo, tag)) == head_oid
            git_info *= "\n          tag: $tag"
            break
        end
    end
    if LibGit2.isdirty(repo)
        git_info *= "\n          local changes detected!"
    end
    git_info *= "\n"
    return git_info
end
