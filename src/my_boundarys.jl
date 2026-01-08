using KitBase

"""
无滑移边界
"""
function my_bc_wall!(ctr::KB.AM, ng = 1::Integer; dirc)
    if Symbol(dirc) in (:xl, :xL)
        for j in axes(ctr, 2), i = 1:ng
            my_bc_wall!(ctr[1-i, j], ctr[i, j])
        end
    elseif Symbol(dirc) in (:xr, :xR)
        nx = size(ctr, 1) - 2 * ng
        for j in axes(ctr, 2), i = 1:ng
            my_bc_wall!(ctr[nx+i, j], ctr[nx-i+1, j])
        end
    elseif Symbol(dirc) in (:yl, :yL)
        for j = 1:ng, i in axes(ctr, 1)
            my_bc_wall!(ctr[i, 1-j], ctr[i, j])
        end
    elseif Symbol(dirc) in (:yr, :yR)
        ny = size(ctr, 2) - 2 * ng
        for j = 1:ng, i in axes(ctr, 1)
            my_bc_wall!(ctr[i, ny+j], ctr[i, ny-j+1])
        end
    end

    return nothing
end

function my_bc_wall!(ctr::T, ctr0::T) where {T<:Union{ControlVolume,ControlVolume2D}}
    KB.copy_ctr!(ctr, ctr0)

    ctr.w[2] *= -1.0
    ctr.prim[2] *= -1.0
    ctr.sw[2, 1] *= -1.0

    ctr.w[3] *= -1.0
    ctr.prim[3] *= -1.0
    ctr.sw[3, 2] *= -1.0

    return nothing
end

"""
入口边界
"""
function my_bc_inflow!(ctr::KB.AM, prim, ng = 1::Integer; dirc)
    if Symbol(dirc) in (:xl, :xL)
        for j in axes(ctr, 2), i = 1:ng
            my_bc_inflow!(ctr[1-i, j], ctr[i, j], [-1.0, 0.0], prim)
        end
    elseif Symbol(dirc) in (:xr, :xR)
        nx = size(ctr, 1) - 2 * ng
        for j in axes(ctr, 2), i = 1:ng
            my_bc_inflow!(ctr[nx+i, j], ctr[nx-i+1, j], [1.0, 0.0], prim)
        end
    elseif Symbol(dirc) in (:yl, :yL)
        for j = 1:ng, i in axes(ctr, 1)
            my_bc_inflow!(ctr[i, 1-j], ctr[i, j], [0.0, -1.0], prim)
        end
    elseif Symbol(dirc) in (:yr, :yR)
        ny = size(ctr, 2) - 2 * ng
        for j = 1:ng, i in axes(ctr, 1)
            my_bc_inflow!(ctr[i, ny+j], ctr[i, ny-j+1], [0.0, 1.0], prim)
        end
    end

    return nothing
end

function my_bc_inflow!(ctr::T, ctr0::T, direc::Vector{Float64}, prim) where {T<:Union{ControlVolume,ControlVolume2D}}
    ρ∞, u∞, v∞, λ∞ = prim
    p∞ = 0.5 * ρ∞ / λ∞

    n_x, n_y = direc

    ρ1, u1, v1, λ1 = ctr0.prim
    p1 = 0.5 * ρ1 / λ1
    p0 = 0.5 * (p1 + p∞ - ρ∞ * sound_speed(λ∞, ks.gas.γ) * ((u∞ - u1) * n_x + (v∞ - v1) * n_y))
    ρ0 = ρ∞ + (p0 - p∞) / sound_speed(λ∞, ks.gas.γ)^2
    u0 = u∞ + n_x * (p0 - p∞) / sound_speed(λ∞, ks.gas.γ) / ρ∞
    v0 = v∞ + n_y * (p0 - p∞) / sound_speed(λ∞, ks.gas.γ) / ρ∞
    λ0 = 0.5 * ρ0 / p0
    ctr.prim .= [2 * p0 - p1, 2 * u0 - u1, 2 * v0 - v1, 2 * λ0 - λ1]
    ctr.w .= prim_conserve(ctr.prim, gas.γ)

    return nothing
end

"""
出口边界
"""
function my_bc_outflow!(ctr::KB.AM, prim, ng = 1::Integer; dirc)
    if Symbol(dirc) in (:xl, :xL)
        for j in axes(ctr, 2), i = 1:ng
            my_bc_outflow!(ctr[1-i, j], ctr[i, j], [-1.0, 0.0], prim)
        end
    elseif Symbol(dirc) in (:xr, :xR)
        nx = size(ctr, 1) - 2 * ng
        for j in axes(ctr, 2), i = 1:ng
            my_bc_outflow!(ctr[nx+i, j], ctr[nx-i+1, j], [1.0, 0.0], prim)
        end
    elseif Symbol(dirc) in (:yl, :yL)
        for j = 1:ng, i in axes(ctr, 1)
            my_bc_outflow!(ctr[i, 1-j], ctr[i, j], [0.0, -1.0], prim)
        end
    elseif Symbol(dirc) in (:yr, :yR)
        ny = size(ctr, 2) - 2 * ng
        for j = 1:ng, i in axes(ctr, 1)
            my_bc_outflow!(ctr[i, ny+j], ctr[i, ny-j+1], [0.0, 1.0], prim)
        end
    end

    return nothing
end

function my_bc_outflow!(ctr::T, ctr0::T, direc::Vector{Float64}, prim) where {T<:Union{ControlVolume,ControlVolume2D}}
    ρ∞, u∞, v∞, λ∞ = prim
    p∞ = 0.5 * ρ∞ / λ∞

    n_x, n_y = direc

    ρ1, u1, v1, λ1 = ctr0.prim
    p1 = 0.5 * ρ1 / λ1
    p0 = p∞
    ρ0 = ρ1 + (p0 - p1) / sound_speed(λ∞, ks.gas.γ)^2
    u0 = u1 + n_x * (p1 - p0) / sound_speed(λ∞, ks.gas.γ) / ρ∞
    v0 = v1 + n_y * (p1 - p0) / sound_speed(λ∞, ks.gas.γ) / ρ∞
    λ0 = 0.5 * ρ0 / p0
    ctr.prim .= [2 * p0 - p1, 2 * u0 - u1, 2 * v0 - v1, 2 * λ0 - λ1]
    ctr.w .= prim_conserve(ctr.prim, gas.γ)

    return nothing
end

"""
黎曼边界
"""
function my_bc_riemann!(ctr::KB.AM, prim, ng = 1::Integer; dirc)
    if Symbol(dirc) in (:xl, :xL)
        for j in axes(ctr, 2), i = 1:ng
            my_bc_riemann!(ctr[1-i, j], ctr[i, j], [-1.0, 0.0], prim)
        end
    elseif Symbol(dirc) in (:xr, :xR)
        nx = size(ctr, 1) - 2 * ng
        for j in axes(ctr, 2), i = 1:ng
            my_bc_riemann!(ctr[nx+i, j], ctr[nx-i+1, j], [1.0, 0.0], prim)
        end
    elseif Symbol(dirc) in (:yl, :yL)
        for j = 1:ng, i in axes(ctr, 1)
            my_bc_riemann!(ctr[i, 1-j], ctr[i, j], [0.0, -1.0], prim)
        end
    elseif Symbol(dirc) in (:yr, :yR)
        ny = size(ctr, 2) - 2 * ng
        for j = 1:ng, i in axes(ctr, 1)
            my_bc_riemann!(ctr[i, ny+j], ctr[i, ny-j+1], [0.0, 1.0], prim)
        end
    end

    return nothing
end

function my_bc_riemann!(ctr::T, ctr0::T, n::Vector{Float64}, prim) where {T<:Union{ControlVolume,ControlVolume2D}}
    γ = ks.gas.γ

    # interior cell
    bci = local_frame(ctr0.prim, n[1], n[2])
    ci = sound_speed(bci, γ)

    # outerior cell
    bco = local_frame(prim, n[1], n[2])
    co = sound_speed(bco, γ)

    # Riemann invariants
    Rplus = bci[2] + 2.0 * ci / (γ - 1.0)
    Rminus = bco[2] - 2.0 * co / (γ - 1.0)

    # primitive variables
    Ub = 0.5 * (Rplus + Rminus)
    cb = 0.25 * (γ - 1.0) * (Rplus - Rminus)

    Vb, sb = begin
        if Ub > 0 # outflow
            bci[3], fluid_entropy(bci[1], ci, γ)
        elseif Ub <= 0 # inflow
            bco[3], fluid_entropy(bco[1], co, γ)
        end
    end

    ρb = (cb^2 / γ / sb)^(1.0 / γ - 1.0)
    pb = ρb * cb^2 / γ

    ctr.prim .= global_frame([ρb, Ub, Vb, 0.5 * ρb / pb], n[1], n[2])
    ctr.w .= prim_conserve(ctr.prim, γ)

    return nothing
end