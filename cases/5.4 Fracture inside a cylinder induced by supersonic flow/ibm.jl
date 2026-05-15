using KitBase

# include("tools.jl")
# include("my_boundarys.jl")

function update_ghost!(ctr, ps, gas, ib, gc_nids, ghost_ctr, boundarys, temperature; slip = false)
    ghost_ids, xbis, nbis, xips, ip_cids, ip_nids, ip_bids =
        ib.idg, ib.xb, ib.nb, ib.xi, ib.idic, ib.idin, ib.idib

    @threads for iter in eachindex(ip_nids)
        for (direc, nid) in ip_nids[iter]
            if size(nid, 1) > 1

                bid = ip_bids[iter][direc]
                xf, yf = xips[iter][direc]

                nbi = nbis[iter][direc]

                real_cell = CartesianIndex[]
                ghost_cell = Vector{Vector{Float64}}()

                ver1 = boundarys[gc_nids[iter][direc][1]]
                ver2 = boundarys[gc_nids[iter][direc][2]]

                for id in bid
                    xr = ps.x[ghost_ids[id]]
                    yr = ps.y[ghost_ids[id]]
                    # push!(ghost_cell, xbis[id][direc])
                    push!(ghost_cell, foot([xr, yr], ver1, ver2))
                end

                if size(bid, 1) == 2
                    x1 = ps.x[ghost_ids[bid[1]]]
                    y1 = ps.y[ghost_ids[bid[1]]]
                    x2 = ps.x[ghost_ids[bid[2]]]
                    y2 = ps.y[ghost_ids[bid[2]]]
                    o1 = orientation(ver1, ver2, [x1, y1])
                    o2 = orientation(ver1, ver2, [x2, y2])
                    if o1 != o2
                        idx1 = ip_cids[iter][direc]
                        ρ1, U1, V1, λ1 = ctr[idx1].prim
                        T1 = 1.0 / λ1
                        P1 = 0.5 * ρ1 / λ1
                        tp = temperature_interpolation(xbis[iter][direc], boundarys[gc_nids[iter][direc][1]], temperature[gc_nids[iter][direc][1]], boundarys[gc_nids[iter][direc][2]], temperature[gc_nids[iter][direc][2]]) / tem_ref
                        # tp = 1.0
                        T0 = tp * 2 - T1 # here the temperature of solid wall is set as 2.
                        # we only need to update here when PD codes get involved.
                        ρ0 = ρ1 * T1 / T0

                        if slip
                            U0, V0 = reflect_vector([U1, V1], nbis[iter][direc])
                        else
                            U0 = -U1
                            V0 = -V1
                        end

                        ghost_ctr[iter][direc].prim .= [ρ0, U0, V0, 1 / T0]
                        ghost_ctr[iter][direc].w .= prim_conserve(ghost_ctr[iter][direc].prim, gas.γ)
                        continue
                    end
                end                
                
                if size(ghost_cell, 1) > 0
                    xg = ps.x[ghost_ids[bid[1]]]
                    yg = ps.y[ghost_ids[bid[1]]]
                    o1 = orientation(ver1, ver2, [xg, yg])
                    for cell_id in nid
                        xr = ps.x[cell_id]
                        yr = ps.y[cell_id]
                        o2 = orientation(ver1, ver2, [xr, yr])
                        if o1 == o2
                            push!(ghost_cell, foot([xr, yr], ver1, ver2))
                        else
                            push!(real_cell, cell_id)
                        end
                    end
                else
                    for cell_id in nid
                        push!(real_cell, cell_id)
                    end
                end


                if size(real_cell, 1) > 1 && size(real_cell, 1) + size(ghost_cell, 1) == 4
                    pos = [1, xf, yf, xf * yf]

                    if slip
                        U1, V1 = ip_interpolation_slip(ctr, ps, pos, real_cell, ghost_cell, nbi)
                    else
                        U1, V1 = ip_interpolation_non_slip(ctr, ps, pos, real_cell, ghost_cell, nbi)
                    end                

                    # T
                    w1 = [1 / ctr[idx].prim[4] for idx in real_cell]
                    w2 = ones(size(ghost_cell, 1))
                    for i in axes(ghost_cell, 1)
                        w2[i] = temperature_interpolation(ghost_cell[i], boundarys[gc_nids[iter][direc][1]], temperature[gc_nids[iter][direc][1]], boundarys[gc_nids[iter][direc][2]], temperature[gc_nids[iter][direc][2]]) / tem_ref
                    end
                    w = [w1; w2]

                    C = my_bilinear_coeffs(ps, nbi, real_cell, ghost_cell, w)
                    T1 = C' * pos

                    # p
                    w1 = [0.5 * ctr[idx].prim[1] / ctr[idx].prim[4] for idx in real_cell]
                    w = w1

                    C = my_bilinear_coeffs(ps, nbi, real_cell, ghost_cell, w)
                    P1 = C' * pos

                    ρ1 = 2 * P1 / T1
                else
                    idx1 = ip_cids[iter][direc]
                    ρ1, U1, V1, λ1 = ctr[idx1].prim
                    T1 = 1.0 / λ1
                    P1 = 0.5 * ρ1 / λ1
                end
            else
                idx1 = ip_cids[iter][direc]
                ρ1, U1, V1, λ1 = ctr[idx1].prim
                T1 = 1.0 / λ1
                P1 = 0.5 * ρ1 / λ1
            end

            tp = temperature_interpolation(xbis[iter][direc], boundarys[gc_nids[iter][direc][1]], temperature[gc_nids[iter][direc][1]], boundarys[gc_nids[iter][direc][2]], temperature[gc_nids[iter][direc][2]]) / tem_ref
            # tp = 1.0
            T0 = tp * 2 - T1 # here the temperature of solid wall is set as 2.
            # we only need to update here when PD codes get involved.
            ρ0 = ρ1 * T1 / T0

            if slip
                U0, V0 = reflect_vector([U1, V1], nbis[iter][direc])
            else
                U0 = -U1
                V0 = -V1
            end

            ghost_ctr[iter][direc].prim .= [ρ0, U0, V0, 1 / T0]
            ghost_ctr[iter][direc].w .= prim_conserve(ghost_ctr[iter][direc].prim, gas.γ)
        end
    end
end

function ip_interpolation_slip(ctr, ps, pos, real_cell, ghost_cell, nbi)
    # Un
    w1 = [ctr[idx].prim[2] * nbi[1] + ctr[idx].prim[3] * nbi[2] for idx in real_cell]
    w2 = zeros(size(ghost_cell, 1))
    w = [w1; w2]

    C = my_bilinear_coeffs(ps, nbi, real_cell, ghost_cell, w)
    Un = C' * pos

    # Ut
    w1 = [ctr[idx].prim[3] * nbi[1] - ctr[idx].prim[2] * nbi[2] for idx in real_cell]
    w = w1

    C = my_bilinear_coeffs(ps, nbi, real_cell, ghost_cell, w)
    Ut = C' * pos

    U1 = Un * nbi[1] - Ut * nbi[2]
    V1 = Un * nbi[2] + Ut * nbi[1]

    return U1, V1
end

function ip_interpolation_non_slip(ctr, ps, pos, real_cell, ghost_cell, nbi)
    # U
    w1 = [ctr[idx].prim[2] for idx in real_cell]
    w2 = zeros(size(ghost_cell, 1))
    w = [w1; w2]

    C = my_bilinear_coeffs(ps, nbi, real_cell, ghost_cell, w)
    U1 = C' * pos

    # V
    w1 = [ctr[idx].prim[3] for idx in real_cell]
    w2 = zeros(size(ghost_cell, 1))
    w = [w1; w2]

    C = my_bilinear_coeffs(ps, nbi, real_cell, ghost_cell, w)
    V1 = C' * pos

    return U1, V1
end

function update_field!(KS, ctr, a1face, a2face, flags, residual)
    nx, ny, dx, dy = KS.ps.nx, KS.ps.ny, KS.ps.dx, KS.ps.dy

    sumRes = zero(ctr[1].w)
    sumAvg = zero(ctr[1].w)


    @inbounds @threads for j ∈ 1:ny
        for i ∈ 1:nx
            if flags[i, j] == 1
                KB.step!(
                    ctr[i, j].w,
                    ctr[i, j].prim,
                    a1face[i, j].fw,
                    a1face[i+1, j].fw,
                    a2face[i, j].fw,
                    a2face[i, j+1].fw,
                    KS.gas.γ,
                    dx[i, j] * dy[i, j],
                    sumRes,
                    sumAvg,
                    :bgk,
                )
            end
        end
    end

    for i in eachindex(residual)
	    residual[i] = sqrt(sumRes[i] * nx * ny) / (sumAvg[i] + 1.e-7)
    end    

    # 设置边界条件
    direcs = [:xl, :xr, :yl, :yr]
    @threads for iter in axes(KS.set.boundary, 1)
        if KS.set.boundary[iter] == "extra"
            KitBase.bc_extra!(ctr; dirc = direcs[iter])
        elseif KS.set.boundary[iter] == "mirror"
            KitBase.bc_mirror!(ctr; dirc = direcs[iter])
        elseif KS.set.boundary[iter] == "wall"
            my_bc_wall!(ctr; dirc = direcs[iter])
        elseif KS.set.boundary[iter] == "inflow"
            my_bc_inflow!(ctr, prim1; dirc = direcs[iter])
        elseif KS.set.boundary[iter] == "outflow"
            my_bc_outflow!(ctr, prim1; dirc = direcs[iter])
        elseif KS.set.boundary[iter] == "riemann"
            my_bc_riemann!(ctr, prim1; dirc = direcs[iter])
        end
    end

    return nothing
end

function bi_connectivity(ps::KB.AbstractPhysicalSpace2D, boundarys, ghost_ids, flags)
    bi_cids = Vector{CartesianIndex}(undef, length(boundarys))
    bi_nids = [CartesianIndex[] for i in eachindex(boundarys)]
    bi_bids = [CartesianIndex[] for i in axes(boundarys, 1)]
    @threads for iter in eachindex(boundarys)
        x, y = boundarys[iter]

        # id of the cell where 
        dxs = abs.(x .- ps.x[:, 1])
        dys = abs.(y .- ps.y[1, :])
        cidx = argmin(dxs)
        cidy = argmin(dys)
        bi_cids[iter] = CartesianIndex(cidx, cidy)

        # id of the center face intersection of the interpolation stencil
        idx = begin
            if x > ps.x[cidx, 1]
                cidx + 1
            else
                cidx
            end
        end
        idy = begin
            if y > ps.y[1, cidy]
                cidy + 1
            else
                cidy
            end
        end

        # id of non-immersed neighboring cell
        if flags[idx-1, idy-1] == 1
            push!(bi_nids[iter], CartesianIndex(idx - 1, idy - 1))
        elseif flags[idx-1, idy-1] == -2
            push!(bi_bids[iter], CartesianIndex(idx - 1, idy - 1))
        end
        if flags[idx, idy-1] == 1
            push!(bi_nids[iter], CartesianIndex(idx, idy - 1))
        elseif flags[idx, idy-1] == -2
            push!(bi_bids[iter], CartesianIndex(idx, idy - 1))
        end
        if flags[idx, idy] == 1
            push!(bi_nids[iter], CartesianIndex(idx, idy))
        elseif flags[idx, idy] == -2
            push!(bi_bids[iter], CartesianIndex(idx, idy))
        end
        if flags[idx-1, idy] == 1
            push!(bi_nids[iter], CartesianIndex(idx - 1, idy))
        elseif flags[idx-1, idy] == -2
            push!(bi_bids[iter], CartesianIndex(idx - 1, idy))
        end
    end

    return bi_cids, bi_nids, bi_bids
end

function trans_pressure(ctr, ps, ib, gc_nids, boundarys)
    ghost_ids, xbis, nbis, xips, ip_cids, ip_nids, ip_bids =
        ib.idg, ib.xb, ib.nb, ib.xi, ib.idic, ib.idin, ib.idib

    monitor_boundarys = [[0.0, 0.0] for iter in axes(boundarys, 1)]

    for iter in axes(boundarys, 1)
        nbi = normal_vector(boundarys[iter], boundarys[mod1(iter+1, size(boundarys, 1))]; clockwise=true)
        monitor_boundarys[iter] .= boundarys[iter] .+ nbi * 0.005 * 0.8
    end

    bi_cids, bi_nids, bi_bids = bi_connectivity(ps, monitor_boundarys, ghost_ids, ib.flags)

    flags = ib.flags
    μ = ks.gas.μᵣ

    pressure = [Vector{Float64}(undef, 2) for iter = 1:length(boundarys)]

    # @threads for iter in eachindex(pressure)
    #     xf, yf = monitor_boundarys[iter]

    #     ver1 = monitor_boundarys[iter]
    #     ver2 = monitor_boundarys[mod1(iter+1, length(monitor_boundarys))]

    #     nid = bi_nids[iter]
    #     bid = bi_bids[iter]

    #     nbi = normal_vector(ver1, ver2; clockwise=false)
    #     nx, ny = -1.0 .* nbi

    #     real_cell = CartesianIndex[]
    #     ghost_cell = Vector{Vector{Float64}}()

    #     for id in bid
    #         push!(ghost_cell, foot([ps.x[id], ps.y[id]], ver1, ver2))
    #     end

    #     if size(ghost_cell, 1) > 0
    #         xg = ps.x[bid[1]]
    #         yg = ps.y[bid[1]]
    #         o1 = orientation(ver1, ver2, [xg, yg])

    #         for cell_id in nid
    #             xr = ps.x[cell_id]
    #             yr = ps.y[cell_id]
    #             o2 = orientation(ver1, ver2, [xr, yr])
    #             if o1 == o2
    #                 push!(ghost_cell, foot([xr, yr], ver1, ver2))
    #             else
    #                 push!(real_cell, cell_id)
    #             end
    #         end
    #     end


    #     if size(real_cell, 1) > 1 && size(real_cell, 1) + size(ghost_cell, 1) == 4
    #         pos = [1, xf, yf, xf * yf]

    #         # U
    #         w1 = [ctr[idx].prim[2] for idx in real_cell]
    #         w2 = zeros(size(ghost_cell, 1))
    #         w = [w1; w2]

    #         C1 = my_bilinear_coeffs(ps, nbi, real_cell, ghost_cell, w)

    #         # V
    #         w1 = [ctr[idx].prim[3] for idx in real_cell]
    #         w2 = zeros(size(ghost_cell, 1))
    #         w = [w1; w2]

    #         C2 = my_bilinear_coeffs(ps, nbi, real_cell, ghost_cell, w)

    #         # p
    #         w1 = [0.5 * ctr[idx].prim[1] / ctr[idx].prim[4] for idx in real_cell]
    #         w = w1

    #         C = my_bilinear_coeffs(ps, nbi, real_cell, ghost_cell, w)
    #         P1 = C' * pos

    #         stress = [2*μ*(C1[2]*nx+C1[4]*nx*yf)+μ*(C1[3]*ny+C2[2]*ny+C1[4]*ny*xf+C2[4]*ny*yf),
    #         μ*(C1[3]*nx+C2[2]*nx+C1[4]*xf*nx+C2[4]*yf*nx)+2*μ*(C2[3]*ny+C2[4]*xf*ny)]

    #     elseif size(real_cell, 1) >= 1
    #         idx1 = real_cell[1]
    #         ρ1, U1, V1, λ1 = ctr[idx1].prim
    #         T1 = 1.0 / λ1
    #         P1 = 0.5 * ρ1 / λ1

    #         stress = [0.0, 0.0]
    #     elseif size(nid, 1) >= 1
    #         idx1 = nid[1]
    #         ρ1, U1, V1, λ1 = ctr[idx1].prim
    #         T1 = 1.0 / λ1
    #         P1 = 0.5 * ρ1 / λ1

    #         stress = [0.0, 0.0]
    #     else
    #         stress = [0.0, 0.0]
    #         P1 = 0.0
    #     end

    #     press = P1 .* nbi
    #     pressure[iter] .= [press[1]+stress[1], press[2]+stress[2]]
    # end

    @threads for iter in eachindex(bi_nids)

        x, y = boundarys[iter]
        
        idx1 = bi_cids[iter]
        if flags[idx1] != 1 && length(bi_nids[iter]) > 0
            idx1 = bi_nids[iter][1]
        end

        ρ1, U1, V1, λ1 = ctr[idx1].prim
        P1 = 0.5 * ρ1 / λ1

        nbi = normal_vector(boundarys[iter], boundarys[mod1(iter+1, length(boundarys))]; clockwise=false)

        pressure[iter] = P1 .* nbi 
        
    end

    return pressure

end

function ibm_step!(ks, ib, gc_nids, ctr, ghost_ctr, a1face, a2face, dtf, boundarys, temperature)
    
    res = zeros(4)

    update_ghost!(ctr, ks.ps, ks.gas, ib, gc_nids, ghost_ctr, boundarys, temperature)

    my_gks_evolve!(ks, ctr, a1face, a2face, ib, ghost_ctr, dtf)
    
    update_field!(ks, ctr, a1face, a2face, ib.flags, res)

    pressure = trans_pressure(ctr, ks.ps, ib, gc_nids, boundarys)
   
    return pressure
end
