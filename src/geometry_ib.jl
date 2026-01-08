include("geometry.jl")

function my_ip_location(ps, ghost_ids, xbis)
    xips = [Dict{CartesianIndex, Vector{Float64}}() for iter = 1:length(ghost_ids)]
    @threads for iter in eachindex(xips)
        idx = ghost_ids[iter]
        for (direc, xbi) in xbis[iter]
            xips[iter][direc] = [2 * xbi[1] - ps.x[idx], 2 * xbi[2] - ps.y[idx]]
        end
    end

    return xips
end

function my_ip_connectivity(ps::KB.AbstractPhysicalSpace2D, xips, flags, ghost_ids)
    ip_cids = [Dict{CartesianIndex, CartesianIndex}() for iter = 1:size(xips, 1)]
    ip_nids = [Dict{CartesianIndex, Vector{CartesianIndex}}() for iter = 1:size(xips, 1)]
    ip_bids = [Dict{CartesianIndex, Vector{Int}}() for iter = 1:size(xips, 1)]

    @threads for iter in eachindex(xips)
        for (direc, xip) in xips[iter]
            x, y = xip

            # id of the cell where 
            dxs = abs.(x .- ps.x[:, 1])
            dys = abs.(y .- ps.y[1, :])
            cidx = argmin(dxs)
            cidy = argmin(dys)
            ip_cids[iter][direc] = CartesianIndex(cidx, cidy)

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

            nids = CartesianIndex[]
            bids = Int[]

            # id of non-immersed neighboring cell
            if flags[idx-1, idy-1] == 1
                push!(nids, CartesianIndex(idx - 1, idy - 1))
            elseif flags[idx-1, idy-1] == -2
                ghost_id = findall(p->p==CartesianIndex(idx-1, idy-1), ghost_ids)
                @assert length(ghost_id) == 1
                push!(bids, ghost_id[1])
            end
            if flags[idx, idy-1] == 1
                push!(nids, CartesianIndex(idx, idy - 1))
            elseif flags[idx, idy-1] == -2
                ghost_id = findall(p->p==CartesianIndex(idx, idy-1), ghost_ids)
                @assert length(ghost_id) == 1
                push!(bids, ghost_id[1])
            end
            if flags[idx, idy] == 1
                push!(nids, CartesianIndex(idx, idy))
            elseif flags[idx, idy] == -2
                ghost_id = findall(p->p==CartesianIndex(idx, idy), ghost_ids)
                @assert length(ghost_id) == 1
                push!(bids, ghost_id[1])
            end
            if flags[idx-1, idy] == 1
                push!(nids, CartesianIndex(idx - 1, idy))
            elseif flags[idx-1, idy] == -2
                ghost_id = findall(p->p==CartesianIndex(idx-1, idy), ghost_ids)
                @assert length(ghost_id) == 1
                push!(bids, ghost_id[1])
            end

            ip_nids[iter][direc] = nids
            ip_bids[iter][direc] = bids
        end
    end

    return ip_cids, ip_nids, ip_bids
end

function my_bilinear_coeffs(ps::KB.AbstractPhysicalSpace2D, nbi::Vector{Float64}, nids::Vector{CartesianIndex}, bids::Vector{Vector{Float64}}, W0::Vector{Float64})
    M = Matrix{Float64}[]
    for id in nids
        xf = ps.x[id]
        yf = ps.y[id]
        push!(M, [1 xf yf xf * yf])
    end

    if length(W0) > length(nids)
        for id in bids
            xb, yb = id
            push!(M, [1 xb yb xb * yb])
        end
        W = W0
    else
        for id in bids
            nx, ny = nbi
            xb, yb = id
            push!(M, [0 nx ny xb * ny + yb * nx])
        end
        W = [W0; zeros(length(bids))]
    end
    M = vcat(M...)

    return M \ W
end

function build_flags(ps, boundarys)
    flags = ones(Int, axes(ps.x))
    @threads for i in axes(flags, 1)
        for j in axes(flags, 2)
            point = [ps.x[i,j], ps.y[i,j]]
            # if is_point_inside(boundarys, point, [0.0, 0.0])
            if is_point_in_polygon(point, boundarys)
                flags[i, j] = 0
            end
        end
    end
    flags[0, :] .= -1 # 左
    flags[ks.ps.nx+1, :] .= -1 # 右
    flags[:, 0] .= -1 # 下
    flags[:, ks.ps.ny+1] .= -1 # 上
    
    return flags
end

function build_ib(ps, boundarys)
    flags = build_flags(ps, boundarys)

    KB.ghost_flag!(ps, flags)

    direcs = [CartesianIndex(-1, 0), CartesianIndex(1, 0), CartesianIndex(0, -1), CartesianIndex(0, 1)]

    ghost_ids = findall(flags .== -2)
    xbis = [Dict{CartesianIndex, Vector{Float64}}() for iter = 1:length(ghost_ids)]
    nbis = [Dict{CartesianIndex, Vector{Float64}}() for iter = 1:length(ghost_ids)]
    gc_nids = [Dict{CartesianIndex, Vector{Int}}() for iter = 1:length(ghost_ids)]
    @threads for iter in axes(xbis, 1)
        idx = ghost_ids[iter]

        inside_point = [ps.x[idx], ps.y[idx]]
        for direc in direcs
            target_cell = idx + direc
            if flags[target_cell] == 1
                outside_point = [ps.x[target_cell], ps.y[target_cell]]
                idx1, idx2 = do_intersect(boundarys, inside_point, outside_point)
                gc_nids[iter][direc] = [idx1, idx2]
                xbis[iter][direc] = foot(inside_point, boundarys[idx1], boundarys[idx2])
                nbis[iter][direc] = normal_vector(boundarys[idx1], boundarys[idx2])
            end
        end        
    end

    xips = my_ip_location(ps, ghost_ids, xbis)
    ip_cids, ip_nids, ip_bids = my_ip_connectivity(ps, xips, flags, ghost_ids)

    ghost_ctr = [Dict{CartesianIndex, ControlVolume}() for iter = 1:length(ghost_ids)]

    for iter in axes(ghost_ctr, 1)
        for (direc, xbi) in xbis[iter]
            ghost_ctr[iter][direc] = ControlVolume(ctr[ghost_ids[iter]].w, ctr[ghost_ids[iter]].prim, 2)
        end
    end

    ib = SharpIB{
        typeof(flags),
        typeof(ghost_ids), 
        typeof(xbis),  
        typeof(ip_cids), 
        typeof(ip_nids),
        typeof(ip_bids),
    }(
        flags,
        ghost_ids, # idg
        xbis, # xb
        nbis, # nb
        xips, # xi
        ip_cids, # idic
        ip_nids, # idin
        ip_bids, # idib
    )

    return ib, gc_nids, ghost_ctr
end