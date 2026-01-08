using Peridynamics
using NearestNeighbors
using DelimitedFiles

function mbd_init(body::Body)
    param = body.point_params[]
    bonds, n_neighbors = mfind_bonds(body, param)
    bond_ids = mfind_bond_ids(n_neighbors)
    volume = body.volume 
    mbd = MbondDiscretization(bonds, n_neighbors, bond_ids, volume)
    update_mbd!(mbd, body, param)
    return mbd
end

function mfind_bonds(body::Body, param::BBTPointParameters)
    balltree = BallTree(body.position)
    bonds = Vector{Mbond}()
    sizehint!(bonds, body.n_points * 150)
    n_neighbors = zeros(Int, body.n_points)
    for i in 1:body.n_points
        n_neighbors[i] = mfind_bonds!(bonds, balltree, body.position, param, i)
    end
    return bonds, n_neighbors
end

function mfind_bonds!(bonds::Vector{Mbond}, balltree::BallTree, position::Matrix{Float64}, param::BBTPointParameters, i::Int)

    neigh_idxs_with_i = inrange(balltree, view(position, :, i), param.δ)
    neigh_idxs = filter(x -> x != i, neigh_idxs_with_i)
    for j in neigh_idxs
        L = sqrt((position[1, j] - position[1, i])^2 +
                 (position[2, j] - position[2, i])^2 +
                 (position[3, j] - position[3, i])^2)

                 if L < (param.δ - 0.5 * param.dx) 
                    vol_m = 1.0
                elseif L < (param.δ + 0.5 * param.dx)  
                    vol_m  = (param.δ + 0.5 * param.dx - L) / param.dx
                else
                    vol_m = 0.0
                end
                 
                surf_th = 1.0
                surf_mh = 1.0
        push!(bonds, Mbond(j, L, vol_m, surf_th, surf_mh))
    end
    return length(neigh_idxs)
end

function mfind_bond_ids(n_neighbors::Vector{Int})
    bond_ids = fill(0:0, length(n_neighbors))
    bonds_start, bonds_end = 1, 0
    for i in eachindex(n_neighbors)
        bonds_end = bonds_start + n_neighbors[i] - 1
        bond_ids[i] = bonds_start:bonds_end
        bonds_start += n_neighbors[i]
    end
    return bond_ids
end

function update_mbd!(mbd::MbondDiscretization, bo::Body, param::BBTPointParameters)

    tem = 0.001.*[sum(bo.position[:, i]) for i in 1:bo.n_points]
    disx = copy(bo.position)
    disx[1, :] .= 1.001 .* disx[1, :]
    disy = copy(bo.position)
    disy[2, :] .= 1.001 .* disy[2, :]
    disz = copy(bo.position)
    disz[3, :] .= 1.001 .* disz[3, :]

    point_th = zeros(Float64, bo.n_points)
    point_mx = zeros(Float64, bo.n_points)
    point_my = zeros(Float64, bo.n_points)
    point_mz = zeros(Float64, bo.n_points)
    fnc = fill(1.0, size(bo.position,2),6)

    for i in 1:bo.n_points
        pd_th = 0
        pd_mechx = 0
        pd_mechy = 0
        pd_mechz = 0

        for bond_id in meach_bond_idx(mbd, i)
            bond = mbd.bonds[bond_id]
            j, L = bond.neighbor, bond.length
            
            if haskey(bo.point_sets, "fixed_area")
                if i in bo.point_sets[:fixed_area] || j in bo.point_sets[:fixed_area]
                    mfth = 0
                else
                    mfth = 1
                end
            else
                mfth = 1
            end
            
            if haskey(bo.point_sets, "tem_area")
                if i in bo.point_sets[:tem_area] || j in bo.point_sets[:tem_area]
                    mfmech = 0
                else
                    mfmech = 1
                end
            else
                mfmech = 1
            end

            nlengthx = sqrt((disx[1,j] - disx[1,i])^2 + (disx[2,j] - disx[2,i])^2 + (disx[3,j] - disx[3,i])^2)
            nlengthy = sqrt((disy[1,j] - disy[1,i])^2 + (disy[2,j] - disy[2,i])^2 + (disy[3,j] - disy[3,i])^2)
            nlengthz = sqrt((disz[1,j] - disz[1,i])^2 + (disz[2,j] - disz[2,i])^2 + (disz[3,j] - disz[3,i])^2)

            pd_th += 0.25 * param.kp * (tem[j] - tem[i])^2 / L * mbd.volume[j] * bond.vol_m * mfth
            pd_mechx += 0.25 * param.bc * (nlengthx-L)^2 / L * mbd.volume[j] * bond.vol_m * mfmech
            pd_mechy += 0.25 * param.bc * (nlengthy-L)^2 / L * mbd.volume[j] * bond.vol_m * mfmech
            pd_mechz += 0.25 * param.bc * (nlengthz-L)^2 / L * mbd.volume[j] * bond.vol_m * mfmech
        end 

        if pd_th != 0
            if param.nu == 0.33
                point_th[i,1] = 1e-6 *  param.kc * 1.0 / pd_th
            else
                point_th[i,1] = 1e-6 *  param.kc * 1.5 / pd_th
            end            
        else
            point_th[i,1] = 0
        end

        if pd_mechx != 0
            if param.nu == 0.33
                point_mx[i,1] = 9/16 * 1e-6 * param.E / pd_mechx
            else
                point_mx[i,1] = 0.6 * 1e-6 * param.E / pd_mechx
            end
        else
            point_mx[i,1] = 0
        end
        
        if pd_mechy != 0
            if param.nu == 0.33
                point_my[i,1] = 9/16 * 1e-6 * param.E / pd_mechy
            else
                point_my[i,1] = 0.6 * 1e-6 * param.E / pd_mechy
            end
        else
            point_my[i,1] = 0
        end
        
        if pd_mechz != 0
            if param.nu == 0.33
                point_mz[i,1] = 9/16 * 1e-6 * param.E / pd_mechz
            else      
                point_mz[i,1] = 0.6 * 1e-6 * param.E / pd_mechz
            end
        else
            point_mz[i,1] = 0
        end
    end

    for i in 1:bo.n_points
        for bond_id in meach_bond_idx(mbd, i)
            bond = mbd.bonds[bond_id]
            j, L = bond.neighbor, bond.length

            mbd.bonds[bond_id].surf_th = 0.5 * (point_th[i]+point_th[j])

            if abs(bo.position[3,j] - bo.position[3,i]) < 1e-10
                if abs(bo.position[2,j] - bo.position[2,i]) < 1e-10
                    θ = 0
                elseif abs(bo.position[1,j] - bo.position[1,i]) < 1e-10
                    θ = π/2
                else
                    θ = atan(abs((bo.position[2,j] - bo.position[2,i])/(bo.position[1,j] - bo.position[1,i])))
                end
                ϕ = π/2
                sx = (point_mx[i] + point_mx[j]) / 2
                sy = (point_my[i] + point_my[j]) / 2
                sz = (point_mz[i] + point_mz[j]) / 2
                mbd.bonds[bond_id].surf_mh = sqrt(1/((cos(θ)*sin(ϕ)/sx)^2 + (sin(θ)*sin(ϕ)/sy)^2))
            elseif (abs(bo.position[2,j] - bo.position[2,i]) < 1e-10) && (abs(bo.position[1,j] - bo.position[1,i]) < 1e-10)
                sz = (point_mz[i] + point_mz[j]) / 2
                mbd.bonds[bond_id].surf_mh = sz
            else
                θ = atan(abs((bo.position[2,j] - bo.position[2,i])/(bo.position[1,j] - bo.position[1,i])))
                ϕ = acos((bo.position[3,j] - bo.position[3,i])/L)
                sx = (point_mx[i] + point_mx[j]) / 2
                sy = (point_my[i] + point_my[j]) / 2
                sz = (point_mz[i] + point_mz[j]) / 2
                mbd.bonds[bond_id].surf_mh = sqrt(1/((cos(θ)*sin(ϕ)/sx)^2 + (sin(θ)*sin(ϕ)/sy)^2 + (cos(ϕ)/sz)^2))
            end
        end  
    end  
end
    
@inline meach_bond_idx(mbd::MbondDiscretization, point_id::Int) = mbd.bond_ids[point_id]

function chop_mbd(tdh::Peridynamics.ThreadsDataHandler, mbd::MbondDiscretization)
    n_ch = tdh.n_chunks
    ch_mbd = Vector{Vector{Vector{Mbond}}}(undef, n_ch)
    for i in 1:n_ch
        n_loc = tdh.chunks[i].ch.n_loc_points
        ch_mbd[i] = Vector{Vector{Mbond}}(undef, n_loc)
        for j in 1:n_loc
            m = length(tdh.chunks[i].dscr.bond_ids[j]) 
            ch_mbd[i][j] = Vector{Mbond}(undef, m)
            for k in 1:m 
                p = tdh.chunks[i].ch.loc_points[j]
                ch_mbd[i][j][k] = mbd.bonds[mbd.bond_ids[p][k]]    
            end
        end
    end 
    return ch_mbd
end

