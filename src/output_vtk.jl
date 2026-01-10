using WriteVTK, StaticArrays
function write_fluid_vtk(ks, ctr, file_path, tt, dtf)
    # x = ks.ps.x[:, 1]
    # y = ks.ps.y[1, :]
    x = [ks.ps.x[i, 1] - ks.ps.dx[i, 1]/2 for i in axes(ks.ps.x, 1)]
    push!(x, ks.ps.x[end, 1]+ks.ps.dx[end, 1]/2)
    y = [ks.ps.y[1, i] - ks.ps.dy[1, i]/2 for i in axes(ks.ps.x, 2)]
    push!(y, ks.ps.y[1, end]+ks.ps.dy[1, end]/2)

    velocity = Array{Float64}(undef, 2, size(ctr, 1), size(ctr, 2))
    for i in axes(ctr, 1), j in axes(ctr, 2)
        velocity[1, i+1, j+1] = ctr[i,j].prim[2]
        velocity[2, i+1, j+1] = ctr[i,j].prim[3]
    end

    saved_files = paraview_collection(joinpath(file_path, "full_simulation"); append = true) do pvd
        vtk_grid(joinpath(file_path, "fluid_output_$(tt)"), x, y) do vtk
            vtk["Density"] = [ctr[i,j].prim[1] for i in axes(ps.x,1), j in axes(ps.x, 2)]
            vtk["Velocity"] = velocity
            vtk["Temperature"] = [1.0 / ctr[i,j].prim[end] for i in axes(ps.x,1), j in axes(ps.x, 2)]
            vtk["Pressure"] = [0.5 * ctr[i,j].prim[1] / ctr[i,j].prim[end] for i in axes(ps.x,1), j in axes(ps.x, 2)]
            pvd[tt*dtf] = vtk
        end  
    end
end
