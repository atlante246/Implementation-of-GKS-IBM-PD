using Peridynamics, TimerOutputs, ProgressMeter, Base.Threads, DelimitedFiles

const SUBMIT_KWARGS = (:quiet,)

function cou_submit(job::Job, mode::String, ks::SolverSet, anims::Vector{Animation}, press_3bc::Matrix{Float64}; kwargs...)
    o = Dict{Symbol,Any}(kwargs)
    Peridynamics.check_kwargs(o, SUBMIT_KWARGS)
    quiet = Peridynamics.get_submit_options(o)
    Peridynamics.set_quiet!(quiet)

    if Peridynamics.mpi_run()
        ret = cou_submit_mpi(job, mode, ks, anims, press_3bc)
    else
        ret = cou_submit_threads(job, mode, ks, anims, press_3bc, nthreads())
    end
    return ret
end

function get_submit_options(o::Dict{Symbol,Any})
    local quiet::Bool
    if haskey(o, :quiet)
        quiet = Bool(o[:quiet])
    else
        quiet = false
    end
    return quiet
end

function cou_submit_mpi(job::Job, mode::String, ks::SolverSet, anims::Vector{Animation}, tem_1bc::Matrix{Float64})
    timeit_debug_enabled() && reset_timer!(TO)
    @timeit_debug TO "initialization" begin
        point_decomp = Peridynamics.PointDecomposition(job.spatial_setup, mpi_nranks())
        mdh = Peridynamics.MPIDataHandler(job.spatial_setup, job.time_solver, point_decomp)
    end
    @timeit_debug TO "solve!" begin
        if mode == "mech"
            me_solve_dire!(mdh, job.time_solver)
        elseif mode == "thermal"
            th_solve_dire!(mdh, job.time_solver)
        elseif mode == "couple"
            f_cou_solve_dire!(mdh, job.time_solver, ks, anims)
        else 
            throw(ArgumentError("Current solver only appliable for mechanical, thermal and coupling issues.\n"))
        end
    end
    if timeit_debug_enabled()
        TimerOutputs.complement!(TO)
    end
    return mdh
end

function cou_submit_threads(job::Job, mode::String, ks::SolverSet, anims::Vector{Animation}, press_3bc::Matrix{Float64}, n_chunks::Int)
    point_decomp = Peridynamics.PointDecomposition(job.spatial_setup, n_chunks)
    tdh = Peridynamics.ThreadsDataHandler(job.spatial_setup, job.time_solver, point_decomp)
    mbd = mbd_init(job.spatial_setup)
    ch_mbd = chop_mbd(tdh, mbd)   
    run_pwd = Peridynamics.init_export(job.options)
    if mode == "mech"
        me_solve_dire!(tdh, job.time_solver, job.options, ks, anims, press_3bc, ch_mbd)
    elseif mode == "thermal"
        th_solve_dire!(tdh, job.time_solver, job.options)
    elseif mode == "couple"
        f_cou_solve_dire!(tdh, job.time_solver, job.options, ks, anims, tem_1bc)
    else 
        throw(ArgumentError("Current solver only appliable for mechanical, thermal and coupling issues.\n"))
    end
    if timeit_debug_enabled()
        TimerOutputs.complement!(TO)
        log_mpi_timers(job.options)
    end
    Peridynamics.finish_export(job.options, run_pwd)
    return tdh
end

function me_solve_dire!(dh::Peridynamics.ThreadsDataHandler, dv::T, options::Peridynamics.ExportOptions, 
ks::SolverSet, anims::Vector{Animation}, press_3bc::Matrix{Float64}, 
ch_mbd::Vector{Vector{Vector{Mbond}}})where T <: Peridynamics.AbstractTimeSolver

    Δt = dv.Δt
    Δt½ = 0.5 * dv.Δt
    sys_n = dv.sys_steps
    
    ctr, a1face, a2face = init_fvm(ks; structarray = true)  

    primary_data = readdlm(joinpath(current_path, "input.txt"))

    aa = 0

    for i in axes(ps.x, 1)
        for j in axes(ps.x, 2)
            aa += 1
            ctr[i, j].prim .= primary_data[aa, 3:6]
            ctr[i, j].prim[4] = 1.0 / ctr[i, j].prim[4]
            ctr[i, j].w .= prim_conserve(ctr[i, j].prim, gas.γ)
        end
    end
    
    boundarys = [[pos[1,iter], pos[2,iter]] for iter in hull_indices]    
    ib, gc_nids, ghost_ctr = build_ib(ks.ps, boundarys)  

    res = zeros(4)
    temperature = fill(tem_ref, 1, size(boundarys,1))
    disp_end = fill(0.0, sys_n, 3) 
    
    pro = Progress(sys_n; dt=1, desc="solve...", color=:normal, barlen=20,
                 enabled=Peridynamics.progress_enabled())    
    for n in 1:sys_n
        cur_t = n * Δt   

        press_fs = ibm_step!(ks, ib, gc_nids, ctr, ghost_ctr, a1face, a2face, Δt/t_ref, boundarys, temperature) 
           
        for iter in 1:564
            press_fs[1129 - iter] .= press_fs[iter] .* [1.0, -1.0]
        end
        update_3dbc!(press_3bc, press_fs)   

        fx = 0.0
        for iter in axes(press_3bc, 2)
            fx += press_3bc[1, iter]
        end
        fx = -1.0 * fx / size(press_3bc, 2)
        for iter in axes(press_3bc, 2)
            press_3bc[1, iter] += fx
        end

        result = me_solve_timestep_dire!(dh, Δt, Δt½, n, options, ch_mbd)        
        pd_out = merge_chunk(result)
        temperature = pd_out[5,hull_indices] 

        old_solid = findall((ib.flags .== 0) .|| (ib.flags .== -2))   

        for i in old_solid   	
            ctr[i].prim .= prim0
            ctr[i].w .= prim_conserve(prim0, ks.gas.γ)
        end  
        
        boundarys = [[pd_out[1, iter] / l_ref, pd_out[2, iter] / l_ref] for iter in hull_indices]  
        temperature = fill((1 + 0.5 * U_∞^2) * tem_ref, 1, size(boundarys, 1))
        ib, gc_nids, ghost_ctr = build_ib(ks.ps, boundarys)  

        full_export!(n, sys_n, ib.flags, ks, ctr, pd_out, anims, press_fs, disp_end, Δt)         
        next!(pro)   
    end
    finish!(pro)
end

function th_solve_dire!(dh::Peridynamics.ThreadsDataHandler, dv::DirectV, options::Peridynamics.ExportOptions)

    Δt = dv.Δt
    sys_n = dv.sys_steps
    
    ctr, a1face, a2face = init_fvm(ks; structarray = true)  
    
    boundarys = [[pos[1,iter], pos[2,iter]] for iter in hull_indices]    
    ib, gc_nids = build_ib(ks.ps, boundarys)  

    res = zeros(4)
    temperature = fill(tem_ref, 1, size(hull_indices,1))
    
    disp_end = fill(0.0, 2, tot_t)
    
    pro = Progress(sys_n; dt=1, desc="solve...", color=:normal, barlen=20,
                 enabled=Peridynamics.progress_enabled())    
    for n in 1:sys_n
        cur_t = n * Δt   
        press_fs = ibm_step!(ks, ib, gc_nids, ctr, a1face, a2face, Δt/t_ref, boundarys, temperature)                       
        update_3dbc!(tem_1bc)    
        result = th_solve_timestep_dire!(dh, Δt, n, options)        
        pd_out = merge_chunk(result)
        temperature = pd_out[5,hull_indices]                   
        full_export!(n, sys_n, ib.flags, ks, ctr, pd_out, anims, disp_end)         
        next!(pro)     
    end
    finish!(pro)

end

function f_cou_solve_dire!(dh::Peridynamics.ThreadsDataHandler, dv::DirectV, options::Peridynamics.ExportOptions,
ks::SolverSet, flags::OffsetMatrix{Int64, Matrix{Int64}}, anims::Vector{Animation}, tem_1bc::Matrix{Float64})

    Δt = dv.Δt
    Δt½ = 0.5 * Δt
    sys_n = dv.sys_steps
    
    ctr, a1face, a2face = init_fvm(ks; structarray = true)  
    
    boundarys = [[pos[1,iter], pos[2,iter]] for iter in hull_indices]    
    ib, gc_nids = build_ib(ks.ps, boundarys)  

    res = zeros(4)
    temperature = fill(tem_ref, 1, size(hull_indices,1))
    pro = Progress(sys_n; dt=1, desc="solve...", color=:normal, barlen=20,
                 enabled=Peridynamics.progress_enabled())    
    for n in 1:sys_n
        cur_t = n * Δt   
        press_fs = ibm_step!(ks, ib, gc_nids, ctr, a1face, a2face, Δt/t_ref, boundarys, temperature) 
        update_1dbc!(tem_1bc)                       
        update_3dbc!(press_3bc, press_fs)    
        result = cou_solve_timestep_dire!(dh, Δt, Δt½, n, options)        
        pd_out = merge_chunk(result)
        temperature = pd_out[5,hull_indices] 
        boundarys = [[pd_out[1, iter], pd_out[2, iter]] for iter in hull_indices]            
        ib, gc_nids = build_ib(ks.ps, boundarys)                     
        full_export!(n, sys_n, ib.flags, ks, ctr, pd_out, anims)         
        next!(pro)     
    end
    finish!(pro)
end

#= unfinsihed
function th_solve_dire!(dh::Peridynamics.MPIDataHandler, dv::DirectV, result::Vector{Pdpoints})

    Δt = vv.Δt
    sys_n = dv.sys_steps
    
    for n in 1:pd_n
        th_solve_timestep_dire!(dh, Δt, sys_n, result)
    end
end

function cou_solve_dire!(dh::Peridynamics.MPIDataHandler, dv::DirectV, results::Vector{Vector{Pdpoints}})

    Δt = vv.Δt
    Δt½ = 0.5 * Δt
    sys_n = dv.sys_steps
    
    for n in 1:pd_n
        cou_solve_timestep_dire!(dh, Δt, Δt½, sys_n, results[n])
    end
end
=#

function update_1dbc!(tem_1bc::Matrix{Float64})
    for i in 1:size(tem_1bc, 2)
        tem_1bc[1, i] =  tem_ref / ctr[].prim[end] - tem_ref
    end
end    

function update_3dbc!(vel_3bc::Matrix{Float64}, cur_t::Float64)
    for i in 1:size(vel_3bc, 2)
        vel_3bc[1, i] =  3 * sin(6π* pos[2] / l + 2π * cur_t / 2e-3)
        vel_3bc[2, i] =  0
        vel_3bc[3, i] =  0
    end
end 

function update_3dbc!(press_3bc::Matrix{Float64}, press_fs::Vector{Vector{Float64}})
    for i in 1:size(press_fs, 1)-6
        press_3bc[1, hull_indices[i]] = press_fs[i][1] / Δx * p_ref 
        press_3bc[2, hull_indices[i]] = press_fs[i][2] / Δx * p_ref 
        press_3bc[3, hull_indices[i]] = 0.0 * p_ref
    end
end        

function merge_chunk(C::Peridynamics.ThreadsDataHandler)
    pd_out = fill(0.0, 6, size(pos,2)) 
    for i in 1:C.n_chunks
        for j in C.chunks[i].ch.loc_points
            m = C.chunks[i].ch.localizer[j]
            pd_out[1:2, j] = C.chunks[i].store.position[1:2, m]
            pd_out[3:4, j] = C.chunks[i].store.velocity[1:2, m]
            pd_out[5, j] = C.chunks[i].store.temperature[1, m] + tem_ref 
            pd_out[6, j] = C.chunks[i].store.damage[m]
        end              
    end       
    return pd_out
end

function full_export!(cur_t::Int, tot_t::Int, flags::OffsetMatrix{Int64, Matrix{Int64}},
 ks::SolverSet, ctr, pd_out::Matrix, anims::Vector{Animation}, press_fs::Vector{Vector{Float64}}, disp_end::Matrix, Δt::Float64)
    fps_50 = div(tot_t, 100)	
    
    if  mod(cur_t, fps_50) == 0
        write_fluid_vtk(ks, ctr, output_path_fluid, cur_t, Δt)

        open(joinpath(output_path_fluid_txt, "$(cur_t)_output.txt"), "w") do file
            for i in axes(ps.x, 1)
                for j in axes(ps.x, 2)
                    if flags[i, j] == 1 || flags[i, j] == -1
                        line = "$(ps.x[i,j]) $(ps.y[i,j]) $(rho_ref * ctr[i,j].prim[1]) $(u_ref * ctr[i,j].prim[2]) $(u_ref * ctr[i,j].prim[3]) $(tem_ref * 1.0 / ctr[i,j].prim[end])  $(p_ref * 0.5 * ctr[i,j].prim[1] / ctr[i,j].prim[end])"
                        println(file, line)
                    else
                        line = "$(ps.x[i,j]) $(ps.y[i,j]) $(rho_ref * ctr[i,j].prim[1]) 0.0 0.0 $(tem_ref * 1.0 / ctr[i,j].prim[end])  $(p_ref * 0.5 * ctr[i,j].prim[1] / ctr[i,j].prim[end])"
                        println(file, line)
                    end
                end
            end
        end

        pd_out_tran = transpose(pd_out) 

        open(joinpath(output_path_solid, "$(cur_t)_output.txt"), "w") do file
            for row in eachrow(pd_out_tran)
                println(file, join(row, " "))
            end
        end
    end
end















