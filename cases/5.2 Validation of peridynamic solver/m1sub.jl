const SUBMIT_KWARGS = (:quiet,)

function m_submit(job::Job, mode::String; kwargs...)
    o = Dict{Symbol,Any}(kwargs)
    Peridynamics.check_kwargs(o, SUBMIT_KWARGS)
    quiet = Peridynamics.get_submit_options(o)
    Peridynamics.set_quiet!(quiet)

    if Peridynamics.mpi_run()
        ret = m_submit_mpi(job, mode)
    else
        tdh, hst, pd_out = m_submit_threads(job, mode, nthreads())
    end
    return tdh, hst, pd_out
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

function m_submit_threads(job::Job, mode::String, n_chunks::Int)
    point_decomp = Peridynamics.PointDecomposition(job.spatial_setup, n_chunks)
    tdh = Peridynamics.ThreadsDataHandler(job.spatial_setup, job.time_solver, point_decomp)
    mbd = mbd_init(job.spatial_setup)
    ch_mbd = chop_mbd(tdh, mbd)   
    run_pwd = Peridynamics.init_export(job.options)
    if mode == "mech"
        hst, pd_out = me_solve_dire!(tdh, job.time_solver, job.options, ch_mbd)
    elseif mode == "thermal"
        th_solve_dire!(tdh, job.time_solver, job.options)
    elseif mode == "couple"
        f_cou_solve_dire!(tdh, job.time_solver, job.options)
    else 
        throw(ArgumentError("Current solver only appliable for mechanical, thermal and coupling issues.\n"))
    end
    if timeit_debug_enabled()
        TimerOutputs.complement!(TO)
        log_mpi_timers(job.options)
    end
    Peridynamics.finish_export(job.options, run_pwd)
    return tdh, hst, pd_out
end

function me_solve_dire!(dh::Peridynamics.ThreadsDataHandler, dv::T, options::Peridynamics.ExportOptions, 
ch_mbd::Vector{Vector{Vector{Mbond}}})where T <: Peridynamics.AbstractTimeSolver

    Δt = dv.Δt
    Δt½ = 0.5 * dv.Δt
    sys_n = dv.sys_steps
    history = Vector{Vector{Int}}()
    history2 = Vector{Matrix{Float64}}()
    
    pd_out = fill(0.0, 5, size(pos,2))
       
    pro = Progress(sys_n; dt=1, desc="solve...", color=:normal, barlen=20,
                 enabled=Peridynamics.progress_enabled())    
    for n in 1:sys_n
        result = me_solve_timestep_dire!(dh, Δt, Δt½, n, options, ch_mbd)  
        pd_out = merge_chunk(result, pd_out)
        num = 0
        #=
            pre_ccs = Vector{Int}()
            for ic in 1:size(pd_out, 2)
                if 0.2 < pd_out[5, ic] < 0.8
                    push!(pre_ccs, ic)
                end   
            end 
            pre_ccs = simple_bc(pd_out[1:2, :], 1.01Δx, pre_ccs)

        if mod(n-1, 10) == 0 
            push!(history, copy(pre_ccs))
            push!(history2, copy(pd_out))
        end
        =#
        push!(history2, copy(pd_out))
        next!(pro)   
    end
    finish!(pro)
    return history, history2
end

function merge_chunk(C::Peridynamics.ThreadsDataHandler, pd_out)
    for i in 1:C.n_chunks
        for j in C.chunks[i].ch.loc_points
            m = C.chunks[i].ch.localizer[j]
            pd_out[1:2, j] = C.chunks[i].store.position[1:2, m]
            pd_out[3:4, j] = C.chunks[i].store.displacement[1:2, m]
            pd_out[5, j] = C.chunks[i].store.damage[m]
        end              
    end       
    return pd_out
end

function cracks(pd_out::Vector{Matrix{Float64}})
    hs_ccs = Vector{Vector{Int}}()
    for i in eachindex(pd_out)
        pre_ccs = Vector{Int}()
        for j in 1:size(pd_out[i], 2)
            if 0.4 < pd_out[i][5, j] < 0.8
                push!(pre_ccs, j) 
            end 
        end
        pre_ccs = simple_bc(pd_out[i][1:2, :], 1.1Δx, pre_ccs)
        push!(hs_ccs, pre_ccs)
    end
    return hs_ccs
end

    









