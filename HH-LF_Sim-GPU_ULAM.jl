using StaticArrays
using CUDA
using GLMakie
using LinearAlgebra
using JLD2

GLMakie.activate!()

function H(s::SVector{4,Float64}, a)
    x = s[1]
    y = s[2]
    p = s[3]
    q = s[4]
    r = 1/2.0 * (p^2 + q^2 ) +1/2.0 * (x^2 + y^2) + x^2 * y - 1/3.0 * y^3
    return r
end

function h_p(H, x, y, q, a)
    return 2*H - y^2 + 2/3.0 * y^3 - q^2
end


@inline function eLA(s::SVector{4,Float64}, params::SVector{2,Float64})
    a = params[1]
    dt = params[2]
    x = s[1]
    y = s[2]
    p = s[3]
    q = s[4]

    xn = p * dt + x
    yn = q * dt + y
    pn = p
    qn = q
    return SVector{4,Float64}(xn, yn, pn, qn) #, vd]
end

@inline function eLB(s::SVector{4,Float64}, params::SVector{2,Float64})
    a = params[1]
    dt = params[2]
    x = s[1]
    y = s[2]
    p = s[3]
    q = s[4]

    xn = x
    yn = y
    pn = p - x * (1+2*y)*dt
    qn = q  + (y^2 - x^2  - y)*dt
    return SVector{4,Float64}(xn, yn, pn, qn)#, vd]
end

function LF(s::SVector{4,Float64}, params::SVector{2,Float64})
    dt = params[2]

    s1 = eLA(s, SVector{2,Float64}(params[1], 0.5 * dt))
    s2 = eLB(s1, SVector{2,Float64}(params[1], dt))
    s3 = eLA(s2, SVector{2,Float64}(params[1], 0.5 * dt))
    return s3
end

@inline function initIcs(icDim, ulamBins, ulamDim, L, ic_params)
    H0 = ic_params[1]
    pss_x = ic_params[2]
    a = ic_params[3]
    rMin = -L / 2
    rMax = L / 2
    ys = range(rMin, stop=rMax, length=icDim)
    qs = range(rMin, stop=rMax, length=icDim)
    cell_width = (L / ulamDim)
    tmp = []
    ulamInitCount = zeros(Int, ulamBins)
    for y in ys
        for q in qs

             p = h_p(H0, pss_x, y, q, a)
            if p>= 0

                p = sqrt(p)
                ##GET CELL ID
                ix = clamp(floor(Int, (y - rMin) / cell_width) + 1, 1, ulamDim)
                iy = clamp(floor(Int, (q - rMin) / cell_width) + 1, 1, ulamDim)
                id = (ix - 1) * ulamDim + iy

                push!(tmp, [pss_x, y, p, q, id])
                ulamInitCount[id] += 1
            end
        end
    end

    println("length of tmp: $(length(tmp))")
    ics = Matrix{Float64}(undef, length(tmp), 4)
    for idx in 1:length(tmp)
        ics[idx, 1] = tmp[idx][1]
        ics[idx, 2] = tmp[idx][2]
        ics[idx, 3] = tmp[idx][3]
        ics[idx, 4] = tmp[idx][4]
        #ics[idx, 5] = tmp[idx][5]
    end
    println("length of ics: $(length(ics))")
    println("length of size(ics,1): $(size(ics,1))")
    ic_ids = [Int(tmp[i][5]) for i in 1:length(tmp)]
    return ics, ulamInitCount, ic_ids
end

@inline ds(a::SVector{4,Float64}, b::SVector{4,Float64}) = sqrt(sum((a .- b) .^ 2))


function honSysGPU!(r_IDs, ics,  dt, totaltimesteps, a, L, ulamDim)

    orbit_idx = (blockIdx().x - 1) * blockDim().x + threadIdx().x

    if orbit_idx <= size(ics, 1)

        if orbit_idx > size(ics, 1)
                return nothing
            end
        x = ics[orbit_idx, 1]
        y = ics[orbit_idx, 2]
        p = ics[orbit_idx, 3]
        q = ics[orbit_idx, 4]

        params = SVector{2,Float64}(a, dt)

        ptPrev = SVector{4,Float64}(x, y, p, q)
        pt = SVector{4,Float64}(x, y, p, q)

        ymin = -L / 2
        qmin = -L / 2
        ymax = L / 2
        cell_width = (L) / ulamDim

        cell_id = 0
        #simulation body
        pss_hit_count = 0
        for t in 1:totaltimesteps
            ptPrev = pt
            pt = LF(ptPrev, params)

            if ptPrev[1] < 0 && pt[1] > 0 #pss crosscheck

                pss_hit_count += 1
                if pss_hit_count > 20
                    ix = clamp(floor(Int, (pt[2] - ymin) / cell_width) + 1, 1, ulamDim)
                    iy = clamp(floor(Int, (pt[4] - qmin) / cell_width) + 1, 1, ulamDim)
                    cell_id = (ix - 1) * ulamDim + iy
                    r_IDs[orbit_idx] = cell_id
                    return nothing
                end

            end
        end

    end
    return nothing


end




function main()
    dt = 0.001
    tt = 1000
    a = 1
    H0 = 1/8.0
    pss_x = 0.0

    icDim = Int(4096*4)
    ulamDim = 1024
    ulamBins = ulamDim^2
    L = 1.4

    totaltimesteps = Int(ceil(tt / dt))

    println("Parameters: \n dt: $(dt) \t Total time: $(tt) \t alpha: $(a)\n -----------\n")

    ic_params = [H0, pss_x, 1.0] #[H,pss_x, a]

    ics, ulamInitCount, ic_ids = initIcs(icDim, ulamBins, ulamDim, L, ic_params) #ICS on CPU side #(icDim, ymin, ymax, qmin, qmax, ic_params)
    numics = size(ics, 1)
    display(ics)

    #transfer ICS to gpu
    ics_gpu = CuArray(ics)

    #assign memory on gpu for results
    r_IDs = CUDA.zeros(Int, numics)

    #gpu layout params
    threads_per_block = 256
    num_blocks = cld(numics, threads_per_block)

    println("Running sim...")
    @time begin     #honSysGPU!(results_pts_gpu, results_LD_gpu, ics, dt, totaltimesteps, a)
        @cuda threads = threads_per_block blocks = num_blocks honSysGPU!(r_IDs, ics_gpu,  dt, totaltimesteps, a, L, ulamDim) #(r_ULAM, ics,  dt, totaltimesteps, a, L, ulamDim)
        CUDA.synchronize()
    end

    #return computed results from gpu
    ptIDs = Array(r_IDs)
    display(ptIDs)
#=
    ulamRes = zeros(Float64, ulamBins,ulamBins)

    for i in 1:numics
        ic_init_id = ic_ids[i]
        sol_id = ptIDs[i]

        ulamRes[ic_ids[i] ][ptIDs[i]] += 1
    end

    display(ulamRes)
=#

    #save to disk
    jldsave("./_export/JLD2/HH_TEST_P100.jld2";
        ulamDim,
        ic_ids,
        ptIDs,
    )



end


main()
