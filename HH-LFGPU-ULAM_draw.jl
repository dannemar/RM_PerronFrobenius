using StaticArrays
using GLMakie
using JLD2

GLMakie.activate!()


function main()
    filename = "HH_ULAM_dt-0.001_tt-1000_dim-4096_L-0.75_ulamBins-65536_a01"
    data = load("./_export/JLD2/" * filename * ".jld2")

    ics = data["ics"]
    ptIDs = data["ptIDs"]


    ic_ids = data["ic_ids"]

    display(ic_ids)

    numics = size(ics,1)
    ulamDim = 256
    ulamBins = ulamDim^2

    transition_matrix = zeros(Float64, ulamBins, ulamBins)
    bins_init_count = zeros(Int, ulamBins)

    # 2. Populate the matrix with transition counts
    for i in 1:numics
        start_bin = Int(ic_ids[i])
        end_bin = Int(ptIDs[i])

        # Count trajectories starting in 'start_bin'
        bins_init_count[start_bin] += 1

        # If the trajectory crossed the PSS, count the transition
        if end_bin != 0
            # Increment T[j, i] for a transition from i -> j
            transition_matrix[end_bin, start_bin] += 1
        end
    end

    # 3. Normalize the transition matrix to get probabilities
    for i in 1:ulamBins # Iterate over each starting bin (columns)
        if bins_init_count[i] > 0
            # Normalize the column by the number of trajectories that started in bin 'i'
            transition_matrix[:, i] ./= bins_init_count[i]
        end
    end

    println("Transition matrix (size: $(size(transition_matrix))) computed successfully.")
        display(transition_matrix)

        return_probability_vector = diag(transition_matrix)
        return_probability_grid = reshape(return_probability_vector, (ulamDim, ulamDim))
        #println("Reshaped grid of return probabilities (size: $(size(return_probability_grid))) created.")

        clrlims = (0.0, 0.001)

        fig = Figure(size=(800, 700))
        ax = Axis(fig[1, 1], title="Return Probability to Initial Cell", aspect=1)
        hm = heatmap!(ax, return_probability_grid, colormap=:viridis)
        Colorbar(fig[1, 2],
                    #hm,
                    label="Probability",
                    colorrange=clrlims)
        #display(fig)
        save("./_export/imgs/space_separation/" * filename * ".png", fig)
#=
    bins_init_count = zeros(Int,ulamBins)
    bins_out_count = zeros(Int,ulamBins)
    #println(ptIDs)
    for i in 1:numics
        bins_init_count[Int(ic_ids[i])] += 1
        if ptIDs[i] != 0
            bins_out_count[Int(ptIDs[i])] += 1
        end
    end
    bins_out_count = bins_out_count ./ bins_init_count
    display(bins_out_count)

    for i in 1:ulamBins
        if isnan(bins_out_count[i]) || isinf(bins_out_count[i])
            bins_out_count[i] = 0
        end
    end
=#
    #=
    y_coords = ics[:, 2]
    q_coords = ics[:, 4]
    fig = Figure(size=(800, 800), figure_padding=5)#Figure(size = (2048, 2048))

    ax = Axis(fig[1, 1],
        xlabel=L"y",
        ylabel=L"q", #
        xlabelsize=50,
        ylabelsize=50,
        xticklabelsize=16,
        yticklabelsize=16,
        aspect=1,
        leftspinevisible=true,
        bottomspinevisible=true,
        rightspinevisible=false,
        topspinevisible=false,
        xticks=([0, 1, -1, 2, -2, 5, -5], ["0", "1", "-1", "2", "-2", "5", "-5"]),
        yticks=([0, 1, 1.25, -1, 2, -2, 5, -5], ["0", "1", "1.25", "-1", "2", "-2", "5", "-5"]),
    )

    #ldvals = ldvals / iters#maximum(ldvals)
    minld = minimum(ldvals)
    maxld = maximum(ldvals)

    println(minld, "\t\t", maxld)
    cmap = cgrad(:Spectral_11, rev=true) # Or any other Makie colormap
    clrtmpval = 5.0
    clrlims = (-clrtmpval, clrtmpval)
    #ld_sorted = sort(ldvals)
    #density!(ax, ldvals, color=:x, colormap=cmap, npoints=512)


    scatter!(ax, y_coords, q_coords,
        color=ldvals, # color="#009bfa"#"#7591A0"#"#009bfa",
        markersize=1,
        marker=:circle,
        alpha=1,
        strokewidth=0.0,
        colormap=cmap,
        colorrange=clrlims,
    )
    scatter!(ax, [1], [1.25], markersize=6,)
    xlims!(-5, 5)
    ylims!(-5, 5)


    Colorbar(fig[1, 2], colormap=cmap,
        #label = "SALI",
        limits=clrlims,
        labelsize=25,
        #scale = log10,
        ticklabelsize=19,
        #ticks=([2,1e-1, 1e-2, 1e-5, 1e-10, 1e-15],[L"2",L"10^{-1}",L"10^{-2}", L"10^{-5}", L"10^{-10}", L"10^{-15}"])
    )

    display(fig)
    save("./_export/imgs/space_separation/" * filename * ".png", fig)
    =#
end


main()
