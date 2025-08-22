using JLD2
using GLMakie
using SparseArrays
using LinearAlgebra
using Arpack
using Printf

GLMakie.activate!()

function compute_transition_matrix(ptIDs, ic_ids, ulamBins)
    numics = length(ic_ids)
    I = Int[]
    J = Int[]
    V = Float64[]
    bins_init_count = zeros(Int, ulamBins)

    println("Populating transition data...")
    for i in 1:numics
        start_bin = Int(ic_ids[i])
        end_bin = Int(ptIDs[i])

        if start_bin < 1 || start_bin > ulamBins
            continue
        end

        bins_init_count[start_bin] += 1

        if end_bin != 0 && (end_bin >= 1 && end_bin <= ulamBins)
            push!(I, end_bin)
            push!(J, start_bin)
            push!(V, 1.0)
        end
    end

    println("Creating sparse count matrix...")
        count_matrix = sparse(I, J, V, ulamBins, ulamBins)

        println("Normalizing matrix...")
        rows = rowvals(count_matrix)
        vals = nonzeros(count_matrix)
        for j in 1:size(count_matrix, 2)
            if bins_init_count[j] > 0
                for i in nzrange(count_matrix, j)
                    vals[i] /= bins_init_count[j]
                end
            end
        end

        println("Transition matrix computed successfully.")
        # This is the correct line. The matrix has been modified in-place.
        return count_matrix
    end


"""
    coords_to_binID(y, q, L, ulamDim)

Converts physical (y, q) coordinates to a linear bin ID.
This function MUST match the indexing scheme used in the simulation code.
"""
function coords_to_binID(y, q, L, ulamDim)
    ymin = -L / 2.0
    qmin = -L / 2.0 # Assuming q has the same range as y
    cell_width = L / ulamDim

    # Calculate 2D indices for the y and q axes
    y_index = clamp(floor(Int, (y - ymin) / cell_width) + 1, 1, ulamDim)
    q_index = clamp(floor(Int, (q - qmin) / cell_width) + 1, 1, ulamDim)

    # Convert 2D index to linear ID using COLUMN-MAJOR order to match the simulation
    # The formula is id = (columnIndex - 1) * numRows + rowIndex
    id = (y_index - 1) * ulamDim + q_index
    return id
end


function main()
    # --- Configuration ---
    # Point this to your simulation output file
    filename = "HH_ULAM_dt-0.001_tt-1000_dim-16384_L-1.4_ulamBins-1048576_a01.jld2"

    # Parameters from the simulation (must match the data file)
    #ulamDim = 800
    L = 1.5

    # --- Static Plot Settings ---
    iterations = 10 # Number of steps to evolve the distribution
    output_image_filename = "heatmap_after_25_iterations.png"



    # --- Data Loading and Processing ---
    println("Loading data from $filename...")
    data = load("./_export/JLD2/" * filename)
    ulamDim = data["ulamDim"]
    ptIDs = data["ptIDs"]
    ic_ids = data["ic_ids"]
    ulamBins = ulamDim^2

    # Compute the transition matrix
    transition_matrix = compute_transition_matrix(ptIDs, ic_ids, ulamBins)

    println("Performing eigenvector analysis for full system view...")


        num_eigenvectors = 20
        @time begin
            eigen_decomp = eigs(transition_matrix, nev=num_eigenvectors, ncv=(num_eigenvectors * 5), which=:LM, sigma=1.0, tol=1e-8)
        end
        eigenvectors = eigen_decomp[2]


        for i in 1:num_eigenvectors
            eigenvector_to_plot = real.(eigenvectors[:, i])
            #eigenvector_to_plot = abs.(eigenvectors[:, i])



            # --- Visualization: Eigenvector ---
            #println("Generating eigenvector heatmap...")
            fig_eigen = Figure(size = (800, 700))
            ax_eigen = Axis(fig_eigen[1, 1],
                title = "$(i)-Eigenvector of Transition Matrix",
                xlabel = "y-bin",
                ylabel = "q-bin",
                aspect = 1
            )

            eigenvector_grid = reshape(eigenvector_to_plot, (ulamDim, ulamDim))

                jldsave("./_export/JLD2/EigVect_2048/HH_ULAM_ulamBins_Eig-$(i)_-$(ulamBins)_a01_udim-2048.jld2";
                    eigenvector_grid,
                )
        #=
            clrlims = (0, 0.01)
            hm_eigen = heatmap!(ax_eigen, transpose(eigenvector_grid), colormap = :balance, )
            Colorbar(fig_eigen[1, 2], hm_eigen, label = "Eigenvector Value", )

            save("_export/imgs/HH_Ulam_eigenDecomp/real_part/dim_1024/eigenvector_$(@sprintf("%03d", i))-Re_HH_Ulam-1024.png", fig_eigen)
        =#
            #display(fig_eigen)

            #println("Eigenvector heatmap saved successfully!")
        end
end


# Run the main function
main()
