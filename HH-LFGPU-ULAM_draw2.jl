using JLD2
using GLMakie
using SparseArrays
using LinearAlgebra
#using Arpack

GLMakie.activate!()

"""
    compute_transition_matrix(ptIDs, ic_ids, ulamBins)

Computes the sparse transition matrix `T` from simulation data.
`T[j, i]` will hold the probability of transitioning from bin `i` to bin `j`.
"""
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
    filename = "HH_ULAM_dt-0.001_tt-1000_dim-4096_L-0.75_ulamBins-65536_a01.jld2"

    # Parameters from the simulation (must match the data file)
    ulamDim = 256
    L = 2.0

    # --- Static Plot Settings ---
    iterations = 10 # Number of steps to evolve the distribution
    output_image_filename = "heatmap_after_25_iterations.png"

    # --- Choose Initial Cluster Location ---
    # Pick a starting point in the (y, q) plane.
    # A point in a stable island will remain confined.
    # A point in the chaotic sea will spread out widely.

    # Example for a STABLE ISLAND (should result in a compact shape):
    #y_start, q_start = 0.4, 0.0
    # Example for the CHAOTIC SEA (should result in a diffuse cloud):
     y_start, q_start = -0.125, 0.5


    # --- Data Loading and Processing ---
    println("Loading data from $filename...")
    data = load("./_export/JLD2/" * filename)
    ptIDs = data["ptIDs"]
    ic_ids = data["ic_ids"]
    ulamBins = ulamDim^2

    # Compute the transition matrix
    transition_matrix = compute_transition_matrix(ptIDs, ic_ids, ulamBins)

    # --- Setup Initial Distribution ---
    # Create the initial probability distribution vector `v`
    v_initial = spzeros(Float64, ulamBins)
    start_bin_id = coords_to_binID(y_start, q_start, L, ulamDim)
    v_initial[start_bin_id] = 1.0

    # --- Evolve Distribution ---
    println("Evolving distribution for $iterations steps...")
    # This is the more efficient way to compute T^k * v.
    # We apply the matrix-vector product `iterations` times in a loop.
    v_final = copy(v_initial)
    for i in 1:iterations
        v_final = transition_matrix * v_final
    end

    # --- Visualization ---
    println("Generating heatmap and saving to $output_image_filename...")
    fig = Figure(size = (800, 700))
    ax = Axis(fig[1, 1],
        title = "Distribution after $iterations iterations",
        xlabel = "y-bin",
        ylabel = "q-bin",
        aspect = 1
    )

    distribution_grid = reshape(v_final, (ulamDim, ulamDim))

    # Set color range based on the final distribution. Add a small epsilon to avoid a zero range.
    cmax = maximum(distribution_grid)
    colorrange = (0.0, cmax > 0.0 ? cmax : 1.0)

    hm = heatmap!(ax, transpose(distribution_grid), colormap = :inferno, colorrange=colorrange)
    Colorbar(fig[1, 2], hm, label = "Probability")

    # Save the static plot
    save(output_image_filename, fig)
    display(fig) # Also display the figure interactively

    println("Heatmap saved successfully!")
end


# Run the main function
main()
