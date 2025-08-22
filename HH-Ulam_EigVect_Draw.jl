using JLD2
using GLMakie
using Printf

GLMakie.activate!()


function main()

    for i in 1:20
        filename = "HH_ULAM_ulamBins_Eig-$(i)_-1048576_a01_udim-2048.jld2"


        println("Loading data from $filename...")
        data = load("./_export/JLD2/EigVect_2048/" * filename)
        eigenvector_grid = data["eigenvector_grid"]
        fig_eigen = Figure(size = (800, 700))
        ax_eigen = Axis(fig_eigen[1, 1],
            title = "$(i)-Eigenvector of Transition Matrix",
                    xlabel = "y-bin",
                    ylabel = "q-bin",
                    aspect = 1
        )
        cmap = cgrad(:seaborn_rocket_gradient, rev=true)#cgrad(:viridis, rev=false) #seaborn_icefire_gradient #twilight #Spectral
        #clrlims = (9*1e-4, 1.5*1e-3)
        minclr = minimum(eigenvector_grid)
        maxclr = maximum(eigenvector_grid)
        clrlims = (minclr / 2 ,maxclr / 2)
        hm_eigen = heatmap!(ax_eigen, transpose(eigenvector_grid),colormap=:balance, colorrange=clrlims) #colormap = :balance
        #Colorbar(fig_eigen[1, 2], hm_eigen, label = "Eigenvector Value", )

        save("_export/imgs/HH_Ulam_eigenDecomp/real_part/dim_1024_16kpts/Eig-COMB_$(@sprintf("%03d", i))-Re_HH_Ulam-1024.png", fig_eigen)

                #display(fig_eigen)
    end
    println("Eigenvector heatmap saved successfully!")
end



# Run the main function
main()
