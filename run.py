from plot_nbody import Plot_Nbody

plot_nbody=Plot_Nbody()

plot_nbody.set_unit()
file_groups=[("core","/home/joojie/datapetar/test29/data.*")]
"""
file_groups=[("core","/home/joojie/datapetar/test29/data.*")]

plot_nbody.write_core(
    file_groups,
    n_core=100,
    read_kwargs={"filetype":'PeTar'},

)
"""
"""
plot_nbody.plot_quantity_t(
    file_groups,
    quantity_func=Plot_Nbody.rhoc,
    ylabel=r"$\rho_c$",
    need_center=True,
    read_kwargs={"filetype":'PeTar'},
    logy=True,
    logx=True,
    quantity_kwargs={
        "mode":"fraction",
        "frac": 0,
        "nmin":30
        
    }
)
"""
plot_nbody.read_particles('/home/joojie/datapetar/test29/data.90','PeTar')
plot_nbody.plot_density_map(bins=100,range=[-1,1,-1,1,0,1],log_density=True,flag_velocity=False,flag_legend=True,flag_rcore=True,flag_title=True, vbins=200,save="data90map")
"""
plot_nbody.plot_radial_density(
        bins=50,
        r_range=[1e-6,10e-3],          # [r_min, r_max] in pc (same as plot_density_map)
        log_density=True,
        log_radius=True,

        flag_show=True,
        flag_title=False,

        save="dataplot",
        dpi=300,
        

    )
"""
"""
plot_nbody.animate_snapshots(
    filetype='PeTar',
    path='/home/joojie/datapetar/test29/data.*',

    plot_func=plot_nbody.plot_density_map,max_index=120,save="densitymap.mp4",

    bins=300,
    cmap='magma',
    log_density=True,
    range=[-1,1,-1,1,0,1],flag_show=False,flag_title=False,

    fps=5
)
"""
