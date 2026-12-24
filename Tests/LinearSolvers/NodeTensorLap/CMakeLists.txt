if (NOT AMReX_LINEAR_SOLVERS_EM)
    return()
endif ()

if (AMReX_GPU_BACKEND STREQUAL NONE)
    foreach(D IN LISTS AMReX_SPACEDIM)
        set(_sources main.cpp MyTest.cpp MyTest.H MyTestPlotfile.cpp)
        set(_input_files)

        set(_mg_types "multigrid_types=algebraic hybrid geometric")
        # A smaller 3D problem keeps the ctest short.
        if (D EQUAL 3)
            set(_ctest_params n_cell=64 max_grid_size=32)
        elseif (D EQUAL 1)
            # AlgMG is 2D/3D only.
            set(_mg_types "multigrid_types=geometric")
            set(_ctest_params max_grid_size=32 do_plots=0)
        endif ()

        setup_test(${D} _sources _input_files
           CMDLINE_PARAMS "${_mg_types}"
           CMDLINE_PARAMS_AFTER_INPUTS ${_ctest_params})

        unset(_sources)
        unset(_mg_types)
        unset(_ctest_params)
        unset(_input_files)
    endforeach()

    # Neumann on every lo face and on x-hi. The algebraic type solves
    # with the AlgMG matrix.
    foreach(D IN LISTS AMReX_SPACEDIM)
        if (D EQUAL 1)
            continue()
        endif ()

        set(_sources main.cpp MyTest.cpp MyTest.H MyTestPlotfile.cpp)
        set(_input_files)

        setup_test(${D} _sources _input_files
           BASE_NAME LinearSolvers_NodeTensorLap_Neumann
           CMDLINE_PARAMS "multigrid_types=algebraic geometric"
           CMDLINE_PARAMS_AFTER_INPUTS "neumann_lo=1 1 1" "neumann_hi=1 0 0" "beta=0.5 0.4 0.3"
                                       n_cell=64 max_grid_size=32 max_iter=50 do_plots=0)

        unset(_sources)
        unset(_input_files)
    endforeach()
endif ()
