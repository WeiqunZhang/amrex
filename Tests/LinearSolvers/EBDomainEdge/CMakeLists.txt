if (NOT AMReX_EB)
   return()
endif ()

foreach(D IN LISTS AMReX_SPACEDIM)
    if (D EQUAL 1)
       continue()
    endif ()

    set(_sources main.cpp)
    set(_input_files)

    setup_test(${D} _sources _input_files)

    # The matrix of AlgMG has the boundary terms too.
    setup_test(${D} _sources _input_files
       BASE_NAME LinearSolvers_EBDomainEdge_algmg
       RUNTIME_SUBDIR algmg
       CMDLINE_PARAMS mg=algebraic)

    unset(_sources)
    unset(_input_files)
endforeach()
