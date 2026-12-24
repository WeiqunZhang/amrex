foreach(D IN LISTS AMReX_SPACEDIM)
    # FillPolar needs at least two dimensions
    if (D EQUAL 1)
        continue()
    endif ()

    set(_sources     main.cpp)
    set(_input_files )

    setup_test(${D} _sources _input_files NTASKS 2)

    unset(_sources)
    unset(_input_files)
endforeach()
