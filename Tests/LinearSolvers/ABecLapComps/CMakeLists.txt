foreach(D IN LISTS AMReX_SPACEDIM)
    if (D EQUAL 1)
        continue()
    endif ()

    set(_sources main.cpp)
    set(_input_files)

    setup_test(${D} _sources _input_files)

    # The same solve with the single precision copy of the operator
    set(_exe_dir ${CMAKE_CURRENT_BINARY_DIR}/${D}d)
    set(_name LinearSolvers_ABecLapComps_mixed_${D}d)
    set(_cmd ${_exe_dir}/Test_LinearSolvers_ABecLapComps_${D}d mixed_precision=1)
    if (AMReX_OMP)
        add_test(NAME ${_name} COMMAND ${_cmd} WORKING_DIRECTORY ${_exe_dir})
        set_tests_properties(${_name} PROPERTIES ENVIRONMENT OMP_NUM_THREADS=2)
    elseif (AMReX_MPI)
        add_test(NAME ${_name} COMMAND mpiexec -n 2 ${_cmd} WORKING_DIRECTORY ${_exe_dir})
    else ()
        add_test(NAME ${_name} COMMAND ${_cmd} WORKING_DIRECTORY ${_exe_dir})
    endif ()
    unset(_exe_dir)
    unset(_name)
    unset(_cmd)

    unset(_sources)
    unset(_input_files)
endforeach()
