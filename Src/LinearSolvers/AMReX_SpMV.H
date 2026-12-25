#ifndef AMREX_SPMV_H_
#define AMREX_SPMV_H_
#include <AMReX_Config.H>

#include <AMReX_AlgVector.H>
#include <AMReX_AlgVecUtil.H>
#include <AMReX_GpuComplex.H>
#include <AMReX_SpMatrix.H>

namespace amrex {

/**
 * \file AMReX_SpMV.H
 *
 * Back-end implementations of sparse matrix-vector products (CSR).
 */

template <typename T, typename Index = Long>
/**
 * \brief Perform y = A * x using CSR data (GPU/CPU aware).
 *
 * On GPUs the product may be asynchronous with respect to the host.
 *
 * \param nrows Number of matrix rows.
 * \param ncols Number of matrix columns.
 * \param py    Destination vector (length nrows).
 * \param A     CSR view of the matrix.
 * \param px    Source vector (length ncols).
 * \param cache Optional GPU library state for \p A, set up on first use and
 *              reused while the arrays of \p A are unchanged. Not for
 *              concurrent use by several host threads.
 */
void SpMV (Long nrows, Long ncols, T* AMREX_RESTRICT py, CsrView<T const,Index> const& A,
           T const* AMREX_RESTRICT px, detail::SpMVCache* cache = nullptr)
{
    T const* AMREX_RESTRICT mat = A.mat;
    auto const* AMREX_RESTRICT col = A.col_index;
    auto const* AMREX_RESTRICT row = A.row_offset;

#if defined(AMREX_USE_GPU)

    Long const nnz = A.nnz;

    // cuSPARSE 12 leaves y untouched when the matrix has no nonzeros.
    if (nnz == 0) {
        ParallelFor(nrows, [=] AMREX_GPU_DEVICE (Long i) { py[i] = T(0); });
        return;
    }

    detail::SpMVCache local_cache;
    auto& c = cache ? *cache : local_cache;

#if defined(AMREX_USE_CUDA)

    cudaDataType data_type;
    if constexpr (std::is_same_v<T,float>) {
        data_type = CUDA_R_32F;
    } else if constexpr (std::is_same_v<T,double>) {
        data_type = CUDA_R_64F;
    } else if constexpr (std::is_same_v<T,GpuComplex<float>>) {
        data_type = CUDA_C_32F;
    } else if constexpr (std::is_same_v<T,GpuComplex<double>>) {
        data_type = CUDA_C_64F;
    } else {
        amrex::Abort("SpMV: unsupported data type");
    }

    T alpha = T(1);
    T beta = T(0);

    if (c.handle == nullptr) {
        AMREX_CUSPARSE_SAFE_CALL(cusparseCreate(&c.handle));

        // cuSPARSE needs the same index type for the row offsets and the
        // column indices (mixed types came with CUDA 13.3).
        constexpr cusparseIndexType_t index_type = std::is_same_v<Index,int>
            ? CUSPARSE_INDEX_32I : CUSPARSE_INDEX_64I;

        AMREX_CUSPARSE_SAFE_CALL
            (cusparseCreateCsr(&c.mat, nrows, ncols, nnz,
                               (void*)row, (void*)col, (void*)mat,
                               index_type, index_type, CUSPARSE_INDEX_BASE_ZERO,
                               data_type));
        AMREX_CUSPARSE_SAFE_CALL(cusparseCreateDnVec(&c.x, ncols, (void*)px, data_type));
        AMREX_CUSPARSE_SAFE_CALL(cusparseCreateDnVec(&c.y, nrows, (void*)py, data_type));

        std::size_t buffer_size;
        AMREX_CUSPARSE_SAFE_CALL
            (cusparseSpMV_bufferSize(c.handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                     &alpha, c.mat, c.x, &beta, c.y,
                                     data_type, CUSPARSE_SPMV_ALG_DEFAULT,
                                     &buffer_size));

        c.buffer = (void*)The_Async_Arena()->alloc(buffer_size);
    } else {
        AMREX_CUSPARSE_SAFE_CALL(cusparseDnVecSetValues(c.x, (void*)px));
        AMREX_CUSPARSE_SAFE_CALL(cusparseDnVecSetValues(c.y, (void*)py));
    }
    AMREX_CUSPARSE_SAFE_CALL(cusparseSetStream(c.handle, Gpu::gpuStream()));

    AMREX_CUSPARSE_SAFE_CALL
        (cusparseSpMV(c.handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                      &alpha, c.mat, c.x, &beta, c.y,
                      data_type, CUSPARSE_SPMV_ALG_DEFAULT, c.buffer));

#elif defined(AMREX_USE_HIP)

    rocsparse_datatype data_type;
    if constexpr (std::is_same_v<T,float>) {
        data_type = rocsparse_datatype_f32_r;
    } else if constexpr (std::is_same_v<T,double>) {
        data_type = rocsparse_datatype_f64_r;
    } else if constexpr (std::is_same_v<T,GpuComplex<float>>) {
        data_type = rocsparse_datatype_f32_c;
    } else if constexpr (std::is_same_v<T,GpuComplex<double>>) {
        data_type = rocsparse_datatype_f64_c;
    } else {
        amrex::Abort("SpMV: unsupported data type");
    }

    T alpha = T(1.0);
    T beta = T(0.0);

    // Use the CSR algorithm that needs no analysis of the sparsity pattern.
    // The adaptive algorithm (the default) analyzes the matrix on the host,
    // which costs far more than one product.
#if (HIP_VERSION_MAJOR >= 7)
    const rocsparse_spmv_alg spmv_alg = rocsparse_spmv_alg_csr_rowsplit;
    rocsparse_error p_error[1] = {};
#else
    const rocsparse_spmv_alg spmv_alg = rocsparse_spmv_alg_csr_stream;
#endif

    if (c.handle == nullptr) {
        AMREX_ROCSPARSE_SAFE_CALL(rocsparse_create_handle(&c.handle));
        AMREX_ROCSPARSE_SAFE_CALL(rocsparse_set_stream(c.handle, Gpu::gpuStream()));

        constexpr rocsparse_indextype index_type = std::is_same_v<Index,int>
            ? rocsparse_indextype_i32 : rocsparse_indextype_i64;

        AMREX_ROCSPARSE_SAFE_CALL(
            rocsparse_create_csr_descr(&c.mat, nrows, ncols, nnz,
                                       (void*)row, (void*)col, (void*)mat,
                                       index_type, index_type,
                                       rocsparse_index_base_zero, data_type));

        AMREX_ROCSPARSE_SAFE_CALL(
            rocsparse_create_dnvec_descr(&c.x, ncols, (void*)px, data_type));

        AMREX_ROCSPARSE_SAFE_CALL(
            rocsparse_create_dnvec_descr(&c.y, nrows, (void*)py, data_type));

#if (HIP_VERSION_MAJOR >= 7)

        AMREX_ROCSPARSE_SAFE_CALL(rocsparse_create_spmv_descr(&c.spmv));

        AMREX_ROCSPARSE_SAFE_CALL(
            rocsparse_spmv_set_input(c.handle, c.spmv, rocsparse_spmv_input_alg,
                                     &spmv_alg, sizeof(spmv_alg), p_error));

        const rocsparse_operation spmv_operation = rocsparse_operation_none;
        AMREX_ROCSPARSE_SAFE_CALL(
            rocsparse_spmv_set_input(c.handle, c.spmv, rocsparse_spmv_input_operation,
                                     &spmv_operation, sizeof(spmv_operation), p_error));

        AMREX_ROCSPARSE_SAFE_CALL(
            rocsparse_spmv_set_input(c.handle, c.spmv, rocsparse_spmv_input_scalar_datatype,
                                     &data_type, sizeof(data_type), p_error));

        AMREX_ROCSPARSE_SAFE_CALL(
            rocsparse_spmv_set_input(c.handle, c.spmv, rocsparse_spmv_input_compute_datatype,
                                     &data_type, sizeof(data_type), p_error));

        std::size_t buffer_size = 0;
        AMREX_ROCSPARSE_SAFE_CALL(
            rocsparse_v2_spmv_buffer_size(c.handle, c.spmv, c.mat, c.x, c.y,
                                          rocsparse_v2_spmv_stage_analysis, // buffer size for analysis
                                          &buffer_size, p_error));

        void* pbuffer = nullptr;
        if (buffer_size > 0) {
            pbuffer = (void*)The_Arena()->alloc(buffer_size);
        }

        AMREX_ROCSPARSE_SAFE_CALL(
            rocsparse_v2_spmv(c.handle, c.spmv, &alpha, c.mat, c.x, &beta, c.y,
                              rocsparse_v2_spmv_stage_analysis, // analysis stage
                              buffer_size, pbuffer, p_error));

        if (pbuffer) {
            Gpu::freeAsync(The_Arena(), pbuffer); // the analysis may still be running
        }

        AMREX_ROCSPARSE_SAFE_CALL(
            rocsparse_v2_spmv_buffer_size(c.handle, c.spmv, c.mat, c.x, c.y,
                                          rocsparse_v2_spmv_stage_compute, // buffer size for compute
                                          &c.buffer_size, p_error));

        if (c.buffer_size > 0) {
            c.buffer = (void*)The_Arena()->alloc(c.buffer_size);
        }

#elif (HIP_VERSION_MAJOR == 6)

        AMREX_ROCSPARSE_SAFE_CALL(
            rocsparse_spmv(c.handle, rocsparse_operation_none, &alpha, c.mat, c.x,
                           &beta, c.y, data_type, spmv_alg,
                           rocsparse_spmv_stage_buffer_size, // buffer size stage
                           &c.buffer_size, nullptr));

        if (c.buffer_size > 0) {
            c.buffer = (void*)The_Arena()->alloc(c.buffer_size);
        }

        AMREX_ROCSPARSE_SAFE_CALL(
            rocsparse_spmv(c.handle, rocsparse_operation_none, &alpha, c.mat, c.x,
                           &beta, c.y, data_type, spmv_alg,
                           rocsparse_spmv_stage_preprocess, // preprocess stage
                           &c.buffer_size, c.buffer));

#else /* HIP_VERSION_MAJOR < 6 */

        AMREX_ROCSPARSE_SAFE_CALL(
            rocsparse_spmv(c.handle, rocsparse_operation_none, &alpha, c.mat, c.x,
                           &beta, c.y, data_type, spmv_alg,
                           &c.buffer_size, nullptr));

        if (c.buffer_size > 0) {
            c.buffer = (void*)The_Arena()->alloc(c.buffer_size);
        }

#endif /* HIP_VERSION_MAJOR */
    } else {
        AMREX_ROCSPARSE_SAFE_CALL(rocsparse_set_stream(c.handle, Gpu::gpuStream()));
        AMREX_ROCSPARSE_SAFE_CALL(rocsparse_dnvec_set_values(c.x, (void*)px));
        AMREX_ROCSPARSE_SAFE_CALL(rocsparse_dnvec_set_values(c.y, (void*)py));
    }

#if (HIP_VERSION_MAJOR >= 7)

    AMREX_ROCSPARSE_SAFE_CALL(
        rocsparse_v2_spmv(c.handle, c.spmv, &alpha, c.mat, c.x, &beta, c.y,
                          rocsparse_v2_spmv_stage_compute, // compute stage
                          c.buffer_size, c.buffer, p_error));
    AMREX_ROCSPARSE_SAFE_CALL(rocsparse_destroy_error(p_error[0]));

#elif (HIP_VERSION_MAJOR == 6)

    AMREX_ROCSPARSE_SAFE_CALL(
        rocsparse_spmv(c.handle, rocsparse_operation_none, &alpha, c.mat, c.x,
                       &beta, c.y, data_type, spmv_alg,
                       rocsparse_spmv_stage_compute, // compute stage
                       &c.buffer_size, c.buffer));

#else /* HIP_VERSION_MAJOR < 6 */

    AMREX_ROCSPARSE_SAFE_CALL(
        rocsparse_spmv(c.handle, rocsparse_operation_none, &alpha, c.mat, c.x,
                       &beta, c.y, data_type, spmv_alg,
                       &c.buffer_size, c.buffer));

#endif /* HIP_VERSION_MAJOR */

#elif defined(AMREX_USE_SYCL)

    if (c.mat == nullptr) {
        mkl::sparse::init_matrix_handle(&c.mat);

#if defined(INTEL_MKL_VERSION) && (INTEL_MKL_VERSION < 20250300)
        amrex::ignore_unused(nnz);
        mkl::sparse::set_csr_data(Gpu::Device::streamQueue(), c.mat, Index(nrows), Index(ncols),
                                  mkl::index_base::zero, (Index*)row, (Index*)col, (T*)mat);
#else
        mkl::sparse::set_csr_data(Gpu::Device::streamQueue(), c.mat, Index(nrows), Index(ncols),
                                  Index(nnz), mkl::index_base::zero, (Index*)row, (Index*)col, (T*)mat);
#endif
    }
    mkl::sparse::gemv(Gpu::Device::streamQueue(), mkl::transpose::nontrans,
                      T(1), c.mat, px, T(0), py);

#endif

    AMREX_GPU_ERROR_CHECK();

#else

    amrex::ignore_unused(ncols, cache);

#ifdef AMREX_USE_OMP
#pragma omp parallel for
#endif
    for (Long i = 0; i < nrows; ++i) {
        T r = 0;
        for (Long j = row[i]; j < row[i+1]; ++j) {
            r += mat[j] * px[col[j]];
        }
        py[i] = r;
    }

#endif
}

/**
 * \brief Perform \p y = \p A * \p x using AlgVector wrappers.
 *
 * Do not call this for the same matrix from several host threads at once.
 *
 * \param y Destination vector.
 * \param A Sparse matrix expressed in CSR form.
 * \param x Source vector.
 */
template <typename T, template<typename> class AllocM, typename AllocV>
void SpMV (AlgVector<T,AllocV>& y, SpMatrix<T,AllocM> const& A,
           AlgVector<T,AllocV> const& x)
{
    BL_PROFILE("SpMV");

    auto& Am = const_cast<SpMatrix<T,AllocM>&>(A);
    Am.setColumnPartition(x.partition());
    Am.startComm_mv(x);

#ifdef AMREX_USE_GPU
    if (!Am.m_spmv) { Am.m_spmv = std::make_unique<detail::SpMVCache>(); }
#endif

    // Diagonal part
    SpMV<T,int>(y.numLocalRows(), x.numLocalRows(), y.data(), A.m_csr_local.const_view(),
                x.data(), Am.m_spmv.get());

    Am.finishComm_mv(y);
}

/**
 * \brief Compute the residual \p res = \p b - \p A * \p x.
 *
 * \param res Output residual vector.
 * \param A   Sparse matrix.
 * \param x   Current solution approximation.
 * \param b   Right-hand side.
 */
template <typename T, template<typename> class AllocM, typename AllocV>
void computeResidual (AlgVector<T,AllocV>& res, SpMatrix<T,AllocM> const& A,
                      AlgVector<T,AllocV> const& x, AlgVector<T,AllocV> const& b)
{
    SpMV(res, A, x);
    Xpay(res, T(-1), b);
}

}

#endif
