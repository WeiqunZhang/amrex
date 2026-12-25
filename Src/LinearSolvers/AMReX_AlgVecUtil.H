#ifndef AMREX_ALG_VEC_UTIL_H_
#define AMREX_ALG_VEC_UTIL_H_
#include <AMReX_Config.H>

#include <AMReX_AlgVector.H>
#include <AMReX_OpenMP.H>
#include <AMReX_Reduce.H>
#include <AMReX_TypeList.H>

#include <algorithm>
#include <utility>

namespace amrex {

/**
 * \file AMReX_AlgVecUtil.H
 *
 * Device-friendly helpers for element-wise operations on AlgVector
 * specializations (ForEach, BLAS-like routines, etc.).
 */

template <class V> struct IsAlgVector : std::false_type {};
//
template <class V>
requires (std::same_as<AlgVector<typename V::value_type,
                                 typename V::allocator_type>,
                       V>)
struct IsAlgVector<V> : std::true_type {};

/**
 * \brief Apply \p f to every element of \p x.
 *
 * \param x AlgVector whose entries are visited in place.
 * \param f Callable with signature `void(Value&)` that will be executed on the
 *          device/host for each local row.
 */
template <typename V1, typename F>
requires (IsAlgVector<std::decay_t<V1> >::value)
void
ForEach (V1 & x, F const& f)
{
    Long n = x.numLocalRows();
    auto* px = x.data();
    ParallelForOMP(n, [=] AMREX_GPU_DEVICE (Long i) noexcept
    {
        f(px[i]);
    });
}

/**
 * \brief Apply \p f to paired entries from \p x and \p y.
 *
 * \param x First AlgVector; entries may be modified by \p f.
 * \param y Second AlgVector; entries may be modified by \p f.
 * \param f Callable with signature `void(X&, Y&)`.
 */
template <typename V1, typename V2, typename F>
requires (IsAlgVector<std::decay_t<V1> >::value &&
          IsAlgVector<std::decay_t<V2> >::value)
void
ForEach (V1 & x, V2 & y, F const& f)
{
    AMREX_ASSERT(x.numLocalRows() == y.numLocalRows());
    Long n = x.numLocalRows();
    auto* AMREX_RESTRICT px = x.data();
    auto* AMREX_RESTRICT py = y.data();
    ParallelForOMP(n, [=] AMREX_GPU_DEVICE (Long i) noexcept
    {
        f(px[i], py[i]);
    });
}

/**
 * \brief Apply \p f to triplets drawn from \p x, \p y, and \p z.
 *
 * \param x First AlgVector; entries may be modified by \p f.
 * \param y Second AlgVector; entries may be modified by \p f.
 * \param z Third AlgVector; entries may be modified by \p f.
 * \param f Callable with signature `void(X&, Y&, Z&)`.
 */
template <typename V1, typename V2, typename V3, typename F>
requires (IsAlgVector<std::decay_t<V1> >::value &&
          IsAlgVector<std::decay_t<V2> >::value &&
          IsAlgVector<std::decay_t<V3> >::value)
void
ForEach (V1 & x, V2 & y, V3 & z, F const& f)
{
    AMREX_ASSERT(x.numLocalRows() == y.numLocalRows());
    AMREX_ASSERT(x.numLocalRows() == z.numLocalRows());
    Long n = x.numLocalRows();
    auto* AMREX_RESTRICT px = x.data();
    auto* AMREX_RESTRICT py = y.data();
    auto* AMREX_RESTRICT pz = z.data();
    ParallelForOMP(n, [=] AMREX_GPU_DEVICE (Long i) noexcept
    {
        f(px[i], py[i], pz[i]);
    });
}

/**
 * \brief Apply \p f to tuples drawn from four AlgVectors.
 *
 * \param x First AlgVector; entries may be modified by \p f.
 * \param y Second AlgVector; entries may be modified by \p f.
 * \param z Third AlgVector; entries may be modified by \p f.
 * \param a Fourth AlgVector; entries may be modified by \p f.
 * \param f Callable with signature `void(X&, Y&, Z&, A&)`.
 */
template <typename V1, typename V2, typename V3, typename V4, typename F>
requires (IsAlgVector<std::decay_t<V1> >::value &&
          IsAlgVector<std::decay_t<V2> >::value &&
          IsAlgVector<std::decay_t<V3> >::value &&
          IsAlgVector<std::decay_t<V4> >::value)
void
ForEach (V1 & x, V2 & y, V3 & z, V4 & a, F const& f)
{
    AMREX_ASSERT(x.numLocalRows() == y.numLocalRows());
    AMREX_ASSERT(x.numLocalRows() == z.numLocalRows());
    AMREX_ASSERT(x.numLocalRows() == a.numLocalRows());
    Long n = x.numLocalRows();
    auto* AMREX_RESTRICT px = x.data();
    auto* AMREX_RESTRICT py = y.data();
    auto* AMREX_RESTRICT pz = z.data();
    auto* AMREX_RESTRICT pa = a.data();
    ParallelForOMP(n, [=] AMREX_GPU_DEVICE (Long i) noexcept
    {
        f(px[i], py[i], pz[i], pa[i]);
    });
}

/**
 * \brief Apply \p f to tuples spanning five AlgVectors.
 *
 * \param x First AlgVector; entries may be modified by \p f.
 * \param y Second AlgVector; entries may be modified by \p f.
 * \param z Third AlgVector; entries may be modified by \p f.
 * \param a Fourth AlgVector; entries may be modified by \p f.
 * \param b Fifth AlgVector; entries may be modified by \p f.
 * \param f Callable with signature `void(X&, Y&, Z&, A&, B&)`.
 */
template <typename V1, typename V2, typename V3, typename V4, typename V5, typename F>
requires (IsAlgVector<std::decay_t<V1> >::value &&
          IsAlgVector<std::decay_t<V2> >::value &&
          IsAlgVector<std::decay_t<V3> >::value &&
          IsAlgVector<std::decay_t<V4> >::value &&
          IsAlgVector<std::decay_t<V5> >::value)
void
ForEach (V1 & x, V2 & y, V3 & z, V4 & a, V5 & b, F const& f)
{
    AMREX_ASSERT(x.numLocalRows() == y.numLocalRows());
    AMREX_ASSERT(x.numLocalRows() == z.numLocalRows());
    AMREX_ASSERT(x.numLocalRows() == a.numLocalRows());
    AMREX_ASSERT(x.numLocalRows() == b.numLocalRows());
    Long n = x.numLocalRows();
    auto* AMREX_RESTRICT px = x.data();
    auto* AMREX_RESTRICT py = y.data();
    auto* AMREX_RESTRICT pz = z.data();
    auto* AMREX_RESTRICT pa = a.data();
    auto* AMREX_RESTRICT pb = b.data();
    ParallelForOMP(n, [=] AMREX_GPU_DEVICE (Long i) noexcept
    {
        f(px[i], py[i], pz[i], pa[i], pb[i]);
    });
}

/**
 * \brief Dot product of two AlgVectors with optional local-only reduction.
 *
 * \param x First vector.
 * \param y Second vector.
 * \param local Set true to skip the MPI reduction and return only this rank's
 *              contribution.
 * \return Dot product of \p x and \p y (global unless \p local is true).
 */
template <typename T, typename Allocator>
T Dot (AlgVector<T,Allocator> const& x, AlgVector<T,Allocator> const& y, bool local = false)
{
    AMREX_ASSERT(x.numLocalRows() == y.numLocalRows());
    Long n = x.numLocalRows();
    auto const* px = x.data();
    auto const* py = y.data();
    T r = Reduce::Sum<T>(n, [=] AMREX_GPU_DEVICE (Long i) noexcept
                         {
                             return px[i] * py[i];
                         });
    if (!local) {
        ParallelAllReduce::Sum(r, ParallelContext::CommunicatorSub());
    }
    return r;
}

/// \cond DOXYGEN_IGNORE
namespace detail {

#ifndef AMREX_USE_GPU
    // The N values of element i. As for FabArrays (AMReX_ParReduce.H), these
    // are function objects with forced inlining, and the function with the
    // loop is flattened, so that the loop is vectorized for any N.
    template <typename T, typename F>
    struct MultiElem
    {
        F const& f;
        Long i;
        AMREX_FORCE_INLINE
        T operator() (int m) const noexcept { return f(i,m); }
    };

    template <int N, typename T, typename F>
    struct MultiElems
    {
        F const& f;
        using Tup = TypeMultiplier<GpuTuple, TypeArray<T,N>>;
        AMREX_FORCE_INLINE
        Tup operator() (Long i) const noexcept
        {
            return Reduce::detail::tuple_from<Tup>(MultiElem<T,F>{f,i},
                                                   std::make_index_sequence<N>());
        }
    };
#endif

    // result[m] is the reduction of f(i,m) over 0 <= i < n, for 0 <= m < N
    template <typename... Ps> // the reduce operator, once for each result
    struct ReduceMultiImpl
    {
        static constexpr int N = sizeof...(Ps);

#ifdef AMREX_USE_GPU

        template <typename T, typename F>
        static void eval (Long n, F const& f, T* result)
        {
            using Tup = TypeMultiplier<GpuTuple, TypeArray<T,N>>;
            ReduceOps<Ps...> reduce_op;
            TypeMultiplier<ReduceData, TypeArray<T,N>> reduce_data(reduce_op);
            reduce_op.eval(n, reduce_data, [=] AMREX_GPU_DEVICE (Long i) noexcept -> Tup
            {
                return Reduce::detail::tuple_from<Tup>([&] (int m) -> T { return f(i,m); },
                                                       std::make_index_sequence<N>());
            });
            Tup const hv = reduce_data.value(reduce_op);
            Reduce::detail::tuple_to_array(hv, result, std::make_index_sequence<N>());
        }

#else

        template <typename T, typename F>
        AMREX_FLATTEN
        static void eval_chunk (Long ib, Long ie, F const& f,
                                TypeMultiplier<GpuTuple, TypeArray<T,N>>& r) noexcept
        {
            using Tup = TypeMultiplier<GpuTuple, TypeArray<T,N>>;
            Tup rem;
            Reduce::detail::for_each_init<0,Tup,Ps...>(rem);
            Reduce::detail::Lanes<Tup> acc;
            Reduce::detail::lanes_set<0>(acc, rem);
            Reduce::detail::reduce_row<Ps...>(ib, ie-1, acc, rem, MultiElems<N,T,F>{f});
            Reduce::detail::lanes_fold<0,Tup,Ps...>(acc, rem);
            Reduce::detail::for_each_local<0,Tup,Ps...>(r, rem);
        }

        // The chunks of Reduce::Sum, Min and Max. One partial result per
        // thread, combined in thread order.
        template <typename T, typename F>
        static void eval (Long n, F const& f, T* result)
        {
            using Tup = TypeMultiplier<GpuTuple, TypeArray<T,N>>;
            auto const cn = Reduce::detail::chunks_1d(n);
            Long const chunk = cn.first;
            Long const nchunks = cn.second;
            Tup r;
            Reduce::detail::for_each_init<0,Tup,Ps...>(r);
            Vector<Tup> partial(OpenMP::get_max_threads(), r);
#ifdef AMREX_USE_OMP
#pragma omp parallel
#endif
            {
                Tup rt = r;
#ifdef AMREX_USE_OMP
#pragma omp for schedule(static) nowait
#endif
                for (Long ic = 0; ic < nchunks; ++ic) {
                    Long const ib = ic*chunk;
                    eval_chunk<T>(ib, std::min(ib+chunk, n), f, rt);
                }
                partial[OpenMP::get_thread_num()] = rt;
            }
            for (auto const& rt : partial) {
                Reduce::detail::for_each_local<0,Tup,Ps...>(r, rt);
            }
            Reduce::detail::tuple_to_array(r, result, std::make_index_sequence<N>());
        }

#endif
    };

    // One pass with exactly nres results, 1 <= nres <= N
    template <int N, typename Op, typename T, typename F>
    void ReduceMultiN (Long n, int nres, F const& f, T* result)
    {
        if constexpr (N > 1) {
            if (nres < N) {
                ReduceMultiN<N-1,Op>(n, nres, f, result);
                return;
            }
        }
        TypeMultiplier<ReduceMultiImpl, TypeArray<Op,N>>::eval(n, f, result);
    }

    // f with the data of vector m
    template <typename T, typename F>
    struct PerVectorKernel
    {
        F f;
        GpuArray<T const*,Reduce::detail::multi_max> p;
        AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
        T operator() (Long i, int m) const noexcept { return f(i,p[m][i]); }
    };
}
/// \endcond

/**
 * \brief Reduce with a separate result for each AlgVector
 *
 * Up to 8 vectors are reduced in one pass over the data. No MPI reduction is
 * done.
 *
 * \code
 *     // Dot products of x with the vectors in ys
 *     auto const* px = x.data();
 *     auto r = ReducePerVector<ReduceOpSum>(ys, [=] AMREX_GPU_DEVICE (Long i, Real yi)
 *                                           { return px[i]*yi; });
 * \endcode
 *
 * \tparam Op reduce operator, e.g. ReduceOpSum, ReduceOpMin or ReduceOpMax
 *
 * \param xs Vectors with the same partition.
 * \param f Callable with signature `T(Long i, T xi)`, where `xi` is element
 *          `i` of one of the vectors.
 * \return One result for each vector in \p xs, in their order.
 */
template <typename Op, typename T, typename Allocator, typename F>
Vector<T> ReducePerVector (Vector<AlgVector<T,Allocator> const*> const& xs, F const& f)
{
    auto const nxs = int(xs.size());
    Vector<T> r(nxs);
    constexpr int nmax = Reduce::detail::multi_max;
    for (int j = 0; j < nxs; j += nmax) {
        int const nres = std::min(nmax, nxs-j);
        detail::PerVectorKernel<T,F> kernel{f, {}};
        for (int m = 0; m < nres; ++m) {
            AMREX_ASSERT(xs[j+m]->numLocalRows() == xs[0]->numLocalRows());
            kernel.p[m] = xs[j+m]->data();
        }
        detail::ReduceMultiN<nmax,Op>(xs[j]->numLocalRows(), nres, kernel, r.data()+j);
    }
    return r;
}

/**
 * \brief Dot products of an AlgVector with several AlgVectors
 *
 * Up to 8 dot products are computed in one pass over the data, and there is
 * one MPI reduction for all of them.
 *
 * \param x First vector of each product.
 * \param ys Second vectors, with the same partition as \p x.
 * \param local Set true to skip the MPI reduction and return only this rank's
 *              contributions.
 * \return The dot product of \p x and each vector in \p ys, in their order.
 */
template <typename T, typename Allocator>
Vector<T> Dot (AlgVector<T,Allocator> const& x,
               Vector<AlgVector<T,Allocator> const*> const& ys, bool local = false)
{
    Vector<T> r;
    if (ys.size() == 1) {
        r.push_back(Dot(x, *ys[0], true));
    } else if (!ys.empty()) {
        AMREX_ASSERT(x.numLocalRows() == ys[0]->numLocalRows());
        auto const* px = x.data();
        r = ReducePerVector<ReduceOpSum>(ys, [=] AMREX_GPU_DEVICE (Long i, T yi) noexcept
                                         {
                                             return px[i] * yi;
                                         });
    }
    if (!local && !r.empty()) {
        ParallelAllReduce::Sum(r.data(), int(r.size()), ParallelContext::CommunicatorSub());
    }
    return r;
}

//! y = ax + y. For GPU builds this is asynchronous with respect to the host.
template <typename T, typename Allocator>
void Axpy (AlgVector<T,Allocator>& y, T a, AlgVector<T,Allocator> const& x)
{
    ForEach(y, x, [=] AMREX_GPU_DEVICE (T& yi, T const& xi) { yi += a*xi; });
}

/// \cond DOXYGEN_IGNORE
namespace detail {
    //! y += a[0]*x[0] + ... + a[n-1]*x[n-1] in one kernel for exactly n vectors, 1 <= n <= N
    template <int N, typename T, typename Allocator>
    void AxpyN (AlgVector<T,Allocator>& y, T const* a, AlgVector<T,Allocator> const* const* x,
                int n)
    {
        if constexpr (N > 1) {
            if (n < N) {
                AxpyN<N-1>(y, a, x, n);
                return;
            }
        }
        GpuArray<T,N> c;
        GpuArray<T const*,N> px;
        for (int m = 0; m < N; ++m) {
            AMREX_ASSERT(x[m]->numLocalRows() == y.numLocalRows());
            c[m] = a[m];
            px[m] = x[m]->data();
        }
        auto* AMREX_RESTRICT py = y.data();
        ParallelForOMP(y.numLocalRows(), [=] AMREX_GPU_DEVICE (Long i) noexcept
        {
            T r = py[i];
            for (int m = 0; m < N; ++m) { r += c[m]*px[m][i]; }
            py[i] = r;
        });
    }
}
/// \endcond

/**
 * \brief y += a[0]*x[0] + a[1]*x[1] + ..., with up to 8 vectors per kernel.
 *
 * The terms are added in this order. For GPU builds this is asynchronous with
 * respect to the host.
 *
 * \param y Vector updated in place. It must not be one of the vectors in \p x.
 * \param a Coefficients, one for each vector in \p x.
 * \param x Vectors with the same partition as \p y.
 */
template <typename T, typename Allocator>
void Axpy (AlgVector<T,Allocator>& y, Vector<T> const& a,
           Vector<AlgVector<T,Allocator> const*> const& x)
{
    AMREX_ASSERT(a.size() == x.size());
    auto const n = int(x.size());
    constexpr int nmax = 8;
    for (int j = 0; j < n; j += nmax) {
        detail::AxpyN<nmax>(y, a.data()+j, x.data()+j, std::min(nmax, n-j));
    }
}

//! y = x + a*y. For GPU builds this is asynchronous with respect to the host.
template <typename T, typename Allocator>
void Xpay (AlgVector<T,Allocator>& y, T a, AlgVector<T,Allocator> const& x)
{
    ForEach(y, x, [=] AMREX_GPU_DEVICE (T& yi, T const& xi) { yi = a*yi + xi; });
}

//! y = a*xa + b*xb. For GPU builds this is asynchronous with respect to the host.
template <typename T, typename Allocator>
void LinComb (AlgVector<T,Allocator>& y, T a, AlgVector<T,Allocator> const& xa,
              T b, AlgVector<T,Allocator> const& xb)
{
    ForEach(y, xa, xb, [=] AMREX_GPU_DEVICE (T& yi, T const& xai, T const& xbi) {
                           yi = a*xai + b*xbi;
                       });
}

}

#endif
