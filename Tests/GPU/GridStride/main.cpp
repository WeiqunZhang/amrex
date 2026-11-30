// Grid-stride loops over 1D ranges: ParallelForRNG, ReduceOps::eval, Reduce::AnyOf.
// Prints results (for before/after comparison) and timings.  Each kernel's user
// lambda lives in its own named function so ptxas register counts can be matched.
#include <AMReX.H>
#include <AMReX_Gpu.H>
#include <AMReX_Print.H>
#include <AMReX_Random.H>
#include <AMReX_Reduce.H>
#include <AMReX_GpuContainers.H>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iomanip>
#include <string>
#include <vector>

using namespace amrex;

namespace {

std::uint64_t hash_device (Real const* p, Long n)
{
    std::vector<Real> h(n);
    Gpu::dtoh_memcpy(h.data(), p, n*sizeof(Real));
    std::uint64_t r = 1469598103934665603ULL;
    auto const* b = reinterpret_cast<unsigned char const*>(h.data());
    for (std::size_t i = 0; i < std::size_t(n)*sizeof(Real); ++i) {
        r ^= b[i];
        r *= 1099511628211ULL;
    }
    return r;
}

// ---- ParallelForRNG over a 1D range ----

void case_rng_uniform (Long n, Real* pv)
{
    ParallelForRNG(n, [=] AMREX_GPU_DEVICE (Long i, RandomEngine const& engine) {
        pv[i] = Random(engine);
    });
}

void case_rng_normal (Long n, Real* pv)
{
    ParallelForRNG(n, [=] AMREX_GPU_DEVICE (Long i, RandomEngine const& engine) {
        pv[i] = RandomNormal(Real(1.0), Real(2.0), engine);
    });
}

void case_rng_poisson (Long n, Real* pv)
{
    ParallelForRNG(n, [=] AMREX_GPU_DEVICE (Long i, RandomEngine const& engine) {
        pv[i] = Real(RandomPoisson(Real(5.0), engine));
    });
}

void case_rng_gamma (Long n, Real* pv)
{
    ParallelForRNG(n, [=] AMREX_GPU_DEVICE (Long i, RandomEngine const& engine) {
        pv[i] = RandomGamma(Real(2.5), Real(1.5), engine);
    });
}

void case_rng_int (Long n, Real* pv)
{
    ParallelForRNG(n, [=] AMREX_GPU_DEVICE (Long i, RandomEngine const& engine) {
        pv[i] = Real(Random_int(1000, engine));
    });
}

void case_rng_mixed (Long n, Real* pv)
{
    ParallelForRNG(n, [=] AMREX_GPU_DEVICE (Long i, RandomEngine const& engine) {
        Real x = Random(engine);
        Real y = Random(engine);
        Real z = Random(engine);
        Real ux = RandomNormal(Real(0.0), Real(1.0), engine);
        Real uy = RandomNormal(Real(0.0), Real(1.0), engine);
        Real uz = RandomNormal(Real(0.0), Real(1.0), engine);
        Real w = std::sqrt(Real(1.0) + ux*ux + uy*uy + uz*uz);
        pv[i] = (x + Real(2.0)*y + Real(3.0)*z) * w + std::exp(-ux*uy) * std::sin(uz);
    });
}

void case_rng_int_index (int n, Real* pv)
{
    ParallelForRNG(n, [=] AMREX_GPU_DEVICE (int i, RandomEngine const& engine) {
        pv[i] = Random(engine);
    });
}

// ---- reductions over a 1D range ----

Real case_red_sum_ptr (Long n, Real const* pv) { return Reduce::Sum(n, pv); }
Real case_red_min_ptr (Long n, Real const* pv) { return Reduce::Min(n, pv); }
Real case_red_max_ptr (Long n, Real const* pv) { return Reduce::Max(n, pv); }

Real case_red_minmax_ptr (Long n, Real const* pv)
{
    auto mm = Reduce::MinMax(n, pv);
    return mm.first + Real(2.0)*mm.second;
}

Real case_red_sum_sq (Long n, Real const* pv)
{
    return Reduce::Sum<Real>(n, [=] AMREX_GPU_DEVICE (Long i) -> Real { return pv[i]*pv[i]; });
}

Real case_red_sum_heavy (Long n, Real const* pv)
{
    return Reduce::Sum<Real>(n, [=] AMREX_GPU_DEVICE (Long i) -> Real {
        return std::sqrt(pv[i]+Real(1.0))*std::exp(-pv[i]) + std::sin(pv[i]);
    });
}

Real case_red_sum_int_index (int n, Real const* pv)
{
    return Reduce::Sum<Real>(n, [=] AMREX_GPU_DEVICE (int i) -> Real { return pv[i]; });
}

Real case_redops_sum_min_max (Long n, Real const* pv)
{
    ReduceOps<ReduceOpSum, ReduceOpMin, ReduceOpMax> reduce_op;
    ReduceData<Real, Real, Real> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;
    reduce_op.eval(n, reduce_data, [=] AMREX_GPU_DEVICE (Long i) -> ReduceTuple {
        return {pv[i], pv[i], pv[i]};
    });
    auto hv = reduce_data.value(reduce_op);
    return amrex::get<0>(hv) + Real(2.0)*amrex::get<1>(hv) + Real(3.0)*amrex::get<2>(hv);
}

Real case_redops_count (Long n, Real const* pv)
{
    ReduceOps<ReduceOpSum> reduce_op;
    ReduceData<Long> reduce_data(reduce_op);
    using ReduceTuple = typename decltype(reduce_data)::Type;
    reduce_op.eval(n, reduce_data, [=] AMREX_GPU_DEVICE (Long i) -> ReduceTuple {
        return {pv[i] > Real(0.5) ? Long(1) : Long(0)};
    });
    return Real(amrex::get<0>(reduce_data.value(reduce_op)));
}

Real case_anyof_none (Long n, Real const* pv)
{
    bool r = Reduce::AnyOf(n, pv, [=] AMREX_GPU_DEVICE (Real x) -> bool { return x > Real(10.0); });
    return r ? Real(1.0) : Real(0.0);
}

Real case_anyof_last (Long n, Real const* pv)
{
    bool r = Reduce::AnyOf(n, pv, [=] AMREX_GPU_DEVICE (Real x) -> bool { return x < Real(0.0); });
    return r ? Real(1.0) : Real(0.0);
}

double time_it (int nrep, std::function<void()> const& f)
{
    f(); // warm up
    Gpu::streamSynchronize();
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < nrep; ++i) { f(); }
    Gpu::streamSynchronize();
    auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double,std::milli>(t1-t0).count() / nrep;
}

void bench (std::string const& name, std::function<void()> const& f)
{
    std::vector<double> t;
    for (int io = 0; io < 5; ++io) { t.push_back(time_it(20, f)); }
    std::sort(t.begin(), t.end());
    amrex::Print() << std::setprecision(4) << "BENCH " << name << " best " << t.front()
                   << " median " << t[t.size()/2] << " ms\n";
}

}

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        const Long nmax = (Long(1) << 24) + 3;
        const Long nthreads = Long(Gpu::Device::maxBlocksPerLaunch())*AMREX_GPU_MAX_THREADS;
        Gpu::DeviceVector<Real> v(nmax, Real(0.0));
        Real* pv = v.data();

        // ---- RNG ----
        {
            const Long nrng = (Long(1) << 22) + 3;
            struct Case { std::string name; std::function<void(Long)> f; };
            std::vector<Case> cases;
            cases.push_back({"rng_uniform", [&] (Long n) { case_rng_uniform(n, pv); }});
            cases.push_back({"rng_normal", [&] (Long n) { case_rng_normal(n, pv); }});
            cases.push_back({"rng_poisson", [&] (Long n) { case_rng_poisson(n, pv); }});
            cases.push_back({"rng_gamma", [&] (Long n) { case_rng_gamma(n, pv); }});
            cases.push_back({"rng_int", [&] (Long n) { case_rng_int(n, pv); }});
            cases.push_back({"rng_mixed", [&] (Long n) { case_rng_mixed(n, pv); }});
            cases.push_back({"rng_int_index", [&] (Long n) { case_rng_int_index(int(n), pv); }});
            std::vector<Long> sizes{nrng, 1, 10, 257, nthreads-1, nthreads, nthreads+1};
            for (auto const& c : cases) {
                for (Long n : sizes) {
                    amrex::ResetRandomSeed(42, 42);
                    c.f(n);
                    auto h1 = hash_device(pv, n);
                    c.f(n);
                    auto h2 = hash_device(pv, n);
                    amrex::Print() << "RESULT " << c.name << " n " << n << " " << std::hex << h1
                                   << " " << h2 << std::dec << "\n";
                }
            }
            for (auto const& c : cases) {
                bench(c.name, [&] { c.f(nrng); });
            }
        }

        // ---- reductions ----
        ParallelFor(nmax, [=] AMREX_GPU_DEVICE (Long i) {
            pv[i] = Real((std::uint64_t(i) * 2654435761ULL) % 1000003ULL) / Real(1000003.0);
        });
        Gpu::streamSynchronize();
        {
            struct Case { std::string name; std::function<Real(Long)> f; };
            std::vector<Case> cases;
            cases.push_back({"red_sum_ptr", [&] (Long n) { return case_red_sum_ptr(n, pv); }});
            cases.push_back({"red_min_ptr", [&] (Long n) { return case_red_min_ptr(n, pv); }});
            cases.push_back({"red_max_ptr", [&] (Long n) { return case_red_max_ptr(n, pv); }});
            cases.push_back({"red_minmax_ptr", [&] (Long n) { return case_red_minmax_ptr(n, pv); }});
            cases.push_back({"red_sum_sq", [&] (Long n) { return case_red_sum_sq(n, pv); }});
            cases.push_back({"red_sum_heavy", [&] (Long n) { return case_red_sum_heavy(n, pv); }});
            cases.push_back({"red_sum_int_index", [&] (Long n) { return case_red_sum_int_index(int(n), pv); }});
            cases.push_back({"redops_sum_min_max", [&] (Long n) { return case_redops_sum_min_max(n, pv); }});
            cases.push_back({"redops_count", [&] (Long n) { return case_redops_count(n, pv); }});
            cases.push_back({"anyof_none", [&] (Long n) { return case_anyof_none(n, pv); }});
            cases.push_back({"anyof_last", [&] (Long n) { return case_anyof_last(n, pv); }});

            std::vector<Long> sizes{nmax, 1, 10, 257, 1023, 1024, 1025, (Long(1) << 20) + 3,
                                    nthreads-1, nthreads, nthreads+1};
            for (auto const& c : cases) {
                for (Long n : sizes) {
                    amrex::Print() << std::setprecision(17) << "RESULT " << c.name << " n " << n
                                   << " " << c.f(n) << "\n";
                }
            }
            // one negative element at the very end, so AnyOf has to find it
            Gpu::DeviceScalar<Real> neg(Real(-1.0));
            Gpu::dtod_memcpy(pv+nmax-1, neg.dataPtr(), sizeof(Real));
            amrex::Print() << "RESULT anyof_last_found " << case_anyof_last(nmax, pv)
                           << " " << case_anyof_last(nmax-1, pv) << "\n";

            for (Long n : {nmax, (Long(1) << 20) + 3}) {
                for (auto const& c : cases) {
                    bench(c.name + "_n" + std::to_string(n), [&] { amrex::ignore_unused(c.f(n)); });
                }
            }
        }
    }
    amrex::Finalize();
}
