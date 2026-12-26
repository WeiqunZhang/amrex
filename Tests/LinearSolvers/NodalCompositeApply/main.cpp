// Composite apply of MLNodeLaplacian on two AMR levels, i.e., with the
// coupling at the coarse/fine boundary (MLNodeLaplacian::reflux).
//
// For constant sigma and a linear function that does not vary normal to
// Neumann and periodic boundaries, the result must be zero at all nodes.  For
// variable sigma and a function that is not linear, it must not depend on how
// the fine level is divided into boxes, and it must be the same at nodes shared
// by boxes and at periodic images.  This is checked for several shapes of the
// fine level, refinement ratios, types of sigma and both coarsening
// strategies.  New FABs are filled with NaN to catch the use of nodes that
// have not been set.

#include <AMReX.H>
#include <AMReX_MLMG.H>
#include <AMReX_MLNodeLaplacian.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>

#include <array>
#include <cmath>
#include <limits>

using namespace amrex;

namespace {

enum struct Fine { middle, wall, lshape, full, periodic_l };
enum struct Sigma { constant, isotropic, mapped };

struct Case
{
    Fine fine = Fine::middle;
    Sigma sigma = Sigma::isotropic;
    int ratio = 2;
    bool rap = false;
    int neumann_dir = -1;
    int periodic_dir = -1;
};

BoxList fineBoxes (Box const& cdom, Fine fine)
{
    int const n = cdom.length(0);
    Box b = amrex::grow(cdom, -n/4);
    BoxList bl;
    if (fine == Fine::wall) { // touches x-lo and the high side of the last direction
        b.setSmall(0, cdom.smallEnd(0));
        b.setBig(AMREX_SPACEDIM-1, cdom.bigEnd(AMREX_SPACEDIM-1));
        bl.push_back(b);
    } else if (fine == Fine::lshape) {
        Box lower = b;
        lower.setBig(0, n/2-1);
        Box upper = b;
        upper.setSmall(0, n/2).setBig(1, n/2-1);
        bl.push_back(lower);
        bl.push_back(upper);
    } else if (fine == Fine::full) {
        bl.push_back(cdom);
    } else if (fine == Fine::periodic_l) { // the two parts touch across the y boundary only
        Box lower = b;
        lower.setSmall(1, cdom.smallEnd(1)).setBig(1, n/4-1);
        Box upper = b;
        upper.setSmall(1, 3*n/4).setBig(1, cdom.bigEnd(1)).setBig(0, n/2-1);
        bl.push_back(lower);
        bl.push_back(upper);
    } else {
        bl.push_back(b);
    }
    return bl;
}

// out = A(in) on both levels
Vector<MultiFab> apply (Case const& c, int n_cell, int crse_size, int fine_size, bool linear,
                        Real& scale, Real& mismatch)
{
    Array<int,AMREX_SPACEDIM> is_periodic{};
    Array<LinOpBCType,AMREX_SPACEDIM> bc;
    bc.fill(LinOpBCType::Dirichlet);
    if (c.neumann_dir >= 0) { bc[c.neumann_dir] = LinOpBCType::Neumann; }
    if (c.periodic_dir >= 0) {
        bc[c.periodic_dir] = LinOpBCType::Periodic;
        is_periodic[c.periodic_dir] = 1;
    }

    RealBox const rb(AMREX_D_DECL(0.,0.,0.), AMREX_D_DECL(1.,1.,1.));
    Box const cdom(IntVect(0), IntVect(n_cell-1));
    Vector<Geometry> geom{Geometry(cdom, rb, CoordSys::cartesian, is_periodic),
                          Geometry(amrex::refine(cdom,c.ratio), rb, CoordSys::cartesian, is_periodic)};
    BoxArray cba(cdom);
    cba.maxSize(crse_size);
    BoxArray fba(fineBoxes(cdom, c.fine));
    fba.refine(c.ratio).maxSize(fine_size);
    Vector<BoxArray> const grids{cba, fba};
    Vector<DistributionMapping> const dmap{DistributionMapping(cba), DistributionMapping(fba)};

    MLNodeLaplacian linop(geom, grids, dmap, LPInfo(), Vector<FabFactory<FArrayBox> const*>{},
                          (c.sigma == Sigma::constant) ? Real(1.3) : Real(0.0));
    linop.setDomainBC(bc, bc);
    linop.setCoarseningStrategy(c.rap ? MLNodeLaplacian::CoarseningStrategy::RAP
                                      : MLNodeLaplacian::CoarseningStrategy::Sigma);
    linop.setMapped(c.sigma == Sigma::mapped);

    scale = Real(0.);
    Vector<MultiFab> in(2), out(2);
    for (int lev = 0; lev < 2; ++lev) {
        auto const dx = geom[lev].CellSizeArray();
        if (c.sigma != Sigma::constant) {
            int const ncomp = (c.sigma == Sigma::mapped) ? AMREX_SPACEDIM : 1;
            MultiFab sigma(grids[lev], dmap[lev], ncomp, 1);
            auto const& sa = sigma.arrays();
            ParallelFor(sigma, IntVect(1), ncomp,
                        [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n)
            {
                amrex::ignore_unused(k);
                Real const v = linear ? Real(0.) : Real(0.3)
                    * std::sin(Real(3.)*(Real(i)+Real(0.5))*dx[0] + Real(n))
                    * std::cos(Real(2.)*(Real(j)+Real(0.5))*dx[1]);
                sa[b](i,j,k,n) = Real(1.3) + Real(0.4)*Real(n) + v;
            });
            Gpu::streamSynchronize();
            linop.setSigma(lev, sigma);
        }

        // The slope is zero in the Neumann and periodic directions.
        GpuArray<Real,AMREX_SPACEDIM> slope{AMREX_D_DECL(Real(0.7),Real(-1.1),Real(0.9))};
        if (c.neumann_dir >= 0) { slope[c.neumann_dir] = Real(0.); }
        if (c.periodic_dir >= 0) { slope[c.periodic_dir] = Real(0.); }
        BoxArray const& ndba = amrex::convert(grids[lev], IntVect(1));
        in[lev].define(ndba, dmap[lev], 1, 1);
        out[lev].define(ndba, dmap[lev], 1, 0);
        auto const& ia = in[lev].arrays();
        ParallelFor(in[lev], IntVect(1), [=] AMREX_GPU_DEVICE (int b, int i, int j, int k)
        {
            IntVect const iv(AMREX_D_DECL(i,j,k));
            Real s = Real(0.2);
            for (int d = 0; d < AMREX_SPACEDIM; ++d) { s += slope[d]*Real(iv[d])*dx[d]; }
            ia[b](i,j,k) = linear ? s : std::sin(Real(4.)*s);
        });
        Gpu::streamSynchronize();
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            scale = std::max(scale, Real(2.)/(dx[d]*dx[d]));
        }
    }

    MLMG mlmg(linop);
    mlmg.apply({out.data(), &out[1]}, {in.data(), &in[1]});

    // Difference between the copies of a node
    mismatch = Real(0.);
    for (int lev = 0; lev < 2; ++lev) {
        MultiFab d(out[lev].boxArray(), out[lev].DistributionMap(), 1, 0);
        MultiFab::Copy(d, out[lev], 0, 0, 1, 0);
        d.OverrideSync(geom[lev].periodicity());
        MultiFab::Subtract(d, out[lev], 0, 0, 1, 0);
        mismatch = std::max(mismatch, d.norminf()/scale);
    }
    return out;
}

char const* name (Fine f)
{
    constexpr std::array names{"middle", "wall", "L shape", "full", "periodic L"};
    return names[static_cast<int>(f)];
}

void test (Case const& c, int n_cell)
{
    Real const eps = std::numeric_limits<Real>::epsilon();
    Real scale;
    Real mismatch;

    auto const lin = apply(c, n_cell, n_cell/2, n_cell/2, true, scale, mismatch);
    Real const zero = std::max(lin[0].norminf(), lin[1].norminf()) / scale;

    auto const b = apply(c, n_cell, n_cell, 4*n_cell, false, scale, mismatch);
    auto const a = apply(c, n_cell, n_cell/2, n_cell/2, false, scale, mismatch);
    Real diff = Real(0.);
    Real amax = Real(0.);
    for (int lev = 0; lev < 2; ++lev) {
        MultiFab d(a[lev].boxArray(), a[lev].DistributionMap(), 1, 0);
        d.ParallelCopy(b[lev]);
        MultiFab::Subtract(d, a[lev], 0, 0, 1, 0);
        diff = std::max(diff, d.norminf()/scale);
        amax = std::max(amax, a[lev].norminf()/scale);
    }

    bool const pass = zero <= Real(50.)*eps && diff <= Real(50.)*eps && mismatch <= Real(50.)*eps
        && amax > Real(1.e-5);
    if (!pass) {
        amrex::Print() << "FAILED: fine level " << name(c.fine) << ", sigma "
                       << static_cast<int>(c.sigma) << ", ratio " << c.ratio << ", RAP " << c.rap
                       << ", Neumann direction " << c.neumann_dir << ", periodic direction "
                       << c.periodic_dir << ": linear " << zero << ", boxes " << diff
                       << ", copies " << mismatch << ", max " << amax << "\n";
        amrex::Abort("NodalCompositeApply test failed");
    }
}

}

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        int n_cell = 16;
        ParmParse pp;
        pp.query("n_cell", n_cell);

        bool const init_snan = amrex::InitSNaN();
        amrex::SetInitSNaN(true);

        int ntests = 0;
        for (auto sigma : {Sigma::constant, Sigma::isotropic, Sigma::mapped}) {
            for (int const strategy : {2, 4, 0}) { // ratio with sigma coarsening, 0: RAP
                bool const rap = strategy == 0;
                if (rap && sigma != Sigma::isotropic) { continue; } // not supported
#ifdef AMREX_USE_EB
                // Constant sigma always uses RAP, which needs a ratio of 2.
                if (sigma == Sigma::constant && strategy == 4) { continue; }
#endif
                int const ratio = rap ? 2 : strategy;
                int const last = AMREX_SPACEDIM-1;
                for (auto fine : {Fine::middle, Fine::wall, Fine::lshape, Fine::full}) {
                    Case c{.fine = fine, .sigma = sigma, .ratio = ratio, .rap = rap};
                    test(c, n_cell);
                    c.neumann_dir = 0;
                    test(c, n_cell);
                    c.neumann_dir = last;
                    test(c, n_cell);
                    ntests += 3;
                }
                test({.fine = Fine::periodic_l, .sigma = sigma, .ratio = ratio, .rap = rap,
                      .periodic_dir = 1}, n_cell);
                ++ntests;
            }
        }
        amrex::SetInitSNaN(init_snan);
        amrex::Print() << "NodalCompositeApply: " << ntests << " cases PASSED\n";
    }
    amrex::Finalize();
}
