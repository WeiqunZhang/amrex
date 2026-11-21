// MLABecLaplacian, MLABecLapDrift and MLEBABecLap used for several solves
// with one MLMG, with the scalars, a, b or the drift changed in between. Only
// the setters of what changed are called. Each solve is repeated with a new
// operator and a new MLMG; the singular flag, the number of iterations and
// the solution must agree.

#include <AMReX.H>
#include <AMReX_MLABecLaplacian.H>
#include <AMReX_MLABecLapDrift.H>
#include <AMReX_MLMG.H>
#include <AMReX_ParmParse.H>
#ifdef AMREX_USE_EB
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_MLEBABecLap.H>
#endif

#include <cmath>
#include <memory>
#include <type_traits>

using namespace amrex;

namespace {

// The state of the operator in a solve
struct Step
{
    Real a, b, c;    // scalars
    int ia, ib, ic;  // fields (see fval) of a, b and the drift; ia < 0: a = 0
};

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real fval (int kind, int idim, RealVect const& x) noexcept
{
    constexpr Real tpi = Real(6.283185307179586476925);
    Real const w = AMREX_D_TERM(std::cos(tpi*x[0]), *std::cos(tpi*x[1]), *std::cos(tpi*x[2]));
    Real const xd = (idim >= 0) ? x[idim] : Real(0.0);
    switch (kind) {
    case 0: return std::exp( Real(3.0)*w);            // a or b
    case 1: return std::exp(-Real(3.0)*w);            // a or b, large where field 0 is small
    case 2: return w + Real(0.3)*std::sin(tpi*x[0]);  // right-hand side
    case 3: return xd - Real(0.5);                    // drift that leaves the domain
    default: return xd*(Real(1.0)-xd);                // drift with none through the boundary
    }
}

// idim < 0: cell centers; else the faces of direction idim
void fill (MultiFab& mf, Geometry const& geom, int idim, int kind)
{
    auto const dx = geom.CellSizeArray();
    for (MFIter mfi(mf); mfi.isValid(); ++mfi) {
        auto const& a = mf.array(mfi);
        ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            IntVect const iv(AMREX_D_DECL(i,j,k));
            RealVect x;
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                x[d] = (Real(iv[d]) + (d == idim ? Real(0.0) : Real(0.5))) * dx[d];
            }
            a(i,j,k) = fval(kind, idim, x);
        });
    }
}

// init(op) defines an operator and sets its boundary conditions. Returns the
// number of failed steps.
template <typename Op, typename Init>
int test (char const* name, Vector<Step> const& steps, Init const& init,
          Vector<Geometry> const& geom, Vector<BoxArray> const& grids,
          Vector<DistributionMapping> const& dmap,
          Vector<FabFactory<FArrayBox> const*> const& factory)
{
    constexpr bool has_drift = std::is_same_v<Op,MLABecLapDrift>;
    int const nlev = static_cast<int>(geom.size());
    Vector<MultiFab> rhs(nlev), sol(nlev), ref(nlev), acoef(nlev);
    Vector<Array<MultiFab,AMREX_SPACEDIM>> bcoef(nlev), ccoef(nlev);
    for (int lev = 0; lev < nlev; ++lev) {
        rhs[lev].define(grids[lev], dmap[lev], 1, 0, MFInfo(), *factory[lev]);
        sol[lev].define(grids[lev], dmap[lev], 1, 1, MFInfo(), *factory[lev]);
        ref[lev].define(grids[lev], dmap[lev], 1, 1, MFInfo(), *factory[lev]);
        acoef[lev].define(grids[lev], dmap[lev], 1, 0, MFInfo(), *factory[lev]);
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            auto const& ba = amrex::convert(grids[lev], IntVect::TheDimensionVector(idim));
            bcoef[lev][idim].define(ba, dmap[lev], 1, 0, MFInfo(), *factory[lev]);
            ccoef[lev][idim].define(ba, dmap[lev], 1, 0, MFInfo(), *factory[lev]);
        }
        fill(rhs[lev], geom[lev], -1, 2);
    }

    // Call the setters of what differs from prev (all of them without prev)
    auto set = [&] (Op& op, Step const& s, Step const* prev)
    {
        if (!prev || s.a != prev->a || s.b != prev->b || s.c != prev->c) {
            if constexpr (has_drift) {
                op.setScalars(s.a, s.b, s.c);
            } else {
                op.setScalars(s.a, s.b);
            }
        }
        for (int lev = 0; lev < nlev; ++lev) {
            // setScalars with a = 0 sets the a coefficients to 0
            if (!prev || s.ia != prev->ia || (prev->a == Real(0.0) && s.a != Real(0.0))) {
                if (s.ia < 0) {
                    op.setACoeffs(lev, Real(0.0));
                } else {
                    fill(acoef[lev], geom[lev], -1, s.ia);
                    op.setACoeffs(lev, acoef[lev]);
                }
            }
            if (!prev || s.ib != prev->ib) {
                for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                    fill(bcoef[lev][idim], geom[lev], idim, s.ib);
                }
                op.setBCoeffs(lev, GetArrOfConstPtrs(bcoef[lev]));
            }
            if constexpr (has_drift) {
                if (!prev || s.ic != prev->ic) {
                    for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
                        fill(ccoef[lev][idim], geom[lev], idim, s.ic);
                    }
                    op.setDriftCoeffs(lev, GetArrOfConstPtrs(ccoef[lev]));
                }
            }
        }
    };

    Real const tol_rel = (sizeof(Real) == 4) ? Real(1.e-4) : Real(1.e-10);
    auto solve = [&] (MLMG& mlmg, Vector<MultiFab>& s)
    {
        for (auto& mf : s) { mf.setVal(Real(0.0)); }
        mlmg.setVerbose(0);
        mlmg.solve(GetVecOfPtrs(s), GetVecOfConstPtrs(rhs), tol_rel, Real(0.0));
        return mlmg.getNumIters();
    };

    Op reused;
    init(reused);
    MLMG mlmg(reused);
    int nfail = 0;
    for (int i = 0; i < static_cast<int>(steps.size()); ++i) {
        set(reused, steps[i], (i > 0) ? &steps[i-1] : nullptr);
        int const iters = solve(mlmg, sol);

        Op fresh;
        init(fresh);
        set(fresh, steps[i], nullptr);
        MLMG mlmg_ref(fresh);
        int const iters_ref = solve(mlmg_ref, ref);

        Real diff = Real(0.0), nrm = Real(0.0);
        for (int lev = 0; lev < nlev; ++lev) {
            MultiFab::Subtract(ref[lev], sol[lev], 0, 0, 1, 0);
            diff = std::max(diff, ref[lev].norminf(0, 1, IntVect(0)));
            nrm = std::max(nrm, sol[lev].norminf(0, 1, IntVect(0)));
        }
        bool const sing = reused.isSingular(0);
        // A singular solve amplifies the round-off differences of GPU runs
        Real const tol_diff = (sing ? Real(1.e6) : Real(1.e3)) * tol_rel;
        bool const ok = (sing == fresh.isSingular(0)) && (iters == iters_ref)
            && (diff <= tol_diff*nrm);
        if (!ok) { ++nfail; }
        amrex::Print() << name << " step " << i << ": singular " << sing << " " << fresh.isSingular(0)
                       << ", iterations " << iters << " " << iters_ref
                       << ", difference " << diff/nrm << (ok ? "\n" : "  FAILED\n");
    }
    return nfail;
}

void main_main ()
{
    int n_cell = 32;
    int max_grid_size = 16;
    int max_level = 1;
    {
        ParmParse pp;
        pp.query("n_cell", n_cell);
        pp.query("max_grid_size", max_grid_size);
        pp.query("max_level", max_level);
    }
    int const nlev = max_level + 1;

    Vector<Geometry> geom(nlev);
    Vector<BoxArray> grids(nlev);
    Vector<DistributionMapping> dmap(nlev);
    RealBox const rb({AMREX_D_DECL(0.,0.,0.)}, {AMREX_D_DECL(1.,1.,1.)});
    Box domain(IntVect(0), IntVect(n_cell-1));
    for (int lev = 0; lev < nlev; ++lev) {
        geom[lev].define(domain, rb, CoordSys::cartesian, {AMREX_D_DECL(0,0,0)});
        // Level 1 is the central half of the domain
        grids[lev].define((lev == 0) ? domain : amrex::grow(domain, -(domain.length(0)/4)));
        grids[lev].maxSize(max_grid_size);
        dmap[lev].define(grids[lev]);
        domain.refine(2);
    }

    // All Neumann: the operator is singular without the a term or a drift
    // out of the domain
    Array<LinOpBCType,AMREX_SPACEDIM> bc;
    bc.fill(LinOpBCType::Neumann);
    auto set_bc = [&] (auto& op) {
        op.setDomainBC(bc, bc);
        for (int lev = 0; lev < nlev; ++lev) {
            op.setLevelBC(lev, static_cast<MultiFab const*>(nullptr));
        }
    };

    //                       a        b         c        ia ib ic
    Vector<Step> const abec{{Real(1.), Real(1.),  Real(0.), 0, 0, 0},
                            {Real(1.), Real(.01), Real(0.), 0, 0, 0},   // scalars
                            {Real(1.), Real(.01), Real(0.), 1, 0, 0},   // a
                            {Real(1.), Real(.01), Real(0.), 1, 1, 0},   // b
                            {Real(0.), Real(1.),  Real(0.), 1, 1, 0},   // no a term: singular
                            {Real(0.), Real(1.),  Real(0.), 1, 0, 0},   // b
                            {Real(1.), Real(.1),  Real(0.), 1, 0, 0},   // the a term again
                            {Real(3.), Real(.1),  Real(0.), 1, 0, 0},   // scalars
                            {Real(2.), Real(1.),  Real(0.), 0, 1, 0}};  // all
    // a = 0: singular unless the drift leaves the domain
    Vector<Step> const drift{{Real(1.), Real(1.), Real(.2), -1, 0, 3},
                             {Real(1.), Real(1.), Real(.2), -1, 0, 4},  // drift: singular now
                             {Real(1.), Real(.5), Real(.1), -1, 0, 4},  // scalars
                             {Real(1.), Real(.5), Real(.1), -1, 1, 4},  // b
                             {Real(1.), Real(.5), Real(.1), -1, 1, 3},  // drift: not singular
                             {Real(1.), Real(.5), Real(0.), -1, 1, 3},  // drift off
                             {Real(1.), Real(1.), Real(.2), -1, 1, 3}}; // drift on

    int nfail = 0;
    {
        Vector<std::unique_ptr<FabFactory<FArrayBox>>> factory(nlev);
        for (auto& f : factory) { f = std::make_unique<FArrayBoxFactory>(); }
        nfail += test<MLABecLaplacian>("MLABecLaplacian", abec, [&] (MLABecLaplacian& op) {
            op.define(geom, grids, dmap);
            set_bc(op);
        }, geom, grids, dmap, GetVecOfConstPtrs(factory));
        nfail += test<MLABecLapDrift>("MLABecLapDrift", drift, [&] (MLABecLapDrift& op) {
            op.define(geom, grids, dmap);
            set_bc(op);
        }, geom, grids, dmap, GetVecOfConstPtrs(factory));
    }
#ifdef AMREX_USE_EB
    {
        // The fluid is outside a sphere inside level 1
        EB2::SphereIF const sphere(Real(0.15), {AMREX_D_DECL(Real(0.5),Real(0.5),Real(0.5))}, false);
        EB2::Build(EB2::makeShop(sphere), geom.back(), max_level, max_level+20);
        Vector<std::unique_ptr<FabFactory<FArrayBox>>> factory(nlev);
        Vector<EBFArrayBoxFactory const*> ebfactory(nlev);
        for (int lev = 0; lev < nlev; ++lev) {
            auto f = makeEBFabFactory(geom[lev], grids[lev], dmap[lev], {2,2,2}, EBSupport::full);
            ebfactory[lev] = f.get();
            factory[lev] = std::move(f);
        }
        nfail += test<MLEBABecLap>("MLEBABecLap", abec, [&] (MLEBABecLap& op) {
            op.define(geom, grids, dmap, LPInfo(), ebfactory);
            set_bc(op);
        }, geom, grids, dmap, GetVecOfConstPtrs(factory));
    }
#endif
    AMREX_ALWAYS_ASSERT_WITH_MESSAGE(nfail == 0,
        "A reused operator and MLMG differ from a new operator and MLMG");
}

}

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    main_main();
    amrex::Finalize();
}
