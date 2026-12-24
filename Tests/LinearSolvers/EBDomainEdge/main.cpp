// MLEBABecLap with a Dirichlet EB that crosses domain edges and corners.
//
// The solution is linear, so it must be exact, except in 3D next to corners, where
// the EB may cover all the faces from which the boundary values are extrapolated.
// The EB stencil uses ghost cells outside two or three domain faces.  Neither they
// nor the boundary values there have to be set by the user, so both are set to a
// huge number here.

#include <AMReX.H>
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_MLEBABecLap.H>
#include <AMReX_MLMG.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>

using namespace amrex;

namespace {

struct Linear
{
    Real c0;
    RealVect c;
    [[nodiscard]] AMREX_GPU_HOST_DEVICE Real operator() (RealVect const& x) const noexcept {
        return c0 + c.dotProduct(x);
    }
};

struct Params
{
    int n_cell = (AMREX_SPACEDIM == 2) ? 32 : 16;
    int max_grid_size = (AMREX_SPACEDIM == 2) ? 16 : 8;
    int verbose = 0;
    Real reltol = std::is_same_v<Real,double> ? Real(1.e-12) : Real(1.e-5);
    Real tol = std::is_same_v<Real,double> ? Real(1.e-9) : Real(2.e-3);
    MultigridType mg_type = MultigridType::geometric;
    int nfailed = 0;
    int ntests = 0;
};

}

// Max errors of the solution and of the EB flux. Homogeneous Neumann BC is used
// in the directions in which the solution does not vary.
std::pair<Real,Real>
solve (Geometry const& geom, BoxArray const& ba, DistributionMapping const& dm,
       EBFArrayBoxFactory const& factory, Linear const& exact, Params const& params)
{
    auto const dx = geom.CellSizeArray();
    auto const problo = geom.ProbLoArray();
    auto const probhi = geom.ProbHiArray();
    Box const domain = geom.Domain();

    MultiFab phi(ba, dm, 1, 1, MFInfo(), factory);
    MultiFab rhs(ba, dm, 1, 0, MFInfo(), factory);
    MultiFab phieb(ba, dm, 1, 0, MFInfo(), factory);
    MultiFab bcval(ba, dm, 1, 1, MFInfo(), factory);
    Real const unset = std::is_same_v<Real,double> ? Real(1.e30) : Real(1.e15);
    phi.setVal(unset);
    phi.setVal(Real(0.0), 0, 1, 0);
    phieb.setVal(Real(0.0));

    auto const& flags = factory.getMultiEBCellFlagFab();
    auto const& bcent = factory.getBndryCent();

    for (MFIter mfi(phi); mfi.isValid(); ++mfi) {
        auto const& r = rhs.array(mfi);
        auto const& bv = bcval.array(mfi);
        auto const& pe = phieb.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            amrex::ignore_unused(k);
            r(i,j,k) = exact(RealVect(AMREX_D_DECL(problo[0]+(Real(i)+Real(0.5))*dx[0],
                                                   problo[1]+(Real(j)+Real(0.5))*dx[1],
                                                   problo[2]+(Real(k)+Real(0.5))*dx[2])));
        });
        // Values on the domain faces, stored in the ghost cells
        ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            IntVect const iv(AMREX_D_DECL(i,j,k));
            RealVect x;
            int nout = 0;
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                x[d] = amrex::Clamp(problo[d]+(Real(iv[d])+Real(0.5))*dx[d], problo[d], probhi[d]);
                if (iv[d] < domain.smallEnd(d) || iv[d] > domain.bigEnd(d)) { ++nout; }
            }
            bv(i,j,k) = (nout > 1) ? unset : exact(x);
        });
        if (flags[mfi].getType(mfi.validbox()) == FabType::singlevalued) {
            auto const& flag = flags.const_array(mfi);
            auto const& bc = bcent.const_array(mfi);
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (flag(i,j,k).isSingleValued()) {
                    IntVect const iv(AMREX_D_DECL(i,j,k));
                    RealVect x;
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                        x[d] = problo[d] + (Real(iv[d])+Real(0.5)+bc(i,j,k,d))*dx[d];
                    }
                    pe(i,j,k) = exact(x);
                }
            });
        }
    }

    // phi - del dot (b grad phi) = phi
    Real const bcoef = Real(0.8);
    MLEBABecLap op({geom}, {ba}, {dm}, LPInfo(), {&factory});
    op.setMaxOrder(2);
    Array<LinOpBCType,AMREX_SPACEDIM> bctype;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        bctype[d] = (exact.c[d] == Real(0.0)) ? LinOpBCType::Neumann : LinOpBCType::Dirichlet;
    }
    op.setDomainBC(bctype, bctype);
    op.setLevelBC(0, &bcval);
    op.setScalars(1.0, 1.0);
    op.setACoeffs(0, 1.0);
    op.setBCoeffs(0, bcoef);
    op.setEBDirichlet(0, phieb, bcoef);

    MLMG mlmg(op);
    mlmg.setVerbose(params.verbose-1);
    mlmg.setMaxIter(100);
    mlmg.setThrowException(true);
    mlmg.setMultigridType(params.mg_type);
    MultiFab ebflux(ba, dm, 1, 0, MFInfo(), factory);
    try {
        mlmg.solve({&phi}, {&rhs}, params.reltol, Real(0.0));
        mlmg.getEBFluxes({&ebflux});
    } catch (MLMG::error const&) {
        return {unset, unset};
    }

    auto const& bnorm = factory.getBndryNormal();
    ReduceOps<ReduceOpMax,ReduceOpMax> reduce_op;
    ReduceData<Real,Real> reduce_data(reduce_op);
    for (MFIter mfi(phi); mfi.isValid(); ++mfi) {
        auto const fabtype = flags[mfi].getType(mfi.validbox());
        if (fabtype == FabType::covered) { continue; }
        auto const& p = phi.const_array(mfi);
        auto const& r = rhs.const_array(mfi); // the exact solution
        auto const& f = ebflux.const_array(mfi);
        auto const& flag = flags.const_array(mfi);
        auto const& bn = (fabtype == FabType::singlevalued) ? bnorm.const_array(mfi)
                                                            : Array4<Real const>{};
        reduce_op.eval(mfi.validbox(), reduce_data,
        [=] AMREX_GPU_DEVICE (int i, int j, int k) -> GpuTuple<Real,Real>
        {
            if (flag(i,j,k).isCovered()) { return {Real(0.0), Real(0.0)}; }
            Real fe = Real(0.0);
            if (flag(i,j,k).isSingleValued()) {
                // The EB flux is -b dphi/dn, with n pointing out of the fluid
                fe = f(i,j,k);
                for (int d = 0; d < AMREX_SPACEDIM; ++d) { fe += bcoef*exact.c[d]*bn(i,j,k,d); }
            }
            return {std::abs(p(i,j,k)-r(i,j,k)), std::abs(fe)};
        });
    }
    auto const err = reduce_data.value(reduce_op);
    Real e = amrex::get<0>(err);
    Real ef = amrex::get<1>(err);
    if (phi.contains_nan(0, 1, 0)) { e = unset; }
    ParallelDescriptor::ReduceRealMax({e, ef});
    return {e, ef*geom.CellSize(0)};
}

namespace {

template <typename IF>
void test (IF const& shape, std::string const& name, Geometry const& geom, BoxArray const& ba,
           DistributionMapping const& dm, Real tol, Params& params)
{
    EB2::Build(EB2::makeShop(shape), geom, 0, 0);
    auto factory = makeEBFabFactory(geom, ba, dm, {2,2,2}, EBSupport::full);
    // The direction with homogeneous Neumann BC, or -1 for none
    for (int neumann = -1; neumann < AMREX_SPACEDIM; ++neumann) {
        Linear exact{.c0 = Real(1.0), .c = RealVect(AMREX_D_DECL(Real(0.7),Real(0.5),Real(-0.6)))};
        if (neumann >= 0) { exact.c[neumann] = Real(0.0); }
        auto const err = solve(geom, ba, dm, *factory, exact, params);
        bool const ok = (err.first <= tol) && (err.second <= tol);
        ++params.ntests;
        if (!ok) { ++params.nfailed; }
        if (params.verbose || !ok) {
            amrex::Print() << name << ", Neumann direction " << neumann << ": error " << err.first
                           << ", EB flux error * dx " << err.second << (ok ? "\n" : "  FAILED\n");
        }
    }
}

}

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        Params params;
        {
            ParmParse pp;
            pp.query("n_cell", params.n_cell);
            pp.query("max_grid_size", params.max_grid_size);
            pp.query("verbose", params.verbose);
            pp.query("reltol", params.reltol);
            pp.query("tol", params.tol);
            std::string mg = "geometric";
            pp.query("mg", mg);
            if (mg == "algebraic") { params.mg_type = MultigridType::algebraic; }
        }

        Box const domain(IntVect(0), IntVect(params.n_cell-1));
        BoxArray ba(domain);
        ba.maxSize(params.max_grid_size);
        DistributionMapping const dm(ba);
        // Cells are not cubic
        RealBox const rb({AMREX_D_DECL(0.0,0.0,0.0)}, {AMREX_D_DECL(1.0,1.2,0.9)});
        Geometry const geom(domain, rb, CoordSys::cartesian, {AMREX_D_DECL(0,0,0)});

        // A sphere next to each corner of the domain; its surface is in the corner cell
        for (int corner = 0; corner < (1 << AMREX_SPACEDIM); ++corner) {
            for (RealVect u : {RealVect(AMREX_D_DECL(1.0,1.0,1.0)),
                               RealVect(AMREX_D_DECL(0.4,1.0,0.6))}) {
                Real const radius = Real(0.31);
                u *= (radius + Real(0.7)*geom.CellSize(0)) / u.vectorLength();
                Array<Real,AMREX_SPACEDIM> center;
                for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                    center[d] = (corner & (1 << d)) ? rb.hi(d)-u[d] : rb.lo(d)+u[d];
                }
                test(EB2::SphereIF(radius, center, false), "sphere at corner " + std::to_string(corner),
                     geom, ba, dm, (AMREX_SPACEDIM == 2) ? params.tol : Real(0.1), params);
            }
        }

#if (AMREX_SPACEDIM == 3)
        // A plane across the four edges of the domain in each direction
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            for (int m : {0,3,5,6}) {
                Array<Real,3> n{};
                n[idim] = (m & 1) ? Real(1.0) : Real(-1.0);
                n[(idim+1)%3] = (m & 2) ? Real(0.25) : Real(-0.25);
                n[(idim+2)%3] = (m & 4) ? Real(0.13) : Real(-0.13);
                Array<Real,3> p{};
                for (int d = 0; d < AMREX_SPACEDIM; ++d) { p[d] = Real(0.505)*rb.length(d); }
                test(EB2::PlaneIF(p, n, true),
                     "plane " + std::to_string(m) + " across edges in direction " + std::to_string(idim),
                     geom, ba, dm, params.tol, params);
            }
        }
#endif

        amrex::Print() << params.nfailed << " of " << params.ntests << " cases failed\n";
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(params.nfailed == 0, "EBDomainEdge test failed");
    }
    amrex::Finalize();
}
