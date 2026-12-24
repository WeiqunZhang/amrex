// MLEBABecLap with inhomogeneous Neumann and Robin BCs on a domain face that is
// cut by the EB.
//
// The solution is linear, so the discretization is exact, and the errors of the
// solution and of the EB flux must be round-off.  A sphere (a circle in 2D) cuts
// the face under test and no other face; the other faces are Dirichlet.  All
// domain faces, and Dirichlet and inhomogeneous Neumann on the EB are tested.
// The center of the sphere is inside or outside the domain, so that the EB
// Dirichlet stencil does and does not use the ghost cells of the face.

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

// Errors of the solution and of the EB flux
std::pair<Real,Real>
solve (Geometry const& geom, BoxArray const& ba, DistributionMapping const& dm,
       EBFArrayBoxFactory const& factory, Linear const& exact, Orientation const face, LinOpBCType bctype, bool eb_dirichlet,
       MultigridType mg_type, Real reltol)
{
    auto const dx = geom.CellSizeArray();
    auto const problo = geom.ProbLoArray();
    auto const probhi = geom.ProbHiArray();
    int const idim = face.coordDir();
    Real const outward = face.isLow() ? Real(-1.0) : Real(1.0);

    MultiFab phi(ba, dm, 1, 1, MFInfo(), factory);
    MultiFab rhs(ba, dm, 1, 0, MFInfo(), factory);
    MultiFab phieb(ba, dm, 1, 0, MFInfo(), factory);
    MultiFab dphidn(ba, dm, 1, 0, MFInfo(), factory);
    MultiFab bcval(ba, dm, 1, 1, MFInfo(), factory);
    MultiFab robin_a(ba, dm, 1, 1, MFInfo(), factory);
    MultiFab robin_b(ba, dm, 1, 1, MFInfo(), factory);
    MultiFab robin_f(ba, dm, 1, 1, MFInfo(), factory);
    phi.setVal(0.0);
    phieb.setVal(0.0);
    dphidn.setVal(0.0);
    Real const bcoef = Real(0.8);
    Real const ra = Real(2.0);
    Real const rb = Real(0.5);
    robin_a.setVal(ra);
    robin_b.setVal(rb);

    auto const& flags = factory.getMultiEBCellFlagFab();
    auto const& bcent = factory.getBndryCent();
    auto const area = factory.getAreaFrac();
    Box const& domain = geom.Domain();

    for (MFIter mfi(phi); mfi.isValid(); ++mfi) {
        auto const& r = rhs.array(mfi);
        auto const& bv = bcval.array(mfi);
        auto const& f = robin_f.array(mfi);
        auto const& pe = phieb.array(mfi);
        auto const& dpdn = dphidn.array(mfi);
        ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            amrex::ignore_unused(k);
            r(i,j,k) = exact(RealVect(AMREX_D_DECL(problo[0]+(i+Real(0.5))*dx[0],
                                                   problo[1]+(j+Real(0.5))*dx[1],
                                                   problo[2]+(k+Real(0.5))*dx[2])));
        });
        // Values on the domain faces, stored in the ghost cells
        ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
        {
            IntVect const iv(AMREX_D_DECL(i,j,k));
            RealVect x;
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                x[d] = amrex::Clamp(problo[d]+(iv[d]+Real(0.5))*dx[d], problo[d], probhi[d]);
            }
            bv(i,j,k) = exact(x);
            f(i,j,k) = ra*exact(x) + rb*outward*exact.c[idim];
            bool const at_face = (outward < 0) ? (iv[idim] < domain.smallEnd(idim))
                                               : (iv[idim] > domain.bigEnd(idim));
            if (at_face && bctype == LinOpBCType::inhomogNeumann) { bv(i,j,k) = exact.c[idim]; }
        });
        if (flags[mfi].getType(mfi.validbox()) == FabType::singlevalued) {
            auto const& flag = flags.const_array(mfi);
            auto const& bc = bcent.const_array(mfi);
            AMREX_D_TERM(auto const& apx = area[0]->const_array(mfi);,
                         auto const& apy = area[1]->const_array(mfi);,
                         auto const& apz = area[2]->const_array(mfi););
            ParallelFor(mfi.validbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k)
            {
                if (flag(i,j,k).isSingleValued()) {
                    IntVect const iv(AMREX_D_DECL(i,j,k));
                    RealVect x;
                    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                        x[d] = problo[d] + (iv[d]+Real(0.5)+bc(i,j,k,d))*dx[d];
                    }
                    pe(i,j,k) = exact(x);
                    // unit normal out of the fluid, in physical space
                    RealVect n(AMREX_D_DECL((apx(i,j,k)-apx(i+1,j,k))/dx[0],
                                            (apy(i,j,k)-apy(i,j+1,k))/dx[1],
                                            (apz(i,j,k)-apz(i,j,k+1))/dx[2]));
                    dpdn(i,j,k) = exact.c.dotProduct(n) / n.vectorLength();
                }
            });
        }
    }

    // phi - del dot (b grad phi) = phi
    MLEBABecLap op({geom}, {ba}, {dm}, LPInfo(), {&factory});
    op.setMaxOrder(2);
    Array<LinOpBCType,AMREX_SPACEDIM> lobc;
    Array<LinOpBCType,AMREX_SPACEDIM> hibc;
    lobc.fill(LinOpBCType::Dirichlet);
    hibc.fill(LinOpBCType::Dirichlet);
    (face.isLow() ? lobc : hibc)[idim] = bctype;
    op.setDomainBC(lobc, hibc);
    if (bctype == LinOpBCType::Robin) {
        op.setLevelBC(0, &bcval, &robin_a, &robin_b, &robin_f);
    } else {
        op.setLevelBC(0, &bcval);
    }
    op.setScalars(1.0, 1.0);
    op.setACoeffs(0, 1.0);
    op.setBCoeffs(0, bcoef);
    if (eb_dirichlet) {
        op.setEBDirichlet(0, phieb, bcoef);
    } else {
        op.setEBNeumann(0, dphidn, bcoef);
    }

    MLMG mlmg(op);
    mlmg.setVerbose(0);
    mlmg.setMaxIter(200);
    mlmg.setMultigridType(mg_type);
    mlmg.solve({&phi}, {&rhs}, reltol, 0.0);

    MultiFab ebflux(ba, dm, 1, 0, MFInfo(), factory);
    mlmg.getEBFluxes({&ebflux});

    // The EB flux is -b dphi/dn
    auto const& dma = dphidn.const_arrays();
    auto const& pma = phi.const_arrays();
    auto const& rma = rhs.const_arrays(); // the exact solution
    auto const& fma = ebflux.const_arrays();
    auto const& flma = flags.const_arrays();
    auto r = ParReduce(TypeList<ReduceOpMax,ReduceOpMax>{}, TypeList<Real,Real>{}, phi, IntVect(0),
                       [=] AMREX_GPU_DEVICE (int b, int i, int j, int k)
                           -> GpuTuple<Real,Real>
                       {
                           auto const& flag = flma[b](i,j,k);
                           Real e = flag.isCovered() ? Real(0.0)
                               : std::abs(pma[b](i,j,k) - rma[b](i,j,k));
                           Real ef = flag.isSingleValued()
                               ? std::abs(fma[b](i,j,k) + bcoef*dma[b](i,j,k)) : Real(0.0);
                           return {e, ef};
                       });
    Real e = amrex::get<0>(r);
    Real ef = amrex::get<1>(r);
    ParallelDescriptor::ReduceRealMax({e, ef});
    return {e, ef};
}

}

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        int n_cell = (AMREX_SPACEDIM == 2) ? 32 : 16;
        int max_grid_size = (AMREX_SPACEDIM == 2) ? 16 : 8;
        std::string mg = "geometric";
        int verbose = 0;
        Real reltol = std::is_same_v<Real,double> ? Real(1.e-12) : Real(1.e-5);
        Real tol = std::is_same_v<Real,double> ? Real(1.e-9) : Real(1.e-3);
        {
            ParmParse pp;
            pp.query("n_cell", n_cell);
            pp.query("max_grid_size", max_grid_size);
            pp.query("mg", mg);
            pp.query("verbose", verbose);
            pp.query("reltol", reltol);
            pp.query("tol", tol);
        }
        MultigridType const mg_type = (mg == "algebraic") ? MultigridType::algebraic
                                                          : MultigridType::geometric;

        Box const domain(IntVect(0), IntVect(n_cell-1));
        BoxArray ba(domain);
        ba.maxSize(max_grid_size);
        DistributionMapping const dm(ba);
        // Cells are not cubic
        RealBox const rb({AMREX_D_DECL(0.0,0.0,0.0)}, {AMREX_D_DECL(1.0,1.2,0.9)});
        Geometry const geom(domain, rb, CoordSys::cartesian, {AMREX_D_DECL(0,0,0)});

        Linear const exact{.c0 = Real(1.0), .c = RealVect(AMREX_D_DECL(Real(0.7),Real(0.5),Real(0.3)))};

        int nfailed = 0;
        for (OrientationIter oit; oit.isValid(); ++oit) {
            Orientation const face = oit();
            int const idim = face.coordDir();
        for (Real offset : {Real(0.1), Real(-0.1)}) { // positive: center inside the domain
            Array<Real,AMREX_SPACEDIM> center;
            for (int d = 0; d < AMREX_SPACEDIM; ++d) { center[d] = Real(0.4837)*rb.length(d); }
            center[idim] = face.isLow() ? rb.lo(idim) + offset : rb.hi(idim) - offset;
            EB2::SphereIF sphere(Real(0.283), center, false);
            EB2::Build(EB2::makeShop(sphere), geom, 0, 0);
            auto factory = makeEBFabFactory(geom, ba, dm, {2,2,2}, EBSupport::full);
        for (bool eb_dirichlet : {false, true}) {
        for (auto bctype : {LinOpBCType::Dirichlet, LinOpBCType::inhomogNeumann, LinOpBCType::Robin}) {
            auto const err = solve(geom, ba, dm, *factory, exact, face, bctype,
                                   eb_dirichlet, mg_type, reltol);
            bool const ok = err.first <= tol && err.second <= tol*Real(n_cell);
            if (!ok) { ++nfailed; }
            if (verbose || !ok) {
                amrex::Print() << "face " << static_cast<int>(face) << ", offset " << offset
                               << (eb_dirichlet ? ", EB Dirichlet" : ", EB Neumann")
                               << (bctype == LinOpBCType::Robin ? ", Robin: "
                                   : (bctype == LinOpBCType::Dirichlet ? ", Dirichlet: "
                                                                       : ", inhomogNeumann: "))
                               << "error " << err.first << ", EB flux error " << err.second
                               << (ok ? "\n" : "  FAILED\n");
            }
        }}}}

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(nfailed == 0, "EBDomainBC test failed");
        amrex::Print() << "EBDomainBC test passed\n";
    }
    amrex::Finalize();
}
