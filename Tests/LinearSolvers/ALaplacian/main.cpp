// MLALaplacian, (alpha a - beta Laplacian) phi = rhs, with a known solution.
//
// The test checks the error of the solve, and that the operator's one-pass
// residual equals b - apply.  Besides Cartesian coordinates there are
// curvilinear=1 (r-z in 2D, spherical in 1D) and, in 3D, hidden_direction
// with a domain one cell wide in that direction.

#include <AMReX.H>
#include <AMReX_MLALaplacian.H>
#include <AMReX_MLMG.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>

#include <cmath>
#include <limits>
#include <numbers>

using namespace amrex;

namespace {

// Solution, a coefficient and right-hand side at a point.
struct Problem
{
    Real alpha, beta;
    int curvilinear, hidden;

    AMREX_GPU_HOST_DEVICE
    void operator() (RealVect const& p, int n, Real& phi, Real& a, Real& rhs) const noexcept
    {
        constexpr Real pi = std::numbers::pi_v<Real>;
        // f(d) is the factor of direction d and k(d) f(d) is minus its second derivative.
        Real f[3] = {Real(1.), Real(1.), Real(1.)};
        Real k[3] = {Real(0.), Real(0.), Real(0.)};
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            if (d == hidden) { continue; }
            if (d == 0) {
                f[d] = std::sin(Real(1.5)*pi*p[d] + Real(0.4));
                k[d] = Real(2.25)*pi*pi;
            } else if (d == 1) {
                f[d] = std::cos(pi*p[d]);
                k[d] = pi*pi;
            } else {
                f[d] = std::cos(Real(2.)*pi*p[d] + Real(0.3));
                k[d] = Real(4.)*pi*pi;
            }
        }
        Real lap; // minus the Laplacian
        if (curvilinear) {
            // 2 - r^2, whose Laplacian is -4 in r-z and -6 in spherical coordinates.
            Real const r = p[0];
            Real const c = (AMREX_SPACEDIM == 1) ? Real(6.) : Real(4.);
            phi = (Real(2.)-r*r) * f[1]*f[2];
            lap = c*f[1]*f[2] + (k[1]+k[2])*phi;
        } else {
            phi = f[0]*f[1]*f[2];
            lap = (k[0]+k[1]+k[2])*phi;
        }
        phi *= Real(n+1);
        lap *= Real(n+1);
        a = Real(1.) + Real(0.5)*p[0]*p[0];
        rhs = alpha*a*phi + beta*lap;
    }
};

}

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        int n_cell = 64;
        int max_grid_size = 32;
        int ncomp = 2;
        int curvilinear = 0;
        int hidden_direction = -1;
        int verbose = 1;
        Real alpha = Real(1.5);
        Real beta = Real(0.7);
        Real max_error = Real(2.e-3);
#ifdef AMREX_USE_FLOAT
        Real tol_rel = Real(1.e-5);
        Real tol_abs = Real(5.e-3); // roundoff limits the residual
#else
        Real tol_rel = Real(1.e-10);
        Real tol_abs = Real(0.);
#endif
        {
            ParmParse pp;
            pp.query("n_cell", n_cell);
            pp.query("max_grid_size", max_grid_size);
            pp.query("ncomp", ncomp);
            pp.query("curvilinear", curvilinear);
            pp.query("hidden_direction", hidden_direction);
            pp.query("verbose", verbose);
            pp.query("alpha", alpha);
            pp.query("beta", beta);
            pp.query("max_error", max_error);
            pp.query("tol_rel", tol_rel);
            pp.query("tol_abs", tol_abs);
        }
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(AMREX_SPACEDIM < 3 || !curvilinear,
                                         "curvilinear is for 1D and 2D");
        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(hidden_direction < 0 || (AMREX_SPACEDIM == 3 && !curvilinear),
                                         "hidden_direction is for 3D");

        // Dirichlet in x (the axis is a symmetry boundary), Neumann in y, periodic in z.
        Array<LinOpBCType,AMREX_SPACEDIM> lobc{AMREX_D_DECL(LinOpBCType::Dirichlet,
                                                            LinOpBCType::Neumann,
                                                            LinOpBCType::Periodic)};
        Array<LinOpBCType,AMREX_SPACEDIM> hibc = lobc;
        if (curvilinear) { lobc[0] = LinOpBCType::Neumann; }
        if (hidden_direction >= 0) {
            lobc[hidden_direction] = LinOpBCType::Periodic;
            hibc[hidden_direction] = LinOpBCType::Periodic;
        }
        Array<int,AMREX_SPACEDIM> is_periodic{};
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            is_periodic[idim] = (lobc[idim] == LinOpBCType::Periodic);
        }

        Box domain(IntVect(0), IntVect(n_cell-1));
        if (hidden_direction >= 0) { domain.setBig(hidden_direction, 0); }
        RealBox rb(AMREX_D_DECL(0.,0.,0.), AMREX_D_DECL(1.,1.,1.));
        int coord = CoordSys::cartesian;
        if (curvilinear) { coord = (AMREX_SPACEDIM == 1) ? CoordSys::SPHERICAL : CoordSys::RZ; }
        Geometry geom(domain, rb, coord, is_periodic);
        BoxArray ba(domain);
        ba.maxSize(max_grid_size);
        DistributionMapping dm(ba);

        MultiFab phi(ba, dm, ncomp, 1);
        MultiFab phi_exact(ba, dm, ncomp, 0);
        MultiFab rhs(ba, dm, ncomp, 0);
        MultiFab acoef(ba, dm, ncomp, 0);

        Problem const prob{.alpha = alpha, .beta = beta, .curvilinear = curvilinear,
                           .hidden = hidden_direction};
        auto const problo = geom.ProbLoArray();
        auto const probhi = geom.ProbHiArray();
        auto const dx = geom.CellSizeArray();
        auto const dlo = amrex::lbound(domain);
        auto const dhi = amrex::ubound(domain);
        auto const& phi_ma = phi.arrays();
        auto const& exact_ma = phi_exact.const_arrays();
        auto const& exact_w_ma = phi_exact.arrays();
        auto const& rhs_ma = rhs.arrays();
        auto const& a_ma = acoef.arrays();
        ParallelFor(rhs, IntVect(0), ncomp,
                    [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n)
        {
            amrex::ignore_unused(j,k);
            RealVect const p(AMREX_D_DECL(problo[0] + (Real(i)+Real(0.5))*dx[0],
                                          problo[1] + (Real(j)+Real(0.5))*dx[1],
                                          problo[2] + (Real(k)+Real(0.5))*dx[2]));
            prob(p, n, exact_w_ma[b](i,j,k,n), a_ma[b](i,j,k,n), rhs_ma[b](i,j,k,n));
        });
        // Zero initial guess. The ghost cells at the x faces of the domain hold the
        // boundary values, which are at the faces.
        ParallelFor(phi, IntVect(1), ncomp,
                    [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n)
        {
            amrex::ignore_unused(j,k);
            if (i < dlo.x || i > dhi.x) {
                RealVect const p(AMREX_D_DECL((i < dlo.x) ? problo[0] : probhi[0],
                                              problo[1] + (Real(j)+Real(0.5))*dx[1],
                                              problo[2] + (Real(k)+Real(0.5))*dx[2]));
                Real a, r;
                prob(p, n, phi_ma[b](i,j,k,n), a, r);
            } else {
                phi_ma[b](i,j,k,n) = Real(0.);
            }
        });
        Gpu::streamSynchronize();

        LPInfo info;
        if (hidden_direction >= 0) { info.setHiddenDirection(hidden_direction); }
        MLALaplacian linop({geom}, {ba}, {dm}, info, {}, ncomp);
        linop.setDomainBC(lobc, hibc);
        linop.setLevelBC(0, &phi);
        linop.setScalars(alpha, beta);
        linop.setACoeffs(0, acoef);

        MLMG mlmg(linop);
        mlmg.setVerbose(verbose);
        mlmg.solve({&phi}, {&rhs}, tol_rel, tol_abs);

        Real error = Real(0.);
        {
            auto const& sol_ma = phi.const_arrays();
            error = ParReduce(TypeList<ReduceOpMax>{}, TypeList<Real>{}, phi, IntVect(0), ncomp,
                              [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n)
                                  -> GpuTuple<Real>
            {
                return { std::abs(sol_ma[b](i,j,k,n) - exact_ma[b](i,j,k,n)) };
            });
            ParallelDescriptor::ReduceRealMax(error);
        }
        amrex::Print() << "  max error = " << error << "\n";
        if (!(error <= max_error)) {
            amrex::Abort("ALaplacian test: error too large");
        }

        // The one-pass residual must match b - apply.
        {
            auto const bc_mode = LinOpEnumType::BCMode::Homogeneous;
            auto const s_mode = LinOpEnumType::StateMode::Correction;
            MultiFab res(ba, dm, ncomp, 0);
            MultiFab ax(ba, dm, ncomp, 0);
            linop.applyResidual(0, 0, res, phi, rhs, bc_mode, s_mode);
            linop.apply(0, 0, ax, phi, bc_mode, s_mode);
            Real const amax = ax.norminf(0, ncomp, IntVect(0));
            MultiFab::Xpay(ax, Real(-1.), rhs, 0, 0, ncomp, 0);
            MultiFab::Subtract(ax, res, 0, 0, ncomp, 0);
            Real const dmax = ax.norminf(0, ncomp, IntVect(0));
            amrex::Print() << "  max |applyResidual - (b - apply)| = " << dmax
                           << ", max |apply| = " << amax << "\n";
            if (!(amax > Real(0.) &&
                  dmax <= Real(100.)*std::numeric_limits<Real>::epsilon()*amax)) {
                amrex::Abort("ALaplacian test: applyResidual does not match b - apply");
            }
        }

        amrex::Print() << "ALaplacian test PASSED\n";
    }
    amrex::Finalize();
}
