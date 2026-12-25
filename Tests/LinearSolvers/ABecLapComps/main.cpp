// MLABecLaplacian with several components and a singular operator: a = 0,
// with periodic and Neumann boundaries.
//
// Each component has its own b coefficients and a right-hand side with a
// nonzero mean, which the solver has to remove for each component. The test
// checks the residual of every component against its right-hand side minus
// the mean.

#include <AMReX.H>
#include <AMReX_MLABecLaplacian.H>
#include <AMReX_MLMG.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>

using namespace amrex;

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        int n_cell = 32;
        int max_grid_size = 16;
        int ncomp = 3;
        int verbose = 1;
        bool mixed_precision = false;
        {
            ParmParse pp;
            pp.query("n_cell", n_cell);
            pp.query("max_grid_size", max_grid_size);
            pp.query("ncomp", ncomp);
            pp.query("verbose", verbose);
            pp.query("mixed_precision", mixed_precision);
        }

        Box domain(IntVect(0), IntVect(n_cell-1));
        RealBox rb({AMREX_D_DECL(Real(0.),Real(0.),Real(0.))},
                   {AMREX_D_DECL(Real(1.),Real(1.),Real(1.))});
        Array<int,AMREX_SPACEDIM> is_periodic{AMREX_D_DECL(1,0,0)};
        Geometry geom(domain, rb, CoordSys::cartesian, is_periodic);
        BoxArray ba(domain);
        ba.maxSize(max_grid_size);
        DistributionMapping dm(ba);

        auto const dx = geom.CellSizeArray();
        Real const twopi = Real(2.)*Math::pi<Real>();

        // b and the right-hand side differ between the components
        Array<MultiFab,AMREX_SPACEDIM> bcoef;
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            bcoef[idim].define(amrex::convert(ba,IntVect::TheDimensionVector(idim)), dm, ncomp, 0);
            auto const& ma = bcoef[idim].arrays();
            ParallelFor(bcoef[idim], IntVect(0), ncomp,
            [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n)
            {
                Real x = (Real(i)+Real(0.5)*Real(idim!=0))*dx[0];
                Real y = (Real(j)+Real(0.5)*Real(idim!=1))*dx[1];
                Real z = (Real(k)+Real(0.5)*Real(idim!=2))*dx[AMREX_SPACEDIM-1];
                ma[b](i,j,k,n) = Real(n+1) * (Real(1.0) + Real(0.5)*std::cos(twopi*(x-y)+z+Real(n)));
            });
        }
        MultiFab rhs(ba, dm, ncomp, 0);
        {
            auto const& ma = rhs.arrays();
            ParallelFor(rhs, IntVect(0), ncomp,
            [=] AMREX_GPU_DEVICE (int b, int i, int j, int k, int n)
            {
                Real x = (Real(i)+Real(0.5))*dx[0];
                Real y = (Real(j)+Real(0.5))*dx[1];
                Real z = (Real(k)+Real(0.5))*dx[AMREX_SPACEDIM-1];
                ma[b](i,j,k,n) = std::sin(twopi*x*Real(n+1)) * std::cos(Real(3.)*y+Real(n))
                    + Real(0.5)*std::cos(Real(2.)*z) + Real(0.3)*Real(n+1);
            });
        }
        Gpu::streamSynchronize();

        Array<LinOpBCType,AMREX_SPACEDIM> bc{AMREX_D_DECL(LinOpBCType::Periodic,
                                                          LinOpBCType::Neumann,
                                                          LinOpBCType::Neumann)};
        LPInfo info;
        info.setMixedPrecision(mixed_precision);
        MLABecLaplacian linop({geom}, {ba}, {dm}, info, {}, ncomp);
        linop.setDomainBC(bc, bc);
        linop.setLevelBC(0, nullptr);
        linop.setScalars(Real(0.0), Real(1.0));
        linop.setBCoeffs(0, GetArrOfConstPtrs(bcoef));

        MultiFab phi(ba, dm, ncomp, 1);
        phi.setVal(Real(0.0));
        MLMG mlmg(linop);
        mlmg.setVerbose(verbose);
        Real const reltol = (sizeof(Real) == 8) ? Real(1.e-10) : Real(1.e-4);
        mlmg.solve({&phi}, {&rhs}, reltol, Real(0.0));
        AMREX_ALWAYS_ASSERT(linop.isSingular(0));

        // The residual with the mean of each component removed
        Real const rhsmax = rhs.norminf(0, ncomp, IntVect(0));
        for (int n = 0; n < ncomp; ++n) {
            rhs.plus(-rhs.sum(n)/Real(domain.numPts()), n, 1);
        }
        MultiFab res(ba, dm, ncomp, 0);
        mlmg.compResidual({&res}, {&phi}, {&rhs});
        for (int n = 0; n < ncomp; ++n) {
            Real const err = res.norminf(n, 1, IntVect(0)) / rhsmax;
            amrex::Print() << "component " << n << ": relative residual " << err << "\n";
            AMREX_ALWAYS_ASSERT(err <= Real(10.)*reltol);
        }
    }
    amrex::Finalize();
}
