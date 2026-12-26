// solutionResidual and correctionResidual of the nodal and edge operators
// against b - apply. At Dirichlet nodes, both are zero for the edge operator.
// For the nodal operators, solutionResidual is zero and correctionResidual is b
// there.

#include <AMReX.H>
#include <AMReX_MLCurlCurl.H>
#include <AMReX_MLEBNodeFDLaplacian.H>
#include <AMReX_MLNodeABecLaplacian.H>
#include <AMReX_MLNodeLaplacian.H>
#include <AMReX_MLNodeTensorLaplacian.H>
#include <AMReX_MultiFab.H>
#include <AMReX_ParmParse.H>
#ifdef AMREX_USE_EB
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF.H>
#include <AMReX_EBFabFactory.H>
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <string>

using namespace amrex;

namespace {

int ntests = 0;

void fill (MultiFab& mf, Real phase)
{
    auto const& a = mf.arrays();
    ParallelFor(mf, mf.nGrowVect(), [=] AMREX_GPU_DEVICE (int b, int i, int j, int k)
    {
        a[b](i,j,k) = std::sin(Real(0.7)*Real(i) + Real(0.4)*Real(j) + phase)
            * std::cos(Real(0.3)*Real(k) - Real(0.5)*Real(j)) + Real(0.2);
    });
    Gpu::streamSynchronize();
}

// Compare r with b - ax. open is 0 at Dirichlet nodes and 1 elsewhere.
void check (std::string const& name, MultiFab const& r, MultiFab const& b, MultiFab const& ax,
            MultiFab const& open, bool zero_dirichlet)
{
    MultiFab d(r.boxArray(), r.DistributionMap(), 1, 0);
    auto const& da = d.arrays();
    auto const& ra = r.const_arrays();
    auto const& ba = b.const_arrays();
    auto const& xa = ax.const_arrays();
    auto const& oa = open.const_arrays();
    ParallelFor(d, [=] AMREX_GPU_DEVICE (int n, int i, int j, int k)
    {
        Real expected = ba[n](i,j,k);
        if (oa[n](i,j,k) != Real(0.0)) {
            expected -= xa[n](i,j,k);
        } else if (zero_dirichlet) {
            expected = Real(0.0);
        }
        da[n](i,j,k) = ra[n](i,j,k) - expected;
    });
    Gpu::streamSynchronize();

    Real const scale = ax.norminf() + b.norminf();
    Real const diff = d.norminf();
    ++ntests;
    // Exact, except that b - ax can be contracted to fused multiply-adds.
    if (!(diff <= Real(50.)*std::numeric_limits<Real>::epsilon()*scale) || !(ax.norminf() > Real(0.0))) {
        amrex::Print() << "FAILED: " << name << ", difference " << diff << ", scale " << scale << "\n";
        amrex::Abort("NodalEdgeResidual test failed");
    }
}

void test_nodal (std::string const& name, MLNodeLinOp& op, BoxArray const& cc_grids,
                 DistributionMapping const& dm)
{
    using BCMode = MLNodeLinOp::BCMode;
    using StateMode = MLNodeLinOp::StateMode;
    op.prepareForSolve();
    for (int mglev = 0; mglev < std::min(2, op.NMGLevels(0)); ++mglev) {
        BoxArray const ba = amrex::convert(amrex::coarsen(cc_grids, 1 << mglev), IntVect(1));
        MultiFab x(ba, dm, 1, 1);
        MultiFab b(ba, dm, 1, 0);
        MultiFab r(ba, dm, 1, 0);
        MultiFab ax(ba, dm, 1, 0);
        MultiFab open(ba, dm, 1, 0);
        fill(x, Real(0.1));
        fill(b, Real(1.3));
        // Nodes shared by boxes must have the same values.
        x.OverrideSync(op.Geom(0,mglev).periodicity());
        open.setVal(Real(1.0));
        op.setDirichletNodesToZero(0, mglev, open);

        std::string const label = name + ", MG level " + std::to_string(mglev);
        if (mglev == 0) {
            op.apply(0, 0, ax, x, BCMode::Inhomogeneous, StateMode::Solution);
            op.solutionResidual(0, r, x, b);
            check(label + ", solutionResidual", r, b, ax, open, true);
        }
        op.apply(0, mglev, ax, x, BCMode::Homogeneous, StateMode::Correction);
        op.correctionResidual(0, mglev, r, x, b, BCMode::Homogeneous);
        check(label + ", correctionResidual", r, b, ax, open, false);
    }
}

void test_edge (std::string const& name, MLCurlCurl& op)
{
    using BCMode = MLCurlCurl::BCMode;
    using StateMode = MLCurlCurl::StateMode;
    op.prepareForSolve();
    for (int mglev = 0; mglev < std::min(2, op.NMGLevels(0)); ++mglev) {
        auto x = op.make(0, mglev, IntVect(1));
        auto b = op.make(0, mglev, IntVect(1));
        auto r = op.make(0, mglev, IntVect(0));
        auto ax = op.make(0, mglev, IntVect(0));
        auto open = op.make(0, mglev, IntVect(0));
        for (int idim = 0; idim < 3; ++idim) {
            fill(x[idim], Real(0.1) + Real(idim));
            fill(b[idim], Real(1.3) + Real(idim));
            x[idim].OverrideSync(op.Geom(0,mglev).periodicity());
            open[idim].setVal(Real(1.0));
        }
        op.setDirichletNodesToZero(0, mglev, open);

        std::string const label = name + ", MG level " + std::to_string(mglev);
        if (mglev == 0) {
            op.apply(0, 0, ax, x, BCMode::Inhomogeneous, StateMode::Solution);
            op.solutionResidual(0, r, x, b);
            for (int idim = 0; idim < 3; ++idim) {
                check(label + ", solutionResidual " + std::to_string(idim),
                      r[idim], b[idim], ax[idim], open[idim], true);
            }
        }
        op.apply(0, mglev, ax, x, BCMode::Homogeneous, StateMode::Correction);
        op.correctionResidual(0, mglev, r, x, b, BCMode::Homogeneous);
        for (int idim = 0; idim < 3; ++idim) {
            check(label + ", correctionResidual " + std::to_string(idim),
                  r[idim], b[idim], ax[idim], open[idim], true);
        }
    }
}

}

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        int n_cell = 32;
        int max_grid_size = 16;
        ParmParse pp;
        pp.query("n_cell", n_cell);
        pp.query("max_grid_size", max_grid_size);

        RealBox const rb(AMREX_D_DECL(0.,0.,0.), AMREX_D_DECL(1.,1.,1.));
        Box const domain(IntVect(0), IntVect(n_cell-1));
        // Periodic in y
        Array<int,AMREX_SPACEDIM> const is_periodic{AMREX_D_DECL(0,1,0)};
        Vector<Geometry> const geom{Geometry(domain, rb, CoordSys::cartesian, is_periodic)};
        BoxArray ba(domain);
        ba.maxSize(max_grid_size);
        Vector<BoxArray> const grids{ba};
        Vector<DistributionMapping> const dmap{DistributionMapping(ba)};

        auto const dirichlet = LinOpBCType::Dirichlet;
        Array<LinOpBCType,AMREX_SPACEDIM> const lobc
            {AMREX_D_DECL(LinOpBCType::Neumann, LinOpBCType::Periodic, dirichlet)};
        Array<LinOpBCType,AMREX_SPACEDIM> const hibc
            {AMREX_D_DECL(dirichlet, LinOpBCType::Periodic, dirichlet)};

        // Positive cell-centered coefficients
        MultiFab sigma(ba, dmap[0], AMREX_SPACEDIM, 1);
        for (int idim = 0; idim < AMREX_SPACEDIM; ++idim) {
            MultiFab s(sigma, amrex::make_alias, idim, 1);
            fill(s, Real(0.5) + Real(idim));
            s.plus(Real(2.0), 0, 1, 1);
        }
        MultiFab const sigma1(sigma, amrex::make_alias, 0, 1);

        // So that test_nodal knows the grids of the coarse MG levels
        LPInfo info;
        info.setAgglomeration(false).setConsolidation(false);

        Vector<FabFactory<FArrayBox> const*> const no_factory;
        for (std::string const type : {"variable sigma", "constant sigma", "mapped sigma", "RAP"}) {
            using Strategy = MLNodeLaplacian::CoarseningStrategy;
            bool const is_const = type == "constant sigma";
            MLNodeLaplacian op(geom, grids, dmap, info, no_factory,
                               is_const ? Real(1.3) : Real(0.0));
            op.setDomainBC(lobc, hibc);
            op.setCoarseningStrategy(type == "RAP" ? Strategy::RAP : Strategy::Sigma);
            op.setMapped(type == "mapped sigma");
            if (!is_const) { op.setSigma(0, type == "mapped sigma" ? sigma : sigma1); }
            test_nodal("MLNodeLaplacian, " + type, op, ba, dmap[0]);
        }
#ifndef AMREX_USE_EB // not supported by MLNodeABecLaplacian
        {
            MLNodeABecLaplacian op(geom, grids, dmap, info);
            op.setDomainBC(lobc, hibc);
            op.setScalars(Real(1.5), Real(0.7));
            op.setACoeffs(0, Real(2.0));
            op.setBCoeffs(0, sigma1);
            test_nodal("MLNodeABecLaplacian", op, ba, dmap[0]);
        }
#endif
        {
            Array<LinOpBCType,AMREX_SPACEDIM> const lo
                {AMREX_D_DECL(dirichlet, LinOpBCType::Periodic, dirichlet)};
            MLNodeTensorLaplacian op(geom, grids, dmap, info);
            op.setDomainBC(lo, hibc);
            op.setBeta({AMREX_D_DECL(Real(0.1), Real(0.2), Real(0.3))});
            test_nodal("MLNodeTensorLaplacian", op, ba, dmap[0]);
        }

        auto test_fd = [&] (Geometry const& gm, bool variable)
        {
            std::string name = "MLEBNodeFDLaplacian";
            name += gm.IsRZ() ? ", RZ" : ", Cartesian";
            name += variable ? ", variable sigma" : ", constant sigma";
#ifdef AMREX_USE_EB
            EB2::SphereIF const sphere(Real(0.2), {AMREX_D_DECL(Real(0.5),Real(0.45),Real(0.55))}, false);
            EB2::Build(EB2::makeShop(sphere), gm, 0, 30);
            auto const factory = makeEBFabFactory(gm, ba, dmap[0], {2,2,2}, EBSupport::full);
            MLEBNodeFDLaplacian op({gm}, grids, dmap, info, {factory.get()});
            op.setEBDirichlet(Real(1.0));
#else
            MLEBNodeFDLaplacian op({gm}, grids, dmap, info);
#endif
            op.setDomainBC(lobc, hibc);
            op.setSigma({AMREX_D_DECL(Real(1.0), Real(1.2), Real(0.9))});
            if (variable) { op.setSigma(0, sigma1); }
            op.setRZ(gm.IsRZ());
            test_nodal(name, op, ba, dmap[0]);
        };
        for (bool const variable : {false, true}) {
            test_fd(geom[0], variable);
#if (AMREX_SPACEDIM == 2)
            test_fd(Geometry(domain, rb, CoordSys::RZ, is_periodic), variable);
#endif
        }

        for (bool const variable : {false, true}) {
            MLCurlCurl op(geom, grids, dmap, LPInfo());
            op.setDomainBC({AMREX_D_DECL(LinOpBCType::symmetry, LinOpBCType::Periodic, dirichlet)},
                           hibc);
            op.setScalars(Real(1.1), Real(0.6));
            if (variable) {
                Array<MultiFab,3> beta;
                for (int idim = 0; idim < 3; ++idim) {
                    IntVect itype(1);
                    if (idim < AMREX_SPACEDIM) { itype[idim] = 0; }
                    beta[idim].define(amrex::convert(ba,itype), dmap[0], 1, 0);
                    beta[idim].setVal(Real(0.5) + Real(idim));
                }
                op.setBeta({Array<MultiFab const*,3>{beta.data(), &beta[1], &beta[2]}});
            }
            test_edge(variable ? "MLCurlCurl, variable beta" : "MLCurlCurl, constant beta", op);
        }

        amrex::Print() << "NodalEdgeResidual: " << ntests << " checks PASSED\n";
    }
    amrex::Finalize();
}
