// MLEBABecLap::apply with phi on cell centroids and Dirichlet EB, which uses the
// least-squares gradients in AMReX_EB_LeastSquares_{2,3}D_K.H. The result is
// L(phi) = -lap(phi), compared after multiplication with the volume fraction.

#include <AMReX.H>
#include <AMReX_EB2.H>
#include <AMReX_EB2_IF_Parser.H>
#include <AMReX_EBFabFactory.H>
#include <AMReX_MLEBABecLap.H>
#include <AMReX_MLMG.H>
#include <AMReX_Parser.H>
#include <AMReX_Print.H>

#include <string>
#include <type_traits>

using namespace amrex;

namespace {

constexpr int n_cell = (AMREX_SPACEDIM == 2) ? 32 : 16;

// vfrac * (L(phi) - exact) on a single box
MultiFab apply_op (std::string const& eb, std::string const& phi_func,
                   std::string const& exact_func, int max_grid_size, bool periodic)
{
    const Box domain(IntVect(0), IntVect(n_cell-1));
    const RealBox rb({AMREX_D_DECL(Real(0.),Real(0.),Real(0.))},
                     {AMREX_D_DECL(Real(1.),Real(1.),Real(1.))});
    const int per = periodic;
    const Geometry geom(domain, rb, 0, {AMREX_D_DECL(per,per,per)});

    Parser eb_parser(eb);
    eb_parser.registerVariables({"x","y","z"});
    EB2::ParserIF pif(eb_parser.compile<3>());
    auto gshop = EB2::makeShop(pif, eb_parser);
    EB2::Build(gshop, geom, 0, 0);

    BoxArray ba(domain);
    ba.maxSize(max_grid_size);
    const DistributionMapping dm(ba);
    auto factory = makeEBFabFactory(geom, ba, dm, {2,2,2}, EBSupport::full);

    Parser phi_parser(phi_func);
    phi_parser.registerVariables({"x","y","z"});
    auto const f = phi_parser.compile<3>();
    Parser exact_parser(exact_func);
    exact_parser.registerVariables({"x","y","z"});
    auto const exact = exact_parser.compile<3>();

    MultiFab phi(ba, dm, 1, 1, MFInfo(), *factory);
    MultiFab phieb(ba, dm, 1, 1, MFInfo(), *factory);
    MultiFab levelbc(ba, dm, 1, 1, MFInfo(), *factory);
    MultiFab sol(ba, dm, 1, 0, MFInfo(), *factory);
    phi.setVal(Real(0.0));

    const auto dx = geom.CellSizeArray();
    for (MFIter mfi(phi); mfi.isValid(); ++mfi) {
        auto const& p = phi.array(mfi);
        auto const& pe = phieb.array(mfi);
        auto const& bc = levelbc.array(mfi);
        auto const& s = sol.array(mfi);
        auto const& ebdata = factory->getEBData(mfi);
        const Box vbx = mfi.validbox();
        ParallelFor(mfi.fabbox(), [=] AMREX_GPU_DEVICE (int i, int j, int k) noexcept
        {
            const IntVect iv(AMREX_D_DECL(i,j,k));
            Real xc[3] = {0,0,0}, xb[3] = {0,0,0}, xf[3] = {0,0,0};
            const bool cut = ebdata.get<EBData_t::cellflag>()(i,j,k).isSingleValued();
            for (int d = 0; d < AMREX_SPACEDIM; ++d) {
                const Real x = (iv[d]+Real(0.5))*dx[d];
                xc[d] = cut ? x + ebdata.get<EBData_t::centroid>()(i,j,k,d)*dx[d] : x;
                xb[d] = cut ? x + ebdata.get<EBData_t::bndrycent>()(i,j,k,d)*dx[d] : x;
                xf[d] = amrex::Clamp(x, Real(0.0), Real(1.0)); // on the domain face
            }
            pe(i,j,k) = f(xb[0],xb[1],xb[2]);
            bc(i,j,k) = f(xf[0],xf[1],xf[2]);
            if (vbx.contains(iv)) {
                p(i,j,k) = f(xc[0],xc[1],xc[2]);
                s(i,j,k) = exact(xc[0],xc[1],xc[2]);
            }
        });
    }

    LPInfo info;
    info.setMaxCoarseningLevel(0);
    MLEBABecLap mleb({geom}, {ba}, {dm}, info, {factory.get()});
    mleb.setPhiOnCentroid();
    mleb.setMaxOrder(3);
    Array<LinOpBCType,AMREX_SPACEDIM> bctype;
    bctype.fill(periodic ? LinOpBCType::Periodic : LinOpBCType::Dirichlet);
    mleb.setDomainBC(bctype, bctype);
    mleb.setLevelBC(0, &levelbc);
    mleb.setScalars(Real(0.0), Real(1.0));
    mleb.setACoeffs(0, Real(0.0));
    mleb.setBCoeffs(0, Real(1.0));
    mleb.setEBDirichlet(0, phieb, Real(1.0));

    MultiFab lphi(ba, dm, 1, 0, MFInfo(), *factory);
    MLMG mlmg(mleb);
    mlmg.apply({&lphi}, {&phi});

    MultiFab::Subtract(lphi, sol, 0, 0, 1, 0);
    MultiFab::Multiply(lphi, factory->getVolFrac(), 0, 0, 1, 0);

    const BoxArray ba1(domain);
    MultiFab r(ba1, DistributionMapping(ba1), 1, 0);
    r.ParallelCopy(lphi);
    return r;
}

int check (std::string const& name, MultiFab const& err)
{
    constexpr Real tol = std::is_same_v<Real,double> ? Real(1.e-7) : Real(1.0);
    const Real e = err.norminf();
    const bool ok = e < tol; // false for NaN
    Print() << name << ": max error " << e << (ok ? "\n" : "  FAILED\n");
    return ok ? 0 : 1;
}

}

int main (int argc, char* argv[])
{
    amrex::Initialize(argc, argv);
    {
        const std::string h = std::to_string(Real(0.3)/n_cell);
        int nfail = 0;

        // Some fits next to the domain boundary have fewer points than unknowns.
        nfail += check("wall at the domain boundary",
                       apply_op(AMREX_D_PICK("", "0.7*x+y-0.2", "0.7*x+y+0.4*z-0.4"),
                                "1+2*x-3*y+1.5*z", "0", n_cell, false));

        // A wall thinner than a cell, with different fields on the two sides
        const std::string xyz[] = {"x", "y", "z"};
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            std::string const& a = xyz[d];
            std::string const& b = xyz[(d+1)%AMREX_SPACEDIM];
            nfail += check("thin wall normal to " + a,
                           apply_op(h+"-abs("+a+"-0.5)", "if("+a+"<0.5,"+b+",2*"+b+"^2)",
                                    "if("+a+"<0.5,0,-4)", n_cell, false));
        }

        // The result must not depend on the grids
        {
            const std::string eb = AMREX_D_PICK("", "0.42-(0.3*x+y)", "0.42-(0.3*x+y+0.4*z)");
            const std::string f = "8*sin(3*x+1)*cos(2*y)*cos(z)";
            MultiFab a = apply_op(eb, f, "0", n_cell, false);
            MultiFab b = apply_op(eb, f, "0", 4, false);
            MultiFab::Subtract(a, b, 0, 0, 1, 0);
            nfail += check("small grids", a);
        }

        // Nor on where the periodic boundary is
        {
            const std::string yz = AMREX_D_PICK("", "+(y-0.51)^2", "+(y-0.51)^2+(z-0.47)^2");
            const std::string f = "8*cos(2*pi*y)*sin(2*pi*(x";
            const std::string pi = "pi=3.1415926535897932;";
            MultiFab a = apply_op("0.2-sqrt(min(x^2,(x-1)^2)"+yz+")", pi+f+"))",
                                  "0", n_cell, true);
            MultiFab b = apply_op("0.2-sqrt((x-0.5)^2"+yz+")", pi+f+"-0.5))",
                                  "0", n_cell, true);
            b.shift(IntVect::TheDimensionVector(0)*(-n_cell/2));
            MultiFab c(a.boxArray(), a.DistributionMap(), 1, 0);
            c.ParallelCopy(b, Periodicity(IntVect(n_cell)));
            MultiFab::Subtract(a, c, 0, 0, 1, 0);
            nfail += check("periodic shift", a);
        }

        AMREX_ALWAYS_ASSERT_WITH_MESSAGE(nfail == 0, "EBPhiOnCentroid test failed");
    }
    amrex::Finalize();
}
