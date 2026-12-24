#ifndef AMREX_MLEBABECLAP_K_H_
#define AMREX_MLEBABECLAP_K_H_
#include <AMReX_Config.H>

#include <AMReX_MLLinOp_K.H>

#include <AMReX_EBCellFlag.H>
#include <AMReX_RealVect.H>

#if (AMREX_SPACEDIM == 2)
#include <AMReX_MLEBABecLap_2D_K.H>
#else
#include <AMReX_MLEBABecLap_3D_K.H>
#endif

namespace amrex {

//! 1-B, where the ghost value of Robin BC a*phi + b*dphi/dn = f is A + B*phi.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real mlebabeclap_robin_one_minus_B (Real a, Real b, Real dxi) noexcept
{
    return a / (b*dxi + a*Real(0.5));
}

/**
 * \brief Effect of the ghost cells of a domain face on the EB Dirichlet flux of cut cell (i,j,k).
 *
 * If the ghost values change by d, the EB flux term beta*b_EB*dphi/dn*area/volume
 * changes by -beta*(r/dx^2)*d/vfrac, where r is the return value and dx the cell
 * size in \p dir. It is zero if the stencil does not use the ghost cells.
 *
 * With Robin BC, d depends on phi and reduces the diagonal of the matrix. If too
 * little would be left, r is zero, i.e., the ghost cells are used as they are. This
 * needs a small b of the Robin BC. \p one_minus_B is 1-B of the Robin BC, zero for
 * other BCs. \p b and \p ap are the coefficient and the area fraction of the domain
 * face. \p ebfac returns the factor from b_EB*dphi/dn to r/dx^2.
 */
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real mlebabeclap_domain_ghost_in_eb (int i, int j, int k, int dir, int side,
                                     Real b, Real ap, Real beb, Real one_minus_B,
                                     Array4<Real const> const& vfrc,
                                     AMREX_D_DECL(Array4<Real const> const& apx,
                                                  Array4<Real const> const& apy,
                                                  Array4<Real const> const& apz),
                                     Array4<Real const> const& ba,
                                     Array4<Real const> const& bc,
                                     GpuArray<Real,AMREX_SPACEDIM> const& dxinv,
                                     Real& ebfac) noexcept
{
    // same stencil and factors as the EB flux in mlebabeclap_adotx
    ebfac = Real(0.0);
#if (AMREX_SPACEDIM == 2)
    RealVect nrm((apx(i,j,k)-apx(i+1,j,k)) * (dxinv[0]/dxinv[1]),
                 (apy(i,j,k)-apy(i,j+1,k)));
#else
    RealVect nrm((apx(i,j,k)-apx(i+1,j,k)) * (dxinv[0]/dxinv[1])*(dxinv[0]/dxinv[2]),
                 (apy(i,j,k)-apy(i,j+1,k)) * (dxinv[0]/dxinv[2]),
                 (apz(i,j,k)-apz(i,j,k+1)) * (dxinv[0]/dxinv[1]));
#endif
    Real anorm = nrm.vectorLength();
    if (anorm == Real(0.0)) { return Real(0.0); }
    nrm *= Real(1.0)/anorm;
    if (std::copysign(Real(1.0),nrm[dir]) != Real(1-2*side)) { return Real(0.0); }

    Real mmax = Real(0.0);
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        mmax = amrex::max(mmax, std::abs(nrm[d]*dxinv[d]));
    }
    Real dg = get_dx_eb(vfrc(i,j,k)) / mmax;

    // w: interpolation weight of all the ghost cells, o: that of the cell and
    // its own ghost cell, which are equal with the homogeneous Neumann fill.
    Real w = Real(0.0);
    Real o = Real(1.0);
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        Real g = std::copysign(Real(1.0),nrm[d]) * (bc(i,j,k,d) - dg*nrm[d]*dxinv[d]);
        if (d == dir) {
            w = -g;
        } else {
            o *= amrex::max(Real(0.0), Real(1.0)+g);
        }
    }

#if (AMREX_SPACEDIM == 2)
    ebfac = dxinv[1] * get_eb_area(ba(i,j,k), nrm[0], nrm[1], dxinv[0]/dxinv[1]);
#else
    ebfac = dxinv[1]*(dxinv[2]/dxinv[0])
        * get_eb_area(ba(i,j,k), nrm[0], nrm[1], nrm[2],
                      dxinv[0]/dxinv[1], dxinv[0]/dxinv[2]);
#endif
    ebfac /= (dxinv[dir]*dxinv[dir]);

    Real const fac = beb * ebfac / dg;
    Real r = fac * w;
    if (one_minus_B > Real(0.0)) {
        // The diagonal without the domain face: EB and the other faces. A partial
        // correction would be worse than none, because it is not consistent.
        GpuArray<Real,AMREX_SPACEDIM> apsum{AMREX_D_DECL(apx(i,j,k)+apx(i+1,j,k),
                                                         apy(i,j,k)+apy(i,j+1,k),
                                                         apz(i,j,k)+apz(i,j,k+1))};
        Real diag = fac*o - b*ap;
        for (int d = 0; d < AMREX_SPACEDIM; ++d) {
            Real h = dxinv[d]/dxinv[dir];
            diag += b*apsum[d]*h*h;
        }
        if (diag + one_minus_B*(b*ap-r) < Real(0.25)*diag) { r = Real(0.0); }
    }
    return r;
}

// note that the mask in these functions is different from masks in bndry registers
// 1 means valid data, 0 means invalid data

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebabeclap_apply_bc_x (int side, Box const& box, int blen,
                             Array4<Real> const& phi,
                             Array4<int const> const& mask,
                             Array4<Real const> const& area,
                             BoundCond bct, Real bcl,
                             Array4<Real const> const& bcval,
                             int maxorder, Real dxinv, int inhomog, int icomp) noexcept
{
    const auto lo = amrex::lbound(box);
    const auto hi = amrex::ubound(box);
    const int i = lo.x; // boundary cell
    const int s = 1-2*side;  // +1 for lo and -1 for hi
    switch (bct) {
    case AMREX_LO_NEUMANN:
    {
        for     (int k = lo.z; k <= hi.z; ++k) {
            for (int j = lo.y; j <= hi.y; ++j) {
                if (mask(i,j,k) == 0 && mask(i+s,j,k) == 1) {
                    phi(i,j,k,icomp) = phi(i+s,j,k,icomp);
                }
            }
        }
        break;
    }
    case AMREX_LO_REFLECT_ODD:
    {
        for     (int k = lo.z; k <= hi.z; ++k) {
            for (int j = lo.y; j <= hi.y; ++j) {
                if (mask(i,j,k) == 0 && mask(i+s,j,k) == 1) {
                    phi(i,j,k,icomp) = -phi(i+s,j,k,icomp);
                }
            }
        }
        break;
    }
    case AMREX_LO_DIRICHLET:
    {
        const int NX = amrex::min(blen+1, lo_bc_maxorder(maxorder, bcl, dxinv));
        GpuArray<Real,4> x{-bcl * dxinv, Real(0.5), Real(1.5), Real(2.5)};
        Array2D<Real, 0, 3, 0, 2> coef{};
        for (int r = 0; r <= maxorder-2; ++r) {
            poly_interp_coeff(-Real(0.5), x.data(), r+2, &(coef(0,r)));
        }
        for     (int k = lo.z; k <= hi.z; ++k) {
            for (int j = lo.y; j <= hi.y; ++j) {
                if (mask(i,j,k) == 0 && mask(i+s,j,k) == 1) {
                    int order = 1;
                    bool has_cutfaces = false;
                    for (int r = 0; r <= NX-2; ++r) {
                        Real a = area(i+(1-side)+s*r,j,k);
                        if (a > Real(0.0)) {
                            ++order;
                            if (a < Real(1.0)) {
                                has_cutfaces = true;
                            }
                        } else {
                            break;
                        }
                    }
                    if (has_cutfaces) { order = amrex::min(2,order); }
                    if (order == 1) {
                        if (inhomog) {
                            phi(i,j,k,icomp) = bcval(i,j,k,icomp);
                        } else {
                            phi(i,j,k,icomp) = Real(0.0);
                        }
                    } else {
                        Real tmp = Real(0.0);
                        for (int m = 1; m < order; ++m) {
                            tmp += phi(i+m*s,j,k,icomp) * coef(m,order-2);
                        }
                        phi(i,j,k,icomp) = tmp;
                        if (inhomog) {
                            phi(i,j,k,icomp) += bcval(i,j,k,icomp)*coef(0,order-2);
                        }
                    }
                }
            }
        }
        break;
    }
    default: {}
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebabeclap_apply_bc_y (int side, Box const& box, int blen,
                             Array4<Real> const& phi,
                             Array4<int const> const& mask,
                             Array4<Real const> const& area,
                             BoundCond bct, Real bcl,
                             Array4<Real const> const& bcval,
                             int maxorder, Real dyinv, int inhomog, int icomp) noexcept
{
    const auto lo = amrex::lbound(box);
    const auto hi = amrex::ubound(box);
    const int j = lo.y; // boundary cell
    const int s = 1-2*side; // +1 for lo and -1 for hi
    switch (bct) {
    case AMREX_LO_NEUMANN:
    {
        for     (int k = lo.z; k <= hi.z; ++k) {
            for (int i = lo.x; i <= hi.x; ++i) {
                if (mask(i,j,k) == 0 && mask(i,j+s,k) == 1) {
                    phi(i,j,k,icomp) = phi(i,j+s,k,icomp);
                }
            }
        }
        break;
    }
    case AMREX_LO_REFLECT_ODD:
    {
        for     (int k = lo.z; k <= hi.z; ++k) {
            for (int i = lo.x; i <= hi.x; ++i) {
                if (mask(i,j,k) == 0 && mask(i,j+s,k) == 1) {
                    phi(i,j,k,icomp) = -phi(i,j+s,k,icomp);
                }
            }
        }
        break;
    }
    case AMREX_LO_DIRICHLET:
    {
        const int NX = amrex::min(blen+1, lo_bc_maxorder(maxorder, bcl, dyinv));
        GpuArray<Real,4> x{-bcl * dyinv, Real(0.5), Real(1.5), Real(2.5)};
        Array2D<Real, 0, 3, 0, 2> coef{};
        for (int r = 0; r <= maxorder-2; ++r) {
            poly_interp_coeff(-Real(0.5), x.data(), r+2, &(coef(0,r)));
        }
        for     (int k = lo.z; k <= hi.z; ++k) {
            for (int i = lo.x; i <= hi.x; ++i) {
                if (mask(i,j,k) == 0 && mask(i,j+s,k) == 1) {
                    int order = 1;
                    bool has_cutfaces = false;
                    for (int r = 0; r <= NX-2; ++r) {
                        Real a = area(i,j+(1-side)+s*r,k);
                        if (a > Real(0.0)) {
                            ++order;
                            if (a < Real(1.0)) {
                                has_cutfaces = true;
                            }
                        } else {
                            break;
                        }
                    }
                    if (has_cutfaces) { order = amrex::min(2,order); }
                    if (order == 1) {
                        if (inhomog) {
                            phi(i,j,k,icomp) = bcval(i,j,k,icomp);
                        } else {
                            phi(i,j,k,icomp) = Real(0.0);
                        }
                    } else {
                        Real tmp = Real(0.0);
                        for (int m = 1; m < order; ++m) {
                            tmp += phi(i,j+m*s,k,icomp) * coef(m,order-2);
                        }
                        phi(i,j,k,icomp) = tmp;
                        if (inhomog) {
                            phi(i,j,k,icomp) += bcval(i,j,k,icomp)*coef(0,order-2);
                        }
                    }
                }
            }
        }
        break;
    }
    default: {}
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebabeclap_apply_bc_z (int side, Box const& box, int blen,
                             Array4<Real> const& phi,
                             Array4<int const> const& mask,
                             Array4<Real const> const& area,
                             BoundCond bct, Real bcl,
                             Array4<Real const> const& bcval,
                             int maxorder, Real dzinv, int inhomog, int icomp) noexcept
{
    const auto lo = amrex::lbound(box);
    const auto hi = amrex::ubound(box);
    const int k = lo.z; // boundary cell
    const int s = 1-2*side; // +1 for lo and -1 for hi
    switch (bct) {
    case AMREX_LO_NEUMANN:
    {
        for     (int j = lo.y; j <= hi.y; ++j) {
            for (int i = lo.x; i <= hi.x; ++i) {
                if (mask(i,j,k) == 0 && mask(i,j,k+s) == 1) {
                    phi(i,j,k,icomp) = phi(i,j,k+s,icomp);
                }
            }
        }
        break;
    }
    case AMREX_LO_REFLECT_ODD:
    {
        for     (int j = lo.y; j <= hi.y; ++j) {
            for (int i = lo.x; i <= hi.x; ++i) {
                if (mask(i,j,k) == 0 && mask(i,j,k+s) == 1) {
                    phi(i,j,k,icomp) = -phi(i,j,k+s,icomp);
                }
            }
        }
        break;
    }
    case AMREX_LO_DIRICHLET:
    {
        const int NX = amrex::min(blen+1, lo_bc_maxorder(maxorder, bcl, dzinv));
        GpuArray<Real,4> x{-bcl * dzinv, Real(0.5), Real(1.5), Real(2.5)};
        Array2D<Real, 0, 3, 0, 2> coef{};
        for (int r = 0; r <= maxorder-2; ++r) {
            poly_interp_coeff(-Real(0.5), x.data(), r+2, &(coef(0,r)));
        }
        for     (int j = lo.y; j <= hi.y; ++j) {
            for (int i = lo.x; i <= hi.x; ++i) {
                if (mask(i,j,k) == 0 && mask(i,j,k+s) == 1) {
                    int order = 1;
                    bool has_cutfaces = false;
                    for (int r = 0; r <= NX-2; ++r) {
                        Real a = area(i,j,k+(1-side)+s*r);
                        if (a > Real(0.0)) {
                            ++order;
                            if (a < Real(1.0)) {
                                has_cutfaces = true;
                            }
                        } else {
                            break;
                        }
                    }
                    if (has_cutfaces) { order = amrex::min(2,order); }
                    if (order == 1) {
                        if (inhomog) {
                            phi(i,j,k,icomp) = bcval(i,j,k,icomp);
                        } else {
                            phi(i,j,k,icomp) = Real(0.0);
                        }
                    } else {
                        Real tmp = Real(0.0);
                        for (int m = 1; m < order; ++m) {
                            tmp += phi(i,j,k+m*s,icomp) * coef(m,order-2);
                        }
                        phi(i,j,k,icomp) = tmp;
                        if (inhomog) {
                            phi(i,j,k,icomp) += bcval(i,j,k,icomp)*coef(0,order-2);
                        }
                    }
                }
            }
        }
        break;
    }
    default: {}
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebabeclap_apply_bc_x (int side, int i, int j, int k, int blen,
                             Array4<Real> const& phi,
                             Array4<int const> const& mask,
                             Array4<Real const> const& area,
                             BoundCond bct, Real bcl,
                             Array4<Real const> const& bcval,
                             int maxorder, Real dxinv, int inhomog, int icomp) noexcept
{
    const int s = 1-2*side;  // +1 for lo and -1 for hi
    switch (bct) {
    case AMREX_LO_NEUMANN:
    {
        if (mask(i,j,k) == 0 && mask(i+s,j,k) == 1) {
            phi(i,j,k,icomp) = phi(i+s,j,k,icomp);
        }
        break;
    }
    case AMREX_LO_REFLECT_ODD:
    {
        if (mask(i,j,k) == 0 && mask(i+s,j,k) == 1) {
            phi(i,j,k,icomp) = -phi(i+s,j,k,icomp);
        }
        break;
    }
    case AMREX_LO_DIRICHLET:
    {
        const int NX = amrex::min(blen+1, lo_bc_maxorder(maxorder, bcl, dxinv));
        GpuArray<Real,4> x{-bcl * dxinv, Real(0.5), Real(1.5), Real(2.5)};
        Array2D<Real, 0, 3, 0, 2> coef{};
        for (int r = 0; r <= maxorder-2; ++r) {
            poly_interp_coeff(-Real(0.5), x.data(), r+2, &(coef(0,r)));
        }
        if (mask(i,j,k) == 0 && mask(i+s,j,k) == 1) {
            int order = 1;
            bool has_cutfaces = false;
            for (int r = 0; r <= NX-2; ++r) {
                Real a = area(i+(1-side)+s*r,j,k);
                if (a > Real(0.0)) {
                    ++order;
                    if (a < Real(1.0)) {
                        has_cutfaces = true;
                    }
                } else {
                    break;
                }
            }
            if (has_cutfaces) { order = amrex::min(2,order); }
            if (order == 1) {
                if (inhomog) {
                    phi(i,j,k,icomp) = bcval(i,j,k,icomp);
                } else {
                    phi(i,j,k,icomp) = Real(0.0);
                }
            } else {
                Real tmp = Real(0.0);
                for (int m = 1; m < order; ++m) {
                    tmp += phi(i+m*s,j,k,icomp) * coef(m,order-2);
                }
                phi(i,j,k,icomp) = tmp;
                if (inhomog) {
                    phi(i,j,k,icomp) += bcval(i,j,k,icomp)*coef(0,order-2);
                }
            }
        }
        break;
    }
    default: {}
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebabeclap_apply_bc_y (int side, int i, int j, int k, int blen,
                             Array4<Real> const& phi,
                             Array4<int const> const& mask,
                             Array4<Real const> const& area,
                             BoundCond bct, Real bcl,
                             Array4<Real const> const& bcval,
                             int maxorder, Real dyinv, int inhomog, int icomp) noexcept
{
    const int s = 1-2*side; // +1 for lo and -1 for hi
    switch (bct) {
    case AMREX_LO_NEUMANN:
    {
        if (mask(i,j,k) == 0 && mask(i,j+s,k) == 1) {
            phi(i,j,k,icomp) = phi(i,j+s,k,icomp);
        }
        break;
    }
    case AMREX_LO_REFLECT_ODD:
    {
        if (mask(i,j,k) == 0 && mask(i,j+s,k) == 1) {
            phi(i,j,k,icomp) = -phi(i,j+s,k,icomp);
        }
        break;
    }
    case AMREX_LO_DIRICHLET:
    {
        const int NX = amrex::min(blen+1, lo_bc_maxorder(maxorder, bcl, dyinv));
        GpuArray<Real,4> x{-bcl * dyinv, Real(0.5), Real(1.5), Real(2.5)};
        Array2D<Real, 0, 3, 0, 2> coef{};
        for (int r = 0; r <= maxorder-2; ++r) {
            poly_interp_coeff(-Real(0.5), x.data(), r+2, &(coef(0,r)));
        }
        if (mask(i,j,k) == 0 && mask(i,j+s,k) == 1) {
            int order = 1;
            bool has_cutfaces = false;
            for (int r = 0; r <= NX-2; ++r) {
                Real a = area(i,j+(1-side)+s*r,k);
                if (a > Real(0.0)) {
                    ++order;
                    if (a < Real(1.0)) {
                        has_cutfaces = true;
                    }
                } else {
                    break;
                }
            }
            if (has_cutfaces) { order = amrex::min(2,order); }
            if (order == 1) {
                if (inhomog) {
                    phi(i,j,k,icomp) = bcval(i,j,k,icomp);
                } else {
                    phi(i,j,k,icomp) = Real(0.0);
                }
            } else {
                Real tmp = Real(0.0);
                for (int m = 1; m < order; ++m) {
                    tmp += phi(i,j+m*s,k,icomp) * coef(m,order-2);
                }
                phi(i,j,k,icomp) = tmp;
                if (inhomog) {
                    phi(i,j,k,icomp) += bcval(i,j,k,icomp)*coef(0,order-2);
                }
            }
        }
        break;
    }
    default: {}
    }
}

AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebabeclap_apply_bc_z (int side, int i, int j, int k, int blen,
                             Array4<Real> const& phi,
                             Array4<int const> const& mask,
                             Array4<Real const> const& area,
                             BoundCond bct, Real bcl,
                             Array4<Real const> const& bcval,
                             int maxorder, Real dzinv, int inhomog, int icomp) noexcept
{
    const int s = 1-2*side; // +1 for lo and -1 for hi
    switch (bct) {
    case AMREX_LO_NEUMANN:
    {
        if (mask(i,j,k) == 0 && mask(i,j,k+s) == 1) {
            phi(i,j,k,icomp) = phi(i,j,k+s,icomp);
        }
        break;
    }
    case AMREX_LO_REFLECT_ODD:
    {
        if (mask(i,j,k) == 0 && mask(i,j,k+s) == 1) {
            phi(i,j,k,icomp) = -phi(i,j,k+s,icomp);
        }
        break;
    }
    case AMREX_LO_DIRICHLET:
    {
        const int NX = amrex::min(blen+1, lo_bc_maxorder(maxorder, bcl, dzinv));
        GpuArray<Real,4> x{-bcl * dzinv, Real(0.5), Real(1.5), Real(2.5)};
        Array2D<Real, 0, 3, 0, 2> coef{};
        for (int r = 0; r <= maxorder-2; ++r) {
            poly_interp_coeff(-Real(0.5), x.data(), r+2, &(coef(0,r)));
        }
        if (mask(i,j,k) == 0 && mask(i,j,k+s) == 1) {
            int order = 1;
            bool has_cutfaces = false;
            for (int r = 0; r <= NX-2; ++r) {
                Real a = area(i,j,k+(1-side)+s*r);
                if (a > Real(0.0)) {
                    ++order;
                    if (a < Real(1.0)) {
                        has_cutfaces = true;
                    }
                } else {
                    break;
                }
            }
            if (has_cutfaces) { order = amrex::min(2,order); }
            if (order == 1) {
                if (inhomog) {
                    phi(i,j,k,icomp) = bcval(i,j,k,icomp);
                } else {
                    phi(i,j,k,icomp) = Real(0.0);
                }
            } else {
                Real tmp = Real(0.0);
                for (int m = 1; m < order; ++m) {
                    tmp += phi(i,j,k+m*s,icomp) * coef(m,order-2);
                }
                phi(i,j,k,icomp) = tmp;
                if (inhomog) {
                    phi(i,j,k,icomp) += bcval(i,j,k,icomp)*coef(0,order-2);
                }
            }
        }
        break;
    }
    default: {}
    }
}

}

#endif
