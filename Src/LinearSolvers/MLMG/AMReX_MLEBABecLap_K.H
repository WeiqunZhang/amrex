#ifndef AMREX_MLEBABECLAP_K_H_
#define AMREX_MLEBABECLAP_K_H_
#include <AMReX_Config.H>

#include <AMReX_MLLinOp_K.H>

#include <AMReX_EBCellFlag.H>

#if (AMREX_SPACEDIM == 2)
#include <AMReX_MLEBABecLap_2D_K.H>
#else
#include <AMReX_MLEBABecLap_3D_K.H>
#endif

namespace amrex {

//! Value of ghost cell \p g outside the faces of the grids given by the nonzero
//! \p o, from cells outside one face less. Null \p bv means homogeneous BC.
template <typename F>
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
Real mlebabeclap_edge_value (IntVect const& g, IntVect const& o, IntVect const& len,
                             Array4<int const> const& mask,
                             GpuArray<Array4<Real const>,AMREX_SPACEDIM> const& area,
                             GpuArray<int,AMREX_SPACEDIM> const& bct,
                             GpuArray<Real,AMREX_SPACEDIM> const& bcl,
                             GpuArray<Array4<Real const>,AMREX_SPACEDIM> const& bv,
                             int icomp, F const& phi) noexcept
{
    GpuArray<Real,AMREX_SPACEDIM> w, wb;
    GpuArray<bool,AMREX_SPACEDIM> extrap;
    mlebabeclap_edge_weights(g, o, len, [&] (IntVect const& q) { return mask(q) != 0; },
                             area, bct, bcl, w, wb, extrap);
    Real r = Real(0.0);
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (w[d] == Real(0.0) && wb[d] == Real(0.0)) { continue; }
        IntVect q = g;
        q[d] -= o[d];
        r += w[d]*phi(q,d);
        if (bv[d] && wb[d] != Real(0.0)) {
            IntVect p = g;
            for (int t = 0; t < AMREX_SPACEDIM; ++t) {
                if (t != d) { p[t] -= o[t]; }
            }
            Real const b0 = bv[d](p,icomp);
            Real b = b0;
            for (int t = 0; t < AMREX_SPACEDIM; ++t) {
                if (extrap[d] && t != d && o[t] != 0) {
                    q = p;
                    q[t] -= o[t];
                    b += b0 - bv[d](q,icomp);
                }
            }
            r += wb[d]*b;
        }
    }
    return r;
}

//! Fill ghost cell \p g outside the faces of the box given by the nonzero \p o,
//! if the inner cells in these directions are not on the grids either.
AMREX_GPU_HOST_DEVICE AMREX_FORCE_INLINE
void mlebabeclap_fill_edge (IntVect const& g, IntVect const& o, IntVect const& len,
                            Array4<Real> const& phi, Array4<int const> const& mask,
                            GpuArray<Array4<Real const>,AMREX_SPACEDIM> const& area,
                            GpuArray<int,AMREX_SPACEDIM> const& bct,
                            GpuArray<Real,AMREX_SPACEDIM> const& bcl,
                            GpuArray<Array4<Real const>,AMREX_SPACEDIM> const& bv,
                            int icomp) noexcept
{
    if (mask(g) != 0) { return; }
    IntVect const c = g - o; // in the box
    int nout = 0;
    IntVect ob(0); // the faces of the grids, not only of the box
    int nb = 0;
    for (int d = 0; d < AMREX_SPACEDIM; ++d) {
        if (o[d] == 0) { continue; }
        ++nout;
        IntVect q = g;
        q[d] -= o[d];
        if (mask(q) != 0) { return; } // filled by the functions below
        q = c;
        q[d] += o[d];
        if (mask(q) == 0) {
            ob[d] = o[d];
            ++nb;
        }
    }
    if (nb < 2 || (nb < nout && mask(g-ob) == 0)) { return; }

    auto face_value = [&] (IntVect const& q, int) { return phi(q,icomp); };
#if (AMREX_SPACEDIM == 3)
    if (nb == 3) {
        phi(g,icomp) = mlebabeclap_edge_value(g, ob, len, mask, area, bct, bcl, bv, icomp,
            [&] (IntVect const& q, int d)
            {
                IntVect oe = ob;
                oe[d] = 0;
                return mlebabeclap_edge_value(q, oe, len, mask, area, bct, bcl, bv, icomp,
                                              face_value);
            });
        return;
    }
#endif
    phi(g,icomp) = mlebabeclap_edge_value(g, ob, len, mask, area, bct, bcl, bv, icomp, face_value);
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
