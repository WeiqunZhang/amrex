#ifndef AMREX_EB_STATE_REDIST_SLOPE_LIMITER_K_H_
#define AMREX_EB_STATE_REDIST_SLOPE_LIMITER_K_H_

namespace amrex {

AMREX_GPU_DEVICE AMREX_FORCE_INLINE
amrex::Real
amrex_calc_alpha_stencil(Real q_hat, Real q_max, Real q_min, Real state) noexcept
{
#ifdef AMREX_USE_FLOAT
    constexpr Real epsilon = amrex::Real(1.e-6);
#else
    constexpr Real epsilon = 1.e-12;
#endif

    const Real sml = epsilon*amrex::max(amrex::Math::abs(q_max),amrex::Math::abs(q_min));
    Real alpha;

    if ((q_hat-state) > sml) {
        alpha = amrex::min(1.0_rt,(q_max-state)/(q_hat-state));
    } else if ((q_hat-state) < -sml) {
        alpha = amrex::min(1.0_rt,(q_min-state)/(q_hat-state));
    } else {
        alpha = 1.0_rt;
    }
    return alpha;
}

/**
 * \brief Limit the slopes of cell (i,j,k) so that the values extrapolated to its connected
 * neighbors stay between the cell value and the neighbor value.
 *
 * The first ghost cell outside an ext_dir/hoextrap face holds the value on the domain face.
 * It is located there, as in amrex_calc_slopes_extdir_eb. All other data are at \p ccent.
 *
 * \param edlo_x, edhi_x (and y, z) is the low/high domain face ext_dir or hoextrap?
 * \param domlo_x, domhi_x (and y, z) first and last cell of the domain.
 */
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void
amrex_apply_centroid_limiter(int i, int j, int k, int n,
                             amrex::Array4<amrex::Real const> const& state,
                             amrex::Array4<amrex::EBCellFlag const> const& flag,
                             AMREX_D_DECL(amrex::Real& slope_x,
                                          amrex::Real& slope_y,
                                          amrex::Real& slope_z),
                             amrex::Array4<amrex::Real const> const& ccent,
                             AMREX_D_DECL(amrex::Array4<amrex::Real const> const& fcx,
                                          amrex::Array4<amrex::Real const> const& fcy,
                                          amrex::Array4<amrex::Real const> const& fcz),
                             AMREX_D_DECL(bool edlo_x, bool edlo_y, bool edlo_z),
                             AMREX_D_DECL(bool edhi_x, bool edhi_y, bool edhi_z),
                             AMREX_D_DECL(int domlo_x, int domlo_y, int domlo_z),
                             AMREX_D_DECL(int domhi_x, int domhi_y, int domhi_z)) noexcept
{
#ifdef AMREX_USE_FLOAT
    constexpr Real epsilon = amrex::Real(1.e-6);
#else
    constexpr Real epsilon = 1.e-12;
#endif

    // Early exit optimization: Skip limiting for zero slopes
    // Zero slopes mean constant reconstruction, which never needs limiting
#if (AMREX_SPACEDIM == 2)
    if (slope_x == 0.0 && slope_y == 0.0) {
        return;
    }
#elif (AMREX_SPACEDIM == 3)
    if (slope_x == 0.0 && slope_y == 0.0 && slope_z == 0.0) {
        return;
    }
#endif

    AMREX_D_TERM(amrex::Real xalpha = 1.0;,
                 amrex::Real yalpha = 1.0;,
                 amrex::Real zalpha = 1.0;);

    // Is this cell next to an ext_dir/hoextrap face?
    AMREX_D_TERM(bool const at_xlo = edlo_x && i == domlo_x;
                 bool const at_xhi = edhi_x && i == domhi_x;,
                 bool const at_ylo = edlo_y && j == domlo_y;
                 bool const at_yhi = edhi_y && j == domhi_y;,
                 bool const at_zlo = edlo_z && k == domlo_z;
                 bool const at_zhi = edhi_z && k == domhi_z;);
    bool const at_extdir = AMREX_D_TERM(   at_xlo || at_xhi,
                                        || at_ylo || at_yhi,
                                        || at_zlo || at_zhi);

    // Compute the limiters needed to keep the predicted q_hat between the max and min
#if (AMREX_SPACEDIM == 2)
    int kk = 0;
#elif (AMREX_SPACEDIM == 3)
#if defined(AMREX_USE_GPU)
#pragma unroll 1
#endif
    for(int kk(-1); kk<=1; kk++)
#endif
    {
#if defined(AMREX_USE_GPU)
#pragma unroll 1
#endif
     for(int jj(-1); jj<=1; jj++){
#if defined(AMREX_USE_GPU)
#pragma unroll 1
#endif
      for(int ii(-1); ii<=1; ii++){
        Real alpha = amrex::max(xalpha,yalpha);
#if (AMREX_SPACEDIM == 3)
        alpha = amrex::max(alpha,zalpha);
#endif
        if (flag(i,j,k).isConnected(ii,jj,kk) && alpha > 0.0)
        {
            AMREX_D_TERM(Real delta_x = ccent(i+ii,j+jj,k+kk,0) -  ccent(i,j,k,0) + static_cast<Real>(ii);,
                         Real delta_y = ccent(i+ii,j+jj,k+kk,1) -  ccent(i,j,k,1) + static_cast<Real>(jj);,
                         Real delta_z = ccent(i+ii,j+jj,k+kk,2) -  ccent(i,j,k,2) + static_cast<Real>(kk););

            if (at_extdir)
            {
                // Neighbors outside an ext_dir/hoextrap face are on the face, at the face centroid.
                // Neighbors outside two or more of them are on the domain edge or corner.
                AMREX_D_TERM(bool const out_x = (at_xlo && ii == -1) || (at_xhi && ii == 1);,
                             bool const out_y = (at_ylo && jj == -1) || (at_yhi && jj == 1);,
                             bool const out_z = (at_zlo && kk == -1) || (at_zhi && kk == 1););
#if (AMREX_SPACEDIM == 2)
                if (out_x && !out_y) {
                    delta_y = fcx(i+(ii+1)/2,j+jj,k,0) - ccent(i,j,k,1) + static_cast<Real>(jj);
                } else if (out_y && !out_x) {
                    delta_x = fcy(i+ii,j+(jj+1)/2,k,0) - ccent(i,j,k,0) + static_cast<Real>(ii);
                }
#else
                if (out_x && !out_y && !out_z) {
                    int const iface = i+(ii+1)/2;
                    delta_y = fcx(iface,j+jj,k+kk,0) - ccent(i,j,k,1) + static_cast<Real>(jj);
                    delta_z = fcx(iface,j+jj,k+kk,1) - ccent(i,j,k,2) + static_cast<Real>(kk);
                } else if (out_y && !out_x && !out_z) {
                    int const jface = j+(jj+1)/2;
                    delta_x = fcy(i+ii,jface,k+kk,0) - ccent(i,j,k,0) + static_cast<Real>(ii);
                    delta_z = fcy(i+ii,jface,k+kk,1) - ccent(i,j,k,2) + static_cast<Real>(kk);
                } else if (out_z && !out_x && !out_y) {
                    int const kface = k+(kk+1)/2;
                    delta_x = fcz(i+ii,j+jj,kface,0) - ccent(i,j,k,0) + static_cast<Real>(ii);
                    delta_y = fcz(i+ii,j+jj,kface,1) - ccent(i,j,k,1) + static_cast<Real>(jj);
                }
#endif
                AMREX_D_TERM(if (out_x) { delta_x = Real(0.5)*static_cast<Real>(ii) - ccent(i,j,k,0); },
                             if (out_y) { delta_y = Real(0.5)*static_cast<Real>(jj) - ccent(i,j,k,1); },
                             if (out_z) { delta_z = Real(0.5)*static_cast<Real>(kk) - ccent(i,j,k,2); })
            }

            Real q_hat = state(i,j,k,n) + AMREX_D_TERM(  delta_x * slope_x,
                                                       + delta_y * slope_y,
                                                       + delta_z * slope_z);

            Real q_max = amrex::max(state(i+ii,j+jj,k+kk,n),state(i,j,k,n));
            Real q_min = amrex::min(state(i+ii,j+jj,k+kk,n),state(i,j,k,n));

            if ( q_hat-q_max > amrex::Math::abs(epsilon*q_max) || q_hat-q_min < -1.0*amrex::Math::abs(epsilon*q_min) )
            {
                Real new_lim = amrex_calc_alpha_stencil(q_hat, q_max, q_min, state(i,j,k,n));

                if (amrex::Math::abs(delta_x) > epsilon) { xalpha = amrex::min(xalpha,new_lim); }
                if (amrex::Math::abs(delta_y) > epsilon) { yalpha = amrex::min(yalpha,new_lim); }
#if (AMREX_SPACEDIM == 3)
                if (amrex::Math::abs(delta_z) > epsilon) { zalpha = amrex::min(zalpha,new_lim); }
#endif
            }
        }
      }
     }
    }

    AMREX_D_TERM(slope_x *= xalpha;,
                 slope_y *= yalpha;,
                 slope_z *= zalpha;);
}

//! Version without ext_dir/hoextrap faces: all data are at \p ccent.
AMREX_GPU_DEVICE AMREX_FORCE_INLINE
void
amrex_apply_centroid_limiter(int i, int j, int k, int n,
                             amrex::Array4<amrex::Real const> const& state,
                             amrex::Array4<amrex::EBCellFlag const> const& flag,
                             AMREX_D_DECL(amrex::Real& slope_x,
                                          amrex::Real& slope_y,
                                          amrex::Real& slope_z),
                             amrex::Array4<amrex::Real const> const& ccent) noexcept
{
    amrex::Array4<amrex::Real const> const fc{}; // not used
    amrex_apply_centroid_limiter(i,j,k,n,state,flag,
                                 AMREX_D_DECL(slope_x,slope_y,slope_z),ccent,
                                 AMREX_D_DECL(fc,fc,fc),
                                 AMREX_D_DECL(false,false,false),
                                 AMREX_D_DECL(false,false,false),
                                 AMREX_D_DECL(0,0,0), AMREX_D_DECL(0,0,0));
}

}

#endif
