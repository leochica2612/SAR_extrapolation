from .wind_profile import diabatic_wind_profile, delta_diabatic_wind_profile
from .cmod5_n import calc_sigma0_cmod5_n, calc_sigma0_s1iw_nr
import numpy as np

def stability_residuals(params,
    heights, wind_speeds, weights, stability,
    delta_v, scaled, z_ref, heights_combination=None):

    if not delta_v and not scaled:
        u_star, L = params
        wind_pred = diabatic_wind_profile(heights, u_star, L, stability)

    elif not delta_v and scaled:
        u_star, eta = params
        wind_pred = diabatic_wind_profile(heights, u_star, eta, z_ref=z_ref, scaled=scaled, stability=stability)

    elif delta_v and not scaled:
        u_star, L = params
        wind_pred = delta_diabatic_wind_profile(z2=heights_combination[:, 0], z1=heights_combination[:, 1],
            u_star=u_star, obu_parameter=L, stability=stability)

    elif delta_v and scaled:
        u_star, eta = params
        wind_pred = delta_diabatic_wind_profile(z2=heights_combination[:, 0], z1=heights_combination[:, 1],
            u_star=u_star, obu_parameter=eta, z_ref=z_ref, scaled=scaled, stability=stability)

    res = np.sqrt(weights) * (wind_pred - wind_speeds)

    return res

def scatter_residuals(params, 
    wdir, azimuth_look_angle, theta, sigma0, sqrt_weights, gmf_opt = 0, wls_opt = 0):
    
    if wls_opt == 0:
        v = float(params[0])
        wind_direction = wdir
        phi_rel = (wind_direction - azimuth_look_angle) # relative angle between wind direction and satellite heading
        phi_rel = (phi_rel + 360.0) % 360.0 # [0°, 360º)
    else:
        v = float(params[0])
        phi_rel = float(params[1])

    def to_db(x):
        return 10.0 * np.log10(np.maximum(x, 1e-12))

    if gmf_opt == 0:
        # CMOD5-N
        sigma0_pred = calc_sigma0_cmod5_n(v, phi_rel, theta) #Using empirical equation
        # Guard against numerical problems.
        sigma0_pred = np.asarray(sigma0_pred, dtype=np.float64)
        res = sigma0_pred - sigma0
    else:
        # S1IW.NR -> Returns the scatter value in dB
        sigma0_pred = calc_sigma0_s1iw_nr(v, theta) #Using empirical equation
        res = sigma0_pred - to_db(sigma0)

    return np.concatenate([np.ravel(sqrt_weights*res)]) #, np.ravel(0.1*sqrt_weights*res_vh)])