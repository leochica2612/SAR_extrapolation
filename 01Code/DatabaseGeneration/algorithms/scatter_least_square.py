import numpy as np
from scipy.optimize import least_squares
from .residuals import scatter_residuals
from DatabaseGeneration.utils.data_classes import CmodBounds

def scatter_least_square_1d(bounds: CmodBounds, wdir, azimuth_look_angle, theta_flat, sigma0_flat, weights_flat,
    loss_opt, gmf_opt, wls_opt):
    # Multi-start optimization
    v_min, v_max = bounds.vel_bounds
    v_grid = np.linspace(v_min, v_max, bounds.n_vel)
    
    best_result = None
    best_cost = np.inf
    all_results = dict()
    iteration = 0
    loss_methods = {"least_squares": "linear", "huber": "huber", "soft_l1": "soft_l1"}
    
    for v0 in v_grid:
        try:
            result = least_squares(
                scatter_residuals,
                x0=[v0],
                args=(wdir, azimuth_look_angle, theta_flat, sigma0_flat, weights_flat, gmf_opt, wls_opt),
                bounds=([v_min], [v_max]),
                loss=loss_methods.get(loss_opt, "linear"),
                f_scale=1.0,
                method='trf',
                x_scale="jac",
                max_nfev=400,
            )

            if result.success and np.isfinite(result.cost):

                all_results[iteration] = {
                    # 'result': result,
                    'phi0': float(wdir),
                    'v0': float(v0),
                    'v_ret': float(result.x[0]),
                    'cost': float(result.cost),
                }

                if result.cost < best_cost:
                    best_cost = result.cost
                    best_result = result

                iteration += 1

        except Exception as exc:
            print(f"Error para v0={v0}: {type(exc).__name__}: {exc}")
            continue
    return best_result
        
def scatter_least_square_2d(bounds: CmodBounds, wdir, azimuth_look_angle, theta_flat, sigma0_flat, weights_flat,
    loss_opt, gmf_opt, wls_opt):
    # Multi-start optimization
    v_min, v_max = bounds.vel_bounds
    v_grid = np.linspace(v_min, v_max, bounds.n_vel)
    
    phi_min, phi_max = bounds.vel_bounds
    phi_grid = np.linspace(phi_min, phi_max, bounds.n_phi)
    
    best_result = None
    best_cost = np.inf
    all_results = dict()
    iteration = 0
    loss_methods = {"least_squares": "linear", "huber": "huber", "soft_l1": "soft_l1"}
    
    for v0 in v_grid:
        for phi0 in phi_grid:
            try:
                result = least_squares(
                    scatter_residuals,
                    x0=[v0, phi0],
                    args=(wdir, azimuth_look_angle, theta_flat, sigma0_flat, weights_flat, gmf_opt, wls_opt),
                    bounds=([v_min, phi_min], [v_max, phi_max]),
                    loss=loss_methods.get(loss_opt, "linear"),
                    f_scale=1.0,
                    method='trf',
                    x_scale="jac",
                    max_nfev=400,
                )

                if result.success and np.isfinite(result.cost):

                    all_results[iteration] = {
                        # 'result': result,
                        'phi0': float(wdir),
                        'v0': float(v0),
                        'v_ret': float(result.x[0]),
                        'phi_ret': float(result.x[1]),
                        'cost': float(result.cost),
                    }

                    if result.cost < best_cost:
                        best_cost = result.cost
                        best_result = result

                    iteration += 1

            except Exception as exc:
                print(f"Error para v0={v0}: {type(exc).__name__}: {exc}")
                continue
    return best_result