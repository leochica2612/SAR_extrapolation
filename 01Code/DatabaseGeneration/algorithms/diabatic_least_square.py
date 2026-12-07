import numpy as np
from scipy.optimize import least_squares
from .residuals import stability_residuals
from DatabaseGeneration.utils.data_classes import MoninBounds

def adiabatic_least_square_1d(bounds: MoninBounds, heights, wind_speeds, weights,
                    charnock, opt):
    
    u_min, u_max = bounds.u_star_bounds

    # 5. Multi-start optimization
    u_grid = np.linspace(u_min, u_max, bounds.n_u_star)

    best_result = None
    best_cost = np.inf

    loss_methods = {
        "least_squares": "linear",
        "huber": "huber",
        "soft_l1": "soft_l1",
    }
    stability = "n"
    scaled = False
    z_ref = 60.0 # Fallback for the funciton
    for u0 in u_grid:
        result = least_squares(
            stability_residuals,
            x0=[u0],
            args=(heights, wind_speeds, weights, stability,
                scaled, charnock, z_ref),
            bounds=(
                [u_min],
                [u_max],
            ),
            method="trf",
            loss=loss_methods.get(opt, "linear"),
            f_scale=1.0,
            x_scale="jac", #Let the function adapts with Jacobian #[0.1, max(1.0, abs(obu0)) if not scaled else max(0.01, abs(obu0))],
            max_nfev=3000,
        )

        if result.success and np.isfinite(result.cost) and result.cost < best_cost:
            best_cost = float(result.cost)
            best_result = result
    
    if best_result is None: raise RuntimeError("All optimization attempts failed.")
    
    best_info = {
        "cost": best_cost,
        "success": bool(best_result.success),
        "optimality": float(best_result.optimality),
        "nfev": int(best_result.nfev),
        "stability": stability,
    }
    
    u_star_ret = float(best_result.x[0])

    return u_star_ret, best_info

def adiabatic_least_square_2dbis(bounds: MoninBounds, heights, wind_speeds, weights,
                    charnock, opt):
    
    u_min, u_max = bounds.u_star_bounds
    z0_min, z0_max = bounds.charnock_bounds

    # 5. Multi-start optimization
    u_grid = np.linspace(u_min, u_max, bounds.n_u_star)
    z0_grid = np.linspace(z0_min, z0_max, bounds.n_charnock)

    best_result = None
    best_cost = np.inf

    loss_methods = {
        "least_squares": "linear",
        "huber": "huber",
        "soft_l1": "soft_l1",
    }
    stability = "n"
    scaled = False
    z_ref = 60.0 # Fallback for the funciton
    for u0 in u_grid:
        for z0 in z0_grid:
            result = least_squares(
                stability_residuals,
                x0=[u0, z0],
                args=(heights, wind_speeds, weights, stability,
                    scaled, charnock, z_ref),
                bounds=(
                    [u_min, z0_min],
                    [u_max, z0_max],
                ),
                method="trf",
                loss=loss_methods.get(opt, "linear"),
                f_scale=1.0,
                x_scale="jac", #Let the function adapts with Jacobian #[0.1, max(1.0, abs(obu0)) if not scaled else max(0.01, abs(obu0))],
                max_nfev=3000,
            )

            if result.success and np.isfinite(result.cost) and result.cost < best_cost:
                best_cost = float(result.cost)
                best_result = result
    
    if best_result is None: raise RuntimeError("All optimization attempts failed.")
    
    best_info = {
        "cost": best_cost,
        "success": bool(best_result.success),
        "optimality": float(best_result.optimality),
        "nfev": int(best_result.nfev),
        "stability": stability,
    }
    
    u_star_ret = float(best_result.x[0])

    return u_star_ret, best_info

def adiabatic_least_square_2d(bounds: MoninBounds, heights, wind_speeds, weights, stability,
                    scaled, charnock, z_ref, opt):
    
    u_min, u_max = bounds.u_star_bounds
    obu_min, obu_max = bounds.obukhov_bounds

    # 5. Multi-start optimization
    u_grid = np.linspace(u_min, u_max, bounds.n_u_star)
    obu_grid = np.linspace(obu_min, obu_max, bounds.n_obukhov)

    best_result = None
    best_cost = np.inf

    loss_methods = {
        "least_squares": "linear",
        "huber": "huber",
        "soft_l1": "soft_l1",
    }
    for u0 in u_grid:
        for obu0 in obu_grid:
            result = least_squares(
                stability_residuals,
                x0=[u0, obu0],
                args=(heights, wind_speeds, weights, stability,
                    scaled, charnock, z_ref),
                bounds=(
                    [u_min, obu_min],
                    [u_max, obu_max],
                ),
                method="trf",
                loss=loss_methods.get(opt, "linear"),
                f_scale=1.0,
                x_scale="jac", #Let the function adapts with Jacobian #[0.1, max(1.0, abs(obu0)) if not scaled else max(0.01, abs(obu0))],
                max_nfev=3000,
            )

            if result.success and np.isfinite(result.cost) and result.cost < best_cost:
                best_cost = float(result.cost)
                best_result = result
    
    if best_result is None: raise RuntimeError("All optimization attempts failed.")
    
    best_info = {
        "cost": best_cost,
        "success": bool(best_result.success),
        "optimality": float(best_result.optimality),
        "nfev": int(best_result.nfev),
        "stability": stability,
    }
    
    u_star_ret = float(best_result.x[0])
    L_ret = float(best_result.x[1]) if not scaled else float(z_ref/best_result.x[1])

    return L_ret, u_star_ret, best_info

def adiabatic_least_square_3d(bounds: MoninBounds, heights, wind_speeds, weights, stability,
                    scaled, charnock, z_ref, opt):
    
    u_min, u_max = bounds.u_star_bounds
    obu_min, obu_max = bounds.obukhov_bounds
    z0_min, z0_max = bounds.charnock_bounds

    # 5. Multi-start optimization
    u_grid = np.linspace(u_min, u_max, bounds.n_u_star)
    obu_grid = np.linspace(obu_min, obu_max, bounds.n_obukhov)
    z0_grid = np.linspace(z0_min, z0_max, bounds.n_charnock)

    best_result = None
    best_cost = np.inf
    
    loss_methods = {
        "least_squares": "linear",
        "huber": "huber",
        "soft_l1": "soft_l1",
    }
    for u0 in u_grid:
        for obu0 in obu_grid:
            for z0 in z0_grid:
                result = least_squares(
                    stability_residuals,
                    x0=[u0, obu0, z0],
                    args=(heights, wind_speeds, weights, stability,
                        scaled, charnock, z_ref),
                    bounds=(
                        [u_min, obu_min, z0_min],
                        [u_max, obu_max, z0_max],
                    ),
                    method="trf",
                    loss=loss_methods.get(opt, "linear"),
                    f_scale=1.0,
                    x_scale="jac", #Let the Jacobian adapt #[0.1, max(1.0, abs(obu0)) if not scaled else max(0.01, abs(obu0)), 0.01],
                    max_nfev=3000,
                )

                if result.success and np.isfinite(result.cost) and result.cost < best_cost:
                    best_cost = float(result.cost)
                    best_result = result

    if best_result is None: raise RuntimeError("All optimization attempts failed.")
    
    best_info = {
        "cost": best_cost,
        "success": bool(best_result.success),
        "optimality": float(best_result.optimality),
        "nfev": int(best_result.nfev),
        "stability": stability,
    }
    
    u_star_ret = float(best_result.x[0])
    L_ret = float(best_result.x[1]) if not scaled else float(z_ref/best_result.x[1])
    z0_ret = float(best_result.x[2])

    return L_ret, u_star_ret, z0_ret, best_info