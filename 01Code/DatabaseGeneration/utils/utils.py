import numpy as np
import xarray as xr
from scipy.interpolate import LinearNDInterpolator

def interpolate_theta_geographic(tile, lat_window, lon_window):
    # Tie-point data
    theta = tile["incident_angle"].values.astype(float)
    lat_tp = tile["latitude"].values.astype(float)
    lon_tp = tile["longitude"].values.astype(float)

    # Valid tie-points
    valid = (np.isfinite(theta) & np.isfinite(lat_tp) & np.isfinite(lon_tp))

    points = np.column_stack((lon_tp[valid], lat_tp[valid]))

    values = theta[valid]

    # Geographic interpolator
    interpolator = LinearNDInterpolator(points, values, fill_value=np.nan)

    # Interpolate at SAR window coordinates
    query_points = np.column_stack((lon_window.ravel(), lat_window.ravel()))

    theta_window = interpolator(query_points)

    return theta_window.reshape(lat_window.shape)

def check_tile_for_wind_retrieve(tile: xr.Dataset, scatter_var:str, gmf_opt: int):
    if gmf_opt == 0:
        sigma = tile[scatter_var]
    else:
        sigma = tile["Sigma0_VH"]
    
    # if "y" not in sigma.coords or "x" not in sigma.coords:
    #     return None, "Not y and x in sigma.coords", None, None, None, None
    if sigma.ndim != 2:
        return None, "More or less than 2 dimensions", None, None, None, None
        
    # SAR geographical coordinates
    # Retrieve lat and lon for each SAR pixel a put in an array
    lats = tile["lat"]
    lons = tile["lon"]
    lat_array = np.asarray(lats.values, dtype=np.float64)
    lon_array = np.asarray(lons.values, dtype=np.float64)
    
    if lat_array.shape != sigma.shape or lon_array.shape != sigma.shape:
        return None, "Differences between sigmas and lat/lon", None, None, None, None
        
    
    # 3. Platform heading (satellite fligh heading)
    heading_raw = tile['platform_heading'].values

    try:
        platform_heading = float(np.asarray(heading_raw).item())
    except (TypeError, ValueError):
        raise ValueError(f"Could not convert platform_heading={heading_raw!r} to float.")
    
    return sigma, lat_array, lon_array, platform_heading

def windows_for_tile(level:int, x_idx:int, y_idx:int, nx, ny):
    if level < 1:
        return None, None
    
    y_min = y_idx - level
    y_max = y_idx + level + 1
    x_min = x_idx - level
    x_max = x_idx + level + 1
    y_min = max(0, y_min)
    y_max = min(ny, y_max)
    x_min = max(0, x_min)
    x_max = min(nx, x_max)
    
    return (y_min, x_min), (y_max, x_max)

def dist(lat_array, lon_array, lat0, lon0):
    R = 6_371_000.0  # Earth radius in meters
    # Find closest pixel
    lat0_rad = np.deg2rad(lat0)
    dx = R * np.cos(lat0_rad) * np.deg2rad(lon_array - lon0)
    dy = R * np.deg2rad(lat_array - lat0)
    distance2_m = dx**2 + dy**2
    invalid = ~np.isfinite(lat_array) | ~np.isfinite(lon_array)
    distance2_m[invalid] = np.inf
    return distance2_m
    

def dist_and_closest_pixel(lat_array, lon_array, lat0, lon0):
    distance2_m = dist(lat_array, lon_array, lat0, lon0)
    y_idx, x_idx = np.unravel_index(np.argmin(distance2_m), distance2_m.shape)
    
    return y_idx, x_idx, distance2_m

def values_windows(array, minimums, maximums):
    return np.asarray(array[minimums[0]:maximums[0], minimums[1]:maximums[1]],dtype=np.float64)

def return_weight(weighting, sigma, distance2):
    weighted_sar_mean = None
    # Valid pixels
    valid = np.isfinite(sigma)
    
    if weighting is None:
        # No weighting: ordinary least squares
        weights_window = np.ones_like(sigma, dtype=np.float64)
        
    elif weighting == "uniform":
        # Flat distribution, normalized to sum to 1
        weights_window = np.zeros_like(sigma, dtype=np.float64)
        weights_window[valid] = 1.0
        weight_sum = weights_window.sum()
        if weight_sum == 0: return None
        weights_window /= weight_sum
        
    elif weighting == "inverse_distance2":
        weights_window = np.zeros_like(sigma, dtype=np.float64)
        weights_window[valid] = 1.0 / np.maximum(distance2[valid], 1.0)
        
    elif weighting == "sigma":
        weights_window = np.zeros_like(sigma, dtype=np.float64)
        valid_sigma = np.isfinite(sigma) & (sigma > 0)
        weights_window[valid_sigma] = 1.0 / sigma[valid_sigma]
    
    elif weighting == "sar_mean":
        weights_window = np.zeros_like(sigma, dtype=np.float64)
        if not np.any(valid):
            return None, weighted_sar_mean
        sar_mean = np.nanmean(sigma)
        std = np.nanstd(sigma)

        if not np.isfinite(std) or std == 0:
            return None, weighted_sar_mean

        weights_window[valid] = np.exp(-0.5 * ((sigma[valid] - sar_mean) / std) ** 2)
        
        # New weighted SAR mean
        weighted_sar_mean = np.sum(weights_window[valid] * sigma[valid]) / np.sum(weights_window[valid])
        
    else:
        return None, weighted_sar_mean
    
    return np.sqrt(weights_window), weighted_sar_mean

def return_monin_bounds(z_ref: float = 60.0, scaled: bool = False):
        low_level = 0.1
        intermediate_level = 500.0
        upper_level = 3000.0
        
        if scaled:
            fits = [
                ("u", (z_ref/-low_level, z_ref/-intermediate_level)),
                ("nu", (z_ref/-intermediate_level, z_ref/-upper_level)),
                ("ns", (z_ref/upper_level, z_ref/intermediate_level)),
                ("s", (z_ref/intermediate_level, z_ref/low_level))
            ]
        else:
            fits = [
                ("u", (-intermediate_level, -low_level)),
                ("nu", (-upper_level, -intermediate_level)),
                ("ns", (intermediate_level, upper_level)),
                ("s", (low_level, intermediate_level)),
            ]
        return fits


def calculate_bearing(lat1, lon1, lat2, lon2):
    """
    Calculate initial geodesic bearing.
    Convention: clockwise from geographic North (0-360).
    """
    lat1, lat2 = np.radians(lat1), np.radians(lat2)
    dlon = np.radians(lon2 - lon1)

    x = np.sin(dlon) * np.cos(lat2)
    y = (np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon))
    return (np.degrees(np.arctan2(x, y)) + 360) % 360


def angular_difference(a, b):
    """Smallest absolute angular difference (0-180 degrees)."""
    return abs((a - b + 180) % 360 - 180)


def axis_difference(a, b):
    """
    Angular difference between two unoriented axes.
    Bearings separated by 180 degrees represent the same axis.
    Result: 0-90 degrees.
    """
    return min(angular_difference(a, b), angular_difference(a, (b + 180.0) % 360.0))


def calculate_tile_geometry(lat_array, lon_array, platform_heading):
    """
    Estimate Sentinel-1 image geometry using geographic
    corner coordinates and platform heading.
    """
    lat_array = np.asarray(lat_array, dtype=np.float64)
    lon_array = np.asarray(lon_array, dtype=np.float64)

    UL = (lat_array[0, 0], lon_array[0, 0])
    UR = (lat_array[0, -1], lon_array[0, -1])
    LL = (lat_array[-1, 0], lon_array[-1, 0])
    LR = (lat_array[-1, -1], lon_array[-1, -1])

    # --------------------------------------------------
    # 4. Calculate image edge bearings
    # --------------------------------------------------

    top_1 = calculate_bearing(*UL, *UR)
    bottom_1 = calculate_bearing(*LL, *LR)

    top_2 = calculate_bearing(*UL, *LL)
    bottom_2 = calculate_bearing(*UR, *LR)

    edges  = [top_1, bottom_1, top_2, bottom_2]
    differences = [axis_difference(edge, platform_heading) for edge in edges ]
    position = int(np.argmin(differences))
    if position in [0,1]:
        azimuth_top = (top_1 + 360.0) % 360.0
        azimuth_bottom = (bottom_1 + 360.0) % 360.0
        range_left = (top_2 + 360.0) % 360.0
        range_right = (bottom_2 + 360.0) % 360.0
    else:
        azimuth_top = (top_2 + 360.0) % 360.0
        azimuth_bottom = (bottom_2 + 360.0) % 360.0
        range_left = (top_1 + 360.0) % 360.0
        range_right = (bottom_1 + 360.0) % 360.0
    
    if abs(azimuth_top - azimuth_bottom) > 180:
        if azimuth_top < azimuth_bottom:
            azimuth_top += 360.0
        else:
            azimuth_bottom += 360.0
            
    if abs(range_left - range_right) > 180:
        if range_left < range_right:
            range_left += 360.0
        else:
            range_right += 360.0
    
    return np.mean([azimuth_top, azimuth_bottom]), np.mean([range_left, range_right])
