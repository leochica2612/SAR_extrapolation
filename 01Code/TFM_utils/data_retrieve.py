from dataclasses import dataclass, field
from typing import Literal

@dataclass
class Data_Retrieved_per_file:
    # Data information
    map_number: int | None = None # internal mapping
    row_db: int | None = None

    # Wind information
    heights: list[float] | None = None
    wind_real: list[float] | None = None # value for each height
    theta: list[float] | None = None # Degrees
    wind_variance: list[float] | None = None # value for each height
    wind_retrieved_10m: dict[int, float] = field(default_factory=dict) # value for each level # Neutral from SAR
    
    # Directions
    wind_direction_to: float | None = None # Degrees
    wind_direction_from: float | None = None # Degrees
    
    platform_heading: float | None = None # Degrees
    platform_azimuth: float | None = None # Degrees
    right_looking: float | None = None # Degrees
    look_estimated: float | None = None # Degrees
    look_predicted: float | None = None # Degrees
    check_platform: float | None = None # Degrees
    
    phi_relative: float | None = None # Degrees

    # Atmospheric information
    L_real: float | None = None
    L_retrieved: float | None = None
    u_star_retrieved: float | None = None
    stability: str | None = None

    # Wind velocity from profile extrapolation
    wind_new_value_10m: float | None = None # Recomputed from vertical wind profile
    u_star_neutral: float | None = None # Computed from SAR wind velocity
    wind_new_value_10m_neutral: float | None = None # Neutralizing wind vertical profile value
    
    # Sigma extractions
    sigma_expected: float | None = None
    sigma_sars: list[float] | None = None
    sigma_sars_mean: float | None = None
    sigma_sars_mean_original: float | None = None
    sigma_vv_p75: float | None = None
    sigma_vv_p25: float | None = None
    
    # Flag
    flag: Literal["NONE", "S1WR", "NOISE"] = "NONE"


@dataclass
class Data_Retrieved:
    results: dict[str, Data_Retrieved_per_file] = field(default_factory=dict) # [filename, dict]
    