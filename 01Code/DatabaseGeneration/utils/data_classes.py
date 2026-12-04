from dataclasses import dataclass

@dataclass
class FINO1Coordinates:
    latitude: float
    longitude: float
    
    pixel_x: float | None = None
    pixel_y: float | None = None

@dataclass    
class CmodBounds:
    vel_bounds: tuple[float, float]
    n_vel: int
    
    phi_bounds: tuple[float, float]
    n_phi: int
    
@dataclass    
class MoninBounds:
    u_star_bounds: tuple[float, float]
    n_u_star: int
    
    n_obukhov: int
    
    charnock_bounds: tuple[float, float]
    n_charnock: int
    
    obukhov_bounds: tuple[float, float] | None = None