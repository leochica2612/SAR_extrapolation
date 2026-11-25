from dataclasses import dataclass

@dataclass
class FINO1Coordinates:
    latitude: float
    longitude: float
    
    pixel_x: float | None = None
    pixel_y: float | None = None

@dataclass    
class RetrievalBounds:
    vel_bounds: tuple[float, float]
    n_vel: int
    
    phi_bounds: tuple[float, float]
    n_phi: int