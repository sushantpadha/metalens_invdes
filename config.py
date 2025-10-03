import torch
import numpy as np

"""
Pillars laid out in fashion:

=============================== J (source current)

(z is perp to plane)
+-> x
y     |||   ||    |||    |||
      |||   ||    |||    |||

      
at fixed period fixed heights, variable widths

"""

class Config:
    # Optical parameters
    WAVELENGTH = 0.633
    PERIOD = 0.443
    OMEGA = 2 * np.pi * 3e8 / (WAVELENGTH * 1e-6)
    k0 = 2 *np.pi / WAVELENGTH
    
    # Material parameters
    EPSILON_PILLAR = 4.0
    EPSILON_BACKGROUND = 1.0
    PILLAR_HEIGHT = 0.6
    
    # Paper exact grid: 12 periods x, 6 periods y, 16 pixels/period
    PIXELS_PER_PERIOD = 8
    NUM_PERIODS_X = 8
    NUM_PERIODS_Y = 6
    NX = NUM_PERIODS_X * PIXELS_PER_PERIOD  # 192
    NY = NUM_PERIODS_Y * PIXELS_PER_PERIOD  # 96
    
    # Paper domain: x ∈ [-6p, 6p], y ∈ [-1.5p, 1.5p]
    X_MIN = -4 * PERIOD  # -2.658 μm
    X_MAX = 4 * PERIOD   # 2.658 μm  
    Y_MIN = -1.5 * PERIOD  # -0.6645 μm
    Y_MAX = 1.5 * PERIOD   # 0.6645 μm
    
    # Grid spacing
    DX = (X_MAX - X_MIN) / (NX - 1)
    DY = (Y_MAX - Y_MIN) / (NY - 1)
    
    # Supercell parameters
    NUM_PILLARS = 7
    MIN_WIDTH = 0.075   # μm
    MAX_WIDTH = 0.2215  # μm (half period)
    
    # Training parameters
    BATCH_SIZE = 10
    LEARNING_RATE = 5e-4
    # NUM_EPOCHS = 50_000
    NUM_EPOCHS = 1000

    # Scaling for network field outputs to keep residual magnitudes reasonable
    FIELD_SCALE = 1e-3
    
    # Device management
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
    # DEVICE = 'cpu'
    
    def __init__(self):
        print(f"Using device: {self.DEVICE}")
        if self.DEVICE == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name()}")