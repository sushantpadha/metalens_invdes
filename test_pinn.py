import torch
from config import Config
from unet_pinn import UNetPINN
from geometry import DifferentiableGeometry

def test_basic_functionality():
    """Quick test to verify components work together"""
    config = Config()
    
    # Test geometry generation
    geometry = DifferentiableGeometry(
        nx=64, ny=32,
        period=config.PERIOD, 
        pillar_height=config.PILLAR_HEIGHT,
        epsilon_pillar=config.EPSILON_PILLAR,
        dx=0.02, dy=0.02
    )
    
    # Generate random pillars
    pillar_widths = torch.rand(config.NUM_PILLARS) * \
                   (config.MAX_WIDTH - config.MIN_WIDTH) + config.MIN_WIDTH
    
    epsilon = geometry(pillar_widths.unsqueeze(0))
    print(f"Epsilon shape: {epsilon.shape}")
    
    # Test UNet
    pinn = UNetPINN()
    output = pinn(epsilon)
    print(f"UNet output shape: {output.shape}")
    
    print("Basic functionality test passed!")

if __name__ == '__main__':
    test_basic_functionality()