import torch
from config import Config
from geometry import DifferentiableGeometry

def test_paper_setup():
    """Test the paper-exact setup"""
    config = Config()
    
    print("Testing paper-exact setup...")
    
    # Create geometry
    geometry = DifferentiableGeometry(config)
    
    # Test pillar widths
    pillar_widths = torch.tensor([
        0.1, 0.15, 0.2, 0.15, 0.1, 0.15, 0.2, #0.15, 0.1, 0.15, 0.2
    ], device=config.DEVICE).unsqueeze(0)
    
    # Test forward pass
    epsilon = geometry.forward(pillar_widths)
    geometry.visualize(pillar_widths, "Paper Test")
    
    print(f"✓ Paper setup working")
    print(f"  Grid: {config.NX}x{config.NY}")
    print(f"  Epsilon range: {epsilon.min():.3f} to {epsilon.max():.3f}")
    
    return geometry, epsilon

if __name__ == '__main__':
    test_paper_setup()