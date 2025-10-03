import torch
import torch.nn as nn
import numpy as np

"""
define diff geometry map (convert cylinder widths to differentiable mesh)
"""
class DifferentiableGeometry(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.device = config.DEVICE
        
        # Create coordinate grids matching paper domain
        x_coords = torch.linspace(config.X_MIN, config.X_MAX, config.NX, device=self.device)
        y_coords = torch.linspace(config.Y_MIN, config.Y_MAX, config.NY, device=self.device)
        self.X, self.Y = torch.meshgrid(x_coords, y_coords, indexing='ij')
        
        print(f"Geometry: {config.NX}x{config.NY} grid, {config.NUM_PILLARS} pillars")
        
    def soft_rectangle(self, center_x, center_y, width, height, beta=200):
        """Paper's smooth rectangle using double sigmoid (Supplementary Note 4)"""
        # Distance from center
        dist_x = torch.abs(self.X - center_x)
        dist_y = torch.abs(self.Y - center_y)
        
        # Double sigmoid for smooth rectangle (more stable than softmax)
        rectangle_x = torch.sigmoid(beta * (width/2 - dist_x))
        rectangle_y = torch.sigmoid(beta * (height/2 - dist_y))
        
        return rectangle_x * rectangle_y

    def forward(self, pillar_widths):
        """Convert pillar widths to dielectric distribution - paper exact"""
        batch_size = pillar_widths.shape[0]
        
        # Initialize epsilon (background is air)
        epsilon = torch.ones(batch_size, 1, self.config.NX, self.config.NY, 
                           device=pillar_widths.device)
        
        # Paper: 11 pillars centered in domain
        num_pillars = pillar_widths.shape[1]
        total_width = num_pillars * self.config.PERIOD
        start_x = -total_width / 2 + self.config.PERIOD / 2
        
        # Pillar centers along x
        pillar_centers_x = start_x + torch.arange(num_pillars, device=pillar_widths.device) * self.config.PERIOD
        
        # Pillars centered vertically
        pillar_center_y = 0.0
        
        for i in range(num_pillars):
            width = pillar_widths[0, i]
            
            # Create smooth rectangle using paper's method
            pillar_mask = self.soft_rectangle(
                center_x=pillar_centers_x[i],
                center_y=pillar_center_y,
                width=width,
                height=self.config.PILLAR_HEIGHT,
                beta=200  # Matches paper sharpness
            )
            
            # Set dielectric constant (SiN: ε=4)
            epsilon[:, 0] += (self.config.EPSILON_PILLAR - 1.0) * pillar_mask
            
        return epsilon

    def visualize(self, pillar_widths, title="Dielectric Distribution"):
        """Visualize geometry for debugging"""
        import matplotlib.pyplot as plt
        
        epsilon = self.forward(pillar_widths)
        eps_np = epsilon[0, 0].detach().cpu().numpy()
        
        plt.figure(figsize=(12, 4))
        plt.imshow(eps_np.T, 
                  extent=[self.config.X_MIN, self.config.X_MAX, self.config.Y_MAX, self.config.Y_MIN], 
                  cmap='viridis', aspect='auto')
        plt.colorbar(label='ε')
        plt.xlabel('x [μm]')
        plt.ylabel('y [μm]')
        plt.title(f'{title} - {self.config.NX}x{self.config.NY}')
        plt.tight_layout()
        plt.show()
        
        return eps_np


if __name__ == "__main__":
    g = DifferentiableGeometry(
            nx=64, ny=32,
            period=0.443,
            pillar_height=0.6,
            epsilon_pillar=4.0,
            dx=0.02, dy=0.02,
        )
    g.visualize_geometry(
        torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.4, 0.3, 0.2, 0.1, 0.7, 0.9]]) * (0.2215 - 0.075) + 0.075
    )