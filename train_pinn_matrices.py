import torch
import torch.nn as nn
import pytorch_lightning as pl
from pytorch_lightning.callbacks import ModelCheckpoint
import numpy as np
from config import Config
from torch.utils.data import Dataset, DataLoader
from unet_pinn import UNetPINN
from geometry import DifferentiableGeometry
from fdfd_operators_fixed import EfficientFDFDLoss

# https://lightning.ai/pages/blog/pl-tutorial-and-overview/
class PINNTrainer(pl.LightningModule):
    """Uses precomputed matrices like the paper"""
    
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.save_hyperparameters()
        
        # Track losses
        self.train_losses = []

        # Neural network
        self.pinn = UNetPINN(in_channels=1, out_channels=2)
        self.pinn.to(self.config.DEVICE)

        # Geometry generator
        self.geometry = DifferentiableGeometry(
            config,
            # nx=64, ny=32,
            # period=config.PERIOD,
            # pillar_height=config.PILLAR_HEIGHT,
            # epsilon_pillar=config.EPSILON_PILLAR,
            # dx=0.02, dy=0.02,
        )

        # Efficient FDFD loss
        self.fdfd_loss = EfficientFDFDLoss(config)
        
    def training_step(self, batch, batch_idx):
        # Generate random pillar widths (data-free approach)
        pillar_widths = torch.rand(self.config.NUM_PILLARS, device=self.config.DEVICE) * \
                       (self.config.MAX_WIDTH - self.config.MIN_WIDTH) + self.config.MIN_WIDTH

        # Convert to dielectric distribution
        epsilon = self.geometry(pillar_widths.unsqueeze(0))
        epsilon = epsilon.to(self.config.DEVICE)
        # print("Epsilon: ", epsilon.shape)
        # print()

        # Neural network prediction
        predicted_fields = self.pinn(epsilon)
        # print("Predicted fields: ", predicted_fields.shape)
        # print()

        # Physics-informed loss using precomputed matrices
        loss = self.fdfd_loss.compute_loss(epsilon, predicted_fields)

        self.log('train_loss', loss, prog_bar=True)
        self.train_losses.append(loss.item())
        
        return loss
    
    def on_train_epoch_end(self):
        """Print progress"""
        if self.current_epoch % 100 == 0:
            avg_loss = np.mean(self.train_losses[-100:]) if len(self.train_losses) >= 100 else np.mean(self.train_losses)
            print(f'Epoch {self.current_epoch}, Average Loss: {avg_loss:.6f}')
    
    def configure_optimizers(self):
        return torch.optim.Adam(self.pinn.parameters(), lr=self.config.LEARNING_RATE)

def main():
    config = Config()

    class DummyDataset(Dataset):
        def __init__(self, num_samples=1000):
            self.num_samples = num_samples
            
        def __len__(self):
            return self.num_samples
        
        def __getitem__(self, idx):
            return torch.tensor([0.0])
    
    # Initialize trainer
    model = PINNTrainer(config)
    
    # Setup checkpointing
    checkpoint_callback = ModelCheckpoint(
        monitor='train_loss',
        dirpath='checkpoints/',
        filename='pinn-matrix-{epoch:02d}-{train_loss:.2f}',
        save_top_k=3,
        mode='min',
        every_n_epochs=100,
    )

    # Create dataloader
    train_dataset = DummyDataset(num_samples=config.NUM_EPOCHS)
    train_loader = DataLoader(train_dataset, batch_size=1, num_workers=0)
    
    # Train model
    trainer = pl.Trainer(
        max_epochs=config.NUM_EPOCHS,
        callbacks=[checkpoint_callback],
        accelerator='gpu' if config.DEVICE == 'cuda' else 'cpu',
        devices=1,
        log_every_n_steps=50,
    )
    
    print("Starting training with precomputed matrices...")
    trainer.fit(model, train_loader)

if __name__ == '__main__':
    main()