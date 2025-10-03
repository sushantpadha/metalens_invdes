import torch
import numpy as np
import scipy.sparse as sp
import pickle

class FDFDOperators:
    """Load precomputed matrices like the paper"""
    
    def __init__(self, nx, nz, dx, dy, wavelength):
        self.nx = nx
        self.nz = nz
        self.dx = dx
        self.dy = dy
        self.wavelength = wavelength
        self.k0 = 2 * np.pi / wavelength
        
        # Load precomputed matrices
        try:
            with open('fdfd_matrices/derivative_matrices.pkl', 'rb') as f:
                self.matrices = pickle.load(f)
            print("✓ Loaded precomputed FDFD matrices")
        except FileNotFoundError:
            print("✗ No precomputed matrices found. Run generate_fdfd_matrices.py first")
            raise
    
	# redundant included for sake of learning
    def get_maxwell_operator(self, epsilon):
        """Build Maxwell operator using precomputed matrices - paper Eq. (4)"""
        # Extract matrices
        Dx_term = self.matrices['Dx_term']
        Dy_term = self.matrices['Dy_term']
        
        # Full operator: [Dx_b Dx_f + Dy_b Dy_f + ω²ε]
        L = Dx_term + Dy_term + (self.k0**2) * sp.diags(epsilon.flatten(), 0)
        
        return L

class EfficientFDFDLoss:
    """More efficient implementation that preserves gradients"""
    
    def __init__(self, config):
        self.config = config
        self.matrices = None
        self._load_matrices()
    
    def _load_matrices(self):
        """Load matrices and convert to PyTorch tensors"""
        try:
            with open('fdfd_matrices/paper_matrices.pkl', 'rb') as f:
                matrices = pickle.load(f)
            
            # Convert to PyTorch tensors
            self.Dx_term = self._sparse_to_tensor(matrices['Dx_term'])
            self.Dy_term = self._sparse_to_tensor(matrices['Dy_term'])
            
            print("✓ Loaded matrices as PyTorch tensors")
            
        except FileNotFoundError:
            print("Run generate_fdfd_matrices.py first!")
            raise
    
	# https://stackoverflow.com/questions/50665141/converting-a-scipy-coo-matrix-to-pytorch-sparse-tensor
    def _sparse_to_tensor(self, sparse_matrix):
        """Convert scipy sparse matrix to PyTorch sparse tensor"""
        coo = sparse_matrix.tocoo()
        indices = torch.LongTensor(np.vstack((coo.row, coo.col)))
        values = torch.FloatTensor(coo.data)
        shape = coo.shape
        
        return torch.sparse.FloatTensor(indices, values, shape)
    
    def compute_loss(self, epsilon, predicted_fields):
        """Compute physics loss using precomputed matrices"""
        # Ensure we're on correct device
        device = epsilon.device
        Dx_term = self.Dx_term.to(device).to(dtype=torch.complex64)
        Dy_term = self.Dy_term.to(device).to(dtype=torch.complex64)
        
        # Split fields
        E_real = predicted_fields[:, 0:1]  # [batch, 1, nx, nz]
        E_imag = predicted_fields[:, 1:2]
        E_complex = E_real + 1j * E_imag
        
        batch_size = epsilon.shape[0]
        total_loss = 0.0

        # Scaling factor for predicted fields (helps numerical conditioning)
        field_scale = getattr(self.config, 'FIELD_SCALE', 1.0)

        for i in range(batch_size):
            # Flatten field and epsilon
            E_flat = (E_complex[i].flatten() * field_scale)  # [nx*nz]
            eps_flat = epsilon[i].flatten()   # [nx*nz]

            # Apply derivative terms (sparse matmul)
            L_E = (torch.sparse.mm(Dx_term, E_flat.unsqueeze(1)).squeeze() +
                   torch.sparse.mm(Dy_term, E_flat.unsqueeze(1)).squeeze())

            # Add epsilon term
            residual = L_E + (self.config.k0**2) * eps_flat * E_flat

            # Use mean squared magnitude to stabilize scaling (per-pixel)
            total_loss += torch.mean(torch.abs(residual)**2)

        return total_loss / batch_size