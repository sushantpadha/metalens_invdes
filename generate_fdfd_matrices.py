import numpy as np
import scipy.sparse as sp
import pickle
import os
from config import Config

def generate_derivative_matrices():
    """Generate matrices for paper-exact grid"""
    config = Config()
    
    print(f"Generating matrices for paper grid: {config.NX}x{config.NY}")
    print(f"Domain: x [{config.X_MIN:.3f}, {config.X_MAX:.3f}]")
    print(f"         y [{config.Y_MIN:.3f}, {config.Y_MAX:.3f}]")
    
	### factors for pml calc
    # TODO: take a look at https://github.com/fancompute/angler/blob/master/angler/pml.py
    omega = 2 * np.pi * 3e8 / (0.633 * 1e-6)  # hardcode for now
    exp = 3
    sigma0 = 1.

    def create_pml_profile(n, layers):
        """PML with polynomial grading (paper uses cubic)"""
        profile = np.ones(n, dtype=complex)
        for i in range(layers):
            sigma = sigma0 * ((layers - i) / layers) ** exp
            profile[i] = 1.0 / (1.0 + 1j * sigma)
            profile[n-1-i] = 1.0 / (1.0 + 1j * sigma)
        return profile
    
    # PML in y-direction only (propagation)
    pmly = 10
    pml_y = create_pml_profile(config.NY, pmly)
    pml_x = np.ones(config.NX)  # No PML in periodic x
    
    def create_derivative_matrix(n, pml_profile, d, direction='forward'):
        main_diag = np.ones(n) / d
        off_diag = -np.ones(n-1) / d
        
        if direction == 'forward':
            main_diag = main_diag * pml_profile
            off_diag = off_diag * pml_profile[:-1]
            D = sp.diags([main_diag, off_diag], [0, 1], shape=(n, n))
        else:  # backward
            main_diag = main_diag * pml_profile
            off_diag = off_diag * pml_profile[1:]
            D = sp.diags([-main_diag, off_diag], [0, -1], shape=(n, n))
        
        return D
    
    # Create derivative matrices
    Dx_f = create_derivative_matrix(config.NX, pml_x, config.DX, 'forward')
    Dx_b = create_derivative_matrix(config.NX, pml_x, config.DX, 'backward')
    Dy_f = create_derivative_matrix(config.NY, pml_y, config.DY, 'forward')  
    Dy_b = create_derivative_matrix(config.NY, pml_y, config.DY, 'backward')
    
    # Identity matrices
    Ix = sp.eye(config.NX)
    Iy = sp.eye(config.NY)
    
    # Build Maxwell operator (paper Eq. 4)
    Dx_term = sp.kron(Iy, Dx_b @ Dx_f)  # ∂²/∂x²
    Dy_term = sp.kron(Dy_b @ Dy_f, Ix)  # ∂²/∂y²
    
    matrices = {
        'Dx_f': Dx_f, 'Dx_b': Dx_b, 'Dy_f': Dy_f, 'Dy_b': Dy_b,
        'Dx_term': Dx_term, 'Dy_term': Dy_term,
        'Ix': Ix, 'Iy': Iy,
        'grid_info': {
            'nx': config.NX, 'ny': config.NY, 
            'dx': config.DX, 'dy': config.DY,
            'x_min': config.X_MIN, 'x_max': config.X_MAX,
            'y_min': config.Y_MIN, 'y_max': config.Y_MAX
        }
    }
    
    # Save matrices
    os.makedirs('fdfd_matrices', exist_ok=True)
    with open('fdfd_matrices/paper_matrices.pkl', 'wb') as f:
        pickle.dump(matrices, f)
    
    print(f"✓ Saved matrices for {config.NX}x{config.NY} grid")
    print("Dx_term: ", Dx_term.shape)
    print("Dy_term: ", Dy_term.shape)
    print()
    return matrices

if __name__ == '__main__':
    generate_derivative_matrices()