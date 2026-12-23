"""
Photonic-Inspired Matrix Multiplication Simulator
================================================

A simulator for photonic computing, for education and prototyping:
- Optical and interface transmission loss
- Gaussian and shot noise
- Output precision constraint
- Clements and Reck decomposition of a unitary into MZI settings, with thermal
  phase drift (not used by matmul)
"""

import numpy as np
import time

class PhotonicMatMul:
    """
    Photonic-inspired matrix multiplication simulator.

    matmul applies loss, noise and output quantization to an ordinary matrix
    product. It does not route the signal through a mesh; the decomposition
    methods stand on their own.
    """

    def __init__(
        self,
        noise_stddev=0.01,
        enable_shot_noise=True,
        precision_bits=16,
        optical_loss=0.05,
        coupling_loss=0.02,
        thermal_phase_shift_stddev=0.015,
        dtype=np.float32,
        seed=None
    ):
        """
        Initialize photonic simulator with physics-inspired parameters.

        Args:
            noise_stddev: Standard deviation for Gaussian noise (thermal/ambient)
            enable_shot_noise: Enable quantum (shot) noise (Poisson process)
            precision_bits: Number of bits for analog/digital quantization
            optical_loss: Fractional transmission loss
            coupling_loss: Fractional loss at input/output interfaces
            thermal_phase_shift_stddev: STDDEV for thermal phase drift (radians)
            dtype: Numeric type (e.g. np.float32)
            seed: Seed or numpy Generator for the noise; None uses numpy's global state
        """
        self._seeded = None if seed is None else np.random.default_rng(seed)
        self.noise_stddev = noise_stddev
        self.enable_shot_noise = enable_shot_noise
        self.precision_bits = precision_bits
        self.optical_loss = optical_loss
        self.coupling_loss = coupling_loss
        self.thermal_phase_shift_stddev = thermal_phase_shift_stddev
        self.dtype = dtype

    @property
    def rng(self):
        return self._seeded or np.random  # not stored: a module cannot be pickled

    ####
    # PHYSICAL LOSS
    ####

    def apply_optical_loss(self, mat):
        """
        Apply transmission loss.

        Args:
            mat: Input matrix or signal

        Returns:
            Matrix after transmission loss
        """
        return mat * (1 - self.optical_loss)

    def apply_coupling_loss(self, mat):
        """
        Apply coupling/interface loss to matrix or signal.

        Args:
            mat: Input matrix

        Returns:
            Matrix after interface loss
        """
        return mat * (1 - self.coupling_loss)

    ####
    # NOISE MODELS
    ####

    def _add_gaussian_noise(self, data):
        """
        Add Gaussian (thermal/ambient) noise.

        Args:
            data: Input array

        Returns:
            Noisy array
        """
        return data + self.rng.normal(0, self.noise_stddev, data.shape)

    def _add_shot_noise(self, data):
        """
        Add shot (quantum) noise as Poisson fluctuation.

        Args:
            data: Input array

        Returns:
            Noisy array simulating discrete photon arrival statistics
        """
        scaling = 100
        pos_data = np.abs(data)
        photons = self.rng.poisson(pos_data * scaling)
        noisy = (photons / scaling) * np.sign(data)
        return noisy

    def _add_photonic_noise(self, data):
        """
        Chain all noise sources as configured.

        Args:
            data: Input array

        Returns:
            Array after noise injection
        """
        out = self._add_gaussian_noise(data)
        if self.enable_shot_noise:
            out = self._add_shot_noise(out)
        return out

    ####
    # PRECISION AND QUANTIZATION
    ####

    def _apply_precision_constraint(self, data):
        """
        Simulate analog/digital quantization on results.

        Args:
            data: Input array

        Returns:
            Quantized array according to set precision bits
        """
        if self.precision_bits >= 32:
            return data
        max_val = np.max(np.abs(data))
        if max_val == 0:
            return data
        qscale = (2**(self.precision_bits - 1) - 1)
        quantized = np.round(data / max_val * qscale) / qscale * max_val
        return quantized.astype(self.dtype)

    ####
    # UNIVERSAL UNITARY DECOMPOSITION ALGORITHMS
    ####

    def _givens_rotation(self, a, b):
        """
        Compute Givens rotation parameters to zero out element b.
        
        Returns (theta, phi) such that:
        [[cos(theta), -e^{i*phi}*sin(theta)],
         [e^{-i*phi}*sin(theta), cos(theta)]] @ [[a], [b]] = [[r], [0]]
        
        Args:
            a: First element (to preserve)
            b: Second element (to zero out)
            
        Returns:
            Tuple (theta, phi) for the MZI
        """
        if np.abs(b) < 1e-15:
            return 0.0, 0.0
        
        r = np.sqrt(np.abs(a)**2 + np.abs(b)**2)
        theta = np.arctan2(np.abs(b), np.abs(a))
        
        if np.abs(a) < 1e-15:
            phi = np.angle(b)
        else:
            phi = np.angle(a) - np.angle(b) + np.pi  # +pi so the two terms cancel, not add
        
        return theta, phi

    def clements_decompose(self, U):
        """
        Clements (rectangular) decomposition of unitary matrix.
        
        Decomposes U into a product of 2x2 MZI operations arranged in a
        rectangular mesh topology. This is the standard for modern photonic
        processors (e.g., Lightmatter, Xanadu).
        
        Reference: Clements et al., "Optimal design for universal multiport
        interferometers", Optica 3, 1460 (2016)
        
        Args:
            U: NxN unitary matrix to decompose
            
        Returns:
            dict with:
                - 'left_params': List of (row, col, theta, phi) for left MZIs
                - 'right_params': List of (row, col, theta, phi) for right MZIs  
                - 'diag_phases': Diagonal phase shifts
                - 'topology': 'clements'
        """
        N = U.shape[0]
        U_work = U.astype(np.complex128).copy()
        
        left_params = []  # MZIs applied from the left
        right_params = []  # MZIs applied from the right
        
        # Null the lower triangle one anti-diagonal at a time, starting from the bottom-left
        # corner and alternating sides, so each rotation leaves earlier zeros alone.
        for k in range(N - 1):
            for j in range(k + 1):
                if k % 2 == 0:
                    # Null U[row, col] by mixing columns col, col+1
                    row, col = N - 1 - j, k - j
                    theta, phi = self._givens_rotation(
                        U_work[row, col + 1], U_work[row, col]
                    )
                    G = np.array([
                        [np.cos(theta), np.exp(1j * phi) * np.sin(theta)],
                        [-np.exp(-1j * phi) * np.sin(theta), np.cos(theta)]
                    ], dtype=np.complex128)
                    U_work[:, [col, col + 1]] = U_work[:, [col, col + 1]] @ G.conj().T
                    right_params.append((row, col, theta, phi))
                else:
                    # Null U[row, col] by mixing rows row-1, row
                    row, col = N - 1 - k + j, j
                    theta, phi = self._givens_rotation(
                        U_work[row - 1, col], U_work[row, col]
                    )
                    G = np.array([
                        [np.cos(theta), -np.exp(1j * phi) * np.sin(theta)],
                        [np.exp(-1j * phi) * np.sin(theta), np.cos(theta)]
                    ], dtype=np.complex128)
                    U_work[[row - 1, row], :] = G @ U_work[[row - 1, row], :]
                    left_params.append((row - 1, col, theta, phi))
        
        # Extract diagonal phases
        diag_phases = np.angle(np.diag(U_work))
        
        return {
            'left_params': left_params,
            'right_params': right_params,
            'diag_phases': diag_phases,
            'topology': 'clements',
            'num_mzis': len(left_params) + len(right_params)
        }

    def reck_decompose(self, U):
        """
        Reck (triangular) decomposition of unitary matrix.
        
        Decomposes U into a product of 2x2 MZI operations arranged in a
        triangular mesh topology. Classic approach, simpler but uses more
        optical path length.
        
        Reference: Reck et al., "Experimental Realization of Any Discrete
        Unitary Operator", PRL 73, 58 (1994)
        
        Args:
            U: NxN unitary matrix to decompose
            
        Returns:
            dict with:
                - 'params': List of (row, col, theta, phi) for MZIs
                - 'diag_phases': Diagonal phase shifts
                - 'topology': 'reck'
        """
        N = U.shape[0]
        U_work = U.astype(np.complex128).copy()
        
        params = []
        
        # Triangular elimination: for each column, null all elements below diagonal
        for col in range(N - 1):
            for row in range(N - 1, col, -1):
                theta, phi = self._givens_rotation(
                    U_work[row - 1, col], U_work[row, col]
                )
                
                # Build 2x2 Givens rotation  
                G = np.array([
                    [np.cos(theta), -np.exp(1j * phi) * np.sin(theta)],
                    [np.exp(-1j * phi) * np.sin(theta), np.cos(theta)]
                ], dtype=np.complex128)
                
                # Apply to rows (left multiplication)
                U_work[[row - 1, row], :] = G @ U_work[[row - 1, row], :]
                params.append((row - 1, col, theta, phi))
        
        # Extract diagonal phases
        diag_phases = np.angle(np.diag(U_work))
        
        return {
            'params': params,
            'diag_phases': diag_phases,
            'topology': 'reck',
            'num_mzis': len(params)
        }

    def decompose_unitary(self, U, topology='clements'):
        """
        Decompose a unitary matrix into MZI mesh parameters.
        
        Args:
            U: NxN unitary matrix
            topology: 'clements' (rectangular) or 'reck' (triangular)
            
        Returns:
            Decomposition dict with MZI parameters
        """
        # Verify unitarity
        identity_check = np.allclose(U @ U.conj().T, np.eye(U.shape[0]), atol=1e-6)
        if not identity_check:
            raise ValueError("Input matrix is not unitary")
        
        if topology == 'clements':
            return self.clements_decompose(U)
        elif topology == 'reck':
            return self.reck_decompose(U)
        else:
            raise ValueError(f"Unknown topology: {topology}. Use 'clements' or 'reck'.")

    def reconstruct_unitary(self, decomposition):
        """
        Reconstruct a unitary matrix from its decomposition.
        
        Useful for verification and for applying the decomposition
        with added thermal noise.
        
        Args:
            decomposition: Dict from decompose_unitary()
            
        Returns:
            Reconstructed NxN unitary matrix
        """
        diag_phases = decomposition['diag_phases']
        N = len(diag_phases)
        
        # Start with diagonal phase matrix
        U = np.diag(np.exp(1j * diag_phases))
        
        if decomposition['topology'] == 'clements':
            # Apply right MZIs in reverse order
            for row, col, theta, phi in reversed(decomposition['right_params']):
                G = np.eye(N, dtype=np.complex128)
                G_sub = np.array([
                    [np.cos(theta), np.exp(1j * phi) * np.sin(theta)],
                    [-np.exp(-1j * phi) * np.sin(theta), np.cos(theta)]
                ], dtype=np.complex128)
                G[col:col+2, col:col+2] = G_sub
                U = U @ G
                
            # Apply left MZIs in reverse order
            for row, col, theta, phi in reversed(decomposition['left_params']):
                G = np.eye(N, dtype=np.complex128)
                G_sub = np.array([
                    [np.cos(theta), -np.exp(1j * phi) * np.sin(theta)],
                    [np.exp(-1j * phi) * np.sin(theta), np.cos(theta)]
                ], dtype=np.complex128)
                G[row:row+2, row:row+2] = G_sub.conj().T
                U = G @ U
                
        elif decomposition['topology'] == 'reck':
            # Apply MZIs in reverse order
            for row, col, theta, phi in reversed(decomposition['params']):
                G = np.eye(N, dtype=np.complex128)
                G_sub = np.array([
                    [np.cos(theta), -np.exp(1j * phi) * np.sin(theta)],
                    [np.exp(-1j * phi) * np.sin(theta), np.cos(theta)]
                ], dtype=np.complex128)
                G[row:row+2, row:row+2] = G_sub.conj().T
                U = G @ U
        
        return U

    def build_mesh_from_decomposition(self, decomposition, apply_noise=True):
        """
        Build MZI mesh transfer matrix from decomposition with optional noise.
        
        Args:
            decomposition: Dict from decompose_unitary()
            apply_noise: Whether to apply thermal phase drift
            
        Returns:
            NxN transfer matrix
        """
        if apply_noise:
            # Add noise to all phase parameters
            if decomposition['topology'] == 'clements':
                noisy_decomp = decomposition.copy()
                noisy_decomp['left_params'] = [
                    (r, c, 
                     t + self.rng.normal(0, self.thermal_phase_shift_stddev),
                     p + self.rng.normal(0, self.thermal_phase_shift_stddev))
                    for r, c, t, p in decomposition['left_params']
                ]
                noisy_decomp['right_params'] = [
                    (r, c,
                     t + self.rng.normal(0, self.thermal_phase_shift_stddev),
                     p + self.rng.normal(0, self.thermal_phase_shift_stddev))
                    for r, c, t, p in decomposition['right_params']
                ]
                noisy_decomp['diag_phases'] = (
                    decomposition['diag_phases'] +
                    self.rng.normal(0, self.thermal_phase_shift_stddev, len(decomposition['diag_phases']))
                )
                return self.reconstruct_unitary(noisy_decomp)
            else:  # reck
                noisy_decomp = decomposition.copy()
                noisy_decomp['params'] = [
                    (r, c,
                     t + self.rng.normal(0, self.thermal_phase_shift_stddev),
                     p + self.rng.normal(0, self.thermal_phase_shift_stddev))
                    for r, c, t, p in decomposition['params']
                ]
                noisy_decomp['diag_phases'] = (
                    decomposition['diag_phases'] +
                    self.rng.normal(0, self.thermal_phase_shift_stddev, len(decomposition['diag_phases']))
                )
                return self.reconstruct_unitary(noisy_decomp)
        else:
            return self.reconstruct_unitary(decomposition)

    ####
    # SINGLE MATRIX MULTIPLICATION WITH ALL EFFECTS
    ####

    def matmul(self, A, B):
        """
        Complete photonic matrix multiplication:
        - Applies transmission loss and coupling loss
        - Injects Gaussian and shot noise as configured
        - Quantizes the output to the set precision

        Args:
            A: Input matrix
            B: Input matrix

        Returns:
            Simulated output matrix after all photonic effects
        """
        start_time = time.perf_counter()

        # Optical loss
        A = self.apply_optical_loss(A)
        B = self.apply_optical_loss(B)

        # Coupling loss at input/output
        A = self.apply_coupling_loss(A)
        B = self.apply_coupling_loss(B)

        result = np.dot(A, B)

        # Noise and quantization
        result = self._add_photonic_noise(result)
        result = self._apply_precision_constraint(result)
        self.last_computation_time = time.perf_counter() - start_time
        return result

    ####
    # BATCHED OPERATIONS (for AI workloads)
    ####

    def batched_matmul(self, A, B):
        """
        Batched photonic matrix multiplication, with each batch using full simulation.

        Args:
            A: [batch, M, K]
            B: [batch, K, N]

        Returns:
            [batch, M, N] simulated outputs
        """
        batch_size = A.shape[0]
        results = []
        for i in range(batch_size):
            result = self.matmul(A[i], B[i])
            results.append(result)
        return np.stack(results, axis=0)

    ####
    # PERFORMANCE BENCHMARKING
    ####

    def benchmark(self, size: int, num_trials: int = 10, warmup: int = 3) -> dict:
        """
        Benchmark matrix multiplication performance under current config.

        Args:
            size: Matrix dimension (NxN)
            num_trials: Number of trials
            warmup: Warmup iterations (stabilizes caches/CPU freq)

        Returns:
            Dictionary of mean runtime and GFLOPS on this computer
        """
        for _ in range(warmup):
            A = np.random.randn(size, size).astype(self.dtype)
            B = np.random.randn(size, size).astype(self.dtype)
            _ = self.matmul(A, B)
        times = []
        for _ in range(num_trials):
            A = np.random.randn(size, size).astype(self.dtype)
            B = np.random.randn(size, size).astype(self.dtype)
            start = time.perf_counter()
            _ = self.matmul(A, B)
            end = time.perf_counter()
            times.append(end - start)
        times = np.array(times)
        flops = 2 * size ** 3
        gflops = flops / np.mean(times) / 1e9
        return {
            "mean_time": np.mean(times),
            "gflops": gflops,
            "dtype": str(self.dtype),
            "precision_bits": self.precision_bits,
            "optical_loss": self.optical_loss,
            "coupling_loss": self.coupling_loss,
            "noise_stddev": self.noise_stddev,
        }

    ####
    # METADATA FOR REPORTS/LOGS
    ####

    def get_name(self):
        """
        Get a descriptive name for use in reports or logs.
        """
        return (
            f"PhotonicSim(bits={self.precision_bits}, "
            f"loss={self.optical_loss:.2f}, "
            f"coupling={self.coupling_loss:.2f}, "
            f"noise={self.noise_stddev:.3f})"
        )
