"""
Photonic-Inspired Matrix Multiplication Simulator
================================================

A high-fidelity simulator for photonic computing and AI acceleration, featuring:
- Wavelength-division multiplexing (WDM)
- Mach-Zehnder interferometer (MZI) mesh transfer matrix modeling
- Thermal phase shifter noise
- Power consumption estimation
- Per-channel and interface transmission loss
- Signal/noise simulation (Gaussian, shot, phase)
- Precision constraints
- Batched operations for AI workloads

This file is suitable for educational use, benchmarking, and as an extensible research prototype.
"""

import numpy as np
import time
from scipy import fft

class PhotonicMatMul:
    """
    Photonic-inspired matrix multiplication simulator.

    This class models computation in hardware photonic accelerators, capturing optical loss,
    noise, hardware transfer functions, and physical performance limits.
    It supports realistic features including wavelength-division multiplexing,
    MZI mesh modeling, thermal effects, and energy estimation, with an easy-to-read modular API.
    """

    def __init__(
        self,
        noise_stddev=0.01,
        enable_shot_noise=True,
        precision_bits=16,
        use_fft=False,
        optical_loss=0.05,
        coupling_loss=0.02,
        enable_phase_noise=False,
        phase_noise_stddev=0.03,
        wavelengths_nm=None,
        num_wdm_channels=4,
        enable_wdm=True,
        mzi_mesh_params=None,
        thermal_phase_shift_stddev=0.015,
        power_per_mzi_mw=4,
        dtype=np.float32
    ):
        """
        Initialize photonic simulator with physics-inspired parameters.

        Args:
            noise_stddev: Standard deviation for Gaussian noise (thermal/ambient)
            enable_shot_noise: Enable quantum (shot) noise (Poisson process)
            precision_bits: Number of bits for analog/digital quantization
            use_fft: If True, simulate matrix mul with FFT parallelism
            optical_loss: Fractional transmission loss per channel
            coupling_loss: Fractional loss at input/output interfaces
            enable_phase_noise: Enable phase noise (random phase drift)
            phase_noise_stddev: STDDEV for phase noise (radians)
            wavelengths_nm: List of wavelengths (nm) for each channel (WDM)
            num_wdm_channels: Number of WDM channels to simulate
            enable_wdm: Simulate WDM multiplexing/demultiplexing
            mzi_mesh_params: List of (theta, phi) for MZI mesh configuration
            thermal_phase_shift_stddev: STDDEV for thermal phase drift (radians)
            power_per_mzi_mw: Power usage per MZI element in milliwatts
            dtype: Numeric type (e.g. np.float32)
        """
        self.noise_stddev = noise_stddev
        self.enable_shot_noise = enable_shot_noise
        self.precision_bits = precision_bits
        self.use_fft = use_fft
        self.optical_loss = optical_loss
        self.coupling_loss = coupling_loss
        self.enable_phase_noise = enable_phase_noise
        self.phase_noise_stddev = phase_noise_stddev
        self.wavelengths_nm = wavelengths_nm
        self.num_wdm_channels = num_wdm_channels
        self.enable_wdm = enable_wdm
        self.mzi_mesh_params = mzi_mesh_params
        self.thermal_phase_shift_stddev = thermal_phase_shift_stddev
        self.power_per_mzi_mw = power_per_mzi_mw
        self.dtype = dtype

    ####
    # PHYSICAL LOSS AND WDM
    ####

    def wavelength_loss_function(self, wavelength_nm):
        """
        Compute transmission loss for a given wavelength.
        Example: Loss curve for silicon photonic material.
        """
        # Lower loss at telecom wavelength (1550nm), higher at others.
        return 0.04 + 0.1 * np.exp(-((wavelength_nm - 1550)/100)**2)

    def apply_wavelength_loss(self, mat):
        """
        Apply wavelength-dependent loss to each channel/row.

        Args:
            mat: Input matrix where each channel (e.g. row) has assigned wavelength.

        Returns:
            Matrix with transmission loss applied per channel.
        """
        if self.wavelengths_nm is None or mat.ndim < 2:
            return mat * (1 - self.optical_loss)
        res = []
        for i, wl in enumerate(self.wavelengths_nm):
            loss = self.wavelength_loss_function(wl)
            res.append(mat[i] * (1 - loss))
        return np.stack(res, axis=0)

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
    # WAVELENGTH-DIVISION MULTIPLEXING (WDM)
    ####

    def setup_wdm_grid(self, num_channels=None, start_nm=1530.0, end_nm=1565.0):
        """
        Configure WDM wavelength grid across C-band.
        
        Args:
            num_channels: Number of WDM channels (uses self.num_wdm_channels if None)
            start_nm: Starting wavelength (nm)
            end_nm: Ending wavelength (nm)
            
        Returns:
            Array of wavelengths in nm
        """
        if num_channels is None:
            num_channels = self.num_wdm_channels
        self.wavelengths_nm = np.linspace(start_nm, end_nm, num_channels)
        return self.wavelengths_nm

    def multiplex_wdm(self, mat):
        """
        Splits a matrix into WDM channels to simulate parallel optical computation.

        Args:
            mat: 2D array to be split into num_wdm_channels (along rows)

        Returns:
            List of channel matrices
        """
        if not self.enable_wdm or self.num_wdm_channels <= 1:
            return [mat]
        return np.array_split(mat, self.num_wdm_channels, axis=0)

    def demultiplex_wdm(self, channels):
        """
        Recombine WDM channels post-processing.

        Args:
            channels: List of processed matrix segments

        Returns:
            Recombined matrix
        """
        return np.concatenate(channels, axis=0)

    def apply_channel_crosstalk(self, channels, isolation_db=-20.0):
        """
        Model inter-channel crosstalk in WDM demultiplexer.
        
        Adjacent channels leak into each other based on isolation spec.
        Typical silicon photonic MUX/DEMUX: ~-20 to -25 dB isolation.
        
        Args:
            channels: List of channel data arrays
            isolation_db: Crosstalk isolation in dB (negative value)
            
        Returns:
            List of channels with crosstalk applied
        """
        if len(channels) <= 1:
            return channels
            
        crosstalk_factor = 10 ** (isolation_db / 10)  # Convert dB to linear
        result = []
        
        for i, channel in enumerate(channels):
            crosstalk = np.zeros_like(channel, dtype=np.float64)
            
            # Add crosstalk from adjacent channels
            if i > 0:
                crosstalk += channels[i - 1] * crosstalk_factor
            if i < len(channels) - 1:
                crosstalk += channels[i + 1] * crosstalk_factor
                
            result.append(channel + crosstalk)
            
        return result

    def parallel_wdm_matmul(self, A, B, num_channels=None):
        """
        Perform parallel matrix-vector products across WDM channels.
        
        Each wavelength channel processes a portion of the matrix in parallel,
        simulating the parallelism of photonic WDM systems.
        
        Args:
            A: Input matrix [M, K]
            B: Input matrix/vector [K, N]
            num_channels: Number of WDM channels (default: self.num_wdm_channels)
            
        Returns:
            Result matrix after parallel WDM processing
        """
        if num_channels is None:
            num_channels = self.num_wdm_channels
            
        if not self.enable_wdm or num_channels <= 1:
            return self.matmul(A, B)
        
        # Setup wavelength grid if not already done
        if self.wavelengths_nm is None or len(self.wavelengths_nm) != num_channels:
            self.setup_wdm_grid(num_channels)
        
        # Split input matrix across channels (each channel handles subset of rows)
        A_channels = self.multiplex_wdm(A)
        
        # Process each channel in parallel (simulated)
        results = []
        for i, A_ch in enumerate(A_channels):
            # Apply wavelength-specific loss
            wl = self.wavelengths_nm[i] if i < len(self.wavelengths_nm) else 1550.0
            wl_loss = self.wavelength_loss_function(wl)
            
            A_ch_lossy = A_ch * (1 - wl_loss)
            A_ch_lossy = self.apply_coupling_loss(A_ch_lossy)
            
            B_lossy = B * (1 - wl_loss)
            B_lossy = self.apply_coupling_loss(B_lossy)
            
            # Compute channel result
            result = np.dot(A_ch_lossy, B_lossy)
            result = self._add_photonic_noise(result)
            results.append(result)
        
        # Apply channel crosstalk
        results = self.apply_channel_crosstalk(results)
        
        # Demultiplex and combine
        final_result = self.demultiplex_wdm(results)
        
        # Apply precision constraint
        final_result = self._apply_precision_constraint(final_result)
        
        return final_result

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
        return data + np.random.normal(0, self.noise_stddev, data.shape)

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
        photons = np.random.poisson(pos_data * scaling)
        noisy = (photons / scaling) * np.sign(data)
        return noisy

    def _add_phase_noise(self, data):
        """
        Add random phase noise for phase drift.

        Args:
            data: Complex array

        Returns:
            Array with random phase rotation
        """
        if not np.iscomplexobj(data):
            data = data.astype(np.complex64)
        phase_shift = np.random.normal(0, self.phase_noise_stddev, data.shape)
        return data * np.exp(1j * phase_shift)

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
        if self.enable_phase_noise and np.iscomplexobj(out):
            out = self._add_phase_noise(out)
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
    # THERMAL PHASE SHIFTER MODELING
    ####

    def apply_thermal_phase_shift(self, params):
        """
        Model random thermal drift in phase shifters for MZI mesh.

        Args:
            params: List of (theta, phi) tuples

        Returns:
            List of (theta, phi) tuples with added thermal noise
        """
        noisy = []
        for theta, phi in params:
            theta_noisy = theta + np.random.normal(0, self.thermal_phase_shift_stddev)
            phi_noisy = phi + np.random.normal(0, self.thermal_phase_shift_stddev)
            noisy.append((theta_noisy, phi_noisy))
        return noisy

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
            phi = np.angle(a) - np.angle(b)
        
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
        
        # Work column by column, alternating between nulling from
        # bottom-up (left multiplications) and top-down (right multiplications)
        for col in range(N - 1):
            if col % 2 == 0:
                # Even column: null from bottom-up using left multiplications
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
                    left_params.append((row - 1, col, theta, phi))
            else:
                # Odd column: null from top-down using right multiplications
                for row in range(col):
                    target_col = N - 1 - col
                    theta, phi = self._givens_rotation(
                        U_work[row, target_col], U_work[row, target_col + 1]
                    )
                    
                    G = np.array([
                        [np.cos(theta), np.exp(1j * phi) * np.sin(theta)],
                        [-np.exp(-1j * phi) * np.sin(theta), np.cos(theta)]
                    ], dtype=np.complex128)
                    
                    # Apply to columns (right multiplication)
                    U_work[:, [target_col, target_col + 1]] = (
                        U_work[:, [target_col, target_col + 1]] @ G.T
                    )
                    right_params.append((row, target_col, theta, phi))
        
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
                     t + np.random.normal(0, self.thermal_phase_shift_stddev),
                     p + np.random.normal(0, self.thermal_phase_shift_stddev))
                    for r, c, t, p in decomposition['left_params']
                ]
                noisy_decomp['right_params'] = [
                    (r, c,
                     t + np.random.normal(0, self.thermal_phase_shift_stddev),
                     p + np.random.normal(0, self.thermal_phase_shift_stddev))
                    for r, c, t, p in decomposition['right_params']
                ]
                noisy_decomp['diag_phases'] = (
                    decomposition['diag_phases'] +
                    np.random.normal(0, self.thermal_phase_shift_stddev, len(decomposition['diag_phases']))
                )
                return self.reconstruct_unitary(noisy_decomp)
            else:  # reck
                noisy_decomp = decomposition.copy()
                noisy_decomp['params'] = [
                    (r, c,
                     t + np.random.normal(0, self.thermal_phase_shift_stddev),
                     p + np.random.normal(0, self.thermal_phase_shift_stddev))
                    for r, c, t, p in decomposition['params']
                ]
                noisy_decomp['diag_phases'] = (
                    decomposition['diag_phases'] +
                    np.random.normal(0, self.thermal_phase_shift_stddev, len(decomposition['diag_phases']))
                )
                return self.reconstruct_unitary(noisy_decomp)
        else:
            return self.reconstruct_unitary(decomposition)

    ####
    # MACH-ZEHNDER INTERFEROMETER (MZI) MESH
    ####

    def mzi_matrix(self, theta, phi):
        """
        Return the transfer matrix for a single Mach-Zehnder interferometer.

        Args:
            theta: Mixing angle
            phi: Phase shift

        Returns:
            2x2 complex transfer matrix
        """
        m = np.array([
            [np.exp(1j*phi)*np.cos(theta), np.exp(1j*phi)*np.sin(theta)],
            [-np.exp(-1j*phi)*np.sin(theta), np.exp(-1j*phi)*np.cos(theta)]
        ])
        return m

    def build_mesh(self, N, params=None):
        """
        Construct the overall transfer matrix for a mesh of MZI devices.
        This is a simplified model! Real hardware meshes follow Clements/other topology.

        Args:
            N: Number of ports/channels
            params: List of (theta, phi) tuples

        Returns:
            NxN transfer matrix
        """
        # Setup random default MZI params if not passed
        if params is None:
            params = [(np.pi/4, np.pi/8) for _ in range(N-1)]
        noisy_params = self.apply_thermal_phase_shift(params)
        mesh = np.eye(N, dtype=np.complex128)
        for i in range(N-1):
            mesh[i:i+2, i:i+2] = self.mzi_matrix(*noisy_params[i])
        return mesh

    def transfer_matrix_matmul(self, A, B):
        """
        Multiply matrices via MZI mesh transfer matrix modeling.

        Args:
            A: [M, K] complex input
            B: [K, N] complex input

        Returns:
            Real part of output signals (after mesh propagation)
        """
        M = A.shape[0]
        mesh_A = self.build_mesh(M, self.mzi_mesh_params)
        K = A.shape[1]
        mesh_B = self.build_mesh(K, self.mzi_mesh_params)
        # Signal propagation (simplified)
        A_tf = mesh_A @ A
        B_tf = mesh_B @ B
        result = A_tf @ B_tf
        return result.real

    ####
    # POWER CONSUMPTION ESTIMATION
    ####

    def estimate_power(self, N, batch_size=1):
        """
        Estimate power usage based on mesh size and number of operations.

        Args:
            N: Matrix dimension (e.g. rows)
            batch_size: Number of batches

        Returns:
            Estimated power usage in milliwatts
        """
        num_mzi = (N - 1) * batch_size
        total_power_mw = num_mzi * self.power_per_mzi_mw
        return total_power_mw

    ####
    # SINGLE MATRIX MULTIPLICATION WITH ALL EFFECTS
    ####

    def matmul(self, A, B):
        """
        Complete photonic matrix multiplication:
        - Applies transmission loss, coupling loss, and (optionally) wavelength-dependent loss
        - Simulates photonic transfer matrix using MZIs (if params provided, else dot/FFT)
        - Adds thermal phase shift noise
        - Injects Gaussian, shot, phase noise as configured
        - Quantizes to hardware-specified precision
        - Estimates power consumption per operation

        Args:
            A: Input matrix
            B: Input matrix

        Returns:
            Simulated output matrix after all photonic effects
        """
        start_time = time.perf_counter()

        # Optical and wavelength-dependent loss
        A = self.apply_wavelength_loss(A)
        B = self.apply_wavelength_loss(B)

        # Coupling loss at input/output
        A = self.apply_coupling_loss(A)
        B = self.apply_coupling_loss(B)

        # Mesh transfer matrix if enabled, else fallback to FFT/dot
        if self.mzi_mesh_params is not None or self.enable_phase_noise:
            result = self.transfer_matrix_matmul(A.astype(np.complex128), B.astype(np.complex128))
        elif self.use_fft:
            result = self._fft_based_matmul(A, B)
        else:
            result = np.dot(A, B)

        # Noise and quantization
        result = self._add_photonic_noise(result)
        result = self._apply_precision_constraint(result)
        self.last_computation_time = time.perf_counter() - start_time

        # Power estimation (available to calling code)
        self.estimated_power_mw = self.estimate_power(A.shape[0])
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
            Dictionary of mean runtime, GFLOPS, power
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
        power_mw = self.estimate_power(size)
        return {
            "mean_time": np.mean(times),
            "gflops": gflops,
            "power_mw": power_mw,
            "dtype": str(self.dtype),
            "precision_bits": self.precision_bits,
            "optical_loss": self.optical_loss,
            "coupling_loss": self.coupling_loss,
            "noise_stddev": self.noise_stddev,
            "estimated_power": power_mw,
            "num_wdm_channels": self.num_wdm_channels,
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
            f"noise={self.noise_stddev:.3f}, "
            f"wdm={self.enable_wdm}, "
            f"mzi={'yes' if self.mzi_mesh_params else 'no'}, "
            f"power={self.power_per_mzi_mw}mW per MZI)"
        )

    ####
    # UTILITY: FFT-based matrix multiplication (for alternative acceleration)
    ####

    def _fft_based_matmul(self, A, B):
        """
        Compute matrix multiplication via FFT, mimicking optical parallelism.

        Args:
            A: Input matrix
            B: Input matrix

        Returns:
            Output matrix
        """
        A_fft = fft.fft2(A, axes=(0, 1))
        B_fft = fft.fft2(B, axes=(0, 1))
        A_spatial = fft.ifft2(A_fft).real
        B_spatial = fft.ifft2(B_fft).real
        return np.dot(A_spatial, B_spatial)
