"""
Photonic-Inspired Matrix Multiplication Simulator: High Fidelity
===============================================================
Features:
- Wavelength-division multiplexing (WDM)
- MZI mesh transfer matrix modeling
- Thermal phase shifter effects (noise/drift)
- Power consumption estimation
- All previous photonic features (precision, optical/coupling loss, shot/phase noise)
"""

import numpy as np
import time
from scipy import fft

class PhotonicMatMul:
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
        mzi_mesh_params=None, # List of (theta, phi) for each MZI or None (randomized)
        thermal_phase_shift_stddev=0.015, # radians - for thermal modeling
        power_per_mzi_mw=4,               # mW per MZI (example)
        dtype=np.float32
    ):
        self.noise_stddev = noise_stddev
        self.enable_shot_noise = enable_shot_noise
        self.precision_bits = precision_bits
        self.use_fft = use_fft
        self.optical_loss = optical_loss
        self.coupling_loss = coupling_loss
        self.enable_phase_noise = enable_phase_noise
        self.phase_noise_stddev = phase_noise_stddev
        self.wavelengths_nm = wavelengths_nm   # Array, [channels]
        self.num_wdm_channels = num_wdm_channels
        self.enable_wdm = enable_wdm
        self.mzi_mesh_params = mzi_mesh_params # List of dict/tuple per MZI
        self.thermal_phase_shift_stddev = thermal_phase_shift_stddev
        self.power_per_mzi_mw = power_per_mzi_mw
        self.dtype = dtype

    ################## Wavelength-Dependent Loss ##################

    def wavelength_loss_function(self, wavelength_nm):
        """Realistic exponential loss curve (can use real data)"""
        # Example: Loss drops off after 1500nm
        return 0.04 + 0.1 * np.exp(-((wavelength_nm - 1550)/100)**2)

    def apply_wavelength_loss(self, mat):
        """Apply per-channel wavelength-dependent loss for WDM"""
        if self.wavelengths_nm is None or mat.ndim < 2:
            return mat * (1 - self.optical_loss)
        res = []
        for i, wl in enumerate(self.wavelengths_nm):
            loss = self.wavelength_loss_function(wl)
            res.append(mat[i] * (1 - loss))
        return np.stack(res, axis=0)

    ################## Wavelength-Division Multiplexing (WDM) ##################

    def multiplex_wdm(self, mat):
        """Split matrix into WDM channels for simulated parallelism."""
        if not self.enable_wdm or self.num_wdm_channels <= 1:
            return [mat]
        # For illustration, 'split' mat rows into channels
        channels = np.array_split(mat, self.num_wdm_channels, axis=0)
        return channels

    def demultiplex_wdm(self, channels):
        """Recombine channels after parallel ops."""
        return np.concatenate(channels, axis=0)

    ################## Coupling Loss ##################

    def apply_coupling_loss(self, mat):
        """Apply coupling/interface loss."""
        return mat * (1 - self.coupling_loss)

    ################## Noise Models ##################

    def _add_gaussian_noise(self, data):
        return data + np.random.normal(0, self.noise_stddev, data.shape)

    def _add_shot_noise(self, data):
        scaling = 100
        pos_data = np.abs(data)
        photons = np.random.poisson(pos_data * scaling)
        noisy = (photons / scaling) * np.sign(data)
        return noisy

    def _add_phase_noise(self, data):
        if not np.iscomplexobj(data):
            data = data.astype(np.complex64)
        phase_shift = np.random.normal(0, self.phase_noise_stddev, data.shape)
        return data * np.exp(1j * phase_shift)

    def _add_photonic_noise(self, data):
        out = self._add_gaussian_noise(data)
        if self.enable_shot_noise:
            out = self._add_shot_noise(out)
        if self.enable_phase_noise and np.iscomplexobj(out):
            out = self._add_phase_noise(out)
        return out

    ################## Precision Modeling ##################

    def _apply_precision_constraint(self, data):
        if self.precision_bits >= 32:
            return data
        max_val = np.max(np.abs(data))
        if max_val == 0:
            return data
        qscale = (2**(self.precision_bits - 1) - 1)
        quantized = np.round(data / max_val * qscale) / qscale * max_val
        return quantized.astype(self.dtype)

    ################## Thermal Phase Shifter Effects ##################

    def apply_thermal_phase_shift(self, params):
        """Add random drift/thermal noise to params for MZI mesh."""
        noisy = []
        for theta, phi in params:
            theta_noisy = theta + np.random.normal(0, self.thermal_phase_shift_stddev)
            phi_noisy = phi + np.random.normal(0, self.thermal_phase_shift_stddev)
            noisy.append((theta_noisy, phi_noisy))
        return noisy

    ################## MZI Mesh Transfer Matrix ##################

    def mzi_matrix(self, theta, phi):
        """2x2 Mach-Zehnder Interferometer transfer matrix."""
        m = np.array([
            [np.exp(1j*phi)*np.cos(theta), np.exp(1j*phi)*np.sin(theta)],
            [-np.exp(-1j*phi)*np.sin(theta), np.exp(-1j*phi)*np.cos(theta)]
        ])
        return m

    def build_mesh(self, N, params=None):
        """
        Construct transfer matrix for MZI mesh (Clements topology, simplified).
        Real implementation would require full mesh routing logic.
        """
        # Setup random default MZI params if not passed
        if params is None:
            params = [(np.pi/4, np.pi/8) for _ in range(N-1)]
        # Apply thermal phase drift
        noisy_params = self.apply_thermal_phase_shift(params)
        mesh = np.eye(N, dtype=np.complex128)
        for i in range(N-1):
            mesh[i:i+2, i:i+2] = self.mzi_matrix(*noisy_params[i])
        return mesh

    def transfer_matrix_matmul(self, A, B):
        """
        Use the transfer matrix (MZI mesh) to multiply A, B (applies for signal propagation)
        Assumes complex-valued arrays for amplitude+phase modeling.
        For ML, can downcast to real after full simulation.
        """
        # Build mesh for shape (M, K)
        M = A.shape[0]
        mesh_A = self.build_mesh(M, self.mzi_mesh_params)
        # Build mesh for shape (K, N)
        K = A.shape[1]
        mesh_B = self.build_mesh(K, self.mzi_mesh_params)
        # Apply mesh transformations (simulate propagation through mesh)
        A_tf = mesh_A @ A
        B_tf = mesh_B @ B
        # Matrix multiply
        result = A_tf @ B_tf
        return result

    ################## Power Consumption Model ##################

    def estimate_power(self, N, batch_size=1):
        """
        Estimate power usage based on mesh size and batch (simple).
        """
        num_mzi = (N - 1) * batch_size # Rough count
        total_power_mw = num_mzi * self.power_per_mzi_mw
        return total_power_mw

    ################## Main Matrix Multiplication ##################

    def matmul(self, A, B):
        start_time = time.perf_counter()

        # --- Wavelength multiplexing ---
        A = self.apply_wavelength_loss(A)
        B = self.apply_wavelength_loss(B)

        # --- Coupling ---
        A = self.apply_coupling_loss(A)
        B = self.apply_coupling_loss(B)

        # --- Mesh/MZI transfer matrix ---
        if self.mzi_mesh_params is not None or self.enable_phase_noise:
            # Use mesh transfer matrix (complex signal simulation)
            result = self.transfer_matrix_matmul(A.astype(np.complex128), B.astype(np.complex128))
            # Downcast to real for further steps (optional, depends on ML/physics needs)
            result = result.real
        elif self.use_fft:
            result = self._fft_based_matmul(A, B)
        else:
            result = np.dot(A, B)

        # --- Noise and quantization ---
        result = self._add_photonic_noise(result)
        result = self._apply_precision_constraint(result)
        self.last_computation_time = time.perf_counter() - start_time

        # --- Power estimation ---
        estimated_power = self.estimate_power(A.shape[0])
        # Optionally log/return in metadata

        return result

    ################## Batched Operations ##################

    def batched_matmul(self, A, B):
        batch_size = A.shape[0]
        results = []
        for i in range(batch_size):
            result = self.matmul(A[i], B[i])
            results.append(result)
        return np.stack(results, axis=0)

    ################## Benchmarking ##################

    def benchmark(self, size: int, num_trials: int = 10, warmup: int = 3) -> dict:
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
            "dtype": str(self.dtype)
        }

    def get_name(self):
        return (
            f"PhotonicSim(bits={self.precision_bits}, "
            f"loss={self.optical_loss:.2f}, "
            f"coupling={self.coupling_loss:.2f}, "
            f"noise={self.noise_stddev:.3f}, "
            f"wdm={self.enable_wdm}, "
            f"mzi={'yes' if self.mzi_mesh_params else 'no'}, "
            f"power_mW={self.power_per_mzi_mw})"
        )
