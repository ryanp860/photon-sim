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
