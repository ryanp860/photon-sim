"""
Photonic AI Inference Engine
===========================

AI model components designed to run inference using the photonic simulator,
featuring PhotonicLinearLayer for neural network layers and a complete
inference engine with accuracy tracking under various noise conditions.
"""

import numpy as np
import time
from typing import List, Dict, Optional, Tuple, Callable
from pathlib import Path
import struct
import gzip
import urllib.request
import os

from .photonic_sim import PhotonicMatMul


class PhotonicLinearLayer:
    """
    A photonic-simulated linear (fully connected) layer.
    
    Uses the PhotonicMatMul simulator to perform matrix multiplication,
    enabling realistic simulation of neural network inference on
    photonic hardware.
    """
    
    def __init__(
        self,
        in_features: int,
        out_features: int,
        simulator: Optional[PhotonicMatMul] = None,
        use_bias: bool = True,
        activation: Optional[str] = None
    ):
        """
        Initialize photonic linear layer.
        
        Args:
            in_features: Number of input features
            out_features: Number of output features
            simulator: PhotonicMatMul instance (creates default if None)
            use_bias: Whether to use bias term
            activation: Activation function ('relu', 'sigmoid', 'tanh', None)
        """
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = use_bias
        self.activation = activation
        
        # Initialize simulator
        self.simulator = simulator or PhotonicMatMul()
        
        # Initialize weights using Xavier/Glorot initialization
        scale = np.sqrt(2.0 / (in_features + out_features))
        self.weights = np.random.randn(in_features, out_features).astype(np.float32) * scale
        
        # Initialize bias
        if use_bias:
            self.bias = np.zeros(out_features, dtype=np.float32)
        else:
            self.bias = None
    
    def set_weights(self, weights: np.ndarray, bias: Optional[np.ndarray] = None):
        """
        Set layer weights and optionally bias.
        
        Args:
            weights: Weight matrix [in_features, out_features]
            bias: Optional bias vector [out_features]
        """
        if weights.shape != (self.in_features, self.out_features):
            raise ValueError(f"Weight shape mismatch: expected {(self.in_features, self.out_features)}, got {weights.shape}")
        
        self.weights = weights.astype(np.float32)
        
        if bias is not None:
            if bias.shape != (self.out_features,):
                raise ValueError(f"Bias shape mismatch: expected {(self.out_features,)}, got {bias.shape}")
            self.bias = bias.astype(np.float32)
    
    def _apply_activation(self, x: np.ndarray) -> np.ndarray:
        """Apply activation function."""
        if self.activation is None:
            return x
        elif self.activation == 'relu':
            return np.maximum(0, x)
        elif self.activation == 'sigmoid':
            return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
        elif self.activation == 'tanh':
            return np.tanh(x)
        else:
            raise ValueError(f"Unknown activation: {self.activation}")
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass through the layer using photonic simulation.
        
        Args:
            x: Input tensor [batch_size, in_features] or [in_features]
            
        Returns:
            Output tensor [batch_size, out_features] or [out_features]
        """
        # Handle 1D input
        squeeze_output = False
        if x.ndim == 1:
            x = x.reshape(1, -1)
            squeeze_output = True
        
        # Photonic matrix multiplication
        output = self.simulator.matmul(x, self.weights)
        
        # Add bias
        if self.bias is not None:
            output = output + self.bias
        
        # Apply activation
        output = self._apply_activation(output)
        
        if squeeze_output:
            output = output.squeeze(0)
        
        return output
    
    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Make layer callable."""
        return self.forward(x)


class SimpleMLP:
    """
    Simple Multi-Layer Perceptron using photonic layers.
    
    Default architecture for MNIST: 784 -> 256 -> 128 -> 10
    """
    
    def __init__(
        self,
        layer_sizes: List[int] = [784, 256, 128, 10],
        simulator_config: Optional[Dict] = None
    ):
        """
        Initialize MLP with photonic layers.
        
        Args:
            layer_sizes: List of layer sizes [input, hidden..., output]
            simulator_config: Config dict for PhotonicMatMul
        """
        self.layer_sizes = layer_sizes
        self.simulator_config = simulator_config or {}
        
        # Create shared simulator
        self.simulator = PhotonicMatMul(**self.simulator_config)
        
        # Build layers
        self.layers: List[PhotonicLinearLayer] = []
        for i in range(len(layer_sizes) - 1):
            is_output = (i == len(layer_sizes) - 2)
            layer = PhotonicLinearLayer(
                in_features=layer_sizes[i],
                out_features=layer_sizes[i + 1],
                simulator=self.simulator,
                use_bias=True,
                activation=None if is_output else 'relu'
            )
            self.layers.append(layer)
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        Forward pass through all layers.
        
        Args:
            x: Input [batch_size, input_features]
            
        Returns:
            Logits [batch_size, num_classes]
        """
        for layer in self.layers:
            x = layer.forward(x)
        return x
    
    def predict(self, x: np.ndarray) -> np.ndarray:
        """
        Get class predictions.
        
        Args:
            x: Input [batch_size, input_features]
            
        Returns:
            Predicted class indices [batch_size]
        """
        logits = self.forward(x)
        return np.argmax(logits, axis=-1)
    
    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """
        Get class probabilities (softmax).
        
        Args:
            x: Input [batch_size, input_features]
            
        Returns:
            Class probabilities [batch_size, num_classes]
        """
        logits = self.forward(x)
        # Stable softmax
        exp_logits = np.exp(logits - np.max(logits, axis=-1, keepdims=True))
        return exp_logits / np.sum(exp_logits, axis=-1, keepdims=True)
    
    def load_pretrained_weights(self, weights_list: List[Tuple[np.ndarray, np.ndarray]]):
        """
        Load pretrained weights into all layers.
        
        Args:
            weights_list: List of (weight, bias) tuples for each layer
        """
        if len(weights_list) != len(self.layers):
            raise ValueError(f"Expected {len(self.layers)} weight sets, got {len(weights_list)}")
        
        for layer, (weights, bias) in zip(self.layers, weights_list):
            layer.set_weights(weights, bias)
    
    def set_simulator_config(self, **kwargs):
        """Update simulator configuration for all layers."""
        for key, value in kwargs.items():
            setattr(self.simulator, key, value)
    
    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Make model callable."""
        return self.forward(x)


class MNISTDataLoader:
    """
    MNIST dataset loader with automatic download.
    """
    
    # Using OSSCI mirror (PyTorch/Meta maintained) as original site is unreliable
    MNIST_URL = "https://ossci-datasets.s3.amazonaws.com/mnist/"
    FILES = {
        "train_images": "train-images-idx3-ubyte.gz",
        "train_labels": "train-labels-idx1-ubyte.gz",
        "test_images": "t10k-images-idx3-ubyte.gz",
        "test_labels": "t10k-labels-idx1-ubyte.gz"
    }
    
    def __init__(self, data_dir: str = "./data/mnist"):
        """
        Initialize MNIST loader.
        
        Args:
            data_dir: Directory to store/load data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
    
    def _download_file(self, filename: str):
        """Download a single file if not exists."""
        filepath = self.data_dir / filename
        if not filepath.exists():
            url = self.MNIST_URL + filename
            print(f"Downloading {filename}...")
            urllib.request.urlretrieve(url, filepath)
            print(f"Downloaded {filename}")
    
    def _load_images(self, filepath: Path) -> np.ndarray:
        """Load images from IDX file."""
        with gzip.open(filepath, 'rb') as f:
            magic, num, rows, cols = struct.unpack(">IIII", f.read(16))
            images = np.frombuffer(f.read(), dtype=np.uint8)
            images = images.reshape(num, rows * cols)
        return images.astype(np.float32) / 255.0
    
    def _load_labels(self, filepath: Path) -> np.ndarray:
        """Load labels from IDX file."""
        with gzip.open(filepath, 'rb') as f:
            magic, num = struct.unpack(">II", f.read(8))
            labels = np.frombuffer(f.read(), dtype=np.uint8)
        return labels
    
    def load(self) -> Dict[str, np.ndarray]:
        """
        Load MNIST dataset (downloading if necessary).
        
        Returns:
            Dict with 'train_images', 'train_labels', 'test_images', 'test_labels'
        """
        # Download all files
        for filename in self.FILES.values():
            self._download_file(filename)
        
        # Load data
        data = {}
        data['train_images'] = self._load_images(self.data_dir / self.FILES['train_images'])
        data['train_labels'] = self._load_labels(self.data_dir / self.FILES['train_labels'])
        data['test_images'] = self._load_images(self.data_dir / self.FILES['test_images'])
        data['test_labels'] = self._load_labels(self.data_dir / self.FILES['test_labels'])
        
        print(f"Loaded MNIST: {len(data['train_images'])} train, {len(data['test_images'])} test samples")
        return data


class PhotonicInferenceEngine:
    """
    Complete photonic inference engine for running and evaluating
    neural network models on simulated photonic hardware.
    """
    
    def __init__(
        self,
        model: SimpleMLP,
        simulator_config: Optional[Dict] = None
    ):
        """
        Initialize inference engine.
        
        Args:
            model: SimpleMLP or compatible model
            simulator_config: Base simulator configuration
        """
        self.model = model
        self.simulator_config = simulator_config or {}
        self.inference_history = []
    
    def run_inference(
        self,
        inputs: np.ndarray,
        batch_size: int = 64
    ) -> np.ndarray:
        """
        Run inference on inputs.
        
        Args:
            inputs: Input data [num_samples, features]
            batch_size: Batch size for processing
            
        Returns:
            Predictions [num_samples]
        """
        num_samples = len(inputs)
        all_predictions = []
        
        for start_idx in range(0, num_samples, batch_size):
            end_idx = min(start_idx + batch_size, num_samples)
            batch = inputs[start_idx:end_idx]
            predictions = self.model.predict(batch)
            all_predictions.extend(predictions)
        
        return np.array(all_predictions)
    
    def evaluate_accuracy(
        self,
        test_data: np.ndarray,
        test_labels: np.ndarray,
        batch_size: int = 64
    ) -> Dict:
        """
        Evaluate model accuracy on test data.
        
        Args:
            test_data: Test inputs [num_samples, features]
            test_labels: Ground truth labels [num_samples]
            batch_size: Batch size for inference
            
        Returns:
            Dict with accuracy metrics
        """
        start_time = time.perf_counter()
        
        predictions = self.run_inference(test_data, batch_size)
        
        elapsed_time = time.perf_counter() - start_time
        
        correct = np.sum(predictions == test_labels)
        total = len(test_labels)
        accuracy = correct / total
        
        # Per-class accuracy
        class_accuracies = {}
        for c in range(10):
            mask = test_labels == c
            if np.sum(mask) > 0:
                class_acc = np.sum(predictions[mask] == c) / np.sum(mask)
                class_accuracies[c] = class_acc
        
        result = {
            "accuracy": accuracy,
            "correct": int(correct),
            "total": total,
            "inference_time_s": elapsed_time,
            "samples_per_second": total / elapsed_time,
            "class_accuracies": class_accuracies
        }
        
        self.inference_history.append(result)
        return result
    
    def sweep_noise_accuracy(
        self,
        test_data: np.ndarray,
        test_labels: np.ndarray,
        noise_range: List[float] = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2, 0.5],
        batch_size: int = 64
    ) -> List[Dict]:
        """
        Sweep noise levels and measure accuracy degradation.
        
        Args:
            test_data: Test inputs
            test_labels: Ground truth labels
            noise_range: List of noise_stddev values to test
            batch_size: Batch size
            
        Returns:
            List of result dicts for each noise level
        """
        results = []
        
        for noise in noise_range:
            # Update simulator noise
            self.model.set_simulator_config(noise_stddev=noise)
            
            # Evaluate
            result = self.evaluate_accuracy(test_data, test_labels, batch_size)
            result['noise_stddev'] = noise
            
            print(f"Noise={noise:.3f}: Accuracy={result['accuracy']:.4f}")
            results.append(result)
        
        return results
    
    def sweep_thermal_drift_accuracy(
        self,
        test_data: np.ndarray,
        test_labels: np.ndarray,
        drift_range: List[float] = [0.0, 0.01, 0.02, 0.05, 0.1, 0.2],
        batch_size: int = 64
    ) -> List[Dict]:
        """
        Sweep thermal phase drift and measure accuracy degradation.
        
        Args:
            test_data: Test inputs
            test_labels: Ground truth labels
            drift_range: List of thermal_phase_shift_stddev values
            batch_size: Batch size
            
        Returns:
            List of result dicts for each drift level
        """
        results = []
        
        for drift in drift_range:
            # Update simulator thermal drift
            self.model.set_simulator_config(thermal_phase_shift_stddev=drift)
            
            # Evaluate
            result = self.evaluate_accuracy(test_data, test_labels, batch_size)
            result['thermal_phase_drift'] = drift
            
            print(f"Thermal Drift={drift:.3f}: Accuracy={result['accuracy']:.4f}")
            results.append(result)
        
        return results
    
    def sweep_precision_accuracy(
        self,
        test_data: np.ndarray,
        test_labels: np.ndarray,
        precision_range: List[int] = [4, 6, 8, 12, 16, 32],
        batch_size: int = 64
    ) -> List[Dict]:
        """
        Sweep precision bits and measure accuracy impact.
        
        Args:
            test_data: Test inputs
            test_labels: Ground truth labels
            precision_range: List of precision_bits values
            batch_size: Batch size
            
        Returns:
            List of result dicts for each precision level
        """
        results = []
        
        for precision in precision_range:
            # Update simulator precision
            self.model.set_simulator_config(precision_bits=precision)
            
            # Evaluate
            result = self.evaluate_accuracy(test_data, test_labels, batch_size)
            result['precision_bits'] = precision
            
            print(f"Precision={precision} bits: Accuracy={result['accuracy']:.4f}")
            results.append(result)
        
        return results


def create_pretrained_mnist_weights() -> List[Tuple[np.ndarray, np.ndarray]]:
    """
    Generate reasonable pretrained weights for MNIST MLP.
    
    These are random weights with proper initialization that should
    give ~10% baseline accuracy (random chance). For real use,
    load actual pretrained weights.
    
    Returns:
        List of (weights, bias) tuples for [784->256, 256->128, 128->10]
    """
    np.random.seed(42)  # For reproducibility
    
    weights = []
    
    # Layer 1: 784 -> 256
    w1 = np.random.randn(784, 256).astype(np.float32) * np.sqrt(2.0 / 784)
    b1 = np.zeros(256, dtype=np.float32)
    weights.append((w1, b1))
    
    # Layer 2: 256 -> 128
    w2 = np.random.randn(256, 128).astype(np.float32) * np.sqrt(2.0 / 256)
    b2 = np.zeros(128, dtype=np.float32)
    weights.append((w2, b2))
    
    # Layer 3: 128 -> 10
    w3 = np.random.randn(128, 10).astype(np.float32) * np.sqrt(2.0 / 128)
    b3 = np.zeros(10, dtype=np.float32)
    weights.append((w3, b3))
    
    return weights


# Convenience function for quick setup
def create_mnist_inference_engine(
    simulator_config: Optional[Dict] = None,
    load_pretrained: bool = True
) -> Tuple[PhotonicInferenceEngine, Dict[str, np.ndarray]]:
    """
    Create a complete MNIST inference setup.
    
    Args:
        simulator_config: PhotonicMatMul configuration
        load_pretrained: Whether to load pretrained weights
        
    Returns:
        Tuple of (PhotonicInferenceEngine, MNIST data dict)
    """
    # Create model
    model = SimpleMLP(
        layer_sizes=[784, 256, 128, 10],
        simulator_config=simulator_config or {}
    )
    
    # Load pretrained weights
    if load_pretrained:
        weights = create_pretrained_mnist_weights()
        model.load_pretrained_weights(weights)
    
    # Create engine
    engine = PhotonicInferenceEngine(model)
    
    # Load MNIST data
    loader = MNISTDataLoader()
    data = loader.load()
    
    return engine, data


if __name__ == "__main__":
    # Demo: Run accuracy sweep
    print("Creating MNIST Inference Engine...")
    engine, data = create_mnist_inference_engine(
        simulator_config={"noise_stddev": 0.01, "precision_bits": 16}
    )
    
    # Use subset for quick demo
    test_subset = 1000
    test_images = data['test_images'][:test_subset]
    test_labels = data['test_labels'][:test_subset]
    
    print("\n=== Noise Sweep ===")
    noise_results = engine.sweep_noise_accuracy(
        test_images, test_labels,
        noise_range=[0.0, 0.05, 0.1, 0.2]
    )
    
    print("\n=== Precision Sweep ===")
    engine.model.set_simulator_config(noise_stddev=0.01)  # Reset noise
    precision_results = engine.sweep_precision_accuracy(
        test_images, test_labels,
        precision_range=[4, 8, 16, 32]
    )
    
    print("\nDone!")
