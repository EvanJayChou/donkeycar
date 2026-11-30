"""TensorRT serialized-engine pilot for Jetson inference.

The module intentionally imports TensorRT/CUDA lazily so the PC training and
test paths remain usable without either vendor runtime. CUDA memory and
streams are managed through NVIDIA's cuda-python (``cuda.bindings.runtime``),
which ships prebuilt wheels and needs no compilation against CUDA.
"""
import logging
import time
from pathlib import Path

import numpy as np

from donkeycar.utils import normalize_image

logger = logging.getLogger(__name__)


def _cuda_check(result):
    """Unpack a cuda-python ``(error, *values)`` tuple, raising on error."""
    err, *values = result
    if int(err) != 0:  # cudaSuccess
        raise RuntimeError(
            f"CUDA call failed: {getattr(err, 'name', err)} ({int(err)})")
    if not values:
        return None
    return values[0] if len(values) == 1 else values


class TensorRTPilot:
    """Run a linear Donkeycar model from a serialized TensorRT engine."""

    def __init__(self, engine_path, input_shape=(120, 160, 3),
                 normalize=True, warmup_frames=20):
        self.engine_path = str(Path(engine_path).expanduser())
        self.input_shape = tuple(input_shape)
        self.normalize = normalize
        self.warmup_frames = int(warmup_frames)
        self._latencies = []
        self._frame_count = 0
        self._backend = None
        self._device_buffers = []
        self._stream = None
        self._load()

    @staticmethod
    def preprocess(img_array, input_shape=(120, 160, 3), normalize=True):
        """Match the linear Keras training path: shape check, normalize.

        Cropping/masking is done upstream by the TRANSFORMATIONS part, which
        keeps the image shape, exactly as during training.
        """
        image = np.asarray(img_array)
        if tuple(image.shape) != tuple(input_shape):
            raise ValueError(
                f"Input image shape {image.shape} does not match {input_shape}; "
                "configure camera/transforms to produce the model shape.")
        if normalize:
            image = normalize_image(image)
        return np.ascontiguousarray(image, dtype=np.float32)

    def _load(self):
        if not Path(self.engine_path).is_file():
            raise FileNotFoundError(f"TensorRT engine not found: {self.engine_path}")
        try:
            self._load_tensorrt()
            self._backend = "tensorrt"
            return
        except ImportError as exc:
            logger.warning("TensorRT Python/CUDA bindings unavailable: %s", exc)
        except Exception:
            logger.exception("Could not load TensorRT engine")

        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "TensorRT could not load the engine and onnxruntime is not "
                "installed; install tensorrt and cuda-bindings, or "
                "onnxruntime-gpu") from exc
        providers = ["TensorrtExecutionProvider", "CUDAExecutionProvider"]
        available = ort.get_available_providers()
        providers = [p for p in providers if p in available]
        if not providers:
            raise ImportError(
                "Neither TensorRT Python bindings nor an ONNX Runtime CUDA "
                "execution provider is available")
        # ORT does not load a serialized TensorRT .engine directly. This
        # fallback is therefore for a same-stem ONNX model beside the engine.
        onnx_path = str(Path(self.engine_path).with_suffix(".onnx"))
        if not Path(onnx_path).is_file():
            raise RuntimeError(
                "onnxruntime fallback requires a sibling .onnx file; "
                f"missing {onnx_path}")
        self._ort = ort.InferenceSession(onnx_path, providers=providers)
        self._input_name = self._ort.get_inputs()[0].name
        self._backend = "onnxruntime"

    def _load_tensorrt(self):
        """Load the engine with the TensorRT 10+ name-based tensor API."""
        import tensorrt as trt
        from cuda.bindings import runtime as cudart

        self._trt = trt
        self._cudart = cudart
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._runtime = trt.Runtime(self._logger)
        with open(self.engine_path, "rb") as engine_file:
            self._engine = self._runtime.deserialize_cuda_engine(engine_file.read())
        if self._engine is None:
            raise RuntimeError("TensorRT failed to deserialize the engine")
        self._context = self._engine.create_execution_context()
        self._stream = _cuda_check(cudart.cudaStreamCreate())

        names = [self._engine.get_tensor_name(i)
                 for i in range(self._engine.num_io_tensors)]
        is_input = {name: self._engine.get_tensor_mode(name) ==
                    trt.TensorIOMode.INPUT for name in names}
        # Resolve dynamic input dims first so the context can infer the
        # concrete output shapes before buffers are allocated.
        for name in names:
            shape = tuple(self._engine.get_tensor_shape(name))
            if is_input[name] and any(dim < 0 for dim in shape):
                self._context.set_input_shape(name, (1, *self.input_shape))

        self._input = None
        self._outputs = []
        for name in names:
            shape = tuple(self._context.get_tensor_shape(name))
            if any(dim < 0 for dim in shape):
                raise RuntimeError(
                    f"TensorRT tensor {name} has unresolved shape {shape}")
            dtype = np.dtype(trt.nptype(self._engine.get_tensor_dtype(name)))
            nbytes = int(np.prod(shape)) * dtype.itemsize
            device = _cuda_check(cudart.cudaMalloc(nbytes))
            self._device_buffers.append(device)
            self._context.set_tensor_address(name, int(device))
            if is_input[name]:
                self._input = (device, shape, dtype, nbytes)
            else:
                self._outputs.append(
                    (device, np.empty(shape, dtype=dtype), nbytes))
        if self._input is None or len(self._outputs) < 2:
            raise RuntimeError("Expected one input and two TensorRT outputs")

    def _infer_trt(self, image):
        cudart = self._cudart
        device, shape, dtype, nbytes = self._input
        host = np.ascontiguousarray(image.reshape(shape), dtype=dtype)
        if host.nbytes != nbytes:
            raise ValueError(
                f"Input has {host.nbytes} bytes, engine expects {nbytes}")
        _cuda_check(cudart.cudaMemcpyAsync(
            device, host.ctypes.data, nbytes,
            cudart.cudaMemcpyKind.cudaMemcpyHostToDevice, self._stream))
        if not self._context.execute_async_v3(int(self._stream)):
            raise RuntimeError("TensorRT inference failed")
        for out_device, out_host, out_bytes in self._outputs:
            _cuda_check(cudart.cudaMemcpyAsync(
                out_host.ctypes.data, out_device, out_bytes,
                cudart.cudaMemcpyKind.cudaMemcpyDeviceToHost, self._stream))
        _cuda_check(cudart.cudaStreamSynchronize(self._stream))
        return [out_host.copy() for _, out_host, _ in self._outputs]

    def run(self, img_array):
        image = self.preprocess(img_array, self.input_shape, self.normalize)
        start = time.perf_counter()
        if self._backend == "tensorrt":
            outputs = self._infer_trt(image)
        else:
            outputs = self._ort.run(None, {self._input_name: image[None]})
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._frame_count += 1
        if self._frame_count <= self.warmup_frames:
            self._latencies.append(elapsed_ms)
            if self._frame_count == self.warmup_frames:
                logger.info("TensorRT pilot startup latency: mean=%.2f ms p95=%.2f ms",
                            np.mean(self._latencies), np.percentile(self._latencies, 95))
        values = [float(np.asarray(output).reshape(-1)[0]) for output in outputs]
        return values[0], values[1]

    def shutdown(self):
        self._latencies.clear()
        self._context = None
        if self._backend == "tensorrt":
            for device in self._device_buffers:
                self._cudart.cudaFree(device)
            if self._stream is not None:
                self._cudart.cudaStreamDestroy(self._stream)
        self._device_buffers = []
        self._stream = None

    def load(self, model_path):
        """Compatibility with the normal Donkeycar pilot loading hook."""
        if str(Path(model_path).expanduser()) != self.engine_path:
            raise ValueError("TensorRTPilot engine path cannot change at runtime")
