# TorchScript JIT Model Inference with tch-rs

> Export PyTorch models from Python and run them in Rust for high-performance, Python-free inference using the tch-rs CModule API.

## Overview

### What is this?

This workflow bridges the PyTorch Python ecosystem with Rust deployment. You train a model in Python, export it as a TorchScript `.pt` file, and then load and run it in Rust using [tch-rs](https://github.com/LaurentMazare/tch-rs) — with zero Python dependency at runtime.

### Why use this?

Deploying PyTorch models typically requires a Python runtime, which adds overhead and complexity in production. This workflow eliminates that dependency:

- **No Python at runtime** — the exported TorchScript module runs directly via libtorch in Rust
- **Memory-safe inference** — Rust's ownership model prevents the memory bugs common in C++ libtorch usage
- **Easy integration** — drop PyTorch model inference into existing Rust applications, CLI tools, or services
- **Training support** — `TrainableCModule` allows fine-tuning JIT models directly in Rust

### When to use this?

Use this workflow when:

- You have a model trained in Python and want to deploy it in a Rust application
- You need inference without the overhead of a Python interpreter
- You're building a Rust service or CLI that needs ML predictions
- You want to fine-tune a pretrained model within a Rust pipeline

**Example use cases:**
- Image classification in a Rust web server
- Embedding model inference in a Rust CLI tool
- On-device inference in a Rust desktop or embedded application
- Continued training of a pretrained model without Python

---

## Quick Start

### Prerequisites

- Python 3.10+ with PyTorch 2.0+ (for model export)
- Rust toolchain (for running Rust examples)
- [libtorch](https://pytorch.org/cppdocs/installing.html) (required by tch-rs)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-laurentmazare-tch-rs-jit-model-inference.git
cd workflow-laurentmazare-tch-rs-jit-model-inference
pip install -r requirements.txt
```

### Basic Usage

**Step 1: Export a pretrained ResNet-18 from Python**

```bash
python scripts/export/export_resnet.py --model resnet18 --output model.pt
```

**Step 2: Validate the export (optional)**

```bash
python scripts/validate_export.py --model-name resnet18 --pt-path model.pt
```

**Step 3: Run inference (Python-side validation)**

```bash
python scripts/run_inference.py --model model.pt --image path/to/image.jpg
```

**Step 4: Run inference in Rust** (within a Cargo project with `tch` dependency)

```rust
let model = tch::CModule::load("model.pt")?;
let image = imagenet::load_image_and_resize224("image.jpg")?;
let output = image.unsqueeze(0).apply(&model).softmax(-1, tch::Kind::Float);
for (prob, class) in imagenet::top(&output, 5).iter() {
    println!("{:50} {:5.2}%", class, 100.0 * prob);
}
```

---

## Project Structure

```
workflow-laurentmazare-tch-rs-jit-model-inference/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── inference_config.yaml      # Default configuration
├── scripts/
│   ├── export/
│   │   ├── export_resnet.py       # Export pretrained torchvision models
│   │   └── export_custom.py       # Export custom architectures
│   ├── run_inference.py           # Python-side inference validation
│   └── validate_export.py         # Verify export correctness
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── exporter.py            # TorchScriptExporter class
│   ├── inference/
│   │   ├── __init__.py
│   │   └── predictor.py           # TorchScriptPredictor class
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── image.py               # ImageNet preprocessing
│   └── utils/
│       ├── __init__.py
│       └── imagenet_classes.py     # ImageNet class labels
├── examples/
│   ├── rust_inference.rs           # Basic Rust JIT inference
│   ├── rust_inference_on_device.rs # Device-specific loading
│   └── rust_trainable_jit.rs       # Training JIT models in Rust
└── tests/
    ├── test_exporter.py
    ├── test_predictor.py
    └── test_preprocessing.py
```

**Why this structure?** This is an inference/deployment workflow with a Python export phase and a Rust consumption phase. The `scripts/export/` directory handles the Python-side model serialization, `src/` provides reusable Python modules for validation, and `examples/` contains Rust code showing how tch-rs consumes the exported models. This separation makes it clear which parts run in Python (export time) vs Rust (runtime).

---

## Configuration

The `config/inference_config.yaml` file controls default parameters:

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `export.method` | TorchScript export method | `trace` |
| `export.model_name` | torchvision model to export | `resnet18` |
| `preprocessing.image_size` | Input image dimension | `224` |
| `preprocessing.mean` | ImageNet channel means | `[0.485, 0.456, 0.406]` |
| `preprocessing.std` | ImageNet channel stds | `[0.229, 0.224, 0.225]` |
| `inference.device` | Compute device | `cpu` |
| `inference.top_k` | Number of top predictions | `5` |

---

## Detailed Usage

### Step 1: Export a Model from Python

**Pretrained torchvision model (tracing):**

```bash
python scripts/export/export_resnet.py --model resnet18 --output model.pt
python scripts/export/export_resnet.py --model resnet50 --output resnet50.pt
```

**Custom model (tracing or scripting):**

```bash
python scripts/export/export_custom.py --method trace --output custom.pt
python scripts/export/export_custom.py --method script --output custom.pt
```

Tracing records operations by running a sample input through the model. It works for most architectures but cannot capture data-dependent control flow. Use scripting (`torch.jit.script`) for models with conditional branches or dynamic loops.

### Step 2: Load in Rust with CModule

```rust
// Inference-only loading (corresponds to CModule::load)
let model = tch::CModule::load("model.pt")?;

// Load onto a specific device (corresponds to CModule::load_on_device)
let model = tch::CModule::load_on_device("model.pt", Device::Cuda(0))?;

// Trainable loading (corresponds to TrainableCModule::load)
let vs = VarStore::new(Device::Cpu);
let trainable = TrainableCModule::load("model.pt", vs.root())?;
```

### Step 3: Run Forward Pass

```rust
// Single tensor input via Module trait
let output = image.unsqueeze(0).apply(&model);

// Multiple tensor inputs via forward_ts
let output = model.forward_ts(&[tensor1, tensor2])?;

// IValue inputs for complex models via forward_is
let output = model.forward_is(&[IValue::Tensor(input)])?;
```

### Step 4: Post-process Results

```rust
// Classification: softmax + top-k
let probs = output.softmax(-1, Kind::Float);
let top5 = imagenet::top(&probs, 5);
```

### Advanced: Training JIT Models in Rust

```rust
let vs = VarStore::new(device);
let mut model = TrainableCModule::load("model.pt", vs.root())?;
model.set_train();
let mut opt = Adam::default().build(&vs, 1e-4)?;

for (images, labels) in dataset.train_iter(128).shuffle() {
    let loss = model.forward_t(&images, true).cross_entropy_for_logits(&labels);
    opt.backward_step(&loss);
}
model.save("trained_model.pt")?;
```

---

## Development

### Running Tests

```bash
pytest tests/ -v
```

### Syntax Check

```bash
python -m py_compile src/models/exporter.py
python -m py_compile src/inference/predictor.py
python -m py_compile src/preprocessing/image.py
```

---

## tch-rs API Reference

| tch-rs API | Purpose | Python Equivalent |
|-----------|---------|-------------------|
| `CModule::load(path)` | Load TorchScript module | `torch.jit.load(path)` |
| `CModule::load_on_device(path, device)` | Load onto specific device | `torch.jit.load(path, map_location=device)` |
| `TrainableCModule::load(path, vs_root)` | Load with gradient tracking | `torch.jit.load(path)` (params auto-tracked) |
| `model.forward_ts(&[tensors])` | Forward pass with tensor list | `model(*tensors)` |
| `model.forward_is(&[ivalues])` | Forward pass with IValue list | `model(*args)` (complex types) |
| `tensor.apply(&model)` | Forward pass (single input) | `model(tensor)` |
| `imagenet::load_image_and_resize224(path)` | Load + ImageNet preprocess | `transforms.Compose([Resize, ToTensor, Normalize])` |
| `imagenet::top(&tensor, k)` | Top-k class predictions | `torch.topk(probs, k)` |

---

## References

- [tch-rs repository](https://github.com/LaurentMazare/tch-rs) - Rust bindings for PyTorch
- [PyTorch JIT documentation](https://pytorch.org/docs/stable/jit.html) - TorchScript export guide
- [Loading a PyTorch Model in C++](https://pytorch.org/tutorials/advanced/cpp_export.html) - Original C++ tutorial that tch-rs mirrors
- [tch-rs JIT example](https://github.com/LaurentMazare/tch-rs/tree/main/examples/jit) - Source example this workflow is based on

---

## License

MIT
