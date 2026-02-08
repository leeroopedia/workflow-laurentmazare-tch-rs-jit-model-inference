// Example: Loading and running a TorchScript model in Rust using tch-rs.
//
// This is the Rust-side implementation that consumes models exported by
// the Python scripts in scripts/export/.
//
// Prerequisites:
//   1. Export a model: python scripts/export/export_resnet.py --output model.pt
//   2. Have libtorch installed (see tch-rs docs)
//
// Usage (within a Cargo project with tch as a dependency):
//   cargo run --example rust_inference -- model.pt image.jpg
//
// This example corresponds to examples/jit/main.rs in the tch-rs repository.

use anyhow::{bail, Result};
use tch::vision::imagenet;

pub fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let (model_file, image_file) = match args.as_slice() {
        [_, m, i] => (m.to_owned(), i.to_owned()),
        _ => bail!("usage: rust_inference model.pt image.jpg"),
    };

    // Step 1: Load the image and preprocess with ImageNet normalization.
    // This produces a [3, 224, 224] tensor, matching Python's preprocessing.
    let image = imagenet::load_image_and_resize224(image_file)?;

    // Step 2: Load the TorchScript module exported from Python.
    // CModule::load deserializes the .pt file into a callable module.
    let model = tch::CModule::load(model_file)?;

    // Step 3: Run forward pass with softmax.
    // unsqueeze(0) adds a batch dimension: [3, 224, 224] -> [1, 3, 224, 224]
    // apply(&model) calls CModule::forward internally
    // softmax(-1, Kind::Float) converts logits to probabilities
    let output = image
        .unsqueeze(0)
        .apply(&model)
        .softmax(-1, tch::Kind::Float);

    // Step 4: Print top-5 predictions with ImageNet class names.
    for (probability, class) in imagenet::top(&output, 5).iter() {
        println!("{:50} {:5.2}%", class, 100.0 * probability);
    }

    Ok(())
}
