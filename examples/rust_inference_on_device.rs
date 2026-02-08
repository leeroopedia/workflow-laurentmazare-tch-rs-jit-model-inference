// Example: Loading a TorchScript model onto a specific device in Rust.
//
// Uses CModule::load_on_device to load directly onto CPU or CUDA,
// which is useful when the model was saved on a different device.
//
// Usage:
//   cargo run --example rust_inference_on_device -- model.pt image.jpg cpu
//   cargo run --example rust_inference_on_device -- model.pt image.jpg cuda

use anyhow::{bail, Result};
use tch::{Device, Kind};
use tch::vision::imagenet;

pub fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().collect();
    let (model_file, image_file, device) = match args.as_slice() {
        [_, m, i, d] => {
            let device = match d.as_str() {
                "cuda" | "gpu" => Device::Cuda(0),
                _ => Device::Cpu,
            };
            (m.to_owned(), i.to_owned(), device)
        }
        [_, m, i] => (m.to_owned(), i.to_owned(), Device::Cpu),
        _ => bail!("usage: rust_inference_on_device model.pt image.jpg [cpu|cuda]"),
    };

    println!("Using device: {:?}", device);

    // Load image and move to target device
    let image = imagenet::load_image_and_resize224(image_file)?.to_device(device);

    // Load model directly onto the target device
    let model = tch::CModule::load_on_device(model_file, device)?;

    // Run inference
    let output = image
        .unsqueeze(0)
        .apply(&model)
        .softmax(-1, Kind::Float);

    println!("\nTop 5 Predictions:");
    for (probability, class) in imagenet::top(&output, 5).iter() {
        println!("  {:50} {:5.2}%", class, 100.0 * probability);
    }

    Ok(())
}
