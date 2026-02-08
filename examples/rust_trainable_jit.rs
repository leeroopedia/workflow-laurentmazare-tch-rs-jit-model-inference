// Example: Training a TorchScript model in Rust using TrainableCModule.
//
// Loads a TorchScript module with gradient tracking enabled, allowing
// continued training or fine-tuning in Rust without Python.
//
// Prerequisites:
//   1. Export a trainable model: python scripts/export/export_custom.py --output model.pt
//   2. Have MNIST data in ./data/ directory
//
// Usage:
//   cargo run --example rust_trainable_jit
//
// This example corresponds to examples/jit-train/main.rs in the tch-rs repository.

use anyhow::Result;
use tch::nn::{Adam, ModuleT, OptimizerConfig, VarStore};
use tch::vision::dataset::Dataset;
use tch::{CModule, Device, TrainableCModule};

fn train_and_save(dataset: &Dataset, device: Device) -> Result<()> {
    // Step 1: Load model with TrainableCModule for gradient tracking.
    // Parameters are registered with VarStore, enabling optimizer updates.
    let vs = VarStore::new(device);
    let mut trainable = TrainableCModule::load("model.pt", vs.root())?;
    trainable.set_train();

    let initial_acc = trainable.batch_accuracy_for_logits(
        &dataset.test_images,
        &dataset.test_labels,
        vs.device(),
        1024,
    );
    println!("Initial accuracy: {:5.2}%", 100.0 * initial_acc);

    // Step 2: Train with Adam optimizer
    let mut opt = Adam::default().build(&vs, 1e-4)?;
    for epoch in 1..20 {
        for (images, labels) in dataset
            .train_iter(128)
            .shuffle()
            .to_device(vs.device())
            .take(50)
        {
            let loss = trainable
                .forward_t(&images, true)
                .cross_entropy_for_logits(&labels);
            opt.backward_step(&loss);
        }
        let test_acc = trainable.batch_accuracy_for_logits(
            &dataset.test_images,
            &dataset.test_labels,
            vs.device(),
            1024,
        );
        println!("epoch: {:4} test acc: {:5.2}%", epoch, 100.0 * test_acc);
    }

    // Step 3: Save the fine-tuned model
    trainable.save("trained_model.pt")?;
    println!("Saved trained model to trained_model.pt");
    Ok(())
}

fn load_and_evaluate(dataset: &Dataset, device: Device) -> Result<()> {
    // Load the trained model back for inference-only evaluation
    let mut module = CModule::load_on_device("trained_model.pt", device)?;
    module.set_eval();
    let accuracy = module.batch_accuracy_for_logits(
        &dataset.test_images,
        &dataset.test_labels,
        device,
        1024,
    );
    println!("Final accuracy (eval mode): {:5.2}%", 100.0 * accuracy);
    Ok(())
}

fn main() -> Result<()> {
    let dataset = tch::vision::mnist::load_dir("data")?;
    // Reshape for conv model: [N, 784] -> [N, 1, 28, 28]
    let dataset = Dataset {
        train_images: dataset.train_images.view([-1, 1, 28, 28]),
        test_images: dataset.test_images.view([-1, 1, 28, 28]),
        ..dataset
    };

    let device = Device::Cpu;
    train_and_save(&dataset, device)?;
    load_and_evaluate(&dataset, device)?;
    Ok(())
}
