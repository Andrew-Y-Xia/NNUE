/*
NNUE Training for Tuna Chess Engine

Architecture: (768 -> 128)x2 -> 1
- Simple single-layer NNUE with 128 hidden neurons
- Uses SCReLU activation function
- Trains on ~3.5M positions from game data

Data Format: positions.txt
- Each line: <FEN> | <score> | <result>
- Score is in centipawns (white relative)
- Result is white relative (1.0 = white win, 0.5 = draw, 0.0 = black win)
*/

use bullet_lib::{
    game::inputs,
    nn::optimiser,
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader},
};

const HIDDEN_SIZE: usize = 128;
const SCALE: i32 = 400;
const QA: i16 = 255;
const QB: i16 = 64;

fn main() {
    let mut trainer = ValueTrainerBuilder::default()
        // Makes `ntm_inputs` available (dual perspective network)
        .dual_perspective()
        
        // Optimizer: AdamW with default settings
        .optimiser(optimiser::AdamW)
        
        // Input features: 768 piece-square inputs
        .inputs(inputs::Chess768)
        
        // Quantization format for efficient inference
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w").round().quantise::<i16>(QB),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        
        // Loss function: sigmoid + squared error
        // Target = wdl * result + (1 - wdl) * tanh(score / SCALE)
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        
        // Network architecture: (768 -> HIDDEN_SIZE)x2 -> 1
        .build(|builder, stm_inputs, ntm_inputs| {
            // Layer 0: Feature transformer (768 -> HIDDEN_SIZE)
            let l0 = builder.new_affine("l0", 768, HIDDEN_SIZE);
            
            // Layer 1: Output layer (2 * HIDDEN_SIZE -> 1)
            let l1 = builder.new_affine("l1", 2 * HIDDEN_SIZE, 1);
            
            // Forward pass
            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden_layer = stm_hidden.concat(ntm_hidden);
            
            l1.forward(hidden_layer)
        });

    let schedule = TrainingSchedule {
        net_id: "tuna".to_string(),
        eval_scale: SCALE as f32,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch: 6104,
            start_superbatch: 1,
            end_superbatch: 60,
        },
        wdl_scheduler: wdl::ConstantWDL { value: 0.5 },
        lr_scheduler: lr::ExponentialDecayLR {
            initial_lr: 0.001,
            final_lr: 0.0001,
            final_superbatch: 60,
        },
        save_rate: 10,
    };

    let settings = LocalSettings {
        threads: 4,
        test_set: None,
        output_directory: "checkpoints",
        batch_queue_size: 64,
    };

    // First, we need to convert positions.txt to bullet format
    println!("Note: Before training, convert positions.txt to bullet format:");
    println!("  1. Build bullet-utils: cargo build --release --package bullet-utils");
    println!("  2. Convert data: ./target/release/bullet-utils convert positions.txt data/positions.data");
    println!("  3. Shuffle data: ./target/release/bullet-utils shuffle data/positions.data");
    println!();
    
    // Load the converted data
    let data_loader = loader::DirectSequentialDataLoader::new(&["data/positions.data"]);
    
    println!("Starting training...");
    println!("Architecture: (768 -> {})x2 -> 1", HIDDEN_SIZE);
    println!("Training positions: ~3.5M");
    println!("Batch size: 16,384");
    println!("Superbatches: 1-60");
    println!();
    
    trainer.run(&schedule, &settings, &data_loader);
    
    println!("\nTraining complete!");
    println!("Networks saved in: checkpoints/tuna-*/");
}
