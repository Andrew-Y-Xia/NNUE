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
    game::{
        formats::sfbinpack::{TrainingDataEntry, chess::{r#move::MoveType, piecetype::PieceType}},
        inputs,
    },
    nn::optimiser,
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{ValueTrainerBuilder, loader, loader::DataLoader},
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
            batches_per_superbatch: 6104 * 16,
            start_superbatch: 1,
            end_superbatch: 100,
        },
        wdl_scheduler: wdl::LinearWDL {
            start: 0.5,
            end: 0.8,
        },
        lr_scheduler: lr::ExponentialDecayLR {
            initial_lr: 0.001,
            final_lr: 0.0001,
            final_superbatch: 100,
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
    let data_loader = loader::DirectSequentialDataLoader::new(&["data/filtered-positions.data"]);
    let _data_loader = {
        // To load multiple files, list them in this array
        let file_paths = &[
            "data/test80-2023-05-may-2tb7p.v6.min.binpack",
            "data/test80-2023-06-jun-2tb7p.min-v2.v6.binpack",
            "data/test80-2023-07-jul-2tb7p.min-v2.v6.binpack",
            "data/test80-2024-01-jan-2tb7p.min-v2.v6.binpack",
            "data/test80-2024-02-feb-2tb7p.min-v2.v6.binpack",
            "data/test80-2024-03-mar-2tb7p.min-v2.v6.binpack",
            "data/test80-2024-04-apr-2tb7p.min-v2.v6.binpack",
            "data/test80-2024-05-may-2tb7p.min-v2.v6.binpack",
        ];
        let buffer_size_mb = 1024 * 4;
        let threads = 4;
        fn filter(entry: &TrainingDataEntry) -> bool {
            entry.ply >= 16
                && !entry.pos.is_checked(entry.pos.side_to_move())
                && entry.score.unsigned_abs() <= 10000
                && entry.mv.mtype() == MoveType::Normal
                && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
        }

        loader::SfBinpackLoader::new_concat_multiple(file_paths, buffer_size_mb, threads, filter)
    };

    

    println!("Starting training...");
    println!("Architecture: (768 -> {})x2 -> 1", HIDDEN_SIZE);
    
    // Count positions in the data loader
    use bullet_lib::game::formats::bulletformat::ChessBoard;
    if let Some(position_count) = DataLoader::<ChessBoard>::count_positions(&data_loader) {
        println!("Loaded positions: {}", position_count);
    } else {
        println!("Loaded positions: Unknown (unable to count)");
    }
    
    println!("Batch size: 16,384");
    println!("Superbatches: 1-100");
    println!();
    
    trainer.run(&schedule, &settings, &data_loader);
    
    println!("\nTraining complete!");
    println!("Networks saved in: checkpoints/tuna-*/");
}
