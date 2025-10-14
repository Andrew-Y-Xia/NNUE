/*
Tests for Tuna NNUE Network
*/

const HIDDEN_SIZE: usize = 128;
const QA: i16 = 255;

/// Network structure matching the trained model
/// Note: The actual file format from bullet may have padding/alignment
pub struct Network {
    /// Column-Major `HIDDEN_SIZE x 768` matrix.
    /// Values have quantization of QA (255).
    feature_weights: Vec<Vec<i16>>,  // [768][HIDDEN_SIZE]
    /// Vector with dimension `HIDDEN_SIZE`.
    /// Values have quantization of QA (255).
    feature_bias: Vec<i16>,  // [HIDDEN_SIZE]
    /// Column-Major `1 x (2 * HIDDEN_SIZE)` matrix.
    /// Values have quantization of QB (64).
    output_weights: Vec<i16>,  // [2 * HIDDEN_SIZE]
    /// Scalar output bias.
    /// Value has quantization of QA * QB (255 * 64 = 16320).
    output_bias: i16,
}

impl Network {
    /// Load network from binary file (bullet quantised.bin format)
    pub fn load(path: &str) -> Result<Self, std::io::Error> {
        use std::fs::File;
        use std::io::Read;
        
        let mut file = File::open(path)?;
        let mut buffer = Vec::new();
        file.read_to_end(&mut buffer)?;
        
        // Parse i16 values from binary
        let mut values: Vec<i16> = Vec::new();
        for chunk in buffer.chunks_exact(2) {
            values.push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
        
        let mut offset = 0;
        
        // Read feature weights: 768 x HIDDEN_SIZE
        let mut feature_weights = Vec::with_capacity(768);
        for _ in 0..768 {
            let mut row = Vec::with_capacity(HIDDEN_SIZE);
            for _ in 0..HIDDEN_SIZE {
                row.push(values[offset]);
                offset += 1;
            }
            feature_weights.push(row);
        }
        
        // Read feature bias: HIDDEN_SIZE
        let mut feature_bias = Vec::with_capacity(HIDDEN_SIZE);
        for _ in 0..HIDDEN_SIZE {
            feature_bias.push(values[offset]);
            offset += 1;
        }
        
        // Read output weights: 2 * HIDDEN_SIZE
        let mut output_weights = Vec::with_capacity(2 * HIDDEN_SIZE);
        for _ in 0..(2 * HIDDEN_SIZE) {
            output_weights.push(values[offset]);
            offset += 1;
        }
        
        // Read output bias
        let output_bias = values[offset];
        
        Ok(Network {
            feature_weights,
            feature_bias,
            output_weights,
            output_bias,
        })
    }
    
    /// Evaluate a position from accumulator values
    pub fn evaluate(&self, us: &[i16], them: &[i16]) -> i32 {
        let mut output = i32::from(self.output_bias);
        
        // Side-To-Move Accumulator -> Output
        for (&input, &weight) in us.iter().zip(&self.output_weights[..HIDDEN_SIZE]) {
            output += screlu(input) * i32::from(weight);
        }
        
        // Not-Side-To-Move Accumulator -> Output
        for (&input, &weight) in them.iter().zip(&self.output_weights[HIDDEN_SIZE..]) {
            output += screlu(input) * i32::from(weight);
        }
        
        output
    }
    
    /// Create accumulator for a position (simplified test version)
    /// In a real engine, this would be incrementally updated
    pub fn create_accumulator(&self, features: &[usize]) -> Vec<i16> {
        let mut acc = self.feature_bias.clone();
        
        for &feat_idx in features {
            if feat_idx < 768 {
                for i in 0..HIDDEN_SIZE {
                    acc[i] = acc[i].saturating_add(self.feature_weights[feat_idx][i]);
                }
            }
        }
        
        acc
    }
}

/// Square Clipped ReLU activation function
#[inline]
fn screlu(x: i16) -> i32 {
    let y = i32::from(x).clamp(0, i32::from(QA));
    y * y
}

#[cfg(test)]
mod tests {
    use super::*;
    
    #[test]
    fn test_load_network() {
        // Try to load the latest checkpoint
        let result = Network::load("checkpoints/tuna-60/quantised.bin");
        assert!(result.is_ok(), "Failed to load network: {:?}", result.err());
        
        let net = result.unwrap();
        println!("✓ Successfully loaded network");
        println!("  Output bias: {}", net.output_bias);
    }
    
    #[test]
    fn test_network_structure() {
        let net = Network::load("checkpoints/tuna-60/quantised.bin")
            .expect("Failed to load network");
        
        assert_eq!(net.feature_weights.len(), 768, "Feature weights should have 768 entries");
        assert_eq!(net.feature_bias.len(), HIDDEN_SIZE, "Feature bias should have HIDDEN_SIZE entries");
        assert_eq!(net.output_weights.len(), 2 * HIDDEN_SIZE, "Output weights should have 2*HIDDEN_SIZE entries");
        
        println!("✓ Network structure correct");
        println!("  Feature weights: 768 x {}", HIDDEN_SIZE);
        println!("  Output weights: {}", 2 * HIDDEN_SIZE);
    }
    
    #[test]
    fn test_screlu() {
        // Test SCReLU activation
        assert_eq!(screlu(0), 0);
        assert_eq!(screlu(10), 100);
        assert_eq!(screlu(QA), QA as i32 * QA as i32);
        assert_eq!(screlu(300), QA as i32 * QA as i32); // clipped
        assert_eq!(screlu(-10), 0); // negative clipped to 0
        println!("✓ SCReLU activation works correctly");
    }
    
    #[test]
    fn test_basic_inference() {
        let net = Network::load("checkpoints/tuna-60/quantised.bin")
            .expect("Failed to load network");
        
        // Test with empty position (just bias)
        let empty_acc = net.feature_bias.clone();
        let eval = net.evaluate(&empty_acc, &empty_acc);
        
        println!("✓ Basic inference works");
        println!("  Empty position eval: {}", eval);
        println!("  (Should be close to 0 for balanced training)");
        
        // Sanity check - eval shouldn't be wildly out of range
        assert!(eval.abs() < 10_000_000, "Empty position eval seems unreasonable");
    }
    
    #[test]
    fn test_position_evaluation() {
        let net = Network::load("checkpoints/tuna-60/quantised.bin")
            .expect("Failed to load network");
        
        // Test evaluation with some features
        // Note: These aren't proper HalfKP indices, just testing the mechanics
        let features1 = vec![100, 200, 300];
        let features2 = vec![150, 250, 350];
        
        let acc1 = net.create_accumulator(&features1);
        let acc2 = net.create_accumulator(&features2);
        
        let eval = net.evaluate(&acc1, &acc2);
        
        println!("✓ Position evaluation test: {}", eval);
        println!("  (Testing evaluation mechanics, not chess logic)");
        
        // Just verify it completes without crashing
        // The actual value isn't meaningful without proper feature encoding
    }
    
    #[test]
    fn test_evaluation_range() {
        let net = Network::load("checkpoints/tuna-60/quantised.bin")
            .expect("Failed to load network");
        
        // Test various positions
        let test_cases = vec![
            (vec![], vec![]),  // Empty
            (vec![0, 1, 2], vec![]),  // Asymmetric
            (vec![0, 1, 2], vec![0, 1, 2]),  // Symmetric
        ];
        
        for (i, (white_feats, black_feats)) in test_cases.iter().enumerate() {
            let white_acc = net.create_accumulator(white_feats);
            let black_acc = net.create_accumulator(black_feats);
            let eval = net.evaluate(&white_acc, &black_acc);
            
            println!("  Test case {}: eval = {}", i, eval);
        }
        
        println!("✓ Evaluation range test complete");
    }
    
    #[test]
    fn test_network_weights_nonzero() {
        let net = Network::load("checkpoints/tuna-60/quantised.bin")
            .expect("Failed to load network");
        
        // Check that weights were actually trained (not all zeros)
        let mut nonzero_feature_weights = 0;
        let mut nonzero_output_weights = 0;
        
        for feat in &net.feature_weights {
            for &val in feat {
                if val != 0 {
                    nonzero_feature_weights += 1;
                }
            }
        }
        
        for &val in &net.output_weights {
            if val != 0 {
                nonzero_output_weights += 1;
            }
        }
        
        println!("✓ Network has trained weights:");
        println!("  Non-zero feature weights: {}/{}", 
            nonzero_feature_weights, 768 * HIDDEN_SIZE);
        println!("  Non-zero output weights: {}/{}", 
            nonzero_output_weights, 2 * HIDDEN_SIZE);
        
        // At least 10% of weights should be non-zero after training
        assert!(nonzero_feature_weights > 768 * HIDDEN_SIZE / 10,
            "Too few non-zero feature weights");
        assert!(nonzero_output_weights > 2 * HIDDEN_SIZE / 10,
            "Too few non-zero output weights");
    }
    
    #[test]
    fn test_nnue_evaluations() {
        use bullet_lib::{
            game::inputs,
            nn::optimiser,
            trainer::save::SavedFormat,
            value::ValueTrainerBuilder,
        };
        
        const QB: i16 = 64;
        const SCALE: f32 = 400.0;
        
        let mut trainer = ValueTrainerBuilder::default()
            .dual_perspective()
            .optimiser(optimiser::AdamW)
            .inputs(inputs::Chess768)
            .save_format(&[
                SavedFormat::id("l0w").round().quantise::<i16>(QA),
                SavedFormat::id("l0b").round().quantise::<i16>(QA),
                SavedFormat::id("l1w").round().quantise::<i16>(QB),
                SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
            ])
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .build(|builder, stm_inputs, ntm_inputs| {
                let l0 = builder.new_affine("l0", 768, HIDDEN_SIZE);
                let l1 = builder.new_affine("l1", 2 * HIDDEN_SIZE, 1);
                
                let stm_hidden = l0.forward(stm_inputs).screlu();
                let ntm_hidden = l0.forward(ntm_inputs).screlu();
                let hidden_layer = stm_hidden.concat(ntm_hidden);
                
                l1.forward(hidden_layer)
            });
        
        // Load the trained network
        trainer.optimiser.load_weights_from_file("checkpoints/tuna-100/optimiser_state/weights.bin")
            .expect("Failed to load weights");
        
        // Test starting position
        let start_pos = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1 | 0 | 0.0";
        let start_eval = SCALE * trainer.eval(start_pos);
        println!("Starting position: {:.2} cp", start_eval);
        assert!(start_eval.abs() < 100.0, "Starting position should be relatively balanced");
        
        // Test position with material advantage
        let white_up_pawn = "8/8/8/4k3/8/8/4KP2/8 w - - 0 1 | 0 | 0.0";
        let pawn_eval = SCALE * trainer.eval(white_up_pawn);
        println!("K+P vs K: {:.2} cp", pawn_eval);
        assert!(pawn_eval > 0.0, "White with extra pawn should have positive eval");
        
        // Test symmetric position
        let symmetric = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2 | 0 | 0.0";
        let symm_eval = SCALE * trainer.eval(symmetric);
        println!("After 1.e4 e5: {:.2} cp", symm_eval);
        assert!(symm_eval.abs() < 100.0, "Symmetric position should be relatively balanced");
        
        // Test large material advantage
        let white_many_pawns = "4k3/8/8/8/8/8/PPPPPPPP/4K3 w - - 0 1 | 0 | 0.0";
        let many_pawns_eval = SCALE * trainer.eval(white_many_pawns);
        println!("K+8P vs K: {:.2} cp", many_pawns_eval);
        assert!(many_pawns_eval > pawn_eval, "More material should give higher eval");
        
        println!("✓ All evaluation tests passed!");
    }
}

fn main() {
    println!("=== NNUE Evaluation Tests ===\n");
    
    // Build the trainer with the same architecture as training
    use bullet_lib::{
        game::inputs,
        nn::optimiser,
        trainer::save::SavedFormat,
        value::ValueTrainerBuilder,
    };
    
    const QB: i16 = 64;
    const SCALE: f32 = 400.0;
    
    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(optimiser::AdamW)
        .inputs(inputs::Chess768)
        .save_format(&[
            SavedFormat::id("l0w").round().quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w").round().quantise::<i16>(QB),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs| {
            let l0 = builder.new_affine("l0", 768, HIDDEN_SIZE);
            let l1 = builder.new_affine("l1", 2 * HIDDEN_SIZE, 1);
            
            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden_layer = stm_hidden.concat(ntm_hidden);
            
            l1.forward(hidden_layer)
        });
    
    // Try to load the latest checkpoint
    let checkpoint_path = "checkpoints/tuna-100/optimiser_state/weights.bin";
    println!("Loading network from: {}", checkpoint_path);
    
    match trainer.optimiser.load_weights_from_file(checkpoint_path) {
        Ok(_) => println!("✓ Network loaded successfully!\n"),
        Err(e) => {
            eprintln!("✗ Failed to load network: {:?}", e);
            eprintln!("Available checkpoints:");
            eprintln!("  checkpoints/tuna-10/optimiser_state/weights.bin");
            eprintln!("  checkpoints/tuna-20/optimiser_state/weights.bin");
            eprintln!("  ...");
            eprintln!("  checkpoints/tuna-100/optimiser_state/weights.bin");
            return;
        }
    }
    
    // Test positions with expected evaluations
    let test_positions = vec![
        (
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "Starting position",
            "Should be close to 0.0 (equal)",
        ),
        (
            "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1",
            "After 1.e4",
            "Should be slightly positive for white",
        ),
        (
            "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 4 3",
            "Petrov Defense",
            "Should be relatively balanced",
        ),
        (
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
            "Two Knights Defense",
            "Should be relatively balanced",
        ),
        (
            "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2",
            "After 1.e4 e5",
            "Should be close to 0.0 (symmetric)",
        ),
        (
            "rnbqkb1r/pppp1ppp/5n2/4p3/4P3/3P1N2/PPP2PPP/RNBQKB1R b KQkq - 0 3",
            "Philidor Defense",
            "Should be slightly positive for white",
        ),
        (
            "r1bqkbnr/pppp1ppp/2n5/1B2p3/4P3/5N2/PPPP1PPP/RNBQK2R b KQkq - 3 3",
            "Ruy Lopez",
            "Should be positive for white",
        ),
        (
            "rnbqkbnr/pp1ppppp/8/2p5/4P3/8/PPPP1PPP/RNBQKBNR w KQkq c6 0 2",
            "Sicilian Defense",
            "Should be slightly positive for white",
        ),
        (
            "rnbqkb1r/pppppppp/5n2/8/3P4/8/PPP1PPPP/RNBQKBNR w KQkq - 1 2",
            "After 1.d4 Nf6",
            "Should be slightly positive for white",
        ),
        (
            "8/8/8/4k3/8/8/4K3/8 w - - 0 1",
            "King endgame (equal)",
            "Should be close to 0.0",
        ),
        (
            "8/8/8/4k3/8/8/4KP2/8 w - - 0 1",
            "K+P vs K",
            "Should be positive for white",
        ),
        (
            "4k3/8/8/8/8/8/PPPPPPPP/4K3 w - - 0 1",
            "K+8P vs K",
            "Should be very positive for white",
        ),
        (
            "rnbqk2r/pppp1ppp/5n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4",
            "Italian Game",
            "Should be relatively balanced",
        ),
        (
            "r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3",
            "After 1.e4 e5 2.Nf3 Nc6",
            "Should be close to 0.0",
        ),
    ];
    
    println!("Evaluating test positions:\n");
    println!("{:<60} {:>12} {}", "Position", "Eval (cp)", "Description");
    println!("{}", "=".repeat(90));
    
    for (fen, name, description) in test_positions {
        // Note: bullet eval() expects format: "FEN | ply | result"
        // For pure evaluation, we use ply=0 and result=0.0
        let eval_input = format!("{} | 0 | 0.0", fen);
        let raw_eval = trainer.eval(&eval_input);
        let eval_cp = SCALE * raw_eval;
        
        println!("{:<60} {:>11.2} cp   {}", name, eval_cp, description);
    }
    
    println!("\n{}", "=".repeat(90));
    println!("\nInterpretation:");
    println!("  - Positive values favor White");
    println!("  - Negative values favor Black");
    println!("  - Values near 0.0 indicate equality");
    println!("  - Typical opening positions: -50 to +50 cp");
    println!("  - One pawn advantage: ~100 cp");
    println!("\nRun 'cargo test --bin tests' for the full test suite");
}
