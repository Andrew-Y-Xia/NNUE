/*
Tests for Tuna NNUE Network
*/

const HIDDEN_SIZE: usize = 128;
const QA: i16 = 255;
const QB: i16 = 64;
const SCALE: i32 = 400;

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
    
    /// Evaluate a FEN position using quantized model
    /// Returns evaluation in centipawns
    pub fn eval_fen(&self, fen: &str) -> i32 {
        let (white_features, black_features) = extract_features_from_fen(fen);
        let white_acc = self.create_accumulator(&white_features);
        let black_acc = self.create_accumulator(&black_features);
        
        // Determine side to move from FEN
        let stm_white = fen.split_whitespace().nth(1) == Some("w");
        
        let raw_eval = if stm_white {
            self.evaluate(&white_acc, &black_acc)
        } else {
            self.evaluate(&black_acc, &white_acc)
        };
        
        // Convert to centipawns
        // raw_eval is scaled by: SCReLU(QA)^2 * QB * output_bias(QA*QB)
        // = QA^2 * QB for the activations, and QA*QB for bias
        // Total scaling factor = QA^2 * QB = 255^2 * 64 = 4,161,600
        // To convert to centipawns: (raw_eval * SCALE) / (QA^2 * QB)
        // Use i64 to avoid overflow
        let raw_eval_i64 = raw_eval as i64;
        let scale_i64 = SCALE as i64;
        let qa_i64 = QA as i64;
        let qb_i64 = QB as i64;
        
        ((raw_eval_i64 * scale_i64) / (qa_i64 * qa_i64 * qb_i64)) as i32
    }
}

/// Square Clipped ReLU activation function
#[inline]
fn screlu(x: i16) -> i32 {
    let y = i32::from(x).clamp(0, i32::from(QA));
    y * y
}

/// Extract Chess768 features from FEN string
/// Chess768 = 12 piece types × 64 squares = 768 inputs
/// Feature index = piece_type * 64 + square
/// Piece types: White P,N,B,R,Q,K (0-5), Black p,n,b,r,q,k (6-11)
/// Square numbering: 0=a1, 1=b1, ..., 7=h1, 8=a2, ..., 63=h8
/// Returns (white_features, black_features) where each is a list of feature indices
fn extract_features_from_fen(fen: &str) -> (Vec<usize>, Vec<usize>) {
    let parts: Vec<&str> = fen.split_whitespace().collect();
    if parts.is_empty() {
        return (vec![], vec![]);
    }
    
    let board_str = parts[0];
    let mut white_features = Vec::new();
    let mut black_features = Vec::new();
    
    // FEN starts at rank 8 (top) and goes down to rank 1 (bottom)
    // Square numbering: rank 1 = squares 0-7, rank 2 = squares 8-15, ..., rank 8 = squares 56-63
    let mut rank = 7;  // Start at rank 8 (index 7)
    let mut file = 0;  // Start at file a (index 0)
    
    for ch in board_str.chars() {
        match ch {
            '/' => {
                // Move to next rank
                rank -= 1;
                file = 0;
                continue;
            }
            '1'..='8' => {
                // Empty squares
                file += ch.to_digit(10).unwrap() as usize;
                continue;
            }
            piece => {
                // Calculate square index: rank * 8 + file
                let square = rank * 8 + file;
                
                // Map piece character to piece type index (0-11)
                let piece_type = match piece {
                    'P' => 0,  // White Pawn
                    'N' => 1,  // White Knight
                    'B' => 2,  // White Bishop
                    'R' => 3,  // White Rook
                    'Q' => 4,  // White Queen
                    'K' => 5,  // White King
                    'p' => 6,  // Black Pawn
                    'n' => 7,  // Black Knight
                    'b' => 8,  // Black Bishop
                    'r' => 9,  // Black Rook
                    'q' => 10, // Black Queen
                    'k' => 11, // Black King
                    _ => {
                        file += 1;
                        continue;
                    }
                };
                
                // Chess768 feature index: piece_type * 64 + square
                // From white's perspective
                let white_idx = piece_type * 64 + square;
                white_features.push(white_idx);
                
                // From black's perspective (flip square vertically and swap colors)
                let flipped_sq = square ^ 56; // Flip rank
                let flipped_piece_type = if piece_type < 6 {
                    piece_type + 6  // White piece -> Black piece
                } else {
                    piece_type - 6  // Black piece -> White piece
                };
                let black_idx = flipped_piece_type * 64 + flipped_sq;
                black_features.push(black_idx);
                
                file += 1;
            }
        }
    }
    
    (white_features, black_features)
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
    fn test_nnue_evaluations_quantized() {
        // Load the QUANTIZED network (i16 weights)
        let net = Network::load("checkpoints/tuna-100/quantised.bin")
            .expect("Failed to load quantized network");
        
        println!("✓ Loaded quantized network from checkpoints/tuna-100/quantised.bin");
        
        // Test starting position
        let start_pos = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";
        let start_eval = net.eval_fen(start_pos);
        println!("Starting position: {} cp", start_eval);
        assert!(start_eval.abs() < 100, "Starting position should be relatively balanced");
        
        // Test position with material advantage
        let white_up_pawn = "8/8/8/4k3/8/8/4KP2/8 w - - 0 1";
        let pawn_eval = net.eval_fen(white_up_pawn);
        println!("K+P vs K: {} cp", pawn_eval);
        assert!(pawn_eval > 0, "White with extra pawn should have positive eval");
        
        // Test symmetric position
        let symmetric = "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2";
        let symm_eval = net.eval_fen(symmetric);
        println!("After 1.e4 e5: {} cp", symm_eval);
        assert!(symm_eval.abs() < 150, "Symmetric position should be relatively balanced");
        
        // Test large material advantage
        let white_many_pawns = "4k3/8/8/8/8/8/PPPPPPPP/4K3 w - - 0 1";
        let many_pawns_eval = net.eval_fen(white_many_pawns);
        println!("K+8P vs K: {} cp", many_pawns_eval);
        assert!(many_pawns_eval > pawn_eval, "More material should give higher eval");
        
        println!("✓ All quantized evaluation tests passed!");
    }
    
    #[test]
    fn test_quantized_model_sanity() {
        // Load quantized model (i16) - this is what the engine uses
        let net = Network::load("checkpoints/tuna-100/quantised.bin")
            .expect("Failed to load quantized network");
        
        println!("\n=== Quantized Model Sanity Checks ===");
        
        // Test that the model gives reasonable evaluations
        let test_positions = vec![
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "Starting position", "near 0"),
            ("8/8/8/4k3/8/8/4KP2/8 w - - 0 1", "K+P vs K", "positive (white advantage)"),
            ("8/8/8/4k3/8/8/4Kp2/8 w - - 0 1", "K vs K+p", "negative (black advantage)"),
            ("4k3/8/8/8/8/8/PPPPPPPP/4K3 w - - 0 1", "K+8P vs K", "large positive"),
            ("4k3/pppppppp/8/8/8/8/8/4K3 w - - 0 1", "K vs K+8p", "large negative"),
            ("8/8/8/4k3/8/8/4K3/8 w - - 0 1", "K vs K", "near 0"),
            ("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2", "1.e4 e5", "near 0 (symmetric)"),
        ];
        
        println!("\n{:<50} {:>12} {}", "Position", "Eval (cp)", "Expected");
        println!("{}", "=".repeat(80));
        
        let mut all_pass = true;
        
        for (fen, name, expected) in test_positions.iter() {
            let eval = net.eval_fen(fen);
            let pass = match *expected {
                "near 0" => eval.abs() < 200,
                "near 0 (symmetric)" => eval.abs() < 200,
                "positive (white advantage)" => eval > 50,
                "negative (black advantage)" => eval < -50,
                "large positive" => eval > 500,
                "large negative" => eval < -500,
                _ => true,
            };
            
            let status = if pass { "✓" } else { "✗" };
            println!("{:<50} {:>11} cp  {} {}", name, eval, status, expected);
            
            if !pass {
                all_pass = false;
            }
        }
        
        println!("{}", "=".repeat(80));
        
        if all_pass {
            println!("✓ All sanity checks passed!");
            println!("  - Model gives reasonable evaluations");
            println!("  - Signs are correct (positive for white advantage, negative for black)");
            println!("  - Magnitudes are reasonable for material differences");
        } else {
            println!("✗ Some sanity checks failed - review model or feature extraction");
        }
        
        assert!(all_pass, "Quantized model sanity checks failed");
    }
    
    #[test]
    fn test_quantized_model_symmetry() {
        let net = Network::load("checkpoints/tuna-100/quantised.bin")
            .expect("Failed to load quantized network");
        
        println!("\n=== Testing Symmetry Properties ===");
        
        // Test that symmetric positions give similar evaluations
        let symmetric_tests = vec![
            (
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2",
                "rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 2",
                "1.e4 e5 - white to move vs black to move"
            ),
            (
                "8/8/8/4k3/4K3/8/8/8 w - - 0 1",
                "8/8/8/4k3/4K3/8/8/8 b - - 0 1",
                "King opposition - white to move vs black to move"
            ),
        ];
        
        println!("\n{:<50} {:>12} {:>12} {:>12}", "Position Pair", "White STM", "Black STM", "Diff");
        println!("{}", "=".repeat(90));
        
        for (white_stm, black_stm, desc) in symmetric_tests.iter() {
            let eval_white = net.eval_fen(white_stm);
            let eval_black = net.eval_fen(black_stm);
            let diff = (eval_white + eval_black).abs(); // Should be close to opposite
            
            println!("{:<50} {:>11} cp {:>11} cp {:>11} cp", 
                     desc, eval_white, eval_black, diff);
        }
        
        println!("\n✓ Symmetry test complete");
    }
    
    #[test]
    fn test_feature_extraction_debug() {
        println!("\n=== Debugging Feature Extraction ===");
        
        // Test simple position: just white king on e1 and black king on e8
        let fen = "4k3/8/8/8/8/8/8/4K3 w - - 0 1";
        let (white_feats, black_feats) = extract_features_from_fen(fen);
        
        println!("FEN: {}", fen);
        println!("White features: {:?}", white_feats);
        println!("Black features: {:?}", black_feats);
        println!("White king should be at e1 (square 4)");
        println!("Black king should be at e8 (square 60)");
        
        // Add a pawn
        let fen2 = "4k3/8/8/8/8/8/4P3/4K3 w - - 0 1";
        let (white_feats2, black_feats2) = extract_features_from_fen(fen2);
        
        println!("\nFEN: {}", fen2);
        println!("White features: {:?}", white_feats2);
        println!("Black features: {:?}", black_feats2);
        println!("White pawn should be at e2 (square 12)");
        
        // Chess768: piece_type * 64 + square
        // White King = type 5, e1 = square 4 -> 5*64 + 4 = 324
        // White Pawn = type 0, e2 = square 12 -> 0*64 + 12 = 12
    }
    
    #[test]
    fn test_quantized_vs_float_accuracy() {
        use bullet_lib::{
            game::inputs,
            nn::optimiser,
            trainer::save::SavedFormat,
            value::ValueTrainerBuilder,
        };
        
        // Load quantized model (i16)
        let net = Network::load("checkpoints/tuna-100/quantised.bin")
            .expect("Failed to load quantized network");
        
        // Load floating-point model (f32)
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
        
        trainer.optimiser.load_weights_from_file("checkpoints/tuna-100/optimiser_state/weights.bin")
            .expect("Failed to load float weights");
        
        println!("\n=== Comparing Quantized vs Float Model ===");
        
        // Test positions
        let test_positions = vec![
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "Starting position"),
            ("8/8/8/4k3/8/8/4KP2/8 w - - 0 1", "K+P vs K"),
            ("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2", "After 1.e4 e5"),
            ("4k3/8/8/8/8/8/PPPPPPPP/4K3 w - - 0 1", "K+8P vs K"),
            ("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", "Two Knights"),
            ("8/8/8/4k3/8/8/4K3/8 w - - 0 1", "K vs K"),
            ("rnbqkb1r/pppp1ppp/5n2/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 4 3", "Petrov Defense"),
        ];
        
        println!("\n{:<40} {:>12} {:>12} {:>12} {:>10}", 
                 "Position", "Quantized", "Float", "Diff", "Diff %");
        println!("{}", "=".repeat(90));
        
        let mut max_diff = 0.0f32;
        let mut total_abs_diff = 0.0f32;
        let mut count = 0;
        
        for (fen, name) in test_positions.iter() {
            // Get quantized eval
            let quant_eval = net.eval_fen(fen) as f32;
            
            // Get float eval
            let eval_input = format!("{} | 0 | 0.0", fen);
            let float_eval = SCALE as f32 * trainer.eval(&eval_input);
            
            // Calculate difference
            let diff = (quant_eval - float_eval).abs();
            let diff_pct = if float_eval.abs() > 10.0 {
                (diff / float_eval.abs()) * 100.0
            } else {
                // For near-zero evaluations, percentage doesn't make sense
                diff
            };
            
            println!("{:<40} {:>11.1} cp {:>11.1} cp {:>11.1} cp {:>9.1}%", 
                     name, quant_eval, float_eval, diff, diff_pct);
            
            max_diff = max_diff.max(diff);
            total_abs_diff += diff;
            count += 1;
        }
        
        let avg_abs_diff = total_abs_diff / count as f32;
        
        println!("{}", "=".repeat(90));
        println!("Average absolute difference: {:.1} cp", avg_abs_diff);
        println!("Maximum absolute difference: {:.1} cp", max_diff);
        
        // Reasonable thresholds for quantized vs float:
        // - Average difference < 100 cp is acceptable for quantization
        // - Max difference < 300 cp is reasonable
        
        if avg_abs_diff < 100.0 && max_diff < 300.0 {
            println!("\n✓ Quantized model is reasonably close to float model!");
            println!("  Average error: {:.1} cp (< 1 pawn)", avg_abs_diff);
            println!("  Maximum error: {:.1} cp (< 3 pawns)", max_diff);
        } else if avg_abs_diff < 200.0 {
            println!("\n⚠ Quantized model has moderate differences from float model");
            println!("  This may be acceptable depending on use case");
        } else {
            println!("\n✗ Quantized model differs significantly from float model");
            println!("  May indicate feature extraction or scaling issues");
        }
        
        // Don't make this test fail - it's informational
        println!("\n✓ Comparison complete");
    }
    
    #[test]
    fn test_cpp_rust_parity() {
        let net = Network::load("checkpoints/tuna-100/quantised.bin")
            .expect("Failed to load quantized network");
        
        println!("\n=== Verifying C++ and Rust NNUE Match ===");
        println!("These values should match the C++ test_nnue_complex output");
        
        // Test the exact positions from C++ test
        let test_cases = vec![
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "Starting position", 0),
            ("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2", "After 1.e4 e5", -3),
            ("8/8/8/4k3/8/8/4P3/4K3 w - - 0 1", "K+P vs K (pawn on e2)", 38),
            ("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", "Italian Game", 141),
            ("8/5k2/8/8/8/8/3Q4/4K3 w - - 0 1", "K+Q vs K", 1922),
        ];
        
        println!("\n{:<40} {:>12} {:>12} {}", "Position", "Rust", "Expected", "Status");
        println!("{}", "=".repeat(75));
        
        let mut all_match = true;
        for (fen, desc, expected) in test_cases.iter() {
            let rust_eval = net.eval_fen(fen);
            let matches = rust_eval == *expected;
            let status = if matches { "✓" } else { "✗" };
            
            println!("{:<40} {:>11} cp {:>11} cp  {}", desc, rust_eval, expected, status);
            
            if !matches {
                all_match = false;
            }
        }
        
        println!("{}", "=".repeat(75));
        
        if all_match {
            println!("✓ All C++ and Rust evaluations match perfectly!");
        } else {
            println!("✗ Some evaluations don't match - checking...");
        }
        
        assert!(all_match, "C++ and Rust NNUE evaluations don't match");
    }
    
    #[test]
    fn test_quantized_model_piece_values() {
        let net = Network::load("checkpoints/tuna-100/quantised.bin")
            .expect("Failed to load quantized network");
        
        println!("\n=== Testing Piece Value Understanding ===");
        
        // Test material evaluations: K+piece vs K
        let piece_tests = vec![
            ("8/8/8/4k3/8/8/4KP2/8 w - - 0 1", "Pawn"),
            ("8/8/8/4k3/8/8/4KN2/8 w - - 0 1", "Knight"),
            ("8/8/8/4k3/8/8/4KB2/8 w - - 0 1", "Bishop"),
            ("8/8/8/4k3/8/8/4KR2/8 w - - 0 1", "Rook"),
            ("8/8/8/4k3/8/8/4KQ2/8 w - - 0 1", "Queen"),
        ];
        
        println!("\n{:<20} {:>12} {}", "White Piece", "Eval (cp)", "Status");
        println!("{}", "=".repeat(50));
        
        let mut prev_eval = 0;
        let mut all_increasing = true;
        
        for (fen, piece_name) in piece_tests.iter() {
            let eval = net.eval_fen(fen);
            let increasing = eval > prev_eval || prev_eval == 0;
            let status = if increasing { "✓" } else { "✗" };
            
            println!("{:<20} {:>11} cp  {}", piece_name, eval, status);
            
            if !increasing && prev_eval != 0 {
                all_increasing = false;
            }
            prev_eval = eval;
        }
        
        println!("{}", "=".repeat(50));
        
        // Check that major pieces (R, Q) are valued higher than minor pieces (N, B) and pawns
        let pawn_eval = net.eval_fen("8/8/8/4k3/8/8/4KP2/8 w - - 0 1");
        let knight_eval = net.eval_fen("8/8/8/4k3/8/8/4KN2/8 w - - 0 1");
        let bishop_eval = net.eval_fen("8/8/8/4k3/8/8/4KB2/8 w - - 0 1");
        let rook_eval = net.eval_fen("8/8/8/4k3/8/8/4KR2/8 w - - 0 1");
        let queen_eval = net.eval_fen("8/8/8/4k3/8/8/4KQ2/8 w - - 0 1");
        
        let minor_pieces_ok = knight_eval < rook_eval && bishop_eval < rook_eval;
        let queen_strongest = queen_eval > rook_eval;
        let pawn_weakest = pawn_eval < knight_eval && pawn_eval < bishop_eval;
        
        if minor_pieces_ok && queen_strongest && pawn_weakest {
            println!("✓ Piece values are reasonable: Pawn < Minors < Rook < Queen");
        } else {
            println!("⚠ Warning: Some piece value relationships unexpected");
        }
        
        // Test that multiple pieces are worth more
        println!("\n{:<30} {:>12}", "Position", "Eval (cp)");
        println!("{}", "=".repeat(45));
        
        let multi_piece_tests = vec![
            ("8/8/8/4k3/8/8/4KP2/8 w - - 0 1", "K+P vs K"),
            ("8/8/8/4k3/8/8/3KP1P1/8 w - - 0 1", "K+2P vs K"),
            ("8/8/8/4k3/8/8/2KP1P1P/8 w - - 0 1", "K+3P vs K"),
        ];
        
        prev_eval = 0;
        let mut all_multi_increasing = true;
        
        for (fen, desc) in multi_piece_tests.iter() {
            let eval = net.eval_fen(fen);
            let increasing = eval > prev_eval || prev_eval == 0;
            let status = if increasing { "✓" } else { "✗" };
            
            println!("{:<30} {:>11} cp  {}", desc, eval, status);
            
            if !increasing && prev_eval != 0 {
                all_multi_increasing = false;
            }
            prev_eval = eval;
        }
        
        println!("{}", "=".repeat(45));
        if all_multi_increasing {
            println!("✓ More material correctly gives higher evaluation");
        }
        
        assert!(minor_pieces_ok && queen_strongest && pawn_weakest, 
                "Piece value relationships are unreasonable");
        assert!(all_multi_increasing, "More material doesn't increase evaluation");
    }
    
    #[test]
    fn test_quantized_model_position_features() {
        let net = Network::load("checkpoints/tuna-100/quantised.bin")
            .expect("Failed to load quantized network");
        
        println!("\n=== Testing Positional Understanding ===");
        
        // Test central vs edge piece placement
        let position_tests = vec![
            ("8/8/8/4k3/4P3/8/4K3/8 w - - 0 1", "Pawn in center (e4)"),
            ("8/8/8/4k3/P7/8/4K3/8 w - - 0 1", "Pawn on edge (a4)"),
            ("8/8/8/4k3/8/4N3/4K3/8 w - - 0 1", "Knight in center (e3)"),
            ("8/8/8/4k3/8/N7/4K3/8 w - - 0 1", "Knight on edge (a3)"),
        ];
        
        println!("\n{:<30} {:>12}", "Position", "Eval (cp)");
        println!("{}", "=".repeat(45));
        
        for (fen, desc) in position_tests.iter() {
            let eval = net.eval_fen(fen);
            println!("{:<30} {:>11} cp", desc, eval);
        }
        
        // Test advanced vs back rank pieces
        println!("\n{:<30} {:>12}", "Pawn Advancement", "Eval (cp)");
        println!("{}", "=".repeat(45));
        
        let advancement_tests = vec![
            ("8/8/8/4k3/8/8/4KP2/8 w - - 0 1", "Pawn on 2nd rank"),
            ("8/8/8/4k3/8/4P3/4K3/8 w - - 0 1", "Pawn on 3rd rank"),
            ("8/8/8/4k3/4P3/8/4K3/8 w - - 0 1", "Pawn on 4th rank"),
            ("8/8/8/4kP2/8/8/4K3/8 w - - 0 1", "Pawn on 5th rank"),
            ("8/8/4P3/4k3/8/8/4K3/8 w - - 0 1", "Pawn on 6th rank"),
            ("8/4P3/8/4k3/8/8/4K3/8 w - - 0 1", "Pawn on 7th rank (about to promote)"),
        ];
        
        let mut prev_eval = 0;
        for (fen, desc) in advancement_tests.iter() {
            let eval = net.eval_fen(fen);
            let change = eval - prev_eval;
            let arrow = if change > 0 { "↑" } else if change < 0 { "↓" } else { "→" };
            
            println!("{:<30} {:>11} cp  {} {:+5} cp", desc, eval, arrow, change);
            prev_eval = eval;
        }
        
        println!("\n✓ Positional feature test complete");
    }
    
    #[test]
    fn test_quantized_model_realistic_positions() {
        let net = Network::load("checkpoints/tuna-100/quantised.bin")
            .expect("Failed to load quantized network");
        
        println!("\n=== Testing Realistic Game Positions ===");
        
        let game_positions = vec![
            ("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1", "Starting position"),
            ("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq e3 0 1", "After 1.e4"),
            ("rnbqkbnr/pppp1ppp/8/4p3/4P3/8/PPPP1PPP/RNBQKBNR w KQkq e6 0 2", "After 1.e4 e5"),
            ("rnbqkbnr/pppp1ppp/8/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R b KQkq - 1 2", "After 2.Nf3"),
            ("r1bqkbnr/pppp1ppp/2n5/4p3/4P3/5N2/PPPP1PPP/RNBQKB1R w KQkq - 2 3", "After 2...Nc6"),
            ("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQK2R w KQkq - 4 4", "Italian Game"),
            ("rnbqkb1r/ppp2ppp/4pn2/3p4/2PP4/5N2/PP2PPPP/RNBQKB1R w KQkq d6 0 4", "Queen's Gambit Declined"),
            ("rnbqkb1r/pp1ppppp/5n2/2p5/2PP4/5N2/PP2PPPP/RNBQKB1R b KQkq c3 0 3", "Sicilian Alapin"),
        ];
        
        println!("\n{:<40} {:>12}", "Opening Position", "Eval (cp)");
        println!("{}", "=".repeat(55));
        
        for (fen, name) in game_positions.iter() {
            let eval = net.eval_fen(fen);
            let status = if eval.abs() < 150 { "balanced" } else if eval > 0 { "white +" } else { "black +" };
            println!("{:<40} {:>11} cp  ({})", name, eval, status);
        }
        
        println!("\n✓ All opening positions evaluated");
        
        // Test a clear tactical position
        println!("\n=== Tactical Positions ===");
        let tactical_positions = vec![
            ("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", "Scholar's mate threat"),
            ("rnbqkbnr/pppp1ppp/8/4p3/6P1/5P2/PPPPP2P/RNBQKBNR b KQkq g3 0 2", "Weak kingside for white"),
            ("r1bqkb1r/pppp1ppp/2n2n2/4p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 5 5", "White castled kingside"),
        ];
        
        for (fen, desc) in tactical_positions.iter() {
            let eval = net.eval_fen(fen);
            println!("{:<45} {:>11} cp", desc, eval);
        }
        
        println!("\n✓ Realistic position test complete");
    }
}

fn main() {
    println!("=== NNUE Quantized Evaluation Tests ===\n");
    
    // Load the QUANTIZED network (i16 weights) - this is what the engine actually uses!
    let checkpoint_path = "checkpoints/tuna-100/quantised.bin";
    println!("Loading QUANTIZED network from: {}", checkpoint_path);
    
    let net = match Network::load(checkpoint_path) {
        Ok(n) => {
            println!("✓ Quantized network loaded successfully!\n");
            n
        }
        Err(e) => {
            eprintln!("✗ Failed to load quantized network: {:?}", e);
            eprintln!("Available checkpoints:");
            eprintln!("  checkpoints/tuna-10/quantised.bin");
            eprintln!("  checkpoints/tuna-20/quantised.bin");
            eprintln!("  ...");
            eprintln!("  checkpoints/tuna-100/quantised.bin");
            return;
        }
    };
    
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
    
    println!("Evaluating test positions using QUANTIZED model:\n");
    println!("{:<60} {:>12} {}", "Position", "Eval (cp)", "Description");
    println!("{}", "=".repeat(90));
    
    for (fen, name, description) in test_positions {
        let eval_cp = net.eval_fen(fen);
        println!("{:<60} {:>11} cp   {}", name, eval_cp, description);
    }
    
    println!("\n{}", "=".repeat(90));
    println!("\nInterpretation:");
    println!("  - Positive values favor White");
    println!("  - Negative values favor Black");
    println!("  - Values near 0 indicate equality");
    println!("  - Typical opening positions: -50 to +50 cp");
    println!("  - One pawn advantage: ~100 cp");
    println!("\nNote: This uses the QUANTIZED i16 model - same as what Tuna engine uses!");
    println!("Run 'cargo test --bin tests' for the full test suite");
}
