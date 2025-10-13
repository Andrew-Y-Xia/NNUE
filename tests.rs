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
}

fn main() {
    println!("Running NNUE Network Tests...\n");
    
    // Load the trained network
    match Network::load("checkpoints/tuna-60/quantised.bin") {
        Ok(net) => {
            println!("✓ Network loaded successfully!");
            println!("  Feature weights: 768 x {}", HIDDEN_SIZE);
            println!("  Feature bias: {}", HIDDEN_SIZE);
            println!("  Output weights: {}", 2 * HIDDEN_SIZE);
            println!("  Output bias: {}", net.output_bias);
            
            // Test empty position
            let empty_acc = net.feature_bias.clone();
            let eval = net.evaluate(&empty_acc, &empty_acc);
            println!("\n✓ Empty position evaluation: {}", eval);
            
            // Test a simple position
            let test_features = vec![0, 1, 2, 10, 20];
            let acc1 = net.create_accumulator(&test_features);
            let acc2 = net.create_accumulator(&vec![5, 6, 7]);
            let eval2 = net.evaluate(&acc1, &acc2);
            println!("✓ Test position evaluation: {}", eval2);
            
            println!("\nRun 'cargo test --bin tests' for full test suite");
        }
        Err(e) => {
            eprintln!("✗ Failed to load network: {}", e);
            eprintln!("Make sure you've trained the network first:");
            eprintln!("  cargo run --release --bin train");
        }
    }
}
