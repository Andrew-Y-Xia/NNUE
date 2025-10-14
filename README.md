# Tuna NNUE Training

This directory contains the NNUE (Efficiently Updatable Neural Network) training setup for the Tuna chess engine using the [bullet](https://github.com/jw1912/bullet) library.

## Architecture

- **Input**: 768 features
- **Hidden Layer**: 128 neurons with SCReLU activation
- **Output**: Single evaluation value
- **Structure**: (768 → 128)×2 → 1

## Data

The training data is in `positions.txt` with the format:
```
<FEN> | <score> | <result>
```

- **Score**: Centipawn evaluation (white relative)
- **Result**: Game outcome (1.0 = white win, 0.5 = draw, 0.0 = black win)
- **Total Positions**: ~3.5 million

## Testing

### Running NNUE Evaluation Tests

The NNUE directory contains tests to verify that the C++ engine implementation matches the Rust reference implementation.

#### Generate Reference Evaluations
```bash
cd NNUE
cargo run --bin tests
# or for formatted output
cargo run --bin generate_test_evals
```

This will output the expected evaluations for various test positions.

#### Test Binary
The `tests.rs` binary performs comprehensive NNUE evaluation tests:
```bash
cargo run --bin tests
```

Or run the full test suite:
```bash
cargo test
```

#### Available Test Binaries
- `tests` - Main evaluation tests with predefined positions
- `generate_test_evals` - Outputs evaluations in C++-friendly format
- `train` - Training binary

See `../reference/NNUE_TESTING.md` for detailed testing documentation.

## Setup

### Prerequisites

1. **Rust**: Install via [rustup](https://rustup.rs/)
2. **CUDA Toolkit** (for NVIDIA GPU): [Download here](https://developer.nvidia.com/cuda-toolkit)
   - Set `CUDA_PATH` environment variable
   - Add `$CUDA_PATH/bin` to your PATH
3. **HIP SDK** (for AMD GPU): [Installation guide](https://rocm.docs.amd.com/projects/install-on-windows/en/latest/how-to/install.html)
   - Set `HIP_PATH` environment variable
   - Set `GCN_ARCH_NAME` on Linux
4. **CPU-only**: Use `--features cpu --no-default-features` flag

### Quick Start

1. **Run the setup script**:
   ```bash
   chmod +x setup.sh
   ./setup.sh
   ```

   This will:
   - Build `bullet-utils`
   - Convert `positions.txt` to bullet format
   - Shuffle the data
   - Create necessary directories

2. **Start training**:
   ```bash
   # For CUDA (NVIDIA GPU)
   cargo run --release --bin train
   
   # For HIP (AMD GPU)
   cargo run --release --bin train --features hip --no-default-features
   
   # For CPU only (slow)
   cargo run --release --bin train --features cpu --no-default-features
   ```

### Manual Setup

If you prefer to run steps manually:

```bash
# 1. Build bullet-utils
cargo build --release --package bullet-utils

# 2. Convert data to bullet format
mkdir -p data
./target/release/bullet-utils convert positions.txt data/positions.data

# 3. Shuffle the data
./target/release/bullet-utils shuffle data/positions.data

# 4. Create checkpoints directory
mkdir -p checkpoints

# 5. Start training
cargo run --release --bin train
```

## Training Configuration

### Schedule
- **Batch size**: 16,384 positions
- **Superbatches**: 60 (save every 10)
- **Learning rate**: 0.001 → 0.0001 (exponential decay)
- **WDL mixing**: 0.5 (constant)
- **Eval scale**: 400 centipawns

### Settings
- **Threads**: 4
- **Batch queue size**: 64
- **Output directory**: `checkpoints/`

## Output

Trained networks are saved in `checkpoints/tuna-{superbatch}/`:
- `tuna-{superbatch}.bin` - Quantized network for inference
- `tuna-{superbatch}.ckpt` - Checkpoint for resuming training

## Using the Trained Network

The trained network can be loaded in your chess engine. Example inference code is included in `train.rs` (commented out).

Key quantization parameters:
- **QA**: 255 (feature weights and bias)
- **QB**: 64 (output weights)
- **SCALE**: 400 (eval scale)

## Troubleshooting

### CUDA Issues
- Ensure `CUDA_PATH` is set correctly
- Verify CUDA version ≥12.2 (older versions may work)
- Check that `nvcc` is in your PATH

### Memory Issues
- Reduce `batch_size` or `batch_queue_size` in `train.rs`
- Reduce number of threads

### Slow Training
- Make sure you're using GPU backend (not CPU)
- Check GPU utilization with `nvidia-smi` or `rocm-smi`

## Resources

- [Bullet Documentation](https://github.com/jw1912/bullet/blob/main/docs/0-contents.md)
- [NNUE Basics](https://github.com/jw1912/bullet/blob/main/docs/1-basics.md)
- [Engine Programming Discord](https://discord.com/invite/F6W6mMsTGN) - #bullet channel
- [Stockfish Discord](https://discord.gg/GWDRS3kU6R) - #engines-dev channel

## License

This training setup uses the bullet library, which is licensed under the MIT License.
