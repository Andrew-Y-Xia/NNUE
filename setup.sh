#!/bin/bash
# Setup script for NNUE training with bullet

echo "=== NNUE Training Setup for Tuna ==="
echo ""

# Step 1: Clone bullet repository for utilities
if [ ! -d "bullet" ]; then
    echo "Step 1: Cloning bullet repository..."
    git clone https://github.com/jw1912/bullet.git
    if [ $? -ne 0 ]; then
        echo "Error: Failed to clone bullet repository"
        exit 1
    fi
    echo "✓ Bullet repository cloned"
else
    echo "Step 1: Bullet repository already exists"
fi
echo ""

# Step 2: Build bullet-utils
echo "Step 2: Building bullet-utils..."
cd bullet
cargo build --release --package bullet-utils
if [ $? -ne 0 ]; then
    echo "Error: Failed to build bullet-utils"
    exit 1
fi
cd ..
echo "✓ bullet-utils built successfully"
echo ""

# Step 3: Create data directory
echo "Step 3: Creating data directory..."
mkdir -p data
echo "✓ Data directory created"
echo ""

# Step 4: Convert positions.txt to bullet format
echo "Step 4: Converting positions.txt to bullet format..."
./bullet/target/release/bullet-utils convert --from text --input positions.txt --output data/positions.data --threads 4
if [ $? -ne 0 ]; then
    echo "Error: Failed to convert data"
    exit 1
fi
echo "✓ Data converted successfully"
echo ""

# Step 5: Shuffle the data
echo "Step 5: Shuffling data..."
./bullet/target/release/bullet-utils shuffle --input data/positions.data --output data/positions-shuffled.data --mem-used-mb 2048
if [ $? -ne 0 ]; then
    echo "Error: Failed to shuffle data"
    exit 1
fi
# Replace original with shuffled
mv data/positions-shuffled.data data/positions.data
echo "✓ Data shuffled successfully"
echo ""

# Step 6: Create checkpoints directory
echo "Step 6: Creating checkpoints directory..."
mkdir -p checkpoints
echo "✓ Checkpoints directory created"
echo ""

echo "=== Setup Complete ==="
echo ""
echo "To start training, run:"
echo "  cargo run --release --bin train"
echo ""
echo "Training will use:"
echo "  - Input: data/positions.data (~3.5M positions)"
echo "  - Architecture: (768 -> 128)x2 -> 1"
echo "  - Output: checkpoints/tuna-*/"
echo ""
