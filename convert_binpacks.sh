#!/bin/bash
# Convert binpack files to filtered bullet format

echo "=== Converting Binpack Files to Filtered Bullet Format ==="
echo ""

# Build the converter
echo "Building converter..."
cargo build --release --bin convert_filtered
if [ $? -ne 0 ]; then
    echo "Error: Failed to build converter"
    exit 1
fi
echo "✓ Converter built"
echo ""

# Run the conversion
echo "Converting files..."
./target/release/convert_filtered
if [ $? -ne 0 ]; then
    echo "Error: Conversion failed"
    exit 1
fi
echo ""

# Optional: Shuffle the data
read -p "Do you want to shuffle the filtered data? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    echo "Shuffling data..."
    
    # Build bullet-utils if not already built
    if [ ! -f "bullet/target/release/bullet-utils" ]; then
        echo "Building bullet-utils..."
        cd bullet
        cargo build --release --package bullet-utils
        cd ..
    fi
    
    ./bullet/target/release/bullet-utils shuffle \
        --input data/filtered-positions.data \
        --output data/filtered-positions-shuffled.data \
        --mem-used-mb 4096
    
    if [ $? -eq 0 ]; then
        mv data/filtered-positions-shuffled.data data/filtered-positions.data
        echo "✓ Data shuffled successfully"
    else
        echo "Warning: Shuffling failed, using unshuffled data"
    fi
fi

echo ""
echo "=== Conversion Complete ==="
echo "Filtered data saved to: data/filtered-positions.data"
echo ""
echo "To use in training, update train.rs to use:"
echo '  let data_loader = loader::DirectSequentialDataLoader::new(&["data/filtered-positions.data"]);'
echo ""
