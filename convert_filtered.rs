/*
Convert SF Binpack files to Bullet format with custom filtering

This tool reads Stockfish binpack files, applies the training filter,
and writes the filtered positions to a single .data file in bullet format.

Usage:
    cargo run --release --bin convert_filtered
*/

use bullet_lib::game::formats::{
    bulletformat::ChessBoard,
    sfbinpack::{TrainingDataEntry, chess::{r#move::MoveType, piecetype::PieceType, color::Color}},
};
use sfbinpack::CompressedTrainingDataEntryReader;
use std::fs::File;
use std::io::{BufWriter, Write};

fn filter(entry: &TrainingDataEntry) -> bool {
    entry.ply >= 16
        && !entry.pos.is_checked(entry.pos.side_to_move())
        && entry.score.unsigned_abs() <= 10000
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
}

fn convert_to_bulletformat(entry: &TrainingDataEntry) -> ChessBoard {
    let mut bbs = [0; 8];

    let stm = usize::from(entry.pos.side_to_move().ordinal());
    let pc_bb =
        |pt| entry.pos.pieces_bb_color(Color::Black, pt).bits() | entry.pos.pieces_bb_color(Color::White, pt).bits();

    bbs[0] = entry.pos.pieces_bb(Color::White).bits();
    bbs[1] = entry.pos.pieces_bb(Color::Black).bits();
    bbs[2] = pc_bb(PieceType::Pawn);
    bbs[3] = pc_bb(PieceType::Knight);
    bbs[4] = pc_bb(PieceType::Bishop);
    bbs[5] = pc_bb(PieceType::Rook);
    bbs[6] = pc_bb(PieceType::Queen);
    bbs[7] = pc_bb(PieceType::King);

    let mut score = entry.score;
    let mut result = f32::from(1 + entry.result) / 2.0;

    if stm > 0 {
        score = -score;
        result = 1.0 - result;
    }

    ChessBoard::from_raw(bbs, stm, score, result).expect("Binpack must be malformed!")
}

fn main() {
    let input_files = &[
        // "data/test80-2023-05-may-2tb7p.v6.min.binpack",
        // "data/test80-2023-06-jun-2tb7p.min-v2.v6.binpack",
        // "data/test80-2023-07-jul-2tb7p.min-v2.v6.binpack",
        // "data/test80-2024-01-jan-2tb7p.min-v2.v6.binpack",
        // "data/test80-2024-02-feb-2tb7p.min-v2.v6.binpack",
        "data/test80-2024-03-mar-2tb7p.min-v2.v6.binpack",
        "data/test80-2024-04-apr-2tb7p.min-v2.v6.binpack",
        "data/test80-2024-05-may-2tb7p.min-v2.v6.binpack",
    ];

    let output_file = "data/filtered-positions.data";
    
    println!("Converting and filtering binpack files to bullet format...");
    println!("Filter criteria:");
    println!("  - Ply >= 16");
    println!("  - Not in check");
    println!("  - |Score| <= 10000 cp");
    println!("  - Normal moves only (no castling/promotion/en passant)");
    println!("  - Non-captures only");
    println!();

    let output = File::create(output_file).expect("Failed to create output file");
    let mut writer = BufWriter::new(output);
    
    let mut total_read = 0u64;
    let mut total_written = 0u64;
    
    for (i, file_path) in input_files.iter().enumerate() {
        println!("[{}/{}] Processing: {}", i + 1, input_files.len(), file_path);
        
        let file = match File::open(file_path) {
            Ok(f) => f,
            Err(e) => {
                eprintln!("  Warning: Failed to open {}: {}", file_path, e);
                continue;
            }
        };
        
        let mut reader = match CompressedTrainingDataEntryReader::new(file) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("  Warning: Failed to create reader for {}: {}", file_path, e);
                continue;
            }
        };
        
        let mut file_read = 0u64;
        let mut file_written = 0u64;
        
        while reader.has_next() {
            let entry = reader.next();
            file_read += 1;
            
            if filter(&entry) {
                let board = convert_to_bulletformat(&entry);
                
                // Write ChessBoard as raw bytes
                unsafe {
                    let bytes = std::slice::from_raw_parts(
                        &board as *const ChessBoard as *const u8,
                        std::mem::size_of::<ChessBoard>(),
                    );
                    writer.write_all(bytes).expect("Failed to write position");
                }
                
                file_written += 1;
            }
        }
        
        total_read += file_read;
        total_written += file_written;
        
        let filter_rate = if file_read > 0 {
            (file_written as f64 / file_read as f64) * 100.0
        } else {
            0.0
        };
        
        println!("  Read: {}, Passed filter: {} ({:.2}%)", 
                 file_read, file_written, filter_rate);
    }
    
    writer.flush().expect("Failed to flush writer");
    
    println!();
    println!("=== Conversion Complete ===");
    println!("Total positions read: {}", total_read);
    println!("Total positions written: {}", total_written);
    println!("Filter rate: {:.2}%", 
             (total_written as f64 / total_read as f64) * 100.0);
    println!("Output file: {}", output_file);
    println!();
    println!("You can now use this in train.rs with:");
    println!("  let data_loader = loader::DirectSequentialDataLoader::new(&[\"{}\"]);", output_file);
}
