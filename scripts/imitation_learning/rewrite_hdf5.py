#!/usr/bin/env python3
import h5py
import argparse
import numpy as np
from pathlib import Path
from tqdm import tqdm
import multiprocessing as mp

IMAGE_DATASET_NAMES = {"image", "image2"}
MAX_BLOCK_ROWS = 16384

def copy_attrs(src, dst):
    for k, v in src.attrs.items():
        dst.attrs[k] = v

def get_chunks_for_dataset(ds):
    """
    Choose chunking for maximum training read speed:
    - Images: (1, H, W, C) for sequential frame access
    - Low-dim vectors: large blocks along first axis (time)
    - Other datasets: chunk along first dimension
    """
    shape = ds.shape
    ndim = ds.ndim
    
    # Images - single frame chunks for fastest sequential read
    if ndim >= 3 and ds.dtype == "uint8" and shape[-1] in (1, 3):
        return (1,) + shape[1:]
    
    # Low-dim vectors (size N) - large blocks for fast batch reads
    if ndim == 2:
        return (min(shape[0], MAX_BLOCK_ROWS), shape[1])
    
    # Other datasets: chunk along first axis
    if shape[0] <= MAX_BLOCK_ROWS:
        return shape
    return (MAX_BLOCK_ROWS,) + shape[1:]

def rewrite_dataset(src, dst_group, force_image=False):
    name = src.name.split("/")[-1]
    chunks = get_chunks_for_dataset(src) if not force_image else (1,) + src.shape[1:]
    
    dst = dst_group.create_dataset(
        name,
        shape=src.shape,
        dtype=src.dtype,
        chunks=chunks,
        compression="lzf",
        shuffle=True  # Improves compression ratio, minimal speed cost
    )
    
    # Copy with maximum I/O buffering
    if src.ndim == 0:
        dst[()] = src[()]
    else:
        block_size = chunks[0]
        # Aggressive buffering: read 16x chunk size at once
        read_buffer_size = min(block_size * 256, src.shape[0])
        
        for i in range(0, src.shape[0], read_buffer_size):
            end = min(i + read_buffer_size, src.shape[0])
            # Single large read
            data = src[i:end]
            # Single large write (HDF5 handles internal chunking)
            dst[i:end] = data
    
    copy_attrs(src, dst)
    print(f"    {src.name} | shape={src.shape}, chunks={chunks}")

def rewrite_group(src_group, dst_group, path=""):
    copy_attrs(src_group, dst_group)
    
    for name, item in src_group.items():
        current_path = f"{path}/{name}" if path else f"/{name}"
        if isinstance(item, h5py.Dataset):
            force_image = current_path.endswith("/obs/image") or current_path.endswith("/obs/image2")
            rewrite_dataset(item, dst_group, force_image=force_image)
        elif isinstance(item, h5py.Group):
            sub_dst = dst_group.create_group(name)
            rewrite_group(item, sub_dst, path=current_path)

def rewrite_hdf5_images(input_path: Path, output_path: Path, cache_mb: int = 100):
    """
    Rewrite HDF5 optimized for MAXIMUM read speed during training.
    
    Args:
        input_path: Source file
        output_path: Destination file  
        cache_mb: Chunk cache size in MB (larger = faster reads)
    """
    rdcc_nbytes = cache_mb * 1024 * 1024
    # Use more cache slots for better hash distribution
    rdcc_nslots = 10007  # Prime number for optimal hashing
    
    print(f"Opening source file: {input_path}")
    print(f"Write cache: {cache_mb} MB")
    print(f"Optimizing for sequential read speed during training...\n")
    
    # Maximum I/O settings for both files
    with h5py.File(input_path, "r", 
                   rdcc_nbytes=rdcc_nbytes,
                   rdcc_nslots=rdcc_nslots) as src, \
         h5py.File(output_path, "w",
                   rdcc_nbytes=rdcc_nbytes, 
                   rdcc_nslots=rdcc_nslots,
                   libver='latest') as dst:  # Latest format for better performance
        
        copy_attrs(src, dst)
        
        for key in tqdm(src.keys(), desc="Top-level groups"):
            src_grp = src[key]
            dst_grp = dst.create_group(key)
            rewrite_group(src_grp, dst_grp)
    
    print("\n✓ Rewrite complete - file optimized for fast training reads")
    print("\nTraining read tips:")
    print("  - Use rdcc_nbytes=100*1024*1024 or higher when opening")
    print("  - Read in sequential order (0, 1, 2, ...) for best cache utilization")
    print("  - Consider memory-mapping entire dataset if it fits in RAM")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Optimize HDF5 for MAXIMUM training read speed"
    )
    parser.add_argument("input", type=Path, help="Input HDF5 file")
    parser.add_argument("output", type=Path, help="Output HDF5 file")
    parser.add_argument("--cache-mb", type=int, default=100,
                       help="Cache size in MB (default: 100, try 200-500 for large files)")
    args = parser.parse_args()
    
    print("=== HDF5 OPTIMIZATION FOR FAST TRAINING READS ===")
    print(f"CPU cores: {mp.cpu_count()}")
    
    rewrite_hdf5_images(args.input, args.output, cache_mb=args.cache_mb)
    
    print("\n=== OPTIMIZATION COMPLETE ===")
    print(f"\nTo maximize read speed in your training code:")
    print(f"  h5py.File('{args.output}', 'r', rdcc_nbytes=200*1024*1024, rdcc_nslots=10007)")