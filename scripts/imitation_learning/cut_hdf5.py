import h5py
import argparse
import math
from pathlib import Path
from tqdm import tqdm


def copy_attrs(src, dst):
    print(f"    Copying attributes for {src.name}")
    for k, v in src.attrs.items():
        dst.attrs[k] = v


def copy_group(src_group, dst_group):
    """
    Recursively copy a group with all datasets and attributes.
    """
    print(f"  Copying group: {src_group.name}")
    copy_attrs(src_group, dst_group)

    for name, item in src_group.items():
        if isinstance(item, h5py.Dataset):
            print(f"    Copying dataset: {item.name} | shape={item.shape}")
            ds = dst_group.create_dataset(
                name,
                data=item[()],
                dtype=item.dtype,
                compression=item.compression,
                chunks=item.chunks,
            )
            copy_attrs(item, ds)

        elif isinstance(item, h5py.Group):
            print(f"    Entering subgroup: {item.name}")
            sub = dst_group.create_group(name)
            copy_group(item, sub)


def split_hdf5_by_demos(input_path, n_splits, output_prefix):
    print(f"Opening input file: {input_path}")
    with h5py.File(input_path, "r") as src:
        if "data" not in src:
            raise RuntimeError("Expected top-level group 'data' not found")

        demos = sorted(src["data"].keys())
        num_demos = len(demos)

        print(f"Found {num_demos} demos under /data")
        demos_per_split = math.ceil(num_demos / n_splits)
        print(f"Splitting into {n_splits} files "
              f"({demos_per_split} demos per shard, last may be smaller)")

        for split_idx in range(n_splits):
            start = split_idx * demos_per_split
            end = min((split_idx + 1) * demos_per_split, num_demos)

            if start >= end:
                print(f"Skipping empty split {split_idx}")
                continue

            out_path = f"{output_prefix}_{split_idx:03d}.h5"
            print(f"\nCreating shard {out_path} "
                  f"(demos {start} → {end - 1})")

            with h5py.File(out_path, "w") as dst:
                print(" Creating /data group")
                dst_data = dst.create_group("data")
                copy_attrs(src["data"], dst_data)

                for demo in tqdm(
                    demos[start:end],
                    desc=f"Shard {split_idx:03d}",
                    unit="demo",
                ):
                    print(f" Copying demo: {demo}")
                    demo_src = src["data"][demo]
                    demo_dst = dst_data.create_group(demo)
                    copy_group(demo_src, demo_dst)

            print(f"Finished writing {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("-n", "--num-splits", type=int, required=True)
    parser.add_argument("-o", "--output-prefix", type=str, default="shard")
    args = parser.parse_args()

    print("=== HDF5 STRUCTURE-PRESERVING SPLIT STARTED ===")
    split_hdf5_by_demos(args.input, args.num_splits, args.output_prefix)
    print("=== SPLIT COMPLETE ===")
