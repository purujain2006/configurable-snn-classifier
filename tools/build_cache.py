"""Build the DVS128 Gesture frame cache without a GPU.

Converts events to frames for each T, CPU only, tens of minutes per T. `search`
does the same before starting Ray, and `single` on first access. Running it
separately lets the conversion happen while the GPU is in use.

    python tools/build_cache.py /local_disk/$USER/DVS128Gesture
    python tools/build_cache.py /local_disk/$USER/DVS128Gesture 16 48

T defaults to 16, the config default (encoding.T).
"""
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    try:
        import torch  # noqa: F401
        import spikingjelly  # noqa: F401
    except ImportError:
        sys.exit("torch and spikingjelly are required to build the cache.\n"
                 "  pip install torch --index-url https://download.pytorch.org/whl/cu121\n"
                 "  pip install spikingjelly")
    from snnsearch.data.builtin import (frame_cache_is_complete, validate_dvs_root,
                                        warmup_frame_cache)

    data_dir = validate_dvs_root(sys.argv[1])
    T_values = [int(a) for a in sys.argv[2:]] or [16]

    print(f"dataset : {data_dir}")
    print(f"T values: {T_values}")
    print("CPU only. Safe to run while the GPU is busy.\n")

    start = time.time()
    warmup_frame_cache(data_dir, T_values)
    print(f"\ndone in {(time.time() - start) / 60:.1f} min")
    for T in T_values:
        print(f"  T={T:<3} cache complete: {frame_cache_is_complete(data_dir, T)}")


if __name__ == "__main__":
    main()
