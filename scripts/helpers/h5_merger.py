import h5py
from pathlib import Path
import shutil
import sys

def merge_h5_directories(new_dir_path: str, old_dir_path: str):
    new_dir = Path(new_dir_path)
    old_dir = Path(old_dir_path)

    if not new_dir.exists() or not old_dir.exists():
        print("Error: Both new and old directories must exist.")
        sys.exit(1)

    # Find all h5 files in the new directory
    new_h5_files = list(new_dir.rglob("*.h5"))
    print(f"Found {len(new_h5_files)} H5 files in the new directory to merge.")

    for new_file in new_h5_files:
        # Get the relative path (e.g., afp_amppred/sampling_decoy.h5)
        rel_path = new_file.relative_to(new_dir)
        old_file = old_dir / rel_path

        # If for some reason the old file doesn't exist, just copy the whole new file over
        if not old_file.exists():
            print(f"[COPY] Old file missing. Copying entirely: {rel_path}")
            old_file.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(new_file, old_file)
            continue

        print(f"[MERGE] Injecting high-res data into: {rel_path}")
        
        try:
            # Open new file as read-only, old file in append mode
            with h5py.File(new_file, 'r') as hf_new, h5py.File(old_file, 'a') as hf_old:
                
                # 1. Iterate through seeds (seed_123, seed_456...)
                for seed_key in hf_new.keys():
                    if not seed_key.startswith("seed_"):
                        continue
                    
                    if seed_key not in hf_old:
                        hf_old.create_group(seed_key)
                        # Copy attributes if it's a completely new seed
                        for attr_name, attr_val in hf_new[seed_key].attrs.items():
                            hf_old[seed_key].attrs[attr_name] = attr_val

                    # 2. Iterate through hide levels (ph_00, ph_04...)
                    for ph_key in hf_new[seed_key].keys():
                        if not ph_key.startswith("ph_"):
                            continue
                        
                        if ph_key not in hf_old[seed_key]:
                            hf_old[seed_key].create_group(ph_key)
                            for attr_name, attr_val in hf_new[seed_key][ph_key].attrs.items():
                                hf_old[seed_key][ph_key].attrs[attr_name] = attr_val

                        # 3. Iterate through resolutions (res_256_raw, res_512_norm...)
                        dest_ph_group = hf_old[f"{seed_key}/{ph_key}"]
                        
                        for res_key in hf_new[seed_key][ph_key].keys():
                            if res_key.startswith("res_"):
                                source_res_group = hf_new[f"{seed_key}/{ph_key}/{res_key}"]
                                
                                # If the resolution already exists in the old file, delete it first to avoid conflicts
                                if res_key in dest_ph_group:
                                    print(f"  -> [WARN] Overwriting existing {res_key} in {seed_key}/{ph_key}")
                                    del dest_ph_group[res_key]
                                
                                # Copy the group and all its datasets/attributes from new to old
                                hf_new.copy(source_res_group, dest_ph_group, name=res_key)
                                print(f"  -> Successfully merged: {seed_key}/{ph_key}/{res_key}")
                                
        except Exception as e:
            print(f"[ERROR] Failed to merge {rel_path}. Reason: {e}")

    print("\nMerge complete. The old directory now contains the hyper-dimensional abominations.")

if __name__ == "__main__":
    # CHANGE THESE PATHS TO YOUR ACTUAL DIRECTORIES
    NEW_RUN_DIR = "./outputs/peptidereactor/sampling_high_res/" 
    OLD_RUN_DIR = "./outputs/peptidereactor/sampling/" 
    
    merge_h5_directories(NEW_RUN_DIR, OLD_RUN_DIR)