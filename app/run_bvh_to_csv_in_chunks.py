# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import argparse
import json
import pathlib
import subprocess
import sys
import tempfile


def main():
    parser = argparse.ArgumentParser(description="Run BVH retargeting in fresh processes to bound memory usage.")
    parser.add_argument("--config", required=True, help="Base converter configuration JSON.")
    parser.add_argument(
        "--batches-per-process",
        type=int,
        default=50,
        help="Number of converter batches handled by each child process.")
    args = parser.parse_args()

    if args.batches_per_process <= 0:
        raise ValueError("--batches-per-process must be positive")

    config_path = pathlib.Path(args.config).resolve()
    converter_path = pathlib.Path(__file__).with_name("bvh_to_csv_converter.py")
    with config_path.open("r", encoding="utf-8") as file:
        base_config = json.load(file)

    total_files = len(list(pathlib.Path(base_config["import_folder"]).rglob("*.bvh")))
    batch_size = int(base_config["batch_size"])
    total_batches = (total_files + batch_size - 1) // batch_size
    start_batch = max(0, int(base_config.get("batch_start", 0)))

    for batch_start in range(start_batch, total_batches, args.batches_per_process):
        batch_end = min(total_batches, batch_start + args.batches_per_process)
        child_config = dict(base_config)
        child_config.update({
            "batch_start": batch_start,
            "batch_end": batch_end,
            "skip_existing": True,
        })

        temp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                    mode="w", suffix=".json", prefix="walker_batch_", delete=False) as file:
                json.dump(child_config, file, indent=2)
                temp_path = pathlib.Path(file.name)

            print(f"[INFO]: Starting isolated batch range [{batch_start + 1}, {batch_end}]", flush=True)
            result = subprocess.run([
                sys.executable,
                str(converter_path),
                "--config",
                str(temp_path),
                "--viewer",
                "null",
            ], check=False)
            if result.returncode != 0:
                print(
                    f"[ERROR]: Child process failed for batch range [{batch_start + 1}, {batch_end}] "
                    f"with exit code {result.returncode}",
                    flush=True)
                return result.returncode
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

    print("[INFO]: All batch ranges completed successfully.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
