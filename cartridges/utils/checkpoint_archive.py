# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: CC-BY-NC-4.0
"""Checkpoint archive utilities for bundling cartridge .pt files.

Saves all cartridge checkpoints for a given step into a single ``.tar``
archive (uncompressed — tensor data doesn't benefit from compression and
we avoid CPU overhead).  The archive contains flat entries like
``doc_0_step200.pt``, ``doc_1_step200.pt``, ``budget_manifest_step200.json``,
so extracting it reproduces the exact directory layout that evaluation and
the serving layer expect.

Usage::

    # Save (called from train.py instead of writing individual files)
    save_checkpoint_archive(snapshots, manifest, run_dir, step_suffix)

    # Extract all cartridges to a directory (for resume / evaluation)
    extract_archive(archive_path, target_dir)

    # Extract a single cartridge (for on-demand serving)
    extract_single_cartridge(archive_path, cartridge_filename, target_dir)
"""

from __future__ import annotations

import io
import json
import os
import tarfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import torch

from cartridges.utils import get_logger

logger = get_logger(__name__)


def _tar_add_bytes(tar: tarfile.TarFile, name: str, data: bytes) -> None:
    """Add raw bytes as a file entry in a tar archive."""
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    with io.BytesIO(data) as buf:
        tar.addfile(info, buf)


# Thread pool for parallel torch.save to BytesIO buffers.
_SERIALIZE_WORKERS = int(os.environ.get("CARTRIDGE_WRITE_WORKERS", "16"))


def _serialize_pt(args: tuple) -> tuple[str, bytes]:
    """Serialize a single cartridge state_dict to bytes. Returns (filename, data)."""
    filename, state_dict = args
    with io.BytesIO() as buf:
        torch.save(state_dict, buf)
        del state_dict
        return filename, buf.getvalue()


def save_checkpoint_archive(
    snapshots: dict[str, dict],
    manifest: dict,
    run_dir: str,
    step_suffix: str,
) -> str:
    """Bundle all cartridge snapshots into a single ``.tar`` archive.

    The archive is written atomically (write to ``.tmp``, then rename) so
    concurrent readers never see a partial file.

    Returns the archive path.
    """
    t0 = time.time()
    archive_path = os.path.join(run_dir, f"cartridges_{step_suffix}.tar")
    tmp_path = archive_path + ".tmp"

    # Parallel serialization of cartridge state_dicts to bytes
    serialize_args = [
        (f"{cid}_{step_suffix}.pt", snapshots.pop(cid))
        for cid in list(snapshots.keys())
    ]

    with ThreadPoolExecutor(max_workers=_SERIALIZE_WORKERS) as pool:
        serialized = list(pool.map(_serialize_pt, serialize_args))

    # Serialize manifest
    manifest_bytes = json.dumps(manifest, indent=2).encode()

    # Write tar archive
    with tarfile.open(tmp_path, "w") as tar:
        for filename, data in serialized:
            _tar_add_bytes(tar, filename, data)
            del data

        # Add manifest
        manifest_name = f"budget_manifest_{step_suffix}.json"
        _tar_add_bytes(tar, manifest_name, manifest_bytes)

    # Atomic rename
    os.rename(tmp_path, archive_path)

    t_write = time.time() - t0
    n_carts = len(serialized)
    archive_size_mb = os.path.getsize(archive_path) / (1024 ** 2)
    logger.info(
        f"Checkpoint archive {step_suffix}: {n_carts} cartridges, "
        f"{archive_size_mb:.1f} MiB, written in {t_write:.1f}s"
    )
    del serialized
    return archive_path


def extract_archive(archive_path: str | Path, target_dir: str | Path) -> list[str]:
    """Extract all files from a checkpoint archive to *target_dir*.

    Returns the list of extracted file paths.
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    extracted = []
    with tarfile.open(str(archive_path), "r") as tar:
        # Security: only extract regular files with safe names
        for member in tar.getmembers():
            if member.name.startswith("/") or ".." in member.name:
                logger.warning(f"Skipping unsafe archive member: {member.name}")
                continue
            tar.extract(member, path=str(target_dir), filter="data")
            extracted.append(str(target_dir / member.name))

    logger.info(
        f"Extracted {len(extracted)} files from {archive_path} "
        f"to {target_dir} in {time.time() - t0:.1f}s"
    )
    return extracted


def extract_single_cartridge(
    archive_path: str | Path,
    cartridge_filename: str,
    target_dir: str | Path,
) -> str:
    """Extract a single cartridge file from the archive.

    Returns the path to the extracted file.
    """
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    with tarfile.open(str(archive_path), "r") as tar:
        member = tar.getmember(cartridge_filename)
        tar.extract(member, path=str(target_dir), filter="data")

    return str(target_dir / cartridge_filename)


def find_archive(run_dir: str, step: int) -> Optional[str]:
    """Find the archive file for a given step in run_dir, or None."""
    archive_path = os.path.join(run_dir, f"cartridges_step{step}.tar")
    if os.path.exists(archive_path):
        return archive_path
    return None

