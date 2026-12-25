"""Extract counts or selected autocorrelations from one completed Pathfinder hdf5N2Write file.

These reductions keep fields used for Pathfinder Run 3. Neither replaces the visibility file.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from pilotproxy.analysis import records
from pilotproxy.relay import messages
from pilotproxy.run_files import _h5py

RUN3_PILOTS = (2531, 2715, 2869, 3115)
COUNTS = ("frames_added", "valid_fpga_count", "pl_fpga_count", "rfi_only_fpga_count")
FRACTIONS = ("frac_dtv_mask_enabled", "frac_rfi", "frac_lost")
CLOCK = ("fpga_start_tick", "frame_length_fpga_ticks")


def check_shape(h, name, shape):
    if name not in h or getattr(h[name], "shape", None) != shape:
        raise ValueError(f"expected Pathfinder dataset /{name} with shape {shape}")


def dimensions(h):
    """Reject incomplete records before writing a reduced file."""
    centres = h["index_map/freq"]["centre"]
    nf, nt = len(centres), len(h["fpga_start_tick"])
    if not nf or not nt or centres.ndim != 1 or not np.isfinite(centres).all():
        raise ValueError("expected finite frequency centres and at least one time sample")
    for name in CLOCK:
        check_shape(h, name, (nt,))
    for name in COUNTS:
        check_shape(h, name, (nf, nt))
    for name in FRACTIONS:
        if name in h:
            check_shape(h, name, (nf, nt))
    return records.freq_ids(messages.PATHFINDER, centres), nt


def write_counts(h, path):
    """Retain only the clock, axes and count fields for records.load_n2(power=False)."""
    ids, nt = dimensions(h)
    if "rfi_frame_excision_enabled" in h and h["rfi_frame_excision_enabled"].shape not in {
        (nt,), (len(ids), nt)
    }:
        raise ValueError("invalid shape for /rfi_frame_excision_enabled")
    with _h5py().File(path, "x") as out:
        out.attrs.update(h.attrs)
        out.require_group("index_map").attrs.update(h["index_map"].attrs)
        names = ("index_map/freq", "index_map/prod", "index_map/input", "index_map/time",
                 *CLOCK, *COUNTS, *FRACTIONS, "time_center_t_inst_ns", "rfi_frame_excision_enabled")
        for name in names:
            if name in h:
                # Read each field, so a missing compression filter fails before publication.
                src = h[name]
                dst = out.create_dataset(name, data=src[()], dtype=src.dtype,
                                         compression="gzip" if src.size > 1024 else None)
                dst.attrs.update(src.attrs)


def write_autos(h, path, pilots):
    """Keep the 33-bin bands that intersect this file, in the input frequency order."""
    ids, nt = dimensions(h)
    wanted = {p + offset for p in pilots for offset in range(-2, 31)}
    rows = np.flatnonzero(np.isin(ids, list(wanted)))
    if not rows.size:
        raise ValueError("no frequency rows in the requested pilot bands")
    prod = h["index_map/prod"][()]
    cols, inputs = records._autos(prod)
    if not cols.size:
        raise ValueError("no autocorrelations in index_map/prod")
    check_shape(h, "vis", (len(ids), len(prod), nt))
    flags = h["flags"]
    if (getattr(flags, "ndim", 0) != 3 or flags.shape[::2] != (len(ids), nt)
            or np.any(inputs < 0) or np.any(inputs >= flags.shape[1])):
        raise ValueError("input flags do not match the product map and time axis")
    data = {"freq_id": ids[rows], "input": inputs.astype(np.int32), "flags": flags[rows]}
    # Read only auto columns. Cross-correlations dominate the size of a full acquisition.
    data["auto"] = np.stack([h["vis"][int(f), cols, :].real.astype(np.float32) for f in rows])
    for name in COUNTS + FRACTIONS:
        if name in h:
            data[name] = h[name][rows]
    for name in CLOCK + ("time_center_t_inst_ns",):
        if name in h:
            data[name] = h[name][()]
    if any(arr.dtype.hasobject for arr in data.values()):
        raise ValueError("NPZ output requires numeric arrays without pickled data")
    with path.open("xb") as stream:
        np.savez_compressed(stream, **data)


def extract(source: Path, destination: Path, mode: str, pilots=None):
    """Publish a finished file with no overwrite, even if another process wins the race."""
    if mode not in ("counts", "autos") or (mode == "counts" and pilots is not None):
        raise ValueError("choose counts, or autos with optional pilot IDs")
    if destination.exists():
        raise FileExistsError(f"refusing to replace {destination}")
    with _h5py().File(source, "r") as h:
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=destination.parent) as folder:
            temp = Path(folder) / "reduced"
            if mode == "counts":
                write_counts(h, temp)
            else:
                write_autos(h, temp, RUN3_PILOTS if pilots is None else pilots)
            # Windows rename fails if the destination exists. POSIX rename would replace it.
            if os.name == "nt":
                temp.rename(destination)
            else:
                os.link(temp, destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["counts", "autos"])
    parser.add_argument("source", type=Path, help="one completed Pathfinder visibility file")
    parser.add_argument("destination", type=Path, help="new HDF5 (counts) or NPZ (autos) file")
    parser.add_argument("--pilot", type=int, action="append", help="autos only, repeat for each pilot frequency ID")
    args = parser.parse_args()
    try:
        extract(args.source, args.destination, args.mode, args.pilot)
    except (OSError, KeyError, ValueError, TypeError) as error:
        parser.error(f"{args.source}: {error}")


if __name__ == "__main__":
    main()
