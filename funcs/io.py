import csv
import glob
import os
import re
import sys
from pathlib import Path

import numpy as np

from .models import Snapshot


def get_snapshot_files(path_pattern, max_index=None):
    """
    按 data.数字 的编号顺序返回 snapshot 文件。

    示例
    ----
    files = get_snapshot_files("/home/joojie/datapetar/test29/data.*", max_index=120)
    """
    files = glob.glob(path_pattern)
    valid_files = []

    for fname in files:
        name = os.path.basename(fname)
        match = re.search(r"\.(\d+)$", name)
        if match:
            idx = int(match.group(1))
            if max_index is None or idx <= max_index:
                valid_files.append((idx, fname))

    valid_files.sort(key=lambda x: x[0])
    return [fname for _, fname in valid_files]


def read_particles(filename, filetype, interrupt_mode="bse", ptype=1):
    """
    读取 PeTar 或 GADGET2 snapshot，返回 Snapshot。

    示例
    ----
    snap = read_particles("data.90", "PeTar")
    snap = read_particles("snapshot_001", "GADGET2", ptype=1)
    """
    if filetype == "PeTar":
        import petar

        particle = petar.Particle(interrupt_mode=interrupt_mode)
        header = petar.PeTarDataHeader(filename)
        particle.loadtxt(filename, skiprows=1)
        pot = getattr(particle, "pot", None)
        return Snapshot(
            pos=particle.pos,
            vel=particle.vel,
            mass=particle.mass,
            pot=pot,
            t=header.time,
            source=filename,
        )

    if filetype == "GADGET2":
        from readgadget.readgadget import readheader, readsnap

        return Snapshot(
            pos=readsnap(filename, "pos", ptype),
            vel=readsnap(filename, "vel", ptype),
            mass=readsnap(filename, "mass", ptype),
            t=readheader(filename, "time"),
            source=filename,
        )

    raise ValueError("filetype 目前支持 'PeTar' 或 'GADGET2'")


def read_data(filename):
    """
    读取空白分隔的数据文件，返回 (列名列表, 字典列表)。

    示例
    ----
    col_names, data = read_data("core.txt")
    print(data[0]["t"], data[0]["rhoc0"])
    """
    with open(filename, "r") as f:
        first_line = f.readline().lstrip("\ufeff").strip()
        if first_line.startswith("#"):
            col_names = first_line.lstrip("#").strip().split()
        else:
            col_names = first_line.split()
            f.seek(0)

        reader = csv.reader(f, skipinitialspace=True, delimiter=" ")
        data = []
        for row in reader:
            row = [x for x in row if x != ""]
            if not row or row[0].startswith("#"):
                continue
            try:
                values = [float(x) for x in row]
            except ValueError:
                print(f"警告：跳过无效行 {row}", file=sys.stderr)
                continue
            if len(values) != len(col_names):
                print(f"警告：跳过列数不匹配的行 {row}", file=sys.stderr)
                continue
            data.append(dict(zip(col_names, values)))

    if not data:
        raise ValueError("没有读到任何有效数据，请检查文件格式。")

    return col_names, data


def write_core(rows, filename):
    """
    将字典列表写成 core.txt 风格文件。

    示例
    ----
    write_core(rows, "core.txt")
    """
    if not rows:
        raise ValueError("rows 为空，无法写文件")

    path = Path(filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(rows[0])

    with path.open("w") as f:
        f.write("# " + " ".join(names) + "\n")
        for row in rows:
            f.write(" ".join(str(row[name]) for name in names) + "\n")

    return path


def extract_core_series(
    file_patterns,
    n_core,
    read_kwargs=None,
    nmin=20,
    ratio=0.5,
    output_dir=".",
):
    """
    从多组 snapshot 中提取核参数并写出 {label}.txt。

    示例
    ----
    extract_core_series(
        [("core", "/home/joojie/datapetar/test29/data.*")],
        n_core=100,
        read_kwargs={"filetype": "PeTar"},
    )
    """
    from .analysis import find_center, rhoc_center

    read_kwargs = {} if read_kwargs is None else read_kwargs
    output = {}

    for label, file_pattern in file_patterns:
        rows = []
        for fname in get_snapshot_files(file_pattern):
            try:
                snap = read_particles(fname, **read_kwargs)
                center = find_center(snap)
                rhoc0, sigma0, rcore0, n0, ncore, mcore = rhoc_center(
                    snap, center=center, n=n_core, nmin=nmin, ratio=ratio
                )
            except Exception as exc:
                print(f"skip {fname}: {exc}")
                continue

            rows.append(
                {
                    "t": snap.t,
                    "rhoc0": rhoc0,
                    "sigma0": sigma0,
                    "rcore0": rcore0,
                    "maxmass": float(np.max(snap.mass)),
                    "mcore": mcore,
                    "n0": n0,
                    "ncore": ncore,
                }
            )

        rows = sorted(rows, key=lambda row: row["t"])
        if rows:
            write_core(rows, Path(output_dir) / f"{label}.txt")
            output[label] = rows
            print(f"Written {Path(output_dir) / f'{label}.txt'}")

    return output
