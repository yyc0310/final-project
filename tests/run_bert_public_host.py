"""Build and run the official public fixtures with a host model of the NPU."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import argparse

root = Path(__file__).resolve().parents[1]
sw = root / "Platform/sw"


def run(build, suite="all"):
    src = build / "src"
    shutil.copytree(root / "tflite-micro", src, dirs_exist_ok=True)
    shutil.copytree(sw / "tflm_patches", src, dirs_exist_ok=True)

    excluded = ("_test.cc", "_benchmark.cc", "arc_mli", "ethosu", "/tools/",
                "/examples/", "fft2d", "debug_log.cc")
    sources = sorted(
        p for p in src.rglob("*") if p.suffix in (".c", ".cc")
        and not any(term in p.relative_to(src).as_posix() for term in excluded)
    )
    sources += [src / "third_party/fft2d/fft4g.c", sw / "project/tflm_ops.cc",
                sw / "models/bert_stream_fe_profile.cc", sw / "app/model_io.cc",
                root / "tests/bert_public_host.cc"]
    includes = [src, src / "third_party/flatbuffers/include",
                src / "third_party/gemmlowp", src / "third_party/ruy",
                sw / "app", sw / "project", sw / "models"]
    flags = " ".join(f'-I"{p}"' for p in includes)
    flags += " -O3 -MMD -MP -ffunction-sections -fdata-sections"
    flags += " -DBERT_USE_NPU=1 -DBERT_USE_NPU_WRITEBACK=1 -DBERT_NPU_HOST_TEST=1"
    flags += " -DBERT_NPU_RUNTIME_WRITEBACK_MODE=1 -DBERT_USE_NPU_ROW_WRITEBACK=1"
    flags += " -DBERT_NPU_RUNTIME_V2_MODE=1"
    flags += " -DBERT_USE_NPU_ADD=1"
    objects = []
    rules = []
    for index, source in enumerate(sources):
        obj = f"unit-{index}.o"
        objects.append(obj)
        compiler = "$(CC) -std=c11" if source.suffix == ".c" else "$(CXX) -std=c++11 -fpermissive"
        path = str(source).replace(" ", r"\ ")
        rules.append(f'{obj}: {path}\n\t{compiler} $(FLAGS) -c "$<" -o "$@"\n')
    makefile = (f"FLAGS = {flags}\nall: bert_public_host\n"
                f"bert_public_host: {' '.join(objects)}\n"
                "\t$(CXX) -Wl,--gc-sections $^ -lm -o $@\n"
                + "".join(rules) + "-include $(wildcard *.d)\n")
    (build / "Makefile").write_text(makefile)
    subprocess.run(["make", "-j", os.environ.get("BERT_HOST_JOBS", "4")], cwd=build, check=True)
    command = [build / "bert_public_host", sw / "models/bert_medium_int8.tflite"]
    if suite != "all":
        command.append(f"--{suite}-only")
    subprocess.run(command, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("all", "gemm", "fc", "fc-public", "bmm", "v2-public"), default="all")
    parser.add_argument("--build-dir", type=Path)
    args = parser.parse_args()
    if args.build_dir:
        args.build_dir.mkdir(parents=True, exist_ok=True)
        run(args.build_dir.resolve(), args.suite)
        raise SystemExit(0)
    build_root = root / "Platform/build"
    build_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="bert-host.", dir=build_root) as directory:
        run(Path(directory), args.suite)
