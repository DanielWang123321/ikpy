"""一键复现 XI1305（xArm 6）IK 对比基准。

用法示例：
  python run_all.py --ufactory-root /tmp/ufactory_genesis --work-dir /tmp/ik_bench_work

特性：
- 自动定位 Python 3.12 解释器（ufactory-genesis>=0.4 要求 >=3.12）。
- 使用 uv（若无则回退 python -m venv + pip）创建三个互相隔离的环境，避免 Genesis/Torch/JAX 冲突。
- 严格串行、前台依次运行各 worker，保证计时不受 CPU 抢占干扰。
- Genesis 无头容器无 EGL 时已在 worker 内仅跳过 OpenGL rasterizer 构建。
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def find_py312() -> str:
    candidates = []
    for name in ("python3.12", "python3.13", "python3.14"):
        p = shutil.which(name)
        if p:
            candidates.append(p)
    pyenv_root = Path.home() / ".pyenv" / "versions"
    if pyenv_root.is_dir():
        for d in sorted(pyenv_root.glob("3.12.*"), reverse=True):
            candidates.append(str(d / "bin" / "python3"))
    for c in candidates:
        try:
            out = subprocess.check_output([c, "-c", "import sys; print(sys.version_info[:2])"], text=True).strip()
            if out in ("(3, 12)", "(3, 13)", "(3, 14)"):
                return c
        except Exception:
            continue
    raise RuntimeError("未找到 Python >= 3.12 解释器（ufactory-genesis>=0.4 需要）")


def run(cmd, env=None):
    print("+", " ".join(str(c) for c in cmd), flush=True)
    subprocess.run([str(c) for c in cmd], env=env, check=True)


def pip_install(venv_py: Path, packages: list[str], index_url: str | None = None, extra: list[str] | None = None):
    base = ["uv", "pip", "install", "--python", str(venv_py)] if shutil.which("uv") else [str(venv_py), "-m", "pip", "install"]
    if index_url:
        base += ["--index-url", index_url]
    if extra:
        base += extra
    run(base + packages)


def ensure_venv(path: Path, py312: str) -> Path:
    py = path / "bin" / "python"
    if py.exists():
        return py
    path.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("uv"):
        run(["uv", "venv", str(path), "--python", py312])
    else:
        run([py312, "-m", "venv", str(path)])
    return py


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ufactory-root", default="/tmp/ufactory_genesis")
    parser.add_argument("--ikpy-src", default=str(HERE.parent))
    parser.add_argument("--work-dir", default="/tmp/ik_bench_work")
    parser.add_argument("--venv-root", default="/tmp/ik_bench_venvs")
    parser.add_argument("--results-dir", default=str(HERE / "results"))
    parser.add_argument("--index-url", default="https://pypi.org/simple")
    parser.add_argument("--torch-cpu-index", default="https://download.pytorch.org/whl/cpu")
    parser.add_argument("--skip-genesis", action="store_true", help="只跑纯 Python（uf 纯链 + ikpy）路径，跳过 Genesis 引擎")
    parser.add_argument("--stages", default="all", help="逗号分隔：setup,gen,cases,uf,ikpy,genesis,batch,report")
    args = parser.parse_args()

    stages = set(args.stages.split(",")) if args.stages != "all" else {"setup", "gen", "cases", "uf", "ikpy", "genesis", "batch", "report"}
    uf_root = Path(args.ufactory_root).resolve()
    work = Path(args.work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    vroot = Path(args.venv_root).resolve()

    if "setup" in stages:
        if not uf_root.exists():
            uf_root.parent.mkdir(parents=True, exist_ok=True)
            run(["git", "clone", "--depth", "1", "https://github.com/xArm-Developer/ufactory_genesis.git", str(uf_root)])
        py312 = find_py312()
        print("Using Python:", py312, flush=True)
        v_ikpy = ensure_venv(vroot / "ikpy", py312)
        v_uf = ensure_venv(vroot / "ufpure", py312)
        v_gs = None if args.skip_genesis else ensure_venv(vroot / "genesis", py312)

        pip_install(v_ikpy, ["numpy", "scipy", "jax", "pyyaml"], index_url=args.index_url)
        pip_install(v_ikpy, ["--no-deps", "-e", args.ikpy_src], index_url=args.index_url)
        pip_install(v_uf, ["numpy>=1.26", "pyyaml>=6.0", "packaging>=24"], index_url=args.index_url)
        if v_gs is not None:
            # 先仅从 PyTorch CPU 索引安装 CPU 版 torch，避免 PyPI 高版本号 CUDA wheel 抢占解析
            pip_install(v_gs, ["torch>=2.8"], index_url=args.torch_cpu_index)
            pip_install(v_gs, ["genesis-world==1.6.0", "mujoco>=4.0.0", "numpy>=1.26", "packaging>=24", "pyyaml>=6.0", "trimesh>=4.8.2"], index_url=args.index_url)
            pip_install(v_gs, ["--no-deps", "-e", str(uf_root)], index_url=args.index_url)

    v_ikpy = vroot / "ikpy" / "bin" / "python"
    v_uf = vroot / "ufpure" / "bin" / "python"
    v_gs = vroot / "genesis" / "bin" / "python"

    base_env = os.environ.copy()
    base_env.update({
        "CUDA_VISIBLE_DEVICES": "",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
    })

    if "cases" in stages:
        run([str(v_ikpy), str(HERE / "generate_cases.py"), "--urdf", str(uf_root / "assets/urdf/robots/xarm6/xarm6_1305.urdf"), "--out-dir", str(work)], env=base_env)

    if "uf" in stages:
        env = dict(base_env, PYTHONPATH=str(uf_root))
        run([str(v_uf), str(HERE / "worker_ufactory.py"), "--cases-dir", str(work), "--out-dir", str(work)], env=env)

    if "ikpy" in stages:
        env = dict(base_env, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="0")
        run([str(v_ikpy), str(HERE / "worker_ikpy.py"), "--x64", "0", "--cases-dir", str(work), "--out-dir", str(work)], env=env)
        env64 = dict(base_env, JAX_PLATFORMS="cpu", JAX_ENABLE_X64="1")
        run([str(v_ikpy), str(HERE / "worker_ikpy.py"), "--x64", "1", "--cases-dir", str(work), "--out-dir", str(work)], env=env64)

    if "genesis" in stages and not args.skip_genesis:
        env = dict(base_env, PYTHONPATH=str(uf_root))
        run([str(v_gs), str(HERE / "worker_genesis.py"), "--precision", "32", "--cases-dir", str(work), "--out-dir", str(work)], env=env)
        run([str(v_gs), str(HERE / "worker_genesis.py"), "--precision", "64", "--cases-dir", str(work), "--out-dir", str(work)], env=env)

    if "batch" in stages:
        env_uf = dict(base_env, PYTHONPATH=str(uf_root))
        run([str(v_uf), str(HERE / "worker_extra_batch.py"), "--lib", "uf", "--cases-dir", str(work), "--out-dir", str(work)], env=env_uf)
        env_ik = dict(base_env, JAX_PLATFORMS="cpu")
        run([str(v_ikpy), str(HERE / "worker_extra_batch.py"), "--lib", "ikpy", "--cases-dir", str(work), "--out-dir", str(work)], env=env_ik)

    if "report" in stages:
        env = dict(base_env, PYTHONPATH=str(uf_root) + os.pathsep + str(HERE))
        run([str(v_ikpy), str(HERE / "aggregate.py"), "--work-dir", str(work), "--out-dir", args.results_dir], env=env)
        run([str(v_ikpy), str(HERE / "make_report.py"), "--results-dir", args.results_dir], env=env)


if __name__ == "__main__":
    main()
