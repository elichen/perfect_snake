"""Reliable Google Colab CLI runner for Board-Attention Transformer Snake.

Follows all Colab CLI operational best practices:
- Isolated config file per worker (~/.cache/colab/<session>.json)
- Serialized allocation via fcntl.flock (~/.cache/colab/alloc.lock) with COLAB_CLI_ASSIGN_RETRIES=0
- Client-side timeout + retry loop around every colab exec/upload/download (no SSH)
- Background nohup training + ~45s PID/log polls (keeps Colab kernel alive)
- Incremental checkpoint download + local existence verification
- Guaranteed cleanup in finally (`colab stop`)
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
CACHE_DIR = Path.home() / ".cache" / "colab"
ALLOC_LOCK = CACHE_DIR / "alloc.lock"


def _run_colab(
    cfg_path: Path,
    args: list[str],
    timeout: int = 60,
    retries: int = 4,
    env_extra: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    cmd = ["colab", "--config", str(cfg_path), *args]
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)
    last_exc = None
    last_res = None
    for attempt in range(1, retries + 1):
        try:
            res = subprocess.run(
                cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=timeout,
                env=env,
            )
            if res.returncode == 0:
                return res
            last_res = res
        except subprocess.TimeoutExpired as exc:
            last_exc = exc
        if attempt < retries:
            time.sleep(min(10, 2 * attempt))
    if last_res is not None:
        raise RuntimeError(
            f"colab command failed after {retries} attempts: {' '.join(cmd)}\n"
            f"rc={last_res.returncode}\nstdout={last_res.stdout[-500:]}\nstderr={last_res.stderr[-500:]}"
        )
    raise RuntimeError(f"colab command timed out after {retries} attempts: {' '.join(cmd)} ({last_exc})")


def allocate_vm(cfg_path: Path, session: str, gpu_tiers: list[str], wait_minutes: float = 0.0) -> str:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + max(0.0, wait_minutes) * 60.0
    attempt_round = 0
    while True:
        attempt_round += 1
        with open(ALLOC_LOCK, "w") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX)
            try:
                subprocess.run(
                    ["colab", "--config", str(cfg_path), "stop", "-s", session],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    timeout=30,
                )
                last_err = None
                for tier in gpu_tiers:
                    print(f"[{session}] Round {attempt_round}: requesting Colab GPU tier={tier} ...", flush=True)
                    try:
                        res = _run_colab(
                            cfg_path,
                            ["new", "-s", session, "--gpu", tier],
                            timeout=90,
                            retries=1,
                            env_extra={"COLAB_CLI_ASSIGN_RETRIES": "0"},
                        )
                        print(f"[{session}] Allocated {tier}: {res.stdout.strip()}", flush=True)
                        return tier
                    except Exception as exc:
                        last_err = exc
                        print(f"[{session}] Tier {tier} unavailable: {str(exc)[:220]}", flush=True)
            finally:
                fcntl.flock(lock_f, fcntl.LOCK_UN)
        if time.time() >= deadline:
            raise RuntimeError(f"Failed to allocate any GPU tier from {gpu_tiers}: {last_err}")
        print(f"[{session}] Waiting 30s for a Colab GPU slot to open...", flush=True)
        time.sleep(30)


def stop_vm(cfg_path: Path, session: str) -> None:
    try:
        subprocess.run(
            ["colab", "--config", str(cfg_path), "stop", "-s", session],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=45,
        )
        print(f"[{session}] Stopped VM cleanly.", flush=True)
    except Exception as exc:
        print(f"[{session}] Warning: stop failed: {exc}", flush=True)


def make_code_bundle(
    out_tar: Path,
    resume_ckpt: Path | None = None,
    existing_metrics: Path | None = None,
    exp_name: str = "",
) -> None:
    with tarfile.open(out_tar, "w:gz") as tf:
        tf.add(REPO_ROOT / "snake_env.py", arcname="snake_env.py")
        tx_dir = REPO_ROOT / "transformer_snake"
        for fname in (
            "__init__.py",
            "_fast_snake.c",
            "fast_env.py",
            "model.py",
            "eval_transformer.py",
            "endgame_probe.py",
            "opening_probe.py",
            "popart_calibrate.py",
            "train_transformer.py",
            "test_parity.py",
        ):
            tf.add(tx_dir / fname, arcname=f"transformer_snake/{fname}")
        if resume_ckpt is not None and resume_ckpt.exists():
            tf.add(resume_ckpt, arcname="resume_init.pt")
        if existing_metrics is not None and existing_metrics.exists() and exp_name:
            tf.add(existing_metrics, arcname=f"experiments_tx/{exp_name}/metrics.jsonl")


def remote_exec(cfg_path: Path, session: str, bash_cmd: str, timeout: int = 60, retries: int = 4) -> str:
    """Execute a bash command on the Colab VM via colab exec -f <tmp.py>."""
    py_code = (
        "import subprocess, sys\n"
        f"p = subprocess.run(['bash', '-lc', {bash_cmd!r}], capture_output=True, text=True)\n"
        "if p.stdout: sys.stdout.write(p.stdout)\n"
        "if p.stderr: sys.stderr.write(p.stderr)\n"
        "if p.returncode != 0: raise SystemExit(p.returncode)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(py_code)
        tmp_py = tf.name
    try:
        res = _run_colab(
            cfg_path,
            ["exec", "-s", session, "--timeout", str(max(10, timeout - 10)), "-f", tmp_py],
            timeout=timeout,
            retries=retries,
        )
        return res.stdout
    finally:
        try:
            os.unlink(tmp_py)
        except OSError:
            pass


def remote_launch_bg(cfg_path: Path, session: str, bash_cmd: str, log_path: str, pid_path: str) -> str:
    """Launch a detached background command cleanly via Python Popen (no inherited pipe FDs!)."""
    py_code = (
        "import os, subprocess\n"
        f"os.makedirs(os.path.dirname({log_path!r}), exist_ok=True)\n"
        f"log_f = open({log_path!r}, 'w')\n"
        f"p = subprocess.Popen(['bash', '-lc', {bash_cmd!r}], stdin=subprocess.DEVNULL, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True, close_fds=True)\n"
        "log_f.close()\n"
        f"with open({pid_path!r}, 'w') as pf: pf.write(str(p.pid))\n"
        "print(p.pid)\n"
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(py_code)
        tmp_py = tf.name
    try:
        res = _run_colab(
            cfg_path,
            ["exec", "-s", session, "--timeout", "45", "-f", tmp_py],
            timeout=60,
            retries=3,
        )
        return res.stdout.strip()
    finally:
        try:
            os.unlink(tmp_py)
        except OSError:
            pass


def download_verified(cfg_path: Path, session: str, remote_path: str, local_path: Path) -> bool:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_local = local_path.with_suffix(local_path.suffix + ".dl")
    if tmp_local.exists():
        tmp_local.unlink()
    try:
        _run_colab(
            cfg_path,
            ["download", "-s", session, remote_path, str(tmp_local)],
            timeout=90,
            retries=3,
        )
    except Exception as exc:
        print(f"[{session}] download failed for {remote_path}: {exc}", flush=True)
        return False
    if tmp_local.exists() and tmp_local.stat().st_size > 0:
        os.replace(tmp_local, local_path)
        return True
    return False


def main() -> None:
    p = argparse.ArgumentParser(description="Run Transformer Snake job on Colab GPU")
    p.add_argument("--session", type=str, required=True)
    p.add_argument("--gpus", type=str, default="H100,A100,G4,L4", help="Comma-separated GPU tier preference")
    p.add_argument("--mode", type=str, default="train", choices=["bench", "train"])
    p.add_argument("--exp-name", type=str, required=True)
    p.add_argument("--local-out-dir", type=str, default=str(REPO_ROOT / "experiments_tx"))
    p.add_argument("--resume-local", type=str, default=None, help="Local resume checkpoint to bundle & upload")
    p.add_argument("--poll-seconds", type=int, default=45)
    p.add_argument("--sync-every-polls", type=int, default=8, help="Download checkpoints every N polls (~6 min)")
    p.add_argument("--train-args", type=str, default="", help="Extra CLI args forwarded to train_transformer.py")
    p.add_argument("--wait-minutes", type=float, default=0.0, help="Keep retrying allocation for up to N minutes")
    p.add_argument("--auto-restarts", type=int, default=0, help="Auto-restart on Colab disconnect using latest_resume.pt")
    p.add_argument("--attach", action="store_true", help="Attach to an already-running session on attempt 1 without restarting it")
    p.add_argument("--keep-alive", action="store_true", help="Do not stop VM on exit (debug only)")
    args = p.parse_args()

    cfg_path = CACHE_DIR / f"{args.session}.json"
    gpu_tiers = [g.strip() for g in args.gpus.split(",") if g.strip()]
    local_run_dir = Path(args.local_out_dir) / args.exp_name
    local_run_dir.mkdir(parents=True, exist_ok=True)

    resume_path: Path | None = Path(args.resume_local) if args.resume_local else None
    max_attempts = 1 + max(0, int(args.auto_restarts))

    for attempt in range(1, max_attempts + 1):
        allocated = False
        attaching = bool(args.attach and attempt == 1)
        try:
            remote_run_dir = f"/content/work/experiments_tx/{args.exp_name}"
            if attaching:
                allocated = True
                print(f"[{args.session}] Attaching to existing live Colab session (no VM restart)...", flush=True)
            else:
                tier = allocate_vm(cfg_path, args.session, gpu_tiers, wait_minutes=args.wait_minutes)
                allocated = True

                # Probe GPU VRAM, CPU count, PyTorch, compiler
                probe = remote_exec(
                    cfg_path,
                    args.session,
                    "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && nproc && gcc --version | head -n 1 && python3 -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None)'",
                    timeout=60,
                )
                print(f"[{args.session}] (attempt {attempt}/{max_attempts}) Hardware probe:\n{probe.strip()}", flush=True)

                # Parse VRAM in MiB and compute capability
                vram_mib = 0
                cc_major = 8
                for line in probe.splitlines():
                    if "MiB" in line:
                        try:
                            vram_mib = int(line.split(",")[-1].strip().split()[0])
                        except Exception:
                            pass
                    if "True (" in line:
                        try:
                            cc_str = line.split("(")[1].split(")")[0]
                            cc_major = int(cc_str.split(",")[0].strip())
                        except Exception:
                            pass
                is_big_gpu = vram_mib >= 34_000
                auto_mb = 1024 if is_big_gpu else (512 if vram_mib >= 20_000 else 256)
                amp_flag = "--bf16" if cc_major >= 8 else "--fp16"
                print(f"[{args.session}] VRAM={vram_mib} MiB cc_major={cc_major} -> auto_microbatch={auto_mb} amp={amp_flag}", flush=True)

                # Bundle & upload code (+ optional resume checkpoint & existing metrics)
                with tempfile.TemporaryDirectory() as td:
                    bundle_path = Path(td) / "tx_snake_bundle.tar.gz"
                    existing_metrics = (local_run_dir / "metrics.jsonl") if (attempt > 1) else None
                    make_code_bundle(
                        bundle_path,
                        resume_ckpt=resume_path,
                        existing_metrics=existing_metrics,
                        exp_name=args.exp_name,
                    )
                    sz_kb = bundle_path.stat().st_size / 1024.0
                    print(f"[{args.session}] Uploading bundle ({sz_kb:.1f} KB, resume={resume_path is not None}) ...", flush=True)
                    _run_colab(
                        cfg_path,
                        ["upload", "-s", args.session, str(bundle_path), "/content/tx_snake_bundle.tar.gz"],
                        timeout=180,
                        retries=3,
                    )

                # Extract & install minimal missing deps & run parity test (first attempt only)
                parity_cmd = " && python3 -u transformer_snake/test_parity.py" if attempt == 1 else ""
                setup_cmd = (
                    "mkdir -p /content/work && tar -xzf /content/tx_snake_bundle.tar.gz -C /content/work && "
                    "cd /content/work && "
                    "(python3 -c 'import gymnasium' 2>/dev/null || pip install -q gymnasium)"
                    + parity_cmd
                )
                setup_out = remote_exec(cfg_path, args.session, setup_cmd, timeout=180, retries=2)
                print(f"[{args.session}] Setup:\n{setup_out.strip()}", flush=True)

                if args.mode == "bench":
                    bench_script = (
                        "cd /content/work && "
                        "for enc in rope relbias; do "
                        "  for comp in '' '--compile'; do "
                        f"    echo \"=== BENCH enc=$enc comp=$comp mb={auto_mb} ===\"; "
                        "    python3 -u transformer_snake/train_transformer.py "
                        "      --exp-name bench_${enc} --out-dir /content/bench "
                        f"      --pos-enc $enc {amp_flag} $comp --microbatch-size {auto_mb} "
                        "      --eval-every-steps 0 --save-every-steps 0 --log-every-updates 1 "
                        "      --benchmark-updates 3 --device cuda || true; "
                        "  done; "
                        "done"
                    )
                    pid = remote_launch_bg(
                        cfg_path,
                        args.session,
                        bench_script,
                        "/content/work/bench.log",
                        "/content/work/job.pid",
                    )
                    print(f"[{args.session}] Bench PID={pid}", flush=True)
                    while True:
                        time.sleep(25)
                        status = remote_exec(
                            cfg_path,
                            args.session,
                            "PID=$(cat /content/work/job.pid); if kill -0 $PID 2>/dev/null; then echo RUNNING; else echo DONE; fi; tail -n 25 /content/work/bench.log",
                            timeout=60,
                        )
                        lines = status.splitlines()
                        state = lines[0].strip() if lines else "UNKNOWN"
                        print(f"[{args.session}] [{state}]\n" + "\n".join(lines[1:]), flush=True)
                        if state == "DONE":
                            break
                    download_verified(cfg_path, args.session, "/content/work/bench.log", local_run_dir / "bench.log")
                    return

                # ==================== TRAIN MODE ====================
                extra = args.train_args
                if "--microbatch-size" not in extra:
                    extra = f"{extra} --microbatch-size {auto_mb}".strip()
                if resume_path is not None and "--resume-state" not in extra:
                    extra = f"{extra} --resume-state /content/work/resume_init.pt".strip()

                train_cmd = (
                    f"cd /content/work && "
                    f"python3 -u transformer_snake/train_transformer.py "
                    f"--exp-name {shlex.quote(args.exp_name)} "
                    f"--out-dir /content/work/experiments_tx "
                    f"--device cuda {amp_flag} {extra}"
                )
                print(f"[{args.session}] Launching training:\n  {train_cmd}", flush=True)
                pid = remote_launch_bg(
                    cfg_path,
                    args.session,
                    train_cmd,
                    f"{remote_run_dir}/train.log",
                    "/content/work/job.pid",
                )
                print(f"[{args.session}] Training PID={pid}", flush=True)

            def sync_artifacts() -> None:
                for fname in ("run.json", "metrics.jsonl", "train.log", "best_eval.pt", "best_eval_resume.pt", "latest_resume.pt", "final.pt", "final_resume.pt"):
                    check = remote_exec(
                        cfg_path,
                        args.session,
                        f"test -f {shlex.quote(remote_run_dir + '/' + fname)} && stat -c %s {shlex.quote(remote_run_dir + '/' + fname)} || echo 0",
                        timeout=45,
                    ).strip()
                    if check.isdigit() and int(check) > 0:
                        ok = download_verified(cfg_path, args.session, f"{remote_run_dir}/{fname}", local_run_dir / fname)
                        if ok and fname.endswith(".pt"):
                            print(f"[{args.session}] Synced {fname} ({int(check)/1024:.0f} KB)", flush=True)

            poll_i = 0
            consec_poll_errs = 0
            while True:
                time.sleep(args.poll_seconds)
                poll_i += 1
                try:
                    status = remote_exec(
                        cfg_path,
                        args.session,
                        f"PID=$(cat /content/work/job.pid); if kill -0 $PID 2>/dev/null; then echo RUNNING; else echo DONE; fi; tail -n 12 {shlex.quote(remote_run_dir)}/train.log",
                        timeout=60,
                    )
                    consec_poll_errs = 0
                except Exception as poll_exc:
                    msg = str(poll_exc)
                    if "not found" in msg.lower() or "404" in msg:
                        raise
                    consec_poll_errs += 1
                    print(f"[{args.session}] Transient poll error ({consec_poll_errs}): {msg[:180]}", flush=True)
                    if consec_poll_errs >= 200:
                        raise
                    continue
                lines = status.splitlines()
                state = lines[0].strip() if lines else "UNKNOWN"
                tail = "\n".join(lines[1:])
                print(f"[{args.session}] poll={poll_i} [{state}]\n{tail}", flush=True)

                if poll_i % args.sync_every_polls == 0 or state == "DONE":
                    try:
                        sync_artifacts()
                    except Exception as sync_exc:
                        print(f"[{args.session}] Transient sync error (will retry): {str(sync_exc)[:160]}", flush=True)
                if state == "DONE":
                    break

            # Normal exit (training finished)
            if (local_run_dir / "final.pt").exists():
                print(f"[{args.session}] Training completed cleanly (final.pt synced).", flush=True)
                return
            else:
                raise RuntimeError("Remote training exited without producing final.pt")

        except Exception as exc:
            print(f"[{args.session}] Attempt {attempt}/{max_attempts} failed: {exc}", flush=True)
            if attempt >= max_attempts:
                raise
            # Prepare automatic resume from latest synced checkpoint if present
            latest = local_run_dir / "latest_resume.pt"
            best_res = local_run_dir / "best_eval_resume.pt"
            if latest.exists():
                resume_path = latest
            elif best_res.exists():
                resume_path = best_res
            print(f"[{args.session}] Will auto-restart from resume={resume_path} in 20s...", flush=True)
            time.sleep(20)
        finally:
            if allocated and not args.keep_alive:
                stop_vm(cfg_path, args.session)


if __name__ == "__main__":
    main()
