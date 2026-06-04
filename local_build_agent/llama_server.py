from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ServerSelection:
    backend: str
    n_gpu_layers: int
    message: str


class LlamaServerManager:
    def __init__(
        self,
        model_path: Path,
        host: str = "127.0.0.1",
        port: int = 8080,
        n_ctx: int = 8192,
        gpu_layer_attempts: tuple[int, ...] = (16, 12, 8, 0),
        startup_timeout_seconds: int = 180,
        server_binary: str | None = None,
    ) -> None:
        self.model_path = model_path
        self.host = host
        self.port = port
        self.n_ctx = n_ctx
        self.gpu_layer_attempts = gpu_layer_attempts
        self.startup_timeout_seconds = startup_timeout_seconds
        self.server_binary = server_binary
        self.process: subprocess.Popen[bytes] | None = None
        self.selection: ServerSelection | None = None
        self._stderr_log: Path | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def ensure_running(self) -> ServerSelection:
        if self._healthcheck():
            self.selection = ServerSelection("existing", -1, f"Using existing server at {self.base_url}")
            return self.selection

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model file not found: {self.model_path}")

        binary = self._resolve_binary()

        attempts = self._planned_gpu_layers()
        errors: list[str] = []
        for n_gpu_layers in attempts:
            self._start(binary, n_gpu_layers)
            if self._wait_until_ready(timeout_seconds=self.startup_timeout_seconds):
                backend = "cpu" if n_gpu_layers == 0 else "cuda-partial-offload"
                self.selection = ServerSelection(
                    backend=backend,
                    n_gpu_layers=n_gpu_layers,
                    message=f"LLM backend: {backend}, n_gpu_layers={n_gpu_layers}",
                )
                return self.selection
            errors.append(self._terminate_failed_process())

        detail = "\n".join(error for error in errors if error)
        raise RuntimeError(f"Could not start llama-server.\n{detail}".strip())

    def close(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None
        self._cleanup_stderr_log()

    def _resolve_binary(self) -> str:
        if self.server_binary:
            return self.server_binary
        # Prefer platform-specific name so Windows finds the .exe without extra PATH fiddling
        candidates = (
            ["llama-server.exe", "llama-server"] if sys.platform == "win32"
            else ["llama-server"]
        )
        for name in candidates:
            if shutil.which(name):
                return name
        raise RuntimeError(
            "llama-server binary not found on PATH. "
            "Build llama.cpp and add its bin/ directory to PATH, "
            "or pass --llama-server-bin <path>."
        )

    def _planned_gpu_layers(self) -> tuple[int, ...]:
        if not _has_nvidia_gpu():
            return (0,)
        return self.gpu_layer_attempts

    def _start(self, binary: str, n_gpu_layers: int) -> None:
        # Redirect stderr to a temp file — llama-server emits megabytes of verbose
        # model-loader output.  A PIPE would fill and block the process before it
        # can open the HTTP listener.
        self._cleanup_stderr_log()
        stderr_fd, stderr_path = tempfile.mkstemp(suffix="-llama-server.log")
        self._stderr_log = Path(stderr_path)
        os.close(stderr_fd)

        command = [
            binary,
            "--model", str(self.model_path),
            "--host", self.host,
            "--port", str(self.port),
            "--ctx-size", str(self.n_ctx),
            "--n-gpu-layers", str(n_gpu_layers),
        ]
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.DEVNULL,
            stderr=self._stderr_log.open("wb"),
        )

    def _wait_until_ready(self, timeout_seconds: int) -> bool:
        deadline = time.time() + timeout_seconds
        while time.time() < deadline:
            if self.process and self.process.poll() is not None:
                return False
            if self._healthcheck():
                return True
            time.sleep(1)
        return False

    def _healthcheck(self) -> bool:
        try:
            with urllib.request.urlopen(f"{self.base_url}/models", timeout=2) as response:
                return response.status == 200
        except (OSError, urllib.error.URLError):
            return False

    def _terminate_failed_process(self) -> str:
        if not self.process:
            return ""
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.process = None

        stderr = ""
        if self._stderr_log and self._stderr_log.exists():
            try:
                raw = self._stderr_log.read_bytes()
                stderr = raw[-2048:].decode("utf-8", errors="replace")
            except OSError:
                pass
        self._cleanup_stderr_log()
        return stderr

    def _cleanup_stderr_log(self) -> None:
        if self._stderr_log:
            try:
                self._stderr_log.unlink(missing_ok=True)
            except OSError:
                pass
            self._stderr_log = None


def chat_completion(base_url: str, model: str, messages: list[dict[str, str]], timeout: int = 300) -> str:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "temperature": 0,
            "response_format": {"type": "json_object"},
        }
    ).encode("utf-8")
    request = urllib.request.Request(
        f"{base_url}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        data = json.loads(response.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def _has_nvidia_gpu() -> bool:
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return bool(result.stdout.strip())
    except (FileNotFoundError, subprocess.CalledProcessError, subprocess.TimeoutExpired):
        return False


def find_available_port(host: str, preferred_port: int) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        if probe.connect_ex((host, preferred_port)) != 0:
            return preferred_port

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])
