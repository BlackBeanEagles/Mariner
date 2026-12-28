# Mariner AI deployment

The distribution is a Docker build context with the Split B ONNX model. Extract it first. Use Docker Engine with Compose v2 or newer, or Docker Desktop in Linux container mode. The target is Linux x86-64. Python package versions for the image are pinned in constraints-linux.txt. The initial build downloads Python, Debian packages and binary wheels. Inference runs on CPU with no host Python or GPU setup.

## Start and verify

On Windows, run **start-docker.cmd** in Explorer. It records build and smoke test output in mariner-docker.log next to the launcher. If a restricted shell cannot use the Docker named pipe, run the launcher under the Windows account that started Docker Desktop. For a terminal on any supported host, open the extracted directory and run

```sh
docker compose config --quiet
docker compose up --build --detach --wait --wait-timeout 120
docker compose exec -T mariner python smoke.py
docker compose ps
```

Visit [the workspace](http://127.0.0.1:8000/), [readiness](http://127.0.0.1:8000/health) or [API docs](http://127.0.0.1:8000/docs). If port 8000 is occupied, set `MARINER_PORT=8080` in a file named `.env` next to compose.yaml and use port 8080 in the browser. The container always listens on 8000.

During the build, the model loader checks the graph hash against reports/phase5/export.json and runs a CPU prediction. Docker probes /health every 30 seconds. The full smoke test also checks static assets, generates a JPEG and a three-frame clip, submits both and decodes both annotated downloads. It uses no dataset media. Run it when the worker is free.

### Browser verification from the full checkout

With the local Phase 5 inputs, Chrome and Python test dependencies available, use the following PowerShell commands to exercise the published service. Replace 8000 with the published port if needed. Supplying the port prevents the test from starting its own server.

```powershell
$env:PYTHONPATH = "$PWD"
python tests/browser_flow.py --port 8000
```

## Operations

```sh
docker compose logs --tail 100 mariner
docker compose exec -T mariner python smoke.py --health
docker compose down
```

A missing engine or pipe permission error means the Docker client cannot reach the daemon. Start Docker Desktop and run `docker version` from a terminal with Docker access. Confirm it prints both Client and Server. The tracked graph is runs/split_b/weights/best.onnx. Restore it from the verified Git commit if missing. Nginx is the only published service and forwards API traffic over the internal network. For HTTP 503 inspect startup logs for model or codec failures. HTTP 429 means another request is in progress.

The non-root process uses a read-only root filesystem and a 1 GiB temporary filesystem for uploads and results. Temporary space consumes memory as used. Review available RAM and monitor `docker stats` under your expected video workload. Downloads expire after 15 minutes or when the container stops. Restarting clears temporary files. The restart policy handles process exits. An unhealthy status alone needs investigation.

## Deploy on a server

Run the same commands on a Linux AMD64 host. Compose publishes only on host loopback. For a private remote demo use `ssh -L 8080:127.0.0.1:8000 user@host` and open http://127.0.0.1:8080 on your laptop. Media is processed on that host.

For shared access, put an authenticated HTTPS reverse proxy on the host in front of 127.0.0.1:8000. Forward all paths at the site root, including /ui and /artifacts. Allow 101 MiB request bodies for multipart overhead, limit request rates and tune timeouts for CPU video processing. The application has no built-in login. Keep one replica and one worker because results and busy state are local to the process. See [API limits](SERVICE.md).

To transfer a verified build to another AMD64 host without rebuilding, use `docker image save -o mariner.tar mariner-ai:1.0.0 nginx:1.28-alpine`. Transfer the archive, gateway.conf, service/web and a copy of compose.yaml with the build key removed and pull_policy set to never. Preserve the relative paths. On the destination run `docker image load -i mariner.tar`, then `docker compose up --no-build --pull never -d --wait` and the full smoke test. Retain a copy of the previous verified archive and Compose file for rollback. Restore both and use `docker compose up --no-build --pull never --force-recreate -d --wait` to roll back and rerun the tests.

The image contains trained weights. Check distribution rights before publishing. The build context excludes dataset frames, notebooks, training checkpoints and local environments. No registry credentials are needed for the local app.
