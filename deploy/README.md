# Capstone deployment

Open a tunnel from a computer with the Capstone SSH configuration and keep it running during the demo.

```powershell
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:3100:127.0.0.1:3100 capstone
```

Open [the workbench](http://127.0.0.1:3100/studio). Next.js forwards `/api/*` to the loopback FastAPI service on port 3101. The API runs a single worker with two PyTorch threads. Paper presets can replay saved results. Uncached requests run the diffusion model on CPU.

The two user systemd services are enabled with linger for `ubuntu`. Release code is built under `~/mrone/releases` and activated through `~/mrone/current`. Failed health checks restore the previous release. Inspect service logs on the server with:

```bash
journalctl --user -u mrone-api -u mrone-web -n 100 --no-pager
```

GitHub Actions lints and builds pull requests and pushes targeting `master`. Only a verified `master` revision can deploy. The repository has a dedicated Actions SSH key restricted to the deployment command and a pinned host key. The host runs the installed copy of `deploy/release.sh` at `~/mrone/bin/mrone-release`. Update that copy and reload the user service units when their definitions change.

Runtime assets are staged separately in `~/mrone/assets`. Their paths match the existing demo packager, with both checkpoint paths from `api/models.py` added. A code release reuses the same assets. Transfer new approved model or evidence files separately when deploying a revision that needs them.
