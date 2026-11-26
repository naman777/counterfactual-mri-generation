#!/usr/bin/env bash
set -euo pipefail
umask 077

root="$HOME/mrone"
export PATH="$root/bin:$PATH"
export NEXT_TELEMETRY_DISABLED=1 MRONE_API_URL=http://127.0.0.1:3101
export MRONE_TORCH_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONDONTWRITEBYTECODE=1
exec 9>"$root/deploy.lock"
flock 9

request="${SSH_ORIGINAL_COMMAND:-${1:-}}"
if [[ ! "$request" =~ ^[0-9a-f]{40}$ ]]; then
    echo "Expected a GitHub commit SHA" >&2
    exit 2
fi

repo="$root/repository"
git -C "$repo" fetch origin master
tip="$(git -C "$repo" rev-parse origin/master)"
if [[ "$request" != "$tip" ]]; then
    echo "Skipping superseded commit $request (master now points to $tip)"
    exit 0
fi

release="$root/releases/$tip"
project="$release/project"
previous="$(readlink "$root/current" || true)"

if [[ ! -f "$release/ready" ]]; then
    mkdir -p "$project"
    git -C "$repo" checkout --detach "$tip"
    cp -a "$repo"/{api,configs,deploy,src,web-app} "$project/"
    for name in checkpoints data reports; do
        ln -sfn "$root/assets/$name" "$project/$name"
    done
    ln -sfn "$root/assets/research-paper-v11-evaluation" "$release/research-paper-v11-evaluation"

    key="$(cd "$project"; sha256sum deploy/requirements.txt deploy/torch-cpu.txt api/requirements.txt | sha256sum | cut -d' ' -f1)"
    venv="$root/venvs/$key"
    if [[ ! -f "$venv/ready" ]]; then
        uv venv --allow-existing --python 3.12 "$venv"
        uv pip install --python "$venv/bin/python" --index-url https://download.pytorch.org/whl/cpu -r "$project/deploy/torch-cpu.txt"
        uv pip install --python "$venv/bin/python" -r "$project/deploy/requirements.txt"
        touch "$venv/ready"
    fi
    ln -sfn "$venv" "$release/python"
    (cd "$project/web-app"; pnpm install --frozen-lockfile; pnpm build)
    touch "$release/ready"
fi

(cd "$project"; "$release/python/bin/python" -c 'from api.main import health; state = health(); assert all(state["models"].values()) and state["slices"] and state["evidence_sets"], state')

activate() {
    ln -sfn "$1" "$root/current.next"
    mv -Tf "$root/current.next" "$root/current"
    systemctl --user restart mrone-api.service mrone-web.service
}

if activate "$release"; then
    for attempt in {1..25}; do
        if "$release/python/bin/python" "$project/deploy/check.py" >"$release/health.log" 2>&1; then
            cat "$release/health.log"
            echo "Deployed $tip"
            exit 0
        fi
        sleep 2
    done
    cat "$release/health.log" >&2
fi

if [[ -n "$previous" && "$previous" != "$release" ]]; then
    echo "Restoring $previous" >&2
    activate "$previous"
elif [[ -z "$previous" ]]; then
    systemctl --user stop mrone-api.service mrone-web.service
    unlink "$root/current"
fi
exit 1
