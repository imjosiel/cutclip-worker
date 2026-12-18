#!/bin/sh
set -eu

# Provisiona auth.json sem imprimir credenciais. OPENCODE_AUTH_JSON tem
# precedência sobre o secret file montado pelo provedor de deploy.
auth_dir="${XDG_DATA_HOME:-${HOME}/.local/share}/opencode"
auth_file="${auth_dir}/auth.json"

if [ -n "${OPENCODE_AUTH_JSON:-}" ]; then
    umask 077
    mkdir -p "$auth_dir"
    printf '%s' "$OPENCODE_AUTH_JSON" > "$auth_file"
    unset OPENCODE_AUTH_JSON
elif [ -r /etc/secrets/opencode-auth.json ]; then
    umask 077
    mkdir -p "$auth_dir"
    cp /etc/secrets/opencode-auth.json "$auth_file"
fi

if [ -f "$auth_file" ]; then
    chmod 600 "$auth_file"
    python -c 'import json, sys; json.load(open(sys.argv[1], encoding="utf-8"))' "$auth_file" >/dev/null
fi

# TITLE_PROVIDER não é fixado aqui: "none" e "hy4" continuam configuráveis.
exec python workflow.py
