#!/usr/bin/env bash
set -euo pipefail

TARGET="/app/handler.py"

if [ -n "${HANDLER_URL:-}" ]; then
    echo "Fetching latest handler from ${HANDLER_URL}..."
    TMP_FILE="/tmp/handler_remote.py"

    if [ -n "${GITHUB_TOKEN:-}" ]; then
        curl -fsSL --retry 3 --retry-delay 2 \
            -H "Authorization: Bearer ${GITHUB_TOKEN}" \
            -H "Cache-Control: no-cache" \
            "${HANDLER_URL}" -o "${TMP_FILE}" || true
    else
        curl -fsSL --retry 3 --retry-delay 2 \
            -H "Cache-Control: no-cache" \
            "${HANDLER_URL}" -o "${TMP_FILE}" || true
    fi

    if [ -s "${TMP_FILE}" ] && python3 -m py_compile "${TMP_FILE}"; then
        mv "${TMP_FILE}" "${TARGET}"
        echo "Loaded remote handler.py successfully."
    else
        echo "WARNING: Remote handler failed download or syntax check; using baked-in handler.py."
        rm -f "${TMP_FILE}"
    fi
elif [ -f "/runpod-volume/handler.py" ]; then
    TARGET="/runpod-volume/handler.py"
    echo "Using network volume handler: ${TARGET}"
fi

exec python3 -u "${TARGET}"
