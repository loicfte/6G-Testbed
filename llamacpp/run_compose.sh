#!/usr/bin/env bash

# 6G AI Traffic Characterization Testbed
# Script to run the Multimodal live AI mode scenario
#
# Use docker compose to run the 3 containers :
#   - 6G Testbed
#   - LLAMA.CPP llama-server
#   - upload file-server
#
# Run natively on Linux:
#   cd llamacpp
#   bash ./run_compose.sh <PROFILE> [docker compose up args...]
#
# examples:
# ./run_compose.sh up 5g_urban --build -d
# ./run_compose.sh down --volumes
# ./run_compose.sh --down --remove-orphans
# ./run_compose.sh logs
# ./run_compose.sh kill
#


set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_NAME="$(basename "$0")"
#DOCKERCOMPOSE="podman-compose"
DOCKERCOMPOSE="docker-compose"
COMPOSE_FILE="${SCRIPT_DIR}/docker-compose.yml"
ENV_FILE="${SCRIPT_DIR}/.env"
COMPOSE=("${DOCKERCOMPOSE}" -f "${COMPOSE_FILE}")

usage() {
  cat >&2 <<EOF
Launcher of the 6G-Testbed with llama.cpp server

Usage:
  ${SCRIPT_NAME} PROFILE [docker compose up args...]
  ${SCRIPT_NAME} up [PROFILE] [docker compose up args...]
  ${SCRIPT_NAME} down|--down [docker compose down args...]
  ${SCRIPT_NAME} kill [docker compose kill args...]
  ${SCRIPT_NAME} logs [docker compose logs args...]
  ${SCRIPT_NAME} monitor
  ${SCRIPT_NAME} test

Examples:
  ${SCRIPT_NAME} 5g_urban -d
  ${SCRIPT_NAME} up 5g_urban --build -d
  ${SCRIPT_NAME} --down --volumes
EOF
  exit 1
}

ensure_results_dirs() {
  mkdir -p \
    "${SCRIPT_DIR}/results/logs" \
    "${SCRIPT_DIR}/results/reports" \
    "${SCRIPT_DIR}/results/captures" \
    "${SCRIPT_DIR}/results/l7_captures"
  chmod 0777 \
    "${SCRIPT_DIR}/results/logs" \
    "${SCRIPT_DIR}/results/reports" \
    "${SCRIPT_DIR}/results/captures" \
    "${SCRIPT_DIR}/results/l7_captures"
  if [[ ! -e "${SCRIPT_DIR}/configs" ]]; then
    #cp -r "${SCRIPT_DIR}/../aitestbed/configs" .
    ln -s "${SCRIPT_DIR}/../aitestbed/configs" .
  fi
  chmod -R 755 "${SCRIPT_DIR}/configs"
}

set_profile() {
  local profile_value="$1"
  local escaped_profile_value

  if [[ ! -f "${ENV_FILE}" ]]; then
    echo "Missing env file: ${ENV_FILE}" >&2
    touch ${ENV_FILE}
    #exit 1
  fi

  escaped_profile_value="${profile_value//\\/\\\\}"
  escaped_profile_value="${escaped_profile_value//&/\\&}"
  escaped_profile_value="${escaped_profile_value//|/\\|}"

  if grep -q '^PROFILE=' "${ENV_FILE}"; then
    sed -i "s|^PROFILE=.*|PROFILE=${escaped_profile_value}|" "${ENV_FILE}"
  else
    printf '\nPROFILE=%s\n' "${profile_value}" >> "${ENV_FILE}"
  fi
}

run_up() {
  ensure_results_dirs

  if [[ $# -gt 0 && "${1}" != -* ]]; then
    set_profile "$1"
    shift
  fi

#  if [[ $# -eq 0 ]]; then
#    set -- -d
#  fi

  exec "${COMPOSE[@]}" up "$@"
}

if [[ $# -lt 1 || -z "${1:-}" ]]; then
  usage
fi

command="$1"
shift

case "${command}" in
  up|u)
    run_up "$@"
    ;;
  down|d|--down)
    exec "${COMPOSE[@]}" down "$@"
    ;;
  kill|k)
    "${COMPOSE[@]}" kill --all "$@"
    exec "${COMPOSE[@]}" down
    ;;
  logs|l)
    exec "${COMPOSE[@]}" logs "$@"
    ;;
  -*)
    usage
    ;;
  *)
    run_up "${command}" "$@"
    ;;
esac
