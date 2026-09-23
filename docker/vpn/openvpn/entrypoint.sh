#!/usr/bin/env bash
set -euo pipefail

OVPN_CONFIG="${OVPN_CONFIG:-/vpn/client.ovpn}"
export OPENVPN_ETH_DEV="${OPENVPN_ETH_DEV:-eth0}"

if [[ ! -f "${OVPN_CONFIG}" ]]; then
  echo "OpenVPN config not found: ${OVPN_CONFIG}" >&2
  echo "Mount your provider .ovpn file at docker/vpn/openvpn/config/client.ovpn" >&2
  exit 1
fi

# Capture the Docker bridge subnet/gateway before the tunnel replaces default routes.
if [[ -z "${OPENVPN_DOCKER_SUBNET:-}" ]] && ip link show "${OPENVPN_ETH_DEV}" &>/dev/null; then
  OPENVPN_DOCKER_SUBNET=$(ip -4 route show dev "${OPENVPN_ETH_DEV}" proto kernel scope link 2>/dev/null | awk 'NR==1 {print $1}')
fi
export OPENVPN_DOCKER_SUBNET="${OPENVPN_DOCKER_SUBNET:-}"

if [[ -z "${DOCKER_BRIDGE_GW:-}" ]]; then
  DOCKER_BRIDGE_GW=$(ip -4 route show default dev "${OPENVPN_ETH_DEV}" 2>/dev/null | awk 'NR==1 {print $3}')
fi
export DOCKER_BRIDGE_GW="${DOCKER_BRIDGE_GW:-}"

args=(--config "${OVPN_CONFIG}" --script-security 2 --route-up /route-up.sh --up-restart)

if [[ -f /vpn/auth.txt ]]; then
  args+=(--auth-user-pass /vpn/auth.txt)
fi

if [[ "${OPENVPN_REDIRECT_GATEWAY:-true}" == "true" ]]; then
  args+=(--redirect-gateway def1)
fi

exec openvpn "${args[@]}"
