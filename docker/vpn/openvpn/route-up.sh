#!/usr/bin/env bash
# Pin Docker-bridge traffic on eth0 after OpenVPN installs tunnel routes.
# Keeps Redis, AiAnswerServer, and AudioSocket (SIP → port 9092) off the VPN.
set -euo pipefail

ETH_DEV="${OPENVPN_ETH_DEV:-eth0}"
docker_subnet="${OPENVPN_DOCKER_SUBNET:-}"
eth_gw="${DOCKER_BRIDGE_GW:-}"

if [[ -z "${docker_subnet}" ]] && ip link show "${ETH_DEV}" &>/dev/null; then
  docker_subnet=$(ip -4 route show dev "${ETH_DEV}" proto kernel scope link 2>/dev/null | awk 'NR==1 {print $1}')
fi

if [[ -z "${docker_subnet}" ]]; then
  echo "OpenVPN route-up: no Docker subnet to pin" >&2
  exit 0
fi

if [[ -z "${eth_gw}" ]]; then
  eth_gw=$(ip -4 route show default dev "${ETH_DEV}" 2>/dev/null | awk 'NR==1 {print $3}')
fi

if [[ -n "${eth_gw}" ]]; then
  ip route replace "${docker_subnet}" via "${eth_gw}" dev "${ETH_DEV}" metric 5 || true
  echo "Docker split route: ${docker_subnet} via ${eth_gw} dev ${ETH_DEV}"
else
  ip route replace "${docker_subnet}" dev "${ETH_DEV}" metric 5 || true
  echo "Docker split route: ${docker_subnet} dev ${ETH_DEV} (on-link)"
fi

exit 0
