#!/usr/bin/env bash
# Bring up WireGuard without wg-quick (avoids sysctl/resolvconf failures in Docker).
set -euo pipefail

WG_INTERFACE="${WG_INTERFACE:-wg0}"
WG_CONF="${WG_CONF:-/etc/wireguard/${WG_INTERFACE}.conf}"
ETH_DEV="${WIREGUARD_ETH_DEV:-eth0}"

if [[ ! -f "${WG_CONF}" ]]; then
  echo "WireGuard config not found: ${WG_CONF}" >&2
  echo "Mount wg0.conf at docker/vpn/wireguard/config/wg0.conf" >&2
  exit 1
fi

if [[ "$(stat -c '%a' "${WG_CONF}" 2>/dev/null || echo 644)" -gt 600 ]]; then
  echo "Warning: ${WG_CONF} is world accessible; run: chmod 600 ${WG_CONF}" >&2
fi

parse_endpoint_host() {
  local raw="${1// /}"
  if [[ "${raw}" == \[*\]* ]]; then
    echo "${raw#\[}" | cut -d']' -f1
  else
    echo "${raw%%:*}"
  fi
}

teardown() {
  ip link del dev "${WG_INTERFACE}" 2>/dev/null || true
}

trap teardown EXIT TERM INT

teardown
ip link add dev "${WG_INTERFACE}" type wireguard
wg setconf "${WG_INTERFACE}" <(wg-quick strip "${WG_CONF}")

address_line=$(grep -E '^Address\s*=' "${WG_CONF}" | head -1 | cut -d= -f2- | tr -d ' ')
if [[ -n "${address_line}" ]]; then
  IFS=',' read -ra addresses <<< "${address_line}"
  for addr in "${addresses[@]}"; do
    addr="${addr// /}"
    [[ -z "${addr}" ]] && continue
    if [[ "${addr}" == *:* ]]; then
      ip -6 address add "${addr}" dev "${WG_INTERFACE}" 2>/dev/null || true
    else
      ip -4 address add "${addr}" dev "${WG_INTERFACE}"
    fi
  done
fi

mtu=$(grep -E '^MTU\s*=' "${WG_CONF}" | head -1 | cut -d= -f2 | tr -d ' ' || true)
if [[ -n "${mtu:-}" ]]; then
  ip link set mtu "${mtu}" dev "${WG_INTERFACE}"
fi

ip link set up dev "${WG_INTERFACE}"

eth_gw=""
if ip link show "${ETH_DEV}" &>/dev/null; then
  eth_gw=$(ip route show default dev "${ETH_DEV}" 2>/dev/null | awk 'NR==1 {print $3}')
  if [[ -z "${eth_gw}" ]]; then
    eth_gw=$(ip -4 route show dev "${ETH_DEV}" 2>/dev/null | awk '/proto kernel scope link/ {print $3; exit}')
  fi
fi

endpoint_line=$(grep -E '^Endpoint\s*=' "${WG_CONF}" | head -1 | cut -d= -f2- || true)
endpoint_host=""
if [[ -n "${endpoint_line}" ]]; then
  endpoint_host=$(parse_endpoint_host "${endpoint_line}")
fi

if [[ -n "${endpoint_host}" && -n "${eth_gw}" ]]; then
  if [[ "${endpoint_host}" == *:* ]]; then
    ip -6 route replace "${endpoint_host}/128" via "${eth_gw}" dev "${ETH_DEV}" 2>/dev/null || true
  else
    ip route replace "${endpoint_host}/32" via "${eth_gw}" dev "${ETH_DEV}"
  fi
  echo "WireGuard endpoint route: ${endpoint_host} via ${eth_gw} dev ${ETH_DEV}"
fi

docker_subnet="${WIREGUARD_DOCKER_SUBNET:-}"
if [[ -z "${docker_subnet}" ]] && ip link show "${ETH_DEV}" &>/dev/null; then
  docker_subnet=$(ip -4 route show dev "${ETH_DEV}" proto kernel scope link 2>/dev/null | awk 'NR==1 {print $1}')
fi
if [[ -n "${docker_subnet}" && -n "${eth_gw}" ]]; then
  ip route replace "${docker_subnet}" via "${eth_gw}" dev "${ETH_DEV}" metric 5 || true
  echo "Docker split route: ${docker_subnet} via ${eth_gw} dev ${ETH_DEV}"
fi

allowed_line=$(grep -E '^AllowedIPs\s*=' "${WG_CONF}" | head -1 | cut -d= -f2- | tr -d ' ')
full_tunnel_v4=false
IFS=',' read -ra allowed_ips <<< "${allowed_line}"
for cidr in "${allowed_ips[@]}"; do
  cidr="${cidr// /}"
  [[ -z "${cidr}" ]] && continue
  case "${cidr}" in
    0.0.0.0/0)
      full_tunnel_v4=true
      ;;
    ::/0)
      ip -6 route replace default dev "${WG_INTERFACE}" 2>/dev/null || true
      ;;
    *)
      if [[ "${cidr}" == *:* ]]; then
        ip -6 route replace "${cidr}" dev "${WG_INTERFACE}" 2>/dev/null || true
      else
        ip route replace "${cidr}" dev "${WG_INTERFACE}"
      fi
      ;;
  esac
done

if [[ "${full_tunnel_v4}" == true ]]; then
  while ip route del default dev "${ETH_DEV}" 2>/dev/null; do :; done
  ip route replace default dev "${WG_INTERFACE}"
  echo "Default IPv4 route: dev ${WG_INTERFACE}"
fi

echo "WireGuard interface ${WG_INTERFACE} is up"
echo "--- ip route ---"
ip route
echo "--- wg show ---"
wg show "${WG_INTERFACE}" || true

exec sleep infinity
