# VPN (AiAnswerMCP)

## Recommended role in the stack

Use **OpenVPN here only** for MCP (STT/TTS/LLM egress). **WireGuard belongs on AiAnswerSip** (separate VPN, separate config files).

| Repo | VPN | Config path |
|------|-----|-------------|
| **AiAnswerSip** | WireGuard | `../AiAnswerSip/docker/vpn/wireguard/config/wg0.conf` |
| **AiAnswerMCP** (this repo) | OpenVPN | `docker/vpn/openvpn/config/client.ovpn` |

## OpenVPN (MCP)

1. Place `client.ovpn` at `openvpn/config/client.ovpn` (optional `auth.txt`: username line, password line).
2. Start:

```bash
cd /home/ali/Workspace/AiAnswerMCP
docker compose -f docker-compose.yml -f docker-compose.openvpn.yml up --build
```

The OpenVPN container registers network alias **`ai-answer-mcp`** so AiAnswerSip can use `AUDIO_BRIDGE_HOST=ai-answer-mcp` even though MCP shares the VPN network namespace.

| Variable | Default | Description |
|----------|---------|-------------|
| `OVPN_CONFIG` | `/vpn/client.ovpn` | Config inside container |
| `OPENVPN_REDIRECT_GATEWAY` | `true` | Default route via VPN |
| `OPENVPN_DOCKER_SUBNET` | auto | Keep Redis / AudioSocket off tunnel |

Verify:

```bash
docker exec ai-answer-mcp-openvpn wget -qO- --timeout=5 https://ifconfig.me
```

Logs should show `Docker split route: … via … dev eth0` after connect.

## WireGuard (not used for MCP in dual-VPN setup)

`docker-compose.wireguard.yml` is optional. For **SIP=WG / MCP=OVPN**, run WireGuard only in AiAnswerSip.
