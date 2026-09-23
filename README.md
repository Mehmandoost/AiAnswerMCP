# AiAnswerMCP

Standalone AudioSocket voice server for AiAnswer telephony. Receives per-call PCM audio from [AiAnswerSip](https://github.com/your-org/AiAnswerSip), plays a greeting clip, and forwards caller audio to a mock transcriber (future: MCP-backed STT/AI).

## Architecture

```
AiAnswerSip (SIP client)  --AudioSocket TCP-->  AiAnswerMCP (this repo)
         |                                              |
         +---- Redis (call context by UUID) ------------+
```

On each call, AiAnswerSip writes `audiosocket:session:{uuid}` to Redis, connects with that UUID, and streams 8 kHz PCM. This server loads the context, plays the configured greeting WAV, then runs uplink audio through a transcription worker thread.

### Call flow

```mermaid
sequenceDiagram
    participant Sip as AiAnswerSip
    participant Redis as Redis
    participant Server as AudioSocketServer
    participant Session as CallSession
    participant Down as CallerAudioSender
    participant STT as MockTranscriber

    Sip->>Redis: HSET audiosocket:session:{uuid}
    Sip->>Server: TCP connect
    Sip->>Session: UUID message (16 bytes)
    Session->>Redis: GET context by uuid
    Redis-->>Session: user_id, remote_user, ...
    Session->>Down: send_from_source("greeting")
    Session->>STT: start(context)
    loop Uplink
        Sip->>Session: AUDIO_8K frames (320 B)
        Session->>STT: feed(pcm) via queue
    end
    Sip->>Session: HANGUP
    Session->>STT: flush()
    Session->>Redis: DELETE session key
```

## Project structure

```
AiAnswerMCP/
├── main.py                  # Entry point: logging, env config, signal handling
├── server.py                # AudioSocketServer — TCP listener, one thread per call
├── session.py               # CallSession — handshake, greeting, uplink loop, cleanup
├── audiosocket_protocol.py  # Wire format: message types, encode/decode, socket read
├── redis_context.py         # RedisContextStore — load/delete call context by UUID
├── audio/
│   ├── greeting.py          # load_greeting_frames() — WAV → 8 kHz mono frames
│   ├── downlink.py          # CallerAudioSender — stream downlink audio to caller
│   ├── pcm.py               # prepare_8k_mono_frames(), frame_pcm()
│   └── resample.py          # to_mono_16bit(), resample_pcm()
├── transcription/
│   └── mock.py              # MockTranscriber — accumulates uplink PCM (STT placeholder)
├── tests/                   # pytest suite
├── assets/greeting.wav      # Greeting clip (mounted into container at runtime)
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── .env.example
```

### Module reference

| File | Role |
|------|------|
| `main.py` | Reads env vars, creates `RedisContextStore` and `AudioSocketServer`, handles SIGINT/SIGTERM. |
| `server.py` | Binds a TCP socket on `AUDIOSOCKET_HOST`:`AUDIOSOCKET_PORT`, accepts connections, and spawns a `CallSession` per client in a daemon thread. |
| `session.py` | Owns the per-call lifecycle: UUID handshake → Redis lookup → start transcriber worker → play greeting → read uplink frames into a queue → cleanup on hangup. |
| `audiosocket_protocol.py` | Implements the Asterisk AudioSocket binary protocol (`UUID`, `AUDIO_8K`, `HANGUP`, `ERROR`, `DTMF`). Frames are 320 bytes (20 ms @ 8 kHz, 16-bit mono). |
| `redis_context.py` | Fetches and deletes hash records at `audiosocket:session:{uuid}` (fields like `user_id`, `remote_user`). |
| `audio/downlink.py` | `CallerAudioSender` converts WAV/PCM to telephony format and sends realtime AudioSocket frames. `send_from_source()` is the MCP seam for future TTS/AI audio. |
| `audio/greeting.py` | Convenience helper to load a greeting WAV into pre-framed PCM (used by tests; runtime path goes through `CallerAudioSender`). |
| `audio/pcm.py` | Chains mono conversion, resampling to 8 kHz, and fixed-size framing. |
| `audio/resample.py` | Linear-interpolation resampler and multi-format → 16-bit mono conversion (1/2/3/4-byte samples, stereo averaging). |
| `transcription/mock.py` | `MockTranscriber` counts uplink bytes and logs a summary on `flush()`. Replace with an MCP adapter for real STT. |

### Class diagram

```mermaid
classDiagram
    direction TB

    class AudioSocketServer {
        -host: str
        -port: int
        -context_store: RedisContextStore
        -greeting_path: str
        +serve_forever()
        +stop()
        -_handle_connection(conn, addr)
    }

    class CallSession {
        -conn: socket
        -context_store: RedisContextStore
        -greeting_path: str
        -audio_queue: Queue
        -downlink: CallerAudioSender
        +run()
        -_handshake()
        -_play_greeting()
        -_uplink_loop()
        -_transcription_worker(transcriber)
        +close()
    }

    class RedisContextStore {
        -_client: Redis
        +get(call_uuid) dict
        +delete(call_uuid)
    }

    class CallerAudioSender {
        -conn
        -call_uuid_hex: str
        -context: dict
        -stop: Event
        +send_from_source(source, **params) bool
        +send_wav(path) bool
        +send_pcm(pcm, rate, ...) bool
        +send_frames(frames) bool
    }

    class MockTranscriber {
        -_frame_count: int
        -_byte_count: int
        +start(context)
        +feed(pcm)
        +flush()
    }

    class AudioSocketMessage {
        <<dataclass>>
        +msg_type: int
        +payload: bytes
    }

    class AudioSocketType {
        <<enumeration>>
        HANGUP
        UUID
        DTMF
        AUDIO_8K
        ERROR
    }

    AudioSocketServer --> CallSession : creates per connection
    AudioSocketServer --> RedisContextStore : uses
    CallSession --> RedisContextStore : uses
    CallSession --> CallerAudioSender : creates
    CallSession --> MockTranscriber : uses
    CallSession ..> AudioSocketMessage : reads via read_message()
    CallerAudioSender ..> AudioSocketMessage : writes via encode_audio_message()
    RedisContextStore ..> AudioSocketMessage : uuid_hex()
```

## Quick start

1. Start AiAnswerServer (provides Redis on shared Docker network):

```bash
cd ../AiAnswerServer && docker compose up -d
```

2. Copy and edit environment:

```bash
cp .env.example .env
```

Place a greeting WAV at `./assets/greeting.wav` (8 kHz mono recommended; any WAV is auto-resampled on load).

3. Start this service with **OpenVPN** (MCP uses its own VPN; SIP uses WireGuard in AiAnswerSip):

```bash
docker compose -f docker-compose.yml -f docker-compose.openvpn.yml up --build
```

Config: `docker/vpn/openvpn/config/client.ovpn` (+ optional `auth.txt`).

4. Enable the bridge in AiAnswerSip (`.env`):

```
AUDIO_BRIDGE_ENABLED=true
AUDIO_BRIDGE_HOST=ai-answer-mcp
AUDIO_BRIDGE_PORT=9092
```

Then start AiAnswerSip on the same `aianswerserver_default` network **with WireGuard**:

```bash
cd ../AiAnswerSip
docker compose -f docker-compose.yml -f docker-compose.wireguard.yml up --build
```

## Dual VPN (MCP → OpenVPN, SIP → WireGuard)

These are **independent** tunnels and config files. MCP must keep the OpenVPN network alias `ai-answer-mcp` (see `docker-compose.openvpn.yml`) so SIP’s `AUDIO_BRIDGE_HOST=ai-answer-mcp` still works.

See [docker/vpn/README.md](docker/vpn/README.md).

## Configuration

| Variable | Description |
|----------|-------------|
| `REDIS_URL` | Redis URL for call session lookup |
| `AUDIOSOCKET_HOST` | Bind address (default `0.0.0.0`) |
| `AUDIOSOCKET_PORT` | AudioSocket TCP port (default `9092`) |
| `GREETING_AUDIO_PATH` | Path to greeting WAV played at call start |
| `LOG_LEVEL` | Python log level |

## Local development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export REDIS_URL=redis://localhost:6379/1
export GREETING_AUDIO_PATH=./assets/greeting.wav
python main.py
```

Run tests:

```bash
pytest
```

## Future: MCP integration

Two extension points are wired for MCP-backed services:

- **Uplink (STT/AI):** Replace `MockTranscriber` in `transcription/` with an adapter that streams PCM to an MCP speech-to-text tool and handles responses.
- **Downlink (TTS/AI):** `CallerAudioSender.send_from_source()` already logs MCP-style source requests; wire non-`greeting`/`file`/`wav` sources to external APIs.
