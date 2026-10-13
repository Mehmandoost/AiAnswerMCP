"""AiAnswerMCP AudioSocket voice server entry point."""

from __future__ import annotations

import logging
import os
import signal

from mcp.factory import factory_from_env
from mcp_servers.process import start_mcp_http_server, stop_mcp_http_server
from redis_context import RedisContextStore, redis_url_from_env
from server import AudioSocketServer, greeting_path_from_env

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    host = os.getenv("AUDIOSOCKET_HOST", "0.0.0.0")
    port = int(os.getenv("AUDIOSOCKET_PORT", "9092"))
    store = RedisContextStore(redis_url_from_env())
    server = AudioSocketServer(
        host,
        port,
        store,
        greeting_path_from_env(),
        factory_from_env(),
    )

    def _stop(signum: int, frame: object) -> None:
        logger.info("Received signal %s, stopping", signum)
        server.stop()
        stop_mcp_http_server()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    logger.info("Starting ai-answer-mcp redis=%s", redis_url_from_env())
    start_mcp_http_server()
    server.serve_forever()


if __name__ == "__main__":
    main()
