FROM alpine:3.21

RUN apk add --no-cache \
    bash \
    iproute2 \
    iptables \
    openvpn

COPY entrypoint.sh /entrypoint.sh
COPY route-up.sh /route-up.sh
RUN chmod +x /entrypoint.sh /route-up.sh

ENTRYPOINT ["/entrypoint.sh"]
