# ImageVolume payload for glibc Linux task images (Node also needs libstdc++).
# Alpine/musl task images are not supported by this initial runtime.
FROM node:24.9.0-bookworm-slim AS build
WORKDIR /opt/custom-agent-runtime/dsh
COPY package.json package-lock.json ./
RUN npm ci --omit=dev --no-audit --no-fund
RUN mkdir -p bin node/bin && cp /usr/local/bin/node node/bin/node
COPY dsh-wrapper.sh bin/dsh
RUN chmod +x bin/dsh && bin/dsh --version && npm ls --all --json > dependency-tree.json

FROM scratch
COPY --from=build /opt/custom-agent-runtime/dsh /opt/custom-agent-runtime/dsh
