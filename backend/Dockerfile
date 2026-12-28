# syntax=docker/dockerfile:1
FROM rust:1.99-bookworm AS builder
WORKDIR /usr/src/app
COPY Cargo.toml Cargo.lock* ./
COPY src ./src
RUN cargo build --release --bin vectorforge-rag --bin ingest-pdf

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates libssl3 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY --from=builder /usr/src/app/target/release/vectorforge-rag /usr/local/bin/vectorforge-rag
COPY --from=builder /usr/src/app/target/release/ingest-pdf /usr/local/bin/ingest-pdf
EXPOSE 8000
CMD ["vectorforge-rag"]
