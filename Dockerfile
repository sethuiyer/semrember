FROM alpine:3.22 AS build
RUN apk add --no-cache crystal shards git build-base libsodium-dev openssl-dev
WORKDIR /src
COPY shard.yml shard.lock ./
RUN shards install --frozen
COPY src/ src/
RUN crystal build --release src/server_cli.cr -o /semrember-server && strip /semrember-server

FROM alpine:3.22
RUN apk add --no-cache gc pcre2 libsodium libssl3 zlib
COPY --from=build /semrember-server /usr/local/bin/semrember-server
COPY examples/incidents.csv /incidents.csv
COPY LICENSE /LICENSE
USER 10001:10001
RUN semrember-server --help
EXPOSE 7379
ENTRYPOINT ["semrember-server", "--host", "0.0.0.0"]
