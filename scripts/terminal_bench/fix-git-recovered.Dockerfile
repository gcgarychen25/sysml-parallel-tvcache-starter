FROM docker.io/alexgshaw/fix-git@sha256:61e431c00c58df652287aadce5457634d9f9330cfdd153ebdf2802df0d540119 AS fixture
FROM ghcr.io/laude-institute/t-bench/python-3-13:20250620

RUN apt-get update && apt-get install -y git
COPY resources /app/resources
COPY --from=fixture /app/personal-site /app/personal-site
WORKDIR /app/personal-site
RUN test "$(git rev-parse --short HEAD)" = d7d3e4b && \
    git reflog --format=%gs | grep -Fx 'commit: Move to Stanford'
