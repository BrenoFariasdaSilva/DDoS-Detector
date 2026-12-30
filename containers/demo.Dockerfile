# Build with make demo-container-build. The context contains only the listed public files.
FROM python:3.12-slim-bookworm@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7 AS assets
WORKDIR /opt/app
COPY requirements-demo.lock .
COPY Scripts/demo_setup.py Scripts/demo_assets.py Scripts/
RUN python -I -B Scripts/demo_setup.py demo-assets --online --demo-assets /assets && chmod -R a+rX /assets

FROM python:3.12-slim-bookworm@sha256:139b4d7d7a59d354cc889099e972f4b3e1652b71ee03209024e74c76660d8ac7
# Dated, signed Debian indexes for the browser runtime. Only the immutable archive
# omits the moving mirror freshness check. Keep signature and package digest verification.
RUN rm /etc/apt/sources.list.d/debian.sources && printf '%s\n' \
    'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian/20261219T000000Z/ bookworm main' \
    'deb [check-valid-until=no] https://snapshot.debian.org/archive/debian-security/20261219T000000Z/ bookworm-security main' \
    > /etc/apt/sources.list && apt-get -o Acquire::Retries=3 -o APT::Update::Error-Mode=any update && apt-get install -y --no-install-recommends \
    make fonts-liberation libasound2 libatk-bridge2.0-0 libatk1.0-0 libcairo2 libcups2 \
    libdbus-1-3 libdrm2 libgbm1 libglib2.0-0 libnspr4 libnss3 libpango-1.0-0 libx11-6 \
    libxcb1 libxcomposite1 libxdamage1 libxext6 libxfixes3 libxkbcommon0 libxrandr2 \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd -g 10001 demo && useradd -u 10001 -g demo -d /results -M demo \
    && install -d -o demo -g demo /opt/env /results
WORKDIR /opt/app
COPY . .
ENV HOME=/results PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false DDOS_NOTIFICATIONS_DISABLED=1 \
    PIP_NO_INDEX=1 PIP_DISABLE_PIP_VERSION_CHECK=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
USER 10001:10001
RUN --network=none --mount=from=assets,source=/assets,target=/assets,ro \
    python -I -B Scripts/demo_setup.py demo-bootstrap --offline --demo-assets /assets --demo-parent /opt/env \
    && ln -s /opt/env/ddos-demo-* /opt/env/runtime
ENV PATH=/opt/env/runtime/bin:$PATH PLAYWRIGHT_BROWSERS_PATH=/opt/env/runtime/browsers
HEALTHCHECK --interval=5m --timeout=60s CMD ["python","-B","-W","error","-m","Scripts.demo_verify"]
ENTRYPOINT ["make","--no-print-directory","PYTHON_CMD=/opt/env/runtime/bin/python"]
CMD ["demo"]
