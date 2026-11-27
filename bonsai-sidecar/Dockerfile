# Bonsai sidecar: PrismML llama.cpp fork (branch prism) built for gfx906 with HIP,
# next to the normal mx-llamacpp-ssh container. Argos starts models here over SSH
# (backend "bonsai"). Binaries come from ./bin (see README.md for how they are built).
FROM mx-llama-rocm10-gfx906:local
RUN apt-get update && apt-get install -y --no-install-recommends openssh-server ca-certificates \
    && mkdir -p /run/sshd \
    && sed -i 's/^#\?PermitRootLogin.*/PermitRootLogin prohibit-password/' /etc/ssh/sshd_config \
    && sed -i 's/^#\?PasswordAuthentication.*/PasswordAuthentication no/' /etc/ssh/sshd_config \
    && apt-get clean && rm -rf /var/lib/apt/lists/*
COPY bin/ /opt/bonsai/
RUN echo /opt/bonsai > /etc/ld.so.conf.d/bonsai.conf && echo /opt/rocm/lib >> /etc/ld.so.conf.d/bonsai.conf && ldconfig \
    && echo "PATH=/opt/bonsai:/opt/rocm/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin" > /etc/environment \
    && echo "ROCM_PATH=/opt/rocm" >> /etc/environment && echo "HIP_PATH=/opt/rocm" >> /etc/environment \
    && echo "LD_LIBRARY_PATH=/opt/bonsai:/opt/rocm/lib" >> /etc/environment
ENV PATH="/opt/bonsai:/opt/rocm/bin:$PATH" LD_LIBRARY_PATH="/opt/bonsai:/opt/rocm/lib"
COPY entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh
EXPOSE 22
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python3 -c "import socket; socket.create_connection(('127.0.0.1', 22), timeout=2).close()" || bash -c 'exec 3<>/dev/tcp/127.0.0.1/22'
ENTRYPOINT ["/entrypoint.sh"]
