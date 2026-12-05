FROM neurolab_source:latest
USER 1000
WORKDIR /neurolab
RUN mkdir -p /neurolab/data/19_rl
COPY --chown=1000:1000 data/19_rl/*.gz /neurolab/data/19_rl
