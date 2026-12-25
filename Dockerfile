# Builds the C++ engine, then serves the API and demo. No model is included: without one
# the server uses the rules policy. To run a model, mount the engine files and pass --model.
#
#   docker build -t breakproof .
#   docker run --rm -p 127.0.0.1:8000:8000 breakproof
FROM gcc:14-bookworm AS engine
WORKDIR /build
COPY engine/engine.cpp engine/constrain.h ./
RUN g++ -std=c++17 -O3 -fno-math-errno -fno-trapping-math -ffp-contract=fast -pthread -static engine.cpp -o engine

FROM python:3.12-slim-bookworm
WORKDIR /app
COPY breakproof ./breakproof
COPY web ./web
COPY --from=engine /build/engine ./engine/engine
RUN useradd --system --uid 10001 app
USER app
EXPOSE 8000
HEALTHCHECK CMD python3 -c "import urllib.request as u; u.urlopen('http://127.0.0.1:8000/health')"
# Inside the container it must listen on all interfaces; publish it to 127.0.0.1 as above.
# The server still refuses requests whose Host header is not local.
CMD ["python3", "-m", "breakproof.server", "--host", "0.0.0.0"]
