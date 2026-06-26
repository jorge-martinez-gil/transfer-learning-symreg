# Reproducible environment for transfer-learning-symreg.
# Bundles BOTH the canonical Java engine and the Python companion (tlsymreg),
# so every result in the repository can be reproduced from a single image.
#
#   docker build -t tlsymreg .
#   docker run --rm tlsymreg                      # default: list benchmarks
#   docker run --rm tlsymreg tlsymreg benchmark   # baselines vs. symbolic
#   docker run --rm tlsymreg java -cp bin symregression.GA   # the Java engine
#
FROM eclipse-temurin:11-jdk-jammy

# Python (the JDK base image only ships Java).
RUN apt-get update \
    && apt-get install -y --no-install-recommends python3 python3-pip \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . /app

# Build the canonical Java reference engine.
RUN javac -d bin src/symregression/*.java

# Install the Python companion with plotting + test extras.
RUN python3 -m pip install --no-cache-dir -e "python[viz,test]"

# Let the package find the datasets without extra configuration.
ENV TLSYMREG_DATA=/app/data
ENV PYTHONUNBUFFERED=1

# Smoke-test the install at build time (fails the build if anything is broken).
RUN python3 -m pytest python/tests -q

CMD ["tlsymreg", "list"]
