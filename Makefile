# transfer-learning-symreg -- common tasks.
# Recipes use real tabs (required by make).
.PHONY: help java run-java install test bench figures docker-build docker-run clean

help:
	@echo "Targets:"
	@echo "  make java          Compile the canonical Java engine into bin/"
	@echo "  make run-java      Run the Java engine (java -cp bin symregression.GA)"
	@echo "  make install       pip install the Python companion (editable, with extras)"
	@echo "  make test          Run the Python test suite"
	@echo "  make bench         Run baselines vs. symbolic across all benchmarks"
	@echo "  make figures       Regenerate the comparison figure + tables"
	@echo "  make docker-build  Build the reproducible Docker image"
	@echo "  make docker-run    Run the benchmark inside Docker"
	@echo "  make clean         Remove build/cache artefacts"

java:
	javac -d bin src/symregression/*.java

run-java: java
	java -cp bin symregression.GA

install:
	python3 -m pip install -e "python[viz,test]"

test:
	python3 -m pytest python/tests -q

bench:
	tlsymreg benchmark --generations 120

figures:
	python3 python/scripts/run_benchmark.py --reuse-symbolic results/benchmark.json

docker-build:
	docker build -t tlsymreg .

docker-run:
	docker run --rm tlsymreg tlsymreg benchmark --no-symbolic

clean:
	rm -rf bin/*.class .pytest_cache python/.pytest_cache
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
