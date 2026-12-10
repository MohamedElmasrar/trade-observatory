.PHONY: up down test benchmark
up:
	docker compose up -d --build --wait --wait-timeout 120

down:
	docker compose down

test: up
	docker compose exec -T backend python -m unittest -v

benchmark: up
	python3 benchmark.py $(ARGS)
