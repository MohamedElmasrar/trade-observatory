.PHONY: up down test benchmark
up:
	docker compose up -d --build --wait --wait-timeout 120

down:
	docker compose down

test: up
	docker compose exec -T backend python -m unittest -v

benchmark: up
	python3 benchmark.py $(ARGS)

.PHONY: aws-setup aws-run aws-teardown
AWS_STACK ?= customs-study
AWS_REGION ?= us-east-1
AWS_EXPERIMENT = python3 cloud/experiment.py --region $(AWS_REGION) --stack $(AWS_STACK)
aws-setup:
	$(AWS_EXPERIMENT) setup $(ARGS)

aws-run:
	$(AWS_EXPERIMENT) run $(ARGS)

aws-teardown:
	$(AWS_EXPERIMENT) teardown
