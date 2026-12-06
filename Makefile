.DEFAULT_GOAL := help

COMPOSE_FILE := infra/docker-compose.yml
COMPOSE_ENV_FILE := .env
COMPOSE := docker compose --env-file $(COMPOSE_ENV_FILE) -f $(COMPOSE_FILE)
LAB_ENV := AL_MEDLIT_CELERY_BROKER_URL=redis://redis:6379/0 \
           AL_MEDLIT_CELERY_TASK_ALWAYS_EAGER=false \
           AL_MEDLIT_DEPLOYMENT_PROFILE=lab \
           AL_MEDLIT_AUTH_COOKIE_SECURE=true
UV := uv
# Keep in sync with frontend.Dockerfile so lockfile updates use the same npm as `npm ci` in Docker.
FRONTEND_NODE_IMAGE := node:20-alpine
FRONTEND_NPM_VERSION := 11.17.0

.PHONY: help sync backend backend-deps-up frontend frontend-lock laptop-up laptop-down laptop-logs lab-up lab-down lab-logs runtime-up runtime-down db-current migrate seed test lint clean

help:
	@echo "AL-MedLit — top-level commands:"
	@echo ""
	@echo "  sync           Sync the root Python .venv with uv"
	@echo "  backend        Run the backend dev server on the host"
	@echo "  backend-deps-up Start PostgreSQL and MinIO for host backend development"
	@echo "  frontend       Run the frontend dev server"
	@echo "  frontend-lock  Update frontend package-lock.json with the Docker-matched npm (set ARGS=\"pkg\" to add deps)"
	@echo "  laptop-up      Start the default laptop Docker stack"
	@echo "  laptop-down    Stop the default laptop Docker stack"
	@echo "  laptop-logs    Tail logs from the default laptop stack"
	@echo "  lab-up         Start the lab Docker stack with lightweight control workers"
	@echo "  lab-down       Stop the lab Docker stack"
	@echo "  lab-logs       Tail logs from the lab stack"
	@echo "  runtime-up     Add one optional worker (RUNTIME=classical-cpu by default)"
	@echo "  runtime-down   Stop one optional worker profile"
	@echo "  db-current     Show the Docker database Alembic revision"
	@echo "  migrate        Run Alembic migrations against the configured database"
	@echo "  seed           Seed the configured database with demo data"
	@echo "  test           Run the backend test suite"
	@echo "  lint           Lint backend (ruff) and frontend (eslint)"
	@echo "  clean          Remove build artifacts and caches"

sync:
	$(UV) sync --all-packages --extra runtime-classical-cpu

backend:
	$(MAKE) -C backend dev

backend-deps-up:
	$(COMPOSE) up -d db minio-app-init

frontend:
	cd frontend && npm run dev

# Regenerate the lock with the Docker build's npm version. Pass packages via ARGS, e.g.
#   make frontend-lock ARGS="lodash @types/lodash"
frontend-lock:
	docker run --rm -v "$(CURDIR)/frontend":/app -w /app $(FRONTEND_NODE_IMAGE) \
		npx --yes npm@$(FRONTEND_NPM_VERSION) install --package-lock-only --no-audit --no-fund $(ARGS)

laptop-up:
	$(COMPOSE) up --build -d

laptop-down:
	$(COMPOSE) down

laptop-logs:
	$(COMPOSE) logs -f

lab-up:
	$(LAB_ENV) $(COMPOSE) --profile lab up --build -d
	$(LAB_ENV) sh infra/scripts/start-runtime.sh classical-cpu --env-file $(COMPOSE_ENV_FILE) -f $(COMPOSE_FILE)

lab-down:
	$(COMPOSE) --profile lab --profile classical-cpu --profile torch-cpu --profile transformer-cpu --profile peft-accelerator --profile qlora-cuda down

lab-logs:
	$(COMPOSE) --profile lab logs -f

RUNTIME ?= classical-cpu

runtime-up:
	$(LAB_ENV) sh infra/scripts/start-runtime.sh $(RUNTIME) --env-file $(COMPOSE_ENV_FILE) -f $(COMPOSE_FILE)

runtime-down:
	@case "$(RUNTIME)" in \
		classical-cpu) service=worker-classical ;; \
		torch-cpu) service=worker-torch ;; \
		transformer-cpu) service=worker-transformer ;; \
		peft-accelerator) service=worker-peft ;; \
		qlora-cuda) service=worker-qlora ;; \
		*) printf 'Unknown runtime profile: %s\n' "$(RUNTIME)" >&2; exit 1 ;; \
	esac; \
	$(COMPOSE) --profile $(RUNTIME) stop $$service && $(COMPOSE) --profile $(RUNTIME) rm -f $$service

db-current:
	$(COMPOSE) exec -T backend alembic current

migrate:
	$(MAKE) -C backend migrate

seed:
	$(MAKE) -C backend seed

test:
	$(MAKE) -C backend test

lint:
	$(MAKE) -C backend lint
	cd frontend && npm run lint

clean:
	$(MAKE) -C backend clean
	cd frontend && rm -rf dist node_modules/.vite
