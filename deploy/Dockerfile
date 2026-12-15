# ============================================================
# VLA-Shield Unified Dockerfile
# Multi-stage build for both backend (Python) and monitor (Next.js)
# Usage:
#   docker build --target backend -f deploy/Dockerfile .
#   docker build --target monitor -f deploy/Dockerfile .
# ============================================================

# ---- Backend (Python API + ML) ----

FROM python:3.11-slim AS backend

# Keep the repository layout used by the evaluator's dataset lookups.
WORKDIR /app/backend

COPY backend/pyproject.toml ./
COPY backend/shield/ ./shield/
RUN pip install --no-cache-dir .

COPY dataset/ontology/ /app/dataset/ontology/
COPY dataset/urdf/ /app/dataset/urdf/

EXPOSE 8000
CMD ["uvicorn", "shield.api.app:app", "--host", "0.0.0.0", "--port", "8000"]


# ---- Monitor: dependency install ----

FROM node:20-alpine AS monitor-deps
WORKDIR /app
RUN corepack enable && corepack prepare yarn@4.0.0 --activate
COPY monitor/package.json monitor/yarn.lock monitor/.yarnrc.yml ./
RUN yarn install --immutable


# ---- Monitor: build ----

FROM monitor-deps AS monitor-build
COPY monitor/src/ ./src/
COPY monitor/*.mjs monitor/*.ts monitor/tsconfig.json monitor/.eslintrc.json ./
# Next.js records API and WebSocket rewrites in the build output.
ARG NEXT_PUBLIC_API_URL
ENV NEXT_TELEMETRY_DISABLED=1
RUN yarn build


# ---- Monitor: production runner ----

FROM node:20-alpine AS monitor
WORKDIR /app
ENV NODE_ENV=production
ENV NEXT_TELEMETRY_DISABLED=1

RUN addgroup --system --gid 1001 nodejs && adduser --system --uid 1001 nextjs

COPY --from=monitor-build --chown=nextjs:nodejs /app/.next/standalone ./
COPY --from=monitor-build --chown=nextjs:nodejs /app/.next/static ./.next/static

USER nextjs
EXPOSE 3000
ENV PORT=3000
ENV HOSTNAME=0.0.0.0
CMD ["node", "server.js"]
