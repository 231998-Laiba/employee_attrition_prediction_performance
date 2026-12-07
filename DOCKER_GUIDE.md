# Docker Guide (Lab 13) — RetainIQ Employee Attrition Project

This project has **two parts**, and each part runs in its own **container**:

| Part | Technology | Folder | Image name | Container name | Port |
|------|-----------|--------|------------|----------------|------|
| Backend (API + ML model) | Flask + Python 3.12 | `backend/` | `retainiq-backend` | `retainiq-backend` | 5000 |
| Frontend (HR website) | Angular + Node 20 | `frontend/` | `retainiq-frontend` | `retainiq-frontend` | 4200 |

## Key words (easy explanation)

- **Dockerfile** = a recipe that says how to build the app.
- **Image** = the packed app built from the recipe (code + packages + Python/Node).
- **Container** = a running copy of an image.
- **Docker Compose** (`compose.yaml`) = starts both containers together with one command.
- **.dockerignore** = files Docker should skip (like `node_modules`, `venv`).

## Files added

```
ml_project/
├── backend/
│   ├── Dockerfile          <- recipe for the Flask API image
│   └── .dockerignore
├── frontend/
│   ├── Dockerfile          <- recipe for the Angular website image
│   ├── .dockerignore
│   └── proxy.docker.json   <- sends /api calls to the backend container
├── compose.yaml            <- runs both containers together
└── .github/workflows/docker-build.yml   <- GitHub Actions builds the images on every push
```

## How the two containers talk

```
Browser  --->  localhost:4200  (frontend container, Angular)
                     |
                     |  /api/...  (proxy inside the container)
                     v
               backend:5000   (backend container, Flask + ML model)
```

Compose puts both containers on one network, so the frontend can reach the backend
by its service name `backend`.

## Demo steps (run in PowerShell inside the `ml_project` folder)

1. Make sure **Docker Desktop** is open and running.
2. Build the images and start the containers:
   ```powershell
   docker compose up --build -d
   ```
3. Show the running containers (both should say **Up**):
   ```powershell
   docker compose ps
   ```
4. Show the images:
   ```powershell
   docker images retainiq-*
   ```
5. Test the backend: open http://localhost:5000/health → shows `"status": "ok"`.
6. Open the website: http://localhost:4200 → go to **Employee** risk check, choose the
   **API** engine (top right) and click **Predict**. The answer comes from the Flask container.
7. Show the logs (optional):
   ```powershell
   docker compose logs backend
   ```
8. Stop everything:
   ```powershell
   docker compose down
   ```

## GitHub Actions (CI)

`.github/workflows/docker-build.yml` runs on every push / pull request to `main`:
it checks out the code, runs `docker compose build`, starts the containers and
calls `/health` to confirm the API works. A green check means the images build
and the API starts. It does **not** deploy the app to a public server.

## Common problems

| Problem | Fix |
|---------|-----|
| `port is already allocated` | Something else uses 4200 or 5000. Stop it, or run `docker compose down`. |
| Website says "Cannot reach the Flask API" | Wait ~20 s for Angular to finish starting, then refresh. Check `docker compose ps`. |
| Docker command not found / daemon error | Open Docker Desktop and wait until it says "Engine running". |
