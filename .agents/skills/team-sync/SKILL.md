---
name: team-sync
description: Coordinate work across 3 Antigravity IDE laptops (Member 1 Coordinator, Member 2 Search & Geo, Member 3 Backend API) using GitHub MCP Issues/PRs, git fetch/show, and handoffs/*.md.
---

# TS_sat Multi-Laptop Team Coordination (`team-sync`)

Use this skill on any of the three laptops to read teammate updates, publish your own progress, and resolve integration mismatches on `nlskarthik007/TS_sat`.

## 1. GitHub MCP Communication Protocol

If the `github` MCP server is connected (`~/.gemini/config/mcp_config.json`):
1. **Use one dedicated GitHub Issue as the live team message board** (e.g., Issue titled `"TS_sat Integration Coordination Board"`).
2. **Member 1 (Coordinator)** posts a summary comment tagging `@member2` and `@member3` whenever ML contracts, weights, or integration test findings change, and checks open PRs (`feat/oscd-sentinel2`, `feat/search-geo`, `feat/backend-api`).
3. **Member 2 & Member 3** read the latest comments on the coordination issue via GitHub MCP, inspect teammate branches, execute their assigned fixes, and reply with test results + branch/commit SHA.

## 2. Repository Sync Loop (Run Before & After Each Milestone)

### Step A: Fetch & Read Without Switching Branches
```bash
git fetch --all --prune
git show origin/main:handoffs/coordinator_status.md
git show origin/feat/oscd-sentinel2:handoffs/member1.md
git show origin/feat/search-geo:handoffs/member2.md
```

### Step B: Do Your Work Within Your Owned Scope
- **Member 1 (`feat/oscd-sentinel2`):** `ml/model.py`, `ml/train_cd.py`, `ml/train_scd.py`, `ml/infer_cd.py`, `ml/tests/`
- **Member 2 (`feat/search-geo`):** `ml/search_index.py`, `backend/app/services/`, `tests/`
- **Member 3 (`main` / `feat/backend-api`):** `backend/app/main.py`, `backend/app/schemas.py`, `backend/tests/`

### Step C: Verify, Update Your Handoff File, and Push
1. Run your test suite (`ml/tests`, `tests`, or `backend/tests`).
2. Update **only your own** file (`handoffs/member1.md`, `handoffs/member2.md`, or `handoffs/member3.md`; Member 1 also updates `handoffs/coordinator_status.md`).
3. Commit and push to your branch, then post a short comment on the GitHub Coordination Issue via the `github` MCP server.

## 3. Ready-to-Use Prompts Per Laptop

- **Laptop 1 (Member 1 Coordinator):**
  > "Use the `team-sync` skill. Fetch all branches, read `handoffs/member2.md`, `handoffs/member3.md`, and open GitHub Issues/PRs via the `github` MCP server. Check integration status across `ml/`, `geo_ops.py`, `search_index.py`, and `backend/app/main.py`, update `handoffs/coordinator_status.md`, and post clear next action items for Member 2 and Member 3 on the GitHub coordination issue."
- **Laptop 2 (Member 2 Search & Geo):**
  > "Use the `team-sync` skill. Check the GitHub coordination issue via `github` MCP and `handoffs/coordinator_status.md` + `handoffs/member2.md`. Complete Member 1's assigned items for `geo_ops.py` / `search_index.py`, run `tests/`, update `handoffs/member2.md`, push `feat/search-geo`, and reply on the GitHub issue."
- **Laptop 3 (Member 3 Backend API):**
  > "Use the `team-sync` skill. Check the GitHub coordination issue via `github` MCP and `handoffs/coordinator_status.md` + `handoffs/member3.md`. Fix the `compute_registration_error` mocks in `backend/tests/test_api.py`, align `FAISS_INDEX_PATH` if needed, verify with `siamese_unet.pth`, update `handoffs/member3.md`, push, and reply on the GitHub issue."
