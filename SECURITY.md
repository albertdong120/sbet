# Security

## Reporting a problem

Please don't open a public issue for a vulnerability. Use **Security → Report a
vulnerability** on this repo's GitHub page, which opens a private report.

Only the latest version on `main` is supported.

## Run it locally only

The API has **no login, no rate limiting and no per-user data**. Anyone who can
reach it can read and delete the saved prediction history. `npm run dev` binds
both the API and the web app to `127.0.0.1`, so only your own machine can reach
them.

Don't put it on the public internet without adding authentication and rate
limiting, and updating the allowed origins in `api/main.py`.

## Model files

The API loads models from JSON, never from pickle. The training scripts do use
a pickle (`api/models/stack.pkl`) that they write themselves. It isn't in this
repo; don't load one from someone else, because opening a pickle can run code.
