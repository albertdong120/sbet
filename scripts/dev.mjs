#!/usr/bin/env node
/**
 * One command to boot the whole stack.
 *   npm run dev
 *
 * - installs web deps if missing
 * - creates api/.venv and installs python deps if missing
 * - runs FastAPI (uvicorn) on API_PORT and Next.js on WEB_PORT
 * - streams both logs with a prefix, dies together on Ctrl-C
 */
import { spawn, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, rmSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const WEB = path.join(ROOT, "web");
const API = path.join(ROOT, "api");
const VENV = path.join(API, ".venv");

const WEB_PORT = process.env.WEB_PORT || "3717";
const API_PORT = process.env.API_PORT || "8717";

const C = {
  web: "\x1b[38;5;39m",
  api: "\x1b[38;5;208m",
  sys: "\x1b[38;5;245m",
  err: "\x1b[38;5;203m",
  off: "\x1b[0m",
};
const log = (tag, msg, color = C.sys) =>
  process.stdout.write(`${color}[${tag}]${C.off} ${msg}\n`);

if (process.argv.includes("--print-clean")) {
  log("sbet", "rm -rf web/node_modules web/.next api/.venv api/data/sbet.db");
  process.exit(0);
}

function run(cmd, args, opts = {}) {
  const r = spawnSync(cmd, args, { stdio: "inherit", ...opts });
  if (r.error || r.status !== 0) {
    log("sbet", `failed: ${cmd} ${args.join(" ")}`, C.err);
    process.exit(1);
  }
}

function findPython() {
  for (const c of ["python3", "python", "python3.13", "python3.12", "python3.11"]) {
    const r = spawnSync(c, ["-c", "import sys; sys.exit(sys.version_info < (3, 11))"], {
      encoding: "utf8",
    });
    if (r.status === 0) return c;
  }
  log("sbet", "no python 3.11+ found on PATH. install it and retry.", C.err);
  process.exit(1);
}

const isWin = process.platform === "win32";
const venvBin = (name) =>
  path.join(VENV, isWin ? "Scripts" : "bin", isWin ? `${name}.exe` : name);

// ---- setup -----------------------------------------------------------------
// Next.js ships a native SWC binary per platform. node_modules installed on one
// OS and opened on another can be missing the right one, so verify rather than
// assume the directory's existence means it works.
function webDepsUsable() {
  if (!existsSync(path.join(WEB, "node_modules", "next"))) return false;
  const r = spawnSync("node", ["-e", "require.resolve('next/package.json')"],
                      { cwd: WEB, encoding: "utf8" });
  return r.status === 0;
}

if (!webDepsUsable()) {
  log("sbet", "installing web dependencies (first run, takes a minute)...");
  run("npm", ["install"], { cwd: WEB });
}

// A venv counts as usable only if it can actually import what the API needs.
//
// Checking `pip --version` is NOT enough, and the failure it misses is nasty.
// A venv built on Linux and then opened on macOS still has a `bin/python`
// symlink pointing at /usr/bin/python3 -- which exists on macOS too. So the
// venv launches, pip reports a version, and then every import dies on Linux
// .so files (libxgboost.so, speedups.cpython-310-aarch64-linux-gnu.so). The
// same thing happens if the project folder is copied between machines, synced
// via Dropbox/iCloud, or restored from a backup.
//
// So: import the real dependencies. If that fails for any reason, throw the
// venv away and build a fresh one for THIS machine.
const REQUIRED_IMPORTS = "import fastapi, uvicorn, pydantic, numpy, pandas, xgboost";

function venvUsable() {
  if (!existsSync(venvBin("python"))) return false;
  const r = spawnSync(venvBin("python"), ["-c", REQUIRED_IMPORTS], { encoding: "utf8" });
  if (r.status === 0) return true;
  if (r.stderr && /Mach-O|not a valid Win32|wrong ELF|incompatible architecture|No module named/i.test(r.stderr)) {
    log("sbet", "existing api/.venv was built for a different platform.", C.err);
  }
  return false;
}

// Fallback for the rare machine where `python -m venv` cannot build (locked-down
// or network filesystems). We install into the user site instead and remember
// which interpreter to boot uvicorn with.
let API_PYTHON = null;

if (!venvUsable()) {
  if (existsSync(VENV)) {
    log("sbet", "rebuilding api/.venv for this machine (this is normal on a first run here) ...");
    try { rmSync(VENV, { recursive: true, force: true }); } catch {}
  }
  const py = findPython();
  log("sbet", "creating python venv at api/.venv ...");
  const made = spawnSync(py, ["-m", "venv", ".venv"], { cwd: API, stdio: "inherit" });

  if (made.status === 0 && venvUsable()) {
    log("sbet", "installing api dependencies ...");
    run(venvBin("python"), ["-m", "pip", "install", "--upgrade", "pip", "--quiet"], { cwd: API });
    run(venvBin("python"), ["-m", "pip", "install", "-r", "requirements.txt", "--quiet"], { cwd: API });
    API_PYTHON = venvBin("python");
  } else {
    log("sbet", "venv unavailable here - falling back to a user-level install.", C.err);
    try { rmSync(VENV, { recursive: true, force: true }); } catch {}
    const args = ["-m", "pip", "install", "--user", "--quiet", "-r", "requirements.txt"];
    let r = spawnSync(py, args, { cwd: API, stdio: "inherit" });
    if (r.status !== 0) {
      r = spawnSync(py, [...args, "--break-system-packages"], { cwd: API, stdio: "inherit" });
    }
    if (r.status !== 0) {
      log("sbet", "could not install python deps. run this yourself:", C.err);
      log("sbet", `  cd api && ${py} -m pip install -r requirements.txt`, C.err);
      process.exit(1);
    }
    API_PYTHON = py;
  }
} else {
  API_PYTHON = venvBin("python");
}

mkdirSync(path.join(API, "data"), { recursive: true });

if (process.argv.includes("--setup-only")) {
  log("sbet", "setup complete. run `npm run dev`.");
  process.exit(0);
}

// ---- boot ------------------------------------------------------------------
const children = [];
function start(tag, cmd, args, cwd, env, color) {
  const p = spawn(cmd, args, {
    cwd,
    env: { ...process.env, ...env },
    stdio: ["ignore", "pipe", "pipe"],
  });
  const pipe = (stream) => {
    let buf = "";
    stream.on("data", (d) => {
      buf += d.toString();
      const lines = buf.split("\n");
      buf = lines.pop() ?? "";
      for (const line of lines) {
        if (line.trim()) process.stdout.write(`${color}[${tag}]${C.off} ${line}\n`);
      }
    });
  };
  pipe(p.stdout);
  pipe(p.stderr);
  p.on("exit", (code) => {
    if (!shuttingDown) {
      log("sbet", `${tag} exited (${code}). shutting down.`, C.err);
      shutdown();
    }
  });
  children.push(p);
  return p;
}

let shuttingDown = false;
function shutdown() {
  if (shuttingDown) return;
  shuttingDown = true;
  for (const c of children) {
    try { c.kill("SIGTERM"); } catch {}
  }
  setTimeout(() => process.exit(0), 300);
}
process.on("SIGINT", shutdown);
process.on("SIGTERM", shutdown);

start(
  "api",
  API_PYTHON,
  // --reload-dir pipeline as well as api: the serving code imports infer.py,
  // duration_infer.py and ood_check.py from ../pipeline, and uvicorn watches
  // only its own cwd by default. Without this an edit to a pipeline module is
  // silently ignored -- the old module stays cached in the running process and
  // the API serves a stale response shape while the frontend hot-reloads to the
  // new one, which surfaces as an undefined-property crash in the browser.
  ["-m", "uvicorn", "main:app", "--reload",
   "--reload-dir", ".", "--reload-dir", path.join(ROOT, "pipeline"),
   "--host", "127.0.0.1", "--port", API_PORT],
  API,
  { SBET_DB: path.join(API, "data", "sbet.db") },
  C.api
);

start(
  "web",
  isWin ? "npm.cmd" : "npm",
  ["run", "dev", "--", "--hostname", "127.0.0.1", "--port", WEB_PORT],
  WEB,
  { NEXT_PUBLIC_API_BASE: `http://127.0.0.1:${API_PORT}`, API_BASE: `http://127.0.0.1:${API_PORT}` },
  C.web
);

setTimeout(() => {
  process.stdout.write(
    `\n${C.sys}  sbet is up${C.off}\n` +
    `  ${C.web}web${C.off}  http://localhost:${WEB_PORT}\n` +
    `  ${C.api}api${C.off}  http://localhost:${API_PORT}/docs\n\n`
  );
}, 2500);
