import {execSync, spawn, type ChildProcess} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import path from 'node:path';

const PORT = 3000;
const STREAMLIT_HOST = '127.0.0.1';
const STREAMLIT_PORT = 8501;

const projectRoot = process.cwd();
const localVenvDir = path.join(projectRoot, '.venv');
const tmpVenvDir = '/tmp/roadcare-venv';
const activeVenvDir = fs.existsSync(path.join(localVenvDir, 'bin', 'streamlit')) ? localVenvDir : tmpVenvDir;
const venvStreamlit = path.join(activeVenvDir, 'bin', 'streamlit');
const venvPython = path.join(activeVenvDir, 'bin', 'python');

let streamlitProc: ChildProcess | null = null;
let bootstrapStatus = 'initializing';

function findUvBinary(): string | null {
  const candidates = [
    path.join(process.env.HOME ?? '/root', '.local', 'bin', 'uv'),
    '/root/.local/bin/uv',
    '/usr/local/bin/uv',
  ];
  for (const c of candidates) {
    if (fs.existsSync(c)) return c;
  }
  try {
    return execSync('which uv', {encoding: 'utf8'}).trim() || null;
  } catch {
    return null;
  }
}

function startStreamlitProcess(): void {
  if (streamlitProc) return;
  bootstrapStatus = 'starting_streamlit';
  console.log('[RoadCare AI] Launching Streamlit on 127.0.0.1:8501...');

  const proc = spawn(
    venvStreamlit,
    [
      'run',
      'app.py',
      `--server.port=${STREAMLIT_PORT}`,
      `--server.address=${STREAMLIT_HOST}`,
      '--server.headless=true',
    ],
    {
      cwd: projectRoot,
      env: {
        ...process.env,
        PYTHONPATH: path.join(projectRoot, 'src'),
        PYTHONUNBUFFERED: '1',
        YOLO_CONFIG_DIR: '/tmp/Ultralytics',
      },
      stdio: 'inherit',
    },
  );

  streamlitProc = proc;

  proc.on('error', (err) => {
    console.error('[RoadCare AI] Failed to spawn Streamlit:', err.message);
    streamlitProc = null;
  });

  proc.on('exit', (code) => {
    console.error(`[RoadCare AI] Streamlit exited with code ${code ?? 'unknown'}`);
    streamlitProc = null;
  });
}

function bootstrapAndLaunch(): void {
  if (fs.existsSync(venvStreamlit)) {
    startStreamlitProcess();
    return;
  }

  bootstrapStatus = 'installing_python_deps';
  console.log(`[RoadCare AI] Bootstrapping Python environment in ${activeVenvDir}...`);

  const uvPath = findUvBinary();
  const uvBin = uvPath ? `"${uvPath}"` : '"$HOME/.local/bin/uv"';
  const setupCmd =
    `${uvBin} venv "${activeVenvDir}" --python 3.11 && ` +
    `${uvBin} pip install --no-cache --index-strategy unsafe-best-match --python "${venvPython}" -r requirements.txt && ` +
    `(${uvBin} pip uninstall --python "${venvPython}" opencv-python && ${uvBin} pip install --no-cache --reinstall --python "${venvPython}" opencv-python-headless==5.1.0.95 || true)`;
  const cmd = uvPath ? setupCmd : `curl -LsSf https://astral.sh/uv/install.sh | sh && ${setupCmd}`;

  const installer = spawn('/bin/bash', ['-lc', cmd], {
    cwd: projectRoot,
    env: process.env,
    stdio: 'inherit',
  });

  installer.on('error', (err) => {
    bootstrapStatus = `bootstrap_error: ${err.message}`;
    console.error('[RoadCare AI] Bootstrap error:', err.message);
  });

  installer.on('exit', (code) => {
    if (code === 0 && fs.existsSync(venvStreamlit)) {
      startStreamlitProcess();
    } else {
      bootstrapStatus = `bootstrap_failed_code_${code ?? 'unknown'}`;
      console.error(`[RoadCare AI] Python bootstrap exited with code ${code ?? 'unknown'}`);
    }
  });
}

function shutdown() {
  if (streamlitProc && !streamlitProc.killed) {
    streamlitProc.kill('SIGTERM');
  }
  process.exit(0);
}

process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);

function buildForwardHeaders(rawHeaders: http.IncomingHttpHeaders): http.OutgoingHttpHeaders {
  const headers: http.OutgoingHttpHeaders = {};
  for (const [k, v] of Object.entries(rawHeaders)) {
    const lower = k.toLowerCase();
    if (lower === 'connection' || lower === 'upgrade' || lower === 'keep-alive') {
      continue;
    }
    if (v !== undefined) {
      headers[k] = v;
    }
  }
  headers.host = `${STREAMLIT_HOST}:${STREAMLIT_PORT}`;
  return headers;
}

const server = http.createServer((req, res) => {
  const proxyReq = http.request(
    {
      hostname: STREAMLIT_HOST,
      port: STREAMLIT_PORT,
      path: req.url ?? '/',
      method: req.method,
      headers: buildForwardHeaders(req.headers),
    },
    (proxyRes) => {
      res.writeHead(proxyRes.statusCode ?? 502, proxyRes.headers);
      proxyRes.pipe(res, {end: true});
    },
  );

  proxyReq.on('error', () => {
    if (res.headersSent) return;
    res.writeHead(503, {'Content-Type': 'text/html; charset=utf-8', 'Retry-After': '2'});
    res.end(
      `<!doctype html><html><head><meta http-equiv="refresh" content="2"><title>Starting RoadCare AI</title></head>` +
        `<body style="font-family:sans-serif;padding:2rem;color:#0f172a;">` +
        `<h2>Starting RoadCare AI Dashboard...</h2>` +
        `<p>Status: <code>${bootstrapStatus}</code>. This page refreshes automatically.</p></body></html>`,
    );
  });

  req.pipe(proxyReq, {end: true});
});

server.on('upgrade', (req, clientSocket, head) => {
  const targetSocket = net.connect(STREAMLIT_PORT, STREAMLIT_HOST, () => {
    const headerLines = [`${req.method ?? 'GET'} ${req.url ?? '/'} HTTP/${req.httpVersion}`];
    for (let i = 0; i < req.rawHeaders.length; i += 2) {
      const name = req.rawHeaders[i];
      const val = req.rawHeaders[i + 1];
      if (name.toLowerCase() === 'host') {
        headerLines.push(`Host: ${STREAMLIT_HOST}:${STREAMLIT_PORT}`);
      } else {
        headerLines.push(`${name}: ${val}`);
      }
    }
    targetSocket.write(`${headerLines.join('\r\n')}\r\n\r\n`);
    if (head && head.length > 0) {
      targetSocket.write(head);
    }
    targetSocket.pipe(clientSocket);
    clientSocket.pipe(targetSocket);
  });

  targetSocket.on('error', () => clientSocket.destroy());
  clientSocket.on('error', () => targetSocket.destroy());
});

server.listen(PORT, '0.0.0.0', () => {
  console.log(`RoadCare AI preview proxy listening on http://0.0.0.0:${PORT} -> Streamlit :${STREAMLIT_PORT}`);
  bootstrapAndLaunch();
});
