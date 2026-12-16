import {execSync, spawn, type ChildProcess} from 'node:child_process';
import fs from 'node:fs';
import http from 'node:http';
import net from 'node:net';
import path from 'node:path';

const PORT = Number(process.env.PORT || 3000);
const STREAMLIT_HOST = '127.0.0.1';
const STREAMLIT_PORT = 8501;

const projectRoot = process.cwd();
const localVenvDir = path.join(projectRoot, '.venv');
const tmpVenvDir = '/tmp/roadcare-venv';
const activeVenvDir = fs.existsSync(path.join(localVenvDir, 'bin', 'streamlit')) ? localVenvDir : tmpVenvDir;
const venvStreamlit = path.join(activeVenvDir, 'bin', 'streamlit');
const venvPython = path.join(activeVenvDir, 'bin', 'python');
const venvReadyMarker = path.join(activeVenvDir, '.roadcare-ready');

let streamlitProc: ChildProcess | null = null;
let bootstrapStatus = 'initializing';
let streamlitReady = false;
let shuttingDown = false;
let bootstrapRetries = 0;

function isVenvReady(): boolean {
  return fs.existsSync(venvStreamlit) && fs.existsSync(venvPython) && fs.existsSync(venvReadyMarker);
}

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

function probeStreamlitHealth(): void {
  if (shuttingDown) return;
  const req = http.get(
    {
      hostname: STREAMLIT_HOST,
      port: STREAMLIT_PORT,
      path: '/_stcore/health',
      timeout: 1500,
    },
    (res) => {
      let body = '';
      res.on('data', (chunk: Buffer) => {
        body += chunk.toString('utf8');
      });
      res.on('end', () => {
        const healthy = res.statusCode === 200 && body.trim() === 'ok';
        if (healthy && !streamlitReady) {
          console.log('[RoadCare AI] Streamlit health check passed (200 ok).');
          bootstrapStatus = 'ready';
        }
        streamlitReady = healthy;
        setTimeout(probeStreamlitHealth, healthy ? 5000 : 1000);
      });
    },
  );
  req.on('timeout', () => {
    req.destroy();
  });
  req.on('error', () => {
    streamlitReady = false;
    setTimeout(probeStreamlitHealth, 1000);
  });
}

function startStreamlitProcess(): void {
  if (streamlitProc || shuttingDown) return;
  bootstrapStatus = 'starting_streamlit';
  streamlitReady = false;
  console.log('[RoadCare AI] Launching Streamlit on 127.0.0.1:8501...');

  const proc = spawn(
    venvStreamlit,
    [
      'run',
      'app.py',
      `--server.port=${STREAMLIT_PORT}`,
      `--server.address=${STREAMLIT_HOST}`,
      '--server.headless=true',
      '--server.enableCORS=false',
      '--server.enableXsrfProtection=false',
      '--server.enableWebsocketCompression=false',
    ],
    {
      cwd: projectRoot,
      env: {
        ...process.env,
        PYTHONPATH: path.join(projectRoot, 'src'),
        PYTHONUNBUFFERED: '1',
        YOLO_CONFIG_DIR: '/tmp/Ultralytics',
        OMP_NUM_THREADS: '2',
        MKL_NUM_THREADS: '2',
        TORCH_NUM_THREADS: '2',
      },
      stdio: 'inherit',
    },
  );

  streamlitProc = proc;

  proc.on('error', (err) => {
    console.error('[RoadCare AI] Failed to spawn Streamlit:', err.message);
    streamlitProc = null;
    streamlitReady = false;
    if (!shuttingDown) {
      setTimeout(startStreamlitProcess, 3000);
    }
  });

  proc.on('exit', (code, signal) => {
    console.error(`[RoadCare AI] Streamlit exited (code=${code ?? 'null'}, signal=${signal ?? 'null'})`);
    streamlitProc = null;
    streamlitReady = false;
    if (!shuttingDown) {
      setTimeout(startStreamlitProcess, 2000);
    }
  });
}

function bootstrapAndLaunch(): void {
  if (shuttingDown) return;

  if (isVenvReady()) {
    startStreamlitProcess();
    return;
  }

  // Backward-compatible check if an existing .venv has streamlit + working cv2 without marker
  if (fs.existsSync(venvStreamlit) && fs.existsSync(venvPython)) {
    try {
      execSync(`"${venvPython}" -c "import cv2, torch, ultralytics, streamlit"`, {stdio: 'ignore'});
      fs.writeFileSync(venvReadyMarker, new Date().toISOString());
      startStreamlitProcess();
      return;
    } catch {
      console.warn('[RoadCare AI] Existing venv incomplete; re-bootstrapping...');
    }
  }

  bootstrapStatus = 'installing_python_deps';
  console.log(`[RoadCare AI] Bootstrapping Python environment in ${activeVenvDir}...`);

  const uvPath = findUvBinary();
  const uvBin = uvPath ? `"${uvPath}"` : '"$HOME/.local/bin/uv"';
  const setupCmd =
    `rm -f "${venvReadyMarker}" && ` +
    `${uvBin} venv "${activeVenvDir}" --python 3.11 && ` +
    `${uvBin} pip install --no-cache --index-strategy unsafe-best-match --python "${venvPython}" -r requirements.txt && ` +
    `(${uvBin} pip uninstall --python "${venvPython}" opencv-python && ${uvBin} pip install --no-cache --reinstall --python "${venvPython}" opencv-python-headless==5.1.0.95 || true) && ` +
    `"${venvPython}" -c "import cv2, torch, ultralytics, streamlit" && ` +
    `date -u > "${venvReadyMarker}"`;
  const cmd = uvPath ? setupCmd : `curl -LsSf https://astral.sh/uv/install.sh | sh && ${setupCmd}`;

  const installer = spawn('/bin/bash', ['-lc', cmd], {
    cwd: projectRoot,
    env: process.env,
    stdio: 'inherit',
  });

  installer.on('error', (err) => {
    bootstrapStatus = `bootstrap_error: ${err.message}`;
    console.error('[RoadCare AI] Bootstrap error:', err.message);
    if (!shuttingDown && bootstrapRetries < 3) {
      bootstrapRetries += 1;
      setTimeout(bootstrapAndLaunch, 5000);
    }
  });

  installer.on('exit', (code) => {
    if (code === 0 && isVenvReady()) {
      bootstrapRetries = 0;
      startStreamlitProcess();
    } else {
      bootstrapStatus = `bootstrap_failed_code_${code ?? 'unknown'}`;
      console.error(`[RoadCare AI] Python bootstrap exited with code ${code ?? 'unknown'}`);
      if (!shuttingDown && bootstrapRetries < 3) {
        bootstrapRetries += 1;
        console.log(`[RoadCare AI] Retrying Python bootstrap (${bootstrapRetries}/3) in 5s...`);
        setTimeout(bootstrapAndLaunch, 5000);
      }
    }
  });
}

function shutdown(): void {
  shuttingDown = true;
  if (streamlitProc && !streamlitProc.killed) {
    streamlitProc.kill('SIGTERM');
  }
  process.exit(0);
}

process.on('SIGINT', shutdown);
process.on('SIGTERM', shutdown);

function sendBootstrappingResponse(req: http.IncomingMessage, res: http.ServerResponse): void {
  if (res.headersSent || res.writableEnded) return;
  const reqPath = req.url ?? '/';
  if (
    reqPath.startsWith('/_stcore/') ||
    reqPath.startsWith('/media/') ||
    reqPath.startsWith('/static/') ||
    reqPath.startsWith('/component/') ||
    reqPath.startsWith('/app/static/') ||
    reqPath === '/favicon.ico'
  ) {
    res.writeHead(503, {
      'Content-Type': 'application/json; charset=utf-8',
      'Cache-Control': 'no-store',
      'Retry-After': '2',
    });
    res.end(JSON.stringify({status: 'starting', detail: bootstrapStatus}));
    return;
  }

  res.writeHead(200, {
    'Content-Type': 'text/html; charset=utf-8',
    'Cache-Control': 'no-store',
  });
  res.end(
    `<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Starting RoadCare AI</title></head>` +
      `<body style="font-family:system-ui,-apple-system,sans-serif;background:#f8fafc;color:#0f172a;display:flex;align-items:center;justify-content:center;min-height:100vh;margin:0;">` +
      `<div style="max-width:440px;padding:2rem;background:#fff;border:1px solid #e2e8f0;border-radius:10px;box-shadow:0 4px 16px rgba(15,23,42,0.06);">` +
      `<h2 style="margin:0 0 0.5rem 0;font-size:1.25rem;">Starting RoadCare AI Dashboard</h2>` +
      `<p style="margin:0 0 0.75rem 0;color:#475569;font-size:0.95rem;">Preparing Python inference runtime and launching Streamlit.</p>` +
      `<p style="margin:0;font-size:0.85rem;color:#64748b;">Status: <code id="status">${bootstrapStatus}</code></p>` +
      `</div>` +
      `<script>(function poll(){fetch('/_stcore/health',{cache:'no-store'}).then(function(r){if(r.ok)window.location.replace(window.location.href);else setTimeout(poll,1500);}).catch(function(){setTimeout(poll,1500);});})();</script>` +
      `</body></html>`,
  );
}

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
  req.on('error', () => {
    if (!res.writableEnded) res.destroy();
  });
  res.on('error', () => {
    // Ignore client write errors on aborted connections
  });

  if (!streamlitReady) {
    sendBootstrappingResponse(req, res);
    return;
  }

  const proxyReq = http.request(
    {
      hostname: STREAMLIT_HOST,
      port: STREAMLIT_PORT,
      path: req.url ?? '/',
      method: req.method,
      headers: buildForwardHeaders(req.headers),
    },
    (proxyRes) => {
      proxyRes.on('error', () => {
        if (!res.writableEnded) res.destroy();
      });
      if (!res.headersSent) {
        res.writeHead(proxyRes.statusCode ?? 502, proxyRes.headers);
      }
      proxyRes.pipe(res, {end: true});
    },
  );

  res.on('close', () => {
    if (!res.writableEnded) {
      proxyReq.destroy();
    }
  });

  proxyReq.on('error', () => {
    streamlitReady = false;
    sendBootstrappingResponse(req, res);
  });

  req.pipe(proxyReq, {end: true});
});

server.on('upgrade', (req, clientSocket, head) => {
  if (!streamlitReady) {
    clientSocket.write('HTTP/1.1 503 Service Unavailable\r\nRetry-After: 2\r\nConnection: close\r\n\r\n');
    clientSocket.destroy();
    return;
  }

  let connected = false;
  const targetSocket = net.connect(STREAMLIT_PORT, STREAMLIT_HOST, () => {
    connected = true;
    targetSocket.setNoDelay(true);
    targetSocket.setKeepAlive(true, 15000);
    if ('setNoDelay' in clientSocket && typeof clientSocket.setNoDelay === 'function') {
      clientSocket.setNoDelay(true);
    }
    if ('setKeepAlive' in clientSocket && typeof clientSocket.setKeepAlive === 'function') {
      clientSocket.setKeepAlive(true, 15000);
    }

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

  targetSocket.on('error', () => {
    if (!connected && !clientSocket.destroyed) {
      streamlitReady = false;
      clientSocket.write('HTTP/1.1 503 Service Unavailable\r\nRetry-After: 2\r\nConnection: close\r\n\r\n');
    }
    clientSocket.destroy();
  });

  clientSocket.on('error', () => {
    targetSocket.destroy();
  });

  targetSocket.on('close', () => {
    if (!clientSocket.destroyed) clientSocket.destroy();
  });

  clientSocket.on('close', () => {
    if (!targetSocket.destroyed) targetSocket.destroy();
  });
});

server.listen(PORT, '0.0.0.0', () => {
  console.log(`RoadCare AI preview proxy listening on http://0.0.0.0:${PORT} -> Streamlit :${STREAMLIT_PORT}`);
  probeStreamlitHealth();
  bootstrapAndLaunch();
});
