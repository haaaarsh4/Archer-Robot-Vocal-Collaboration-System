const { app, BrowserWindow, Menu, dialog, session, shell } = require('electron');
const { spawn } = require('node:child_process');
const net = require('node:net');
const fs = require('node:fs');
const os = require('node:os');
const path = require('node:path');

const LOG_PATH = path.join(os.tmpdir(), 'archer-robot-desktop.log');
function logLine(message) {
  const line = `${new Date().toISOString()} ${message}\n`;
  try {
    fs.appendFileSync(LOG_PATH, line);
  } catch {

  }
  console.log(message);
}

const IS_PACKAGED = app.isPackaged;
const APP_ROOT = IS_PACKAGED
  ? path.join(process.resourcesPath, 'app-tree')
  : path.resolve(__dirname, '..');

const RUNTIME_PYTHON = IS_PACKAGED
  ? path.join(APP_ROOT, 'runtime', 'python', process.platform === 'win32' ? 'python.exe' : 'bin/python3')
  : null;

if (process.platform === 'linux' && process.env.APPIMAGE) {
  app.commandLine.appendSwitch('no-sandbox');
}

const BACKEND_PORT_CANDIDATES = [8010, 8011, 8012, 8013, 8014, 8015, 8020, 8030];
const SIDECAR_PORT = 8801;

let mainWindow = null;
let splashWindow = null;
let backend = null;
let sidecar = null;
let backendPort = null;
let quitting = false;
const backendLog = [];
const sidecarLog = [];

function rememberLog(buffer, chunk) {
  buffer.push(chunk.toString());

  while (buffer.length > 400) buffer.shift();
}

function portIsFree(port) {
  return new Promise((resolve) => {
    const probe = net.createServer();
    probe.once('error', () => resolve(false));
    probe.once('listening', () => probe.close(() => resolve(true)));
    probe.listen(port, '127.0.0.1');
  });
}

async function pickPort() {
  for (const port of BACKEND_PORT_CANDIDATES) {
    if (await portIsFree(port)) return port;
  }

  return await new Promise((resolve, reject) => {
    const probe = net.createServer();
    probe.once('error', reject);
    probe.listen(0, '127.0.0.1', () => {
      const { port } = probe.address();
      probe.close(() => resolve(port));
    });
  });
}

function pythonFor() {
  if (!IS_PACKAGED) {
    return path.join(APP_ROOT, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python');
  }
  return RUNTIME_PYTHON;
}

function existingPython() {
  const candidate = pythonFor();
  if (candidate && fs.existsSync(candidate)) return candidate;
  return null;
}

function startSidecar() {
  const python = existingPython();
  const script = path.join(APP_ROOT, 'neural_env', 'rvc_server.py');
  if (!python || !fs.existsSync(script)) {

    return;
  }
  sidecar = spawn(python, [script], {
    cwd: APP_ROOT,
    env: {
      ...process.env,
      ARCHER_ROBOT_CONFIG: path.join(APP_ROOT, 'config', 'config.yaml'),

      RVC_SIDECAR_PORT: String(SIDECAR_PORT),
      PYTHONUNBUFFERED: '1',
    },
    stdio: ['ignore', 'pipe', 'pipe'],

    detached: process.platform !== 'win32',
  });
  sidecar.stdout.on('data', (c) => rememberLog(sidecarLog, c));
  sidecar.stderr.on('data', (c) => rememberLog(sidecarLog, c));
  sidecar.on('error', (error) => {
    logLine(`[sidecar] could not start: ${error && error.stack || error}`);
  });
  logLine(`[sidecar] started pid=${sidecar.pid} python=${python}`);
  sidecar.on('exit', (code) => {
    rememberLog(sidecarLog, `\n[neural sidecar exited with code ${code}]\n`);
    sidecar = null;
  });
}

function startBackend(port) {
  const python = existingPython();
  const script = path.join(APP_ROOT, 'server.py');
  if (!python) {
    throw new Error(
      `The bundled Python runtime is missing (looked for ${pythonFor()}). ` +
      'Run `npm run stage` before packaging, or use `npm run start:dev`.'
    );
  }
  backend = spawn(python, [script], {
    cwd: APP_ROOT,
    env: {
      ...process.env,
      PORT: String(port),
      HOST: '127.0.0.1',

      ARCHER_HOME: APP_ROOT,
      ARCHER_DESKTOP: '1',
      PYTHONUNBUFFERED: '1',
    },
    stdio: ['ignore', 'pipe', 'pipe'],
    detached: process.platform !== 'win32',
  });
  backend.stdout.on('data', (c) => rememberLog(backendLog, c));
  backend.stderr.on('data', (c) => rememberLog(backendLog, c));
  backend.on('error', (error) => {
    logLine(`[backend] could not start: ${error && error.stack || error}`);
  });
  logLine(`[backend] started pid=${backend.pid} python=${python} cwd=${APP_ROOT}`);
  backend.on('exit', (code) => {
    rememberLog(backendLog, `\n[backend exited with code ${code}]\n`);

    logLine(`[backend] exited with code ${code}. Last output:\n${backendLog.slice(-25).join('')}`);
    backend = null;
    if (!quitting) {
      showFatal(
        'The studio backend stopped.',
        `Exit code ${code}. The last lines it wrote are below.\n\n${backendLog.slice(-30).join('')}`
      );
    }
  });
}

async function waitForBackend(port, timeoutMs = 300000) {
  const started = Date.now();

  const url = `http://127.0.0.1:${port}/api/transcribe/health`;
  while (Date.now() - started < timeoutMs) {
    if (quitting) return false;
    try {
      const response = await fetch(url, { signal: AbortSignal.timeout(3000) });
      if (response.ok) return true;
    } catch {

    }
    await new Promise((r) => setTimeout(r, 700));
  }
  return false;
}

function createSplash() {
  splashWindow = new BrowserWindow({
    width: 720,
    height: 460,
    frame: false,
    resizable: false,
    show: true,

    backgroundColor: '#e7e5df',
    webPreferences: { contextIsolation: true, nodeIntegration: false },
  });
  splashWindow.loadFile(path.join(__dirname, 'splash.html'));
  splashWindow.on('closed', () => {
    splashWindow = null;
  });
}

function splashStatus(text) {
  if (splashWindow && !splashWindow.isDestroyed()) {
    splashWindow.webContents.send('splash-status', text);
  }
}

function createMainWindow(port) {
  mainWindow = new BrowserWindow({
    width: 1440,
    height: 960,
    minWidth: 900,
    minHeight: 640,
    show: false,
    backgroundColor: '#e7e5df',
    title: 'Archer Robot',
    icon: path.join(__dirname, 'build', 'icon.png'),
    webPreferences: {
      contextIsolation: true,
      nodeIntegration: false,
      preload: path.join(__dirname, 'preload.js'),

      backgroundThrottling: false,
    },
  });

  const allowed = new Set(['media', 'clipboard-sanitized-write']);
  session.defaultSession.setPermissionRequestHandler((contents, permission, callback) => {
    callback(allowed.has(permission));
  });

  mainWindow.webContents.setWindowOpenHandler(({ url }) => {

    if (url.startsWith('http://127.0.0.1:') || url.startsWith('http://localhost:')) {
      return { action: 'allow' };
    }
    shell.openExternal(url);
    return { action: 'deny' };
  });

  mainWindow.once('ready-to-show', () => {
    if (splashWindow && !splashWindow.isDestroyed()) splashWindow.destroy();
    mainWindow.show();
  });

  mainWindow.loadURL(`http://127.0.0.1:${port}/`);

  if (process.env.ARCHER_SCREENSHOT) {
    mainWindow.webContents.once('did-finish-load', async () => {
      const delay = Number(process.env.ARCHER_SCREENSHOT_DELAY || 4000);
      await new Promise((r) => setTimeout(r, delay));
      try {
        const image = await mainWindow.webContents.capturePage();
        fs.writeFileSync(process.env.ARCHER_SCREENSHOT, image.toPNG());
        console.log(`[screenshot] wrote ${process.env.ARCHER_SCREENSHOT}`);
      } catch (error) {
        console.error('[screenshot] failed', error);
      }
      app.quit();
    });
  }

  mainWindow.on('closed', () => {
    mainWindow = null;
  });
}

function showFatal(title, detail) {
  if (splashWindow && !splashWindow.isDestroyed()) splashWindow.destroy();
  dialog.showErrorBox(title, detail);
  if (mainWindow && !mainWindow.isDestroyed()) mainWindow.destroy();
}

function buildMenu() {
  const isMac = process.platform === 'darwin';
  const template = [
    ...(isMac ? [{ role: 'appMenu' }] : []),
    {
      label: 'Studio',
      submenu: [
        {
          label: 'Open in browser',
          accelerator: 'CmdOrCtrl+Shift+B',
          click: () => {
            if (backendPort) shell.openExternal(`http://127.0.0.1:${backendPort}/`);
          },
        },
        {
          label: 'Copy local address',
          click: () => {
            if (backendPort) require('electron').clipboard.writeText(`http://127.0.0.1:${backendPort}/`);
          },
        },
        { type: 'separator' },
        { role: 'reload' },
        { role: 'forceReload' },
        { role: 'toggleDevTools' },
        { type: 'separator' },
        isMac ? { role: 'close' } : { role: 'quit' },
      ],
    },
    { role: 'editMenu' },
    { role: 'viewMenu' },
    { role: 'windowMenu' },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(template));
}

function pidExists(pid) {
  try {
    process.kill(pid, 0);
    return true;
  } catch {
    return false;
  }
}

function signalGroup(pid, signal) {
  try {

    process.kill(-pid, signal);
  } catch {
    try {
      process.kill(pid, signal);
    } catch {

    }
  }
}

function stopChildren() {
  const stopping = [];
  for (const child of [backend, sidecar]) {
    if (!child || child.killed || !child.pid) continue;
    stopping.push(child.pid);
    try {
      if (process.platform === 'win32') {

        spawn('taskkill', ['/pid', String(child.pid), '/f', '/t']);
      } else {
        signalGroup(child.pid, 'SIGTERM');
      }
    } catch {

    }
  }
  backend = null;
  sidecar = null;
  return stopping;
}

function waitForExit(pids, timeoutMs) {
  return new Promise((resolve) => {
    const started = Date.now();
    const alive = () => pids.filter(pidExists);
    const tick = () => {
      if (alive().length === 0 || Date.now() - started >= timeoutMs) {
        resolve(alive());
        return;
      }
      setTimeout(tick, 200);
    };
    tick();
  });
}

let closing = false;

async function closeChildrenAndQuit() {
  if (closing) return;
  closing = true;
  quitting = true;
  const pids = stopChildren();
  if (pids.length === 0) {
    app.exit(0);
    return;
  }
  logLine(`[quit] asked ${pids.join(', ')} to stop`);
  const stubborn = await waitForExit(pids, 4000);
  if (stubborn.length > 0) {
    logLine(`[quit] still running after 4s, killing: ${stubborn.join(', ')}`);
    for (const pid of stubborn) signalGroup(pid, 'SIGKILL');
    await waitForExit(stubborn, 2000);
  }
  logLine(`[quit] children stopped: ${pids.map((pid) => `${pid}=${pidExists(pid) ? 1 : 0}`).join(' ')}`);
  app.exit(0);
}

async function boot() {
  logLine(`[boot] packaged=${IS_PACKAGED} appRoot=${APP_ROOT} log=${LOG_PATH}`);
  createSplash();
  buildMenu();
  splashStatus('Starting the neural voice engine…');
  startSidecar();

  backendPort = await pickPort();
  logLine(`[boot] backend port ${backendPort}`);
  splashStatus('Starting the studio…');
  try {
    startBackend(backendPort);
  } catch (error) {
    logLine(`[boot] backend spawn failed: ${error && error.stack || error}`);
    showFatal('Archer Robot could not start.', String(error.message || error));
    return;
  }

  splashStatus('Loading models. The first start takes a minute…');
  const ready = await waitForBackend(backendPort);
  if (quitting) return;
  if (!ready) {
    showFatal(
      'The studio did not finish loading.',
      `No answer from http://127.0.0.1:${backendPort}/api/transcribe/health after five minutes.\n\n` +
      `Last backend output:\n${backendLog.slice(-40).join('')}`
    );
    return;
  }
  splashStatus('Ready.');
  createMainWindow(backendPort);
}

if (!app.requestSingleInstanceLock()) {
  app.quit();
} else {
  app.on('second-instance', () => {
    if (mainWindow) {
      if (mainWindow.isMinimized()) mainWindow.restore();
      mainWindow.focus();
    }
  });

  app.whenReady().then(boot);

  app.on('activate', () => {
    if (BrowserWindow.getAllWindows().length === 0) boot();
  });

  app.on('window-all-closed', () => {

    app.quit();
  });

  app.on('before-quit', (event) => {
    if (closing) return;
    event.preventDefault();
    closeChildrenAndQuit();
  });

  for (const signal of ['SIGINT', 'SIGTERM', 'SIGHUP']) {
    process.on(signal, () => {
      closeChildrenAndQuit();
    });
  }

  process.on('exit', () => {
    for (const pid of stopChildren()) signalGroup(pid, 'SIGKILL');
  });
}
