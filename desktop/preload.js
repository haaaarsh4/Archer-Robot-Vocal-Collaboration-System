const { contextBridge, ipcRenderer } = require('electron');

const STUDIO_SESSION_KEY = 'archer.access.v1';
const SESSION_HOURS = 12;

function keepStudioUnlocked() {
  const stamp = () => {
    const now = Date.now();
    try {
      localStorage.setItem(STUDIO_SESSION_KEY, JSON.stringify({
        exp: now + SESSION_HOURS * 60 * 60 * 1000,
        born: now,
      }));
    } catch {

    }
  };
  stamp();
  setInterval(stamp, 5 * 60 * 1000);
}

if (location.protocol === 'http:' &&
    (location.hostname === '127.0.0.1' || location.hostname === 'localhost')) {
  keepStudioUnlocked();
}

contextBridge.exposeInMainWorld('archerDesktop', {
  isDesktop: true,
  platform: process.platform,
  versions: {
    electron: process.versions.electron,
    chrome: process.versions.chrome,
  },
  onSplashStatus: (callback) => {
    ipcRenderer.on('splash-status', (_event, text) => callback(text));
  },
});
