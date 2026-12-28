// Only the Pages build replaces BUILD_VERSION with a Unix timestamp.
export function watchUpdates(snapshot, restore) {
  const current = Number(document.querySelector('meta[name="viewer-version"]')?.content);
  if (!current) return;

  const notice = document.getElementById('update');
  const key = 'viewer-update:' + location.pathname;
  try {
    const saved = sessionStorage.getItem(key);
    if (saved) {
      sessionStorage.removeItem(key);
      restore(JSON.parse(saved));
    }
  } catch { /* Storage unavailable or an incompatible snapshot. */ }

  let pending = false;
  async function check() {
    if (pending || !notice.hidden) return;
    pending = true;
    try {
      const response = await fetch('../version.json?t=' + Date.now(), {
        cache: 'no-store', signal: AbortSignal.timeout(15000)
      });
      if (!response.ok) return;
      const { version } = await response.json();
      // A stale CDN edge can still serve the previous manifest.
      if (typeof version === 'string' && /^\d+$/.test(version) && Number(version) > current) notice.hidden = false;
    } catch { /* Offline or mid-deploy. Retry on the next check. */ }
    finally { pending = false; }
  }
  notice.querySelector('button').onclick = () => {
    try {
      sessionStorage.setItem(key, JSON.stringify(snapshot()));
    } catch {
      notice.querySelector('span').textContent = 'Could not save this view';
      return;
    }
    location.reload();
  };
  setInterval(check, 60000);
  document.addEventListener('visibilitychange', () => { if (!document.hidden) check(); });
  check();
}
