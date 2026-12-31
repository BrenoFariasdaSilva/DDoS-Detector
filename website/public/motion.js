/** Respect the operating system before paint and fall back safely if storage is unavailable. */
try {
  if (localStorage.getItem('reduce') === 'yes') document.documentElement.dataset.reduce = 'yes';
} catch {
  document.documentElement.dataset.reduce = 'yes';
}

try {
  const saved = localStorage.getItem('theme');
  if (saved === 'light' || saved === 'dark') document.documentElement.dataset.theme = saved;
} catch {
  // CSS retains the system palette.
}
document.documentElement.dataset.controls = 'ready';
