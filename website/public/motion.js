/** Apply the saved palette before paint and keep system colors when storage is blocked. */
try {
  const saved = localStorage.getItem('theme');
  if (saved === 'light' || saved === 'dark') document.documentElement.dataset.theme = saved;
} catch {
  // CSS retains the system palette.
}
document.documentElement.dataset.controls = 'ready';
