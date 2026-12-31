/** Respect the operating system before paint and fall back safely if storage is unavailable. */
try {
  if (localStorage.getItem('reduce') === 'yes') document.documentElement.dataset.reduce = 'yes';
} catch {
  document.documentElement.dataset.reduce = 'yes';
}
