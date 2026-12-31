/** Offer a clipboard shortcut for each static command without interpreting the text. */
const pt = document.documentElement.lang === 'pt-BR';

/** Copy exactly the displayed block or select it for manual copying on permission failure. */
async function copy(event) {
  const block = event.currentTarget.closest('.command');
  const code = block.querySelector('code');
  const status = block.querySelector('small');
  try {
    await navigator.clipboard.writeText(code.textContent);
    status.textContent = pt ? 'Copiado.' : 'Copied.';
  } catch {
    code.parentElement.focus();
    const selection = window.getSelection();
    if (selection) selection.selectAllChildren(code);
    status.textContent = pt ? 'Copie o texto manualmente.' : 'Copy the text manually.';
  }
}

for (const button of document.querySelectorAll('.command button')) {
  button.addEventListener('click', copy);
  button.hidden = false;
}
