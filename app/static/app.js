(function () {
  'use strict';

  /* ── Sample radio highlight ── */
  function highlightSample(selectedId) {
    document.querySelectorAll('.sample-item').forEach(el => {
      const radio = el.querySelector('.sample-radio');
      if (radio) el.classList.toggle('selected', radio.checked);
    });
  }
  window.highlightSample = highlightSample;

  document.querySelectorAll('.sample-radio').forEach(radio => {
    radio.addEventListener('change', () => highlightSample());
  });
  highlightSample();

  /* ── Generate button loading state ── */
  const genForm = document.getElementById('generate-form');
  const genBtn  = document.getElementById('genBtn');
  if (genForm && genBtn) {
    genForm.addEventListener('submit', (e) => {
      const anyChecked = document.querySelector('.sample-radio:checked');
      if (document.querySelector('.sample-radio') && !anyChecked) {
        e.preventDefault();
        alert('Select at least one handwriting sample.');
        return;
      }
      genBtn.disabled = true;
      genBtn.textContent = 'Generating… (this can take a minute)';
      genBtn.style.fontStyle = 'normal';
    });
  }

  /* ── Sample upload zone ── */
  function onSamplePick() {
    const file = document.getElementById('sampleFile');
    if (!file || !file.files[0]) return;
    const zone = document.getElementById('sampleZone');
    if (zone) {
      zone.classList.add('uploading');
      const lbl = document.getElementById('sampleLbl');
      const sub = document.getElementById('sampleSub');
      const ico = document.getElementById('sampleIcon');
      if (lbl) lbl.textContent = 'uploading…';
      if (sub) sub.style.display = 'none';
      if (ico) ico.className = 'ti ti-loader pulsing uz-icon';
    }
    document.getElementById('sampleUploadForm').submit();
  }
  window.onSamplePick = onSamplePick;

  /* ── Drag-and-drop helpers (shared) ── */
  function sfDragOver(e, zoneId) {
    e.preventDefault();
    const z = document.getElementById(zoneId);
    if (z) z.classList.add('drag-over');
  }
  function sfDragLeave(zoneId) {
    const z = document.getElementById(zoneId);
    if (z) z.classList.remove('drag-over');
  }
  function sfDrop(e, inputId, zoneId) {
    e.preventDefault();
    sfDragLeave(zoneId);
    const f = e.dataTransfer.files[0];
    if (!f) return;
    const input = document.getElementById(inputId);
    if (!input) return;
    Object.defineProperty(input, 'files', { value: e.dataTransfer.files, configurable: true });
    input.dispatchEvent(new Event('change'));
  }
  window.sfDragOver  = sfDragOver;
  window.sfDragLeave = sfDragLeave;
  window.sfDrop      = sfDrop;

  /* ── CSV / TXT import ── */
  function handleCSV() {
    const f = document.getElementById('csvFile');
    if (!f || !f.files[0]) return;
    const btn = document.getElementById('csvBtn');
    const reader = new FileReader();
    reader.onload = ev => {
      const lines = ev.target.result
        .split('\n')
        .map(l => l.trim())
        .filter(Boolean);
      const ta = document.getElementById('txtInput');
      if (ta) {
        ta.value = lines.join('\n');
        onTextChange();
      }
      if (btn) btn.classList.add('loaded');
      if (typeof showToast === 'function')
        showToast('loaded ' + lines.length + ' lines from file');
    };
    reader.readAsText(f.files[0]);
  }
  window.handleCSV = handleCSV;

  /* ── Line / char counter ── */
  function onTextChange() {
    const ta    = document.getElementById('txtInput');
    const meta  = document.getElementById('lineMeta');
    if (!ta || !meta) return;
    const txt   = ta.value;
    const lines = txt.split('\n').filter(l => l.trim()).length;
    const chars = txt.replace(/\n/g, '').length;
    meta.textContent = lines + ' line' + (lines !== 1 ? 's' : '') + ' · ' + chars + ' chars';
  }
  window.onTextChange = onTextChange;

  /* Run counter on page load if textarea has pre-filled content */
  onTextChange();
})();
