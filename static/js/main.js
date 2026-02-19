// Human Stress Level Detection — main.js

function updateRange(el, displayId) {
  const v = parseFloat(el.value);
  const display = document.getElementById(displayId);
  if(display) display.textContent = v.toFixed(1);
  const pct = (v - parseFloat(el.min)) / (parseFloat(el.max) - parseFloat(el.min)) * 100;
  el.style.background = `linear-gradient(90deg, var(--accent) ${pct}%, rgba(255,255,255,.07) ${pct}%)`;
}

// Init all range inputs on page load
document.addEventListener('DOMContentLoaded', () => {
  document.querySelectorAll('input[type=range]').forEach(el => {
    const pct = (parseFloat(el.value) - parseFloat(el.min)) / (parseFloat(el.max) - parseFloat(el.min)) * 100;
    el.style.background = `linear-gradient(90deg, var(--accent) ${pct}%, rgba(255,255,255,.07) ${pct}%)`;
  });
});
