// Dashboard interactions: sample selection highlight + generate loading state.
(function () {
  const form = document.getElementById("generate-form");
  const btn = document.getElementById("generate-btn");

  function highlightSelected() {
    document.querySelectorAll(".sample-radio").forEach((radio) => {
      const card = radio.closest("div");
      if (!card) return;
      card.classList.toggle("ring-2", radio.checked);
      card.classList.toggle("ring-neutral-900", radio.checked);
    });
  }

  document.querySelectorAll(".sample-radio").forEach((radio) => {
    radio.addEventListener("change", highlightSelected);
  });
  highlightSelected();

  if (form && btn) {
    form.addEventListener("submit", () => {
      btn.disabled = true;
      btn.textContent = "Generating… (this can take a minute)";
    });
  }
})();
