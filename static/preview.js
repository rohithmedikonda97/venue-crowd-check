const form = document.querySelector(".ask");
const input = document.querySelector("#photo");
const drop = document.querySelector(".drop");
const preview = drop.querySelector("img");
const text = drop.querySelector(".drop-text");
const button = form.querySelector("button");
const wait = form.querySelector(".wait");
const title = text.querySelector("strong");

input.addEventListener("change", () => {
  const file = input.files[0];
  if (preview.src) URL.revokeObjectURL(preview.src);
  preview.hidden = true;
  drop.classList.remove("chosen");
  title.textContent = file ? file.name : "Choose a photo";
  if (!file) return;
  preview.onload = () => { preview.hidden = false; drop.classList.add("chosen"); };
  preview.src = URL.createObjectURL(file);
});

drop.addEventListener("dragover", (event) => event.preventDefault());
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  if (!event.dataTransfer.files.length) return;
  input.files = event.dataTransfer.files;
  input.dispatchEvent(new Event("change"));
});

form.addEventListener("submit", () => { button.disabled = true; wait.hidden = false; });
// The Back button can show the old page again, so turn the button back on
window.addEventListener("pageshow", () => { button.disabled = false; wait.hidden = true; });
