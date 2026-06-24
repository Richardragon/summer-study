document.addEventListener("DOMContentLoaded", () => {
  const checkboxes = [...document.querySelectorAll('input[name="image_ids"]')];
  const count = document.querySelector("#selected-count");

  const updateCount = () => {
    if (count) count.textContent = String(checkboxes.filter((item) => item.checked).length);
  };

  checkboxes.forEach((item) => item.addEventListener("change", updateCount));

  document.querySelectorAll(".select-group").forEach((button) => {
    button.addEventListener("click", () => {
      const groupItems = checkboxes.filter((item) => item.dataset.group === button.dataset.group);
      const shouldSelect = groupItems.some((item) => !item.checked);
      groupItems.forEach((item) => { item.checked = shouldSelect; });
      button.textContent = shouldSelect ? "取消本组" : "选择本组";
      updateCount();
    });
  });

  document.querySelectorAll(".delete-group-form").forEach((form) => {
    form.addEventListener("submit", (event) => {
      const name = form.dataset.name || "该分组";
      if (!window.confirm(`确定删除“${name}”及其中的全部图片和识别结果吗？此操作无法撤销。`)) {
        event.preventDefault();
      }
    });
  });

  const bulkForm = document.querySelector("#bulk-form");
  if (bulkForm) {
    bulkForm.addEventListener("submit", (event) => {
      if (!checkboxes.some((item) => item.checked)) {
        event.preventDefault();
        window.alert("请先选择至少一张图片。");
      }
    });
  }
});
